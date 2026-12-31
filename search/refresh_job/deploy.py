"""Build the search service's image with the published package and deploy it.

Run by the top-up's job after ``publish.py`` when ``REFRESH_DEPLOY`` is
``on``. ``published.json`` beside the top-up's reports names the package that
was published last, and ``deployed.json`` the one the service runs. Only the
package this run built is deployed: when ``published.json`` names another, or
the package the service runs already, there is nothing to deploy. Otherwise Cloud Build builds the
image from the newest commit of the branch in the settings
(``refresh.release``), looked up on GitHub first, with the steps of
``search_service/cloudbuild.yaml`` and the published revision and manifest
hash, and Cloud Run gets a revision with that image. The script waits on the
service itself until Cloud Run has applied each change, since the job's
account may deploy to the service but not read the project's operations. A
revision that does not
start never takes traffic. A revision that starts but does not report the new
manifest on ``/health`` loses its traffic to the revision before, and the run
fails. Only a deploy that holds is written to ``deployed.json``.

The calls go to the two services' REST APIs with the token of the job's
service account, read from the metadata server, so the image needs no client
library of Google's. Outside Google Cloud, ``GOOGLE_ACCESS_TOKEN`` gives the
token instead.

Usage::

    python search/refresh_job/deploy.py
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from search.cli import add_data_root_argument, configure_logging, settings_from
from search.config import ReleaseSettings
from search.corpus.refresh import REPORTS_DIR

logger = logging.getLogger("deploy")

#: The build's steps, shared with a build by hand.
BUILD_CONFIG = Path(__file__).resolve().parents[2] / "search_service" / "cloudbuild.yaml"
#: The package step 09 built, below the live directory, and its manifest.
PACKAGES_DIR = "package"
MANIFEST_NAME = "package.json"
#: What was published, and what the service runs, beside the top-up's reports.
PUBLISHED_NAME = "published.json"
DEPLOYED_NAME = "deployed.json"
#: Where a job's service account gets its token.
TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
)
#: A token given by hand, for a run outside Google Cloud.
TOKEN_ENV = "GOOGLE_ACCESS_TOKEN"
BUILD_API = "https://cloudbuild.googleapis.com/v1"
GITHUB_API = "https://api.github.com"
RUN_API = "https://run.googleapis.com/v2"
#: The states a build ends in.
BUILD_DONE = frozenset({"SUCCESS", "FAILURE", "INTERNAL_ERROR", "TIMEOUT", "CANCELLED", "EXPIRED"})
#: Seconds between two looks at a build, the service or ``/health``.
POLL_S = 15.0
#: How many looks at the service before a change counts as stuck.
SETTLE_LOOKS = 80


class Cloud:
    """JSON over HTTPS to Google Cloud's APIs, with a bearer token."""

    def __init__(self, client: httpx.Client, token: str) -> None:
        self.client = client
        self.headers = {"Authorization": f"Bearer {token}"}

    def call(self, method: str, url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one request and return its JSON, failing on any status but success."""
        response = self.client.request(method, url, json=body, headers=self.headers)
        if response.is_error:
            raise SystemExit(
                f"{method} {url} answered {response.status_code}: {response.text[:500]}"
            )
        return response.json()


def access_token(client: httpx.Client) -> str:
    """The token of the job's service account, or the one given by hand."""
    given = os.environ.get(TOKEN_ENV)
    if given:
        return given
    response = client.get(TOKEN_URL, headers={"Metadata-Flavor": "Google"})
    response.raise_for_status()
    return response.json()["access_token"]


def newest_commit(client: httpx.Client, release: ReleaseSettings) -> str:
    """The commit at the tip of the branch the image is built from, as GitHub has it."""
    owner_repo = release.source.removeprefix("https://github.com/").removesuffix(".git")
    response = client.get(
        f"{GITHUB_API}/repos/{owner_repo}/commits/{release.branch}",
        headers={"Accept": "application/vnd.github.sha"},
    )
    response.raise_for_status()
    commit = response.text.strip()
    if len(commit) != 40 or not all(c in "0123456789abcdef" for c in commit):
        raise SystemExit(f"GitHub gave no commit for {release.branch}: {commit[:80]!r}")
    return commit


def build_request(
    release: ReleaseSettings,
    commit: str,
    published: dict[str, str],
    tag: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """The build of the service's image with the published package.

    Args:
        release: Where to build.
        commit: The commit of *release.source* to build.
        published: The revision and manifest hash that were published.
        tag: The image's tag.
        config: ``search_service/cloudbuild.yaml``, whose steps and images the
            build runs.

    Returns:
        The body of a request to create the build.
    """
    return {
        "source": {"gitSource": {"url": release.source, "revision": commit}},
        "steps": config["steps"],
        "images": config["images"],
        "substitutions": {
            "_TAG": tag,
            "_INDEX_REVISION": published["revision"],
            "_INDEX_MANIFEST_SHA256": published["manifest_sha256"],
        },
        "serviceAccount": f"projects/{release.project}/serviceAccounts/{release.build_account}",
        "options": {"logging": "CLOUD_LOGGING_ONLY"},
        "timeout": f"{release.build_timeout_s}s",
    }


def build(
    cloud: Cloud,
    release: ReleaseSettings,
    request: dict[str, Any],
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Run the build and wait for it.

    Returns:
        The image by its digest.

    Raises:
        SystemExit: If the build does not succeed.
    """
    builds = f"{BUILD_API}/projects/{release.project}/locations/{release.region}/builds"
    operation = cloud.call("POST", builds, request)
    build_id = operation["metadata"]["build"]["id"]
    logger.info("Build %s started", build_id)
    while True:
        state = cloud.call("GET", f"{builds}/{build_id}")
        if state.get("status") in BUILD_DONE:
            break
        sleep(POLL_S)
    if state["status"] != "SUCCESS":
        raise SystemExit(f"Build {build_id} ended in {state['status']}.")
    return f"{release.image}@{state['results']['images'][0]['digest']}"


def settle(cloud: Cloud, url: str, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Wait until Cloud Run has applied the service's latest change.

    Returns:
        The service as it stands then.

    Raises:
        SystemExit: If the change is not applied within ``SETTLE_LOOKS`` looks.
    """
    for look in range(SETTLE_LOOKS):
        if look:
            sleep(POLL_S)
        service = cloud.call("GET", url)
        applied = str(service.get("observedGeneration")) == str(service.get("generation"))
        if applied and not service.get("reconciling"):
            return service
    raise SystemExit(f"Cloud Run did not apply the change to {url} in time.")


def service_url(release: ReleaseSettings) -> str:
    """The Cloud Run service's address in the API."""
    place = f"projects/{release.project}/locations/{release.region}"
    return f"{RUN_API}/{place}/services/{release.service}"


def short_name(revision: str) -> str:
    """A revision's own name, from its full resource name."""
    return revision.rsplit("/", 1)[-1]


def serving(service: dict[str, Any]) -> str:
    """The revision that holds most of the service's traffic now.

    The newest ready revision need not be it: after a rollback by hand, the
    traffic sits on an older one.
    """
    statuses = [status for status in service.get("trafficStatuses", []) if status.get("revision")]
    if not statuses:
        return service["latestReadyRevision"]
    return max(statuses, key=lambda status: status.get("percent", 0))["revision"]


def deploy(
    cloud: Cloud,
    release: ReleaseSettings,
    image: str,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, str, str]:
    """Give the service a revision with *image*, with all traffic on the newest revision.

    Returns:
        The revision that held the traffic before, the new revision, and the
        service's URL.

    Raises:
        SystemExit: If the new revision is not the newest one ready.
    """
    url = service_url(release)
    service = cloud.call("GET", url)
    previous = serving(service)
    template = dict(service["template"])
    # A name of the revision before would clash; Cloud Run names the new one.
    template.pop("revision", None)
    containers = [dict(container) for container in template["containers"]]
    containers[0]["image"] = image
    template["containers"] = containers
    body = {
        "template": template,
        "traffic": [{"type": "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST", "percent": 100}],
    }
    # The mask keeps every other setting of the service as it is.
    cloud.call("PATCH", f"{url}?updateMask=template,traffic", body)
    service = settle(cloud, url, sleep)
    if service["latestReadyRevision"] != service["latestCreatedRevision"]:
        raise SystemExit(
            f"{short_name(service['latestCreatedRevision'])} is not ready; "
            f"{short_name(service['latestReadyRevision'])} still serves."
        )
    return previous, service["latestReadyRevision"], service["uri"]


def serves(
    client: httpx.Client,
    uri: str,
    digest: str,
    attempts: int,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Whether ``/health`` reports the manifest *digest* within *attempts* asks."""
    for attempt in range(attempts):
        if attempt:
            sleep(POLL_S)
        try:
            response = client.get(f"{uri}/health")
            if response.is_success and response.json().get("manifest_sha256") == digest:
                return True
        except (httpx.HTTPError, ValueError):
            pass
    return False


def roll_back(
    cloud: Cloud,
    release: ReleaseSettings,
    revision: str,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Send all traffic to *revision*."""
    url = service_url(release)
    body = {
        "traffic": [
            {
                "type": "TRAFFIC_TARGET_ALLOCATION_TYPE_REVISION",
                "revision": short_name(revision),
                "percent": 100,
            }
        ],
    }
    cloud.call("PATCH", f"{url}?updateMask=traffic", body)
    settle(cloud, url, sleep)


def release_package(
    client: httpx.Client,
    cloud: Cloud,
    release: ReleaseSettings,
    reports: Path,
    built: str,
    config: dict[str, Any],
    today: datetime.date,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    """Build and deploy the package this run built, once published, if the service does not run it.

    Args:
        client: Asks ``/health``.
        cloud: Calls Cloud Build and Cloud Run.
        release: Where to build and deploy.
        reports: The top-up's reports, with ``published.json`` and ``deployed.json``.
        built: The SHA-256 of the manifest of the package this run built.
        config: ``search_service/cloudbuild.yaml``.
        today: Dates the image's tag.
        sleep: Waits between two looks.

    Returns:
        What was written to ``deployed.json``, or None when there was nothing
        to deploy.

    Raises:
        SystemExit: If the build, the deploy or the check of ``/health`` fails.
    """
    published_path = reports / PUBLISHED_NAME
    deployed_path = reports / DEPLOYED_NAME
    if not deployed_path.is_file():
        raise SystemExit(f"{deployed_path} does not say which package the service runs.")
    deployed = json.loads(deployed_path.read_text(encoding="utf-8"))
    if not published_path.is_file():
        logger.info("Nothing has been published; nothing to deploy.")
        return None
    published = json.loads(published_path.read_text(encoding="utf-8"))
    if published["revision"] == deployed["revision"]:
        logger.info("The service runs revision %s already.", published["revision"])
        return None
    if published["manifest_sha256"] != built:
        logger.info(
            "%s names revision %s, not the package this run built; nothing to deploy.",
            PUBLISHED_NAME,
            published["revision"],
        )
        return None

    tag = f"refresh-{today:%Y%m%d}-{published['revision'][:8]}"
    commit = newest_commit(client, release)
    request = build_request(release, commit, published, tag, config)
    image = build(cloud, release, request, sleep)
    logger.info("Built %s from commit %s", image, commit)
    previous, revision, uri = deploy(cloud, release, image, sleep)
    if not serves(client, uri, published["manifest_sha256"], release.health_attempts, sleep):
        roll_back(cloud, release, previous, sleep)
        raise SystemExit(
            f"{short_name(revision)} did not report manifest {published['manifest_sha256']}; "
            f"the traffic is back on {short_name(previous)}."
        )
    record = {
        **published,
        "image": image,
        "commit": commit,
        "cloud_run_revision": short_name(revision),
        "deployed_on": today.isoformat(),
    }
    deployed_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    logger.info("%s serves revision %s", short_name(revision), published["revision"])
    return record


def main() -> None:
    """Deploy the package published last, if the service does not run it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    args = parser.parse_args()

    configure_logging()
    settings = settings_from(args)
    if settings.refresh is None or settings.refresh.release is None:
        raise SystemExit("The settings have no refresh.release section.")
    config = yaml.safe_load(BUILD_CONFIG.read_text(encoding="utf-8"))
    manifest = settings.refresh.dir / PACKAGES_DIR / settings.service.package / MANIFEST_NAME
    built = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with httpx.Client(timeout=60.0) as client:
        cloud = Cloud(client, access_token(client))
        release_package(
            client,
            cloud,
            settings.refresh.release,
            settings.refresh.dir / REPORTS_DIR,
            built,
            config,
            datetime.datetime.now(datetime.UTC).date(),
        )


if __name__ == "__main__":
    main()
