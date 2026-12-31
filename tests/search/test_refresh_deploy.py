"""Tests for search/refresh_job/deploy.py, the build and deploy of a published package."""

from __future__ import annotations

import datetime
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
import yaml

from search.config import ReleaseSettings

SCRIPT = Path(__file__).resolve().parents[2] / "search" / "refresh_job" / "deploy.py"


def load_deploy() -> ModuleType:
    """Import the script, which is not in a package."""
    spec = importlib.util.spec_from_file_location("refresh_deploy", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


deploy_script = load_deploy()

RELEASE = ReleaseSettings(
    project="proj",
    region="reg",
    service="search",
    image="reg-docker.pkg.dev/proj/repo/search",
    source="https://github.com/owner/repo.git",
    branch="main",
    build_account="builder@proj.iam.gserviceaccount.com",
    build_timeout_s=1800,
    health_attempts=3,
)
CONFIG = yaml.safe_load(deploy_script.BUILD_CONFIG.read_text(encoding="utf-8"))
SERVICE_URL = "https://run.googleapis.com/v2/projects/proj/locations/reg/services/search"
BUILDS_URL = "https://cloudbuild.googleapis.com/v1/projects/proj/locations/reg/builds"
REVISIONS = "projects/proj/locations/reg/services/search/revisions/"
NEW_DIGEST = "n" * 64


class FakeCloud:
    """Cloud Build, Cloud Run and the service's ``/health``, as far as the script uses them."""

    def __init__(
        self,
        build_status: str = "SUCCESS",
        ready: bool = True,
        serves_new: bool = True,
        settles: bool = True,
    ):
        self.build_status = build_status
        self.ready = ready
        self.serves_new = serves_new
        self.settles = settles
        self.build_looks = 0
        self.unsettled_looks = 0
        self.requests: list[tuple[str, str, Any]] = []
        self.service: dict[str, Any] = {
            "name": "projects/proj/locations/reg/services/search",
            "etag": "e1",
            "uri": "https://search.run.app",
            "template": {"revision": "search-00009-old", "containers": [{"image": "old"}]},
            "traffic": [{"type": "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST", "percent": 100}],
            "latestReadyRevision": REVISIONS + "search-00009-old",
            "latestCreatedRevision": REVISIONS + "search-00009-old",
            "generation": "9",
            "observedGeneration": "9",
            "reconciling": False,
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        url = str(request.url)
        self.requests.append((request.method, url, body))
        if url == "https://api.github.com/repos/owner/repo/commits/main":
            return httpx.Response(200, text="c" * 40)
        if url == BUILDS_URL and request.method == "POST":
            return httpx.Response(200, json={"metadata": {"build": {"id": "b1"}}})
        if url == f"{BUILDS_URL}/b1":
            self.build_looks += 1
            if self.build_looks < 2:
                return httpx.Response(200, json={"status": "WORKING"})
            return httpx.Response(
                200,
                json={
                    "status": self.build_status,
                    "results": {"images": [{"name": "x", "digest": "sha256:d1"}]},
                },
            )
        if url == SERVICE_URL and request.method == "GET":
            if self.service["reconciling"]:
                # Cloud Run applies a change over a look or two.
                self.unsettled_looks += 1
                if self.settles and self.unsettled_looks >= 2:
                    self.service["observedGeneration"] = self.service["generation"]
                    self.service["reconciling"] = False
            return httpx.Response(200, json=self.service)
        if url.startswith(SERVICE_URL + "?updateMask=") and request.method == "PATCH":
            masked = url.split("=", 1)[1].split(",")
            assert set(body) == set(masked)
            self.service = {**self.service, **body}
            self.service["generation"] = str(int(self.service["generation"]) + 1)
            self.service["reconciling"] = True
            self.unsettled_looks = 0
            if body["traffic"][0]["type"].endswith("LATEST"):
                self.service["latestCreatedRevision"] = REVISIONS + "search-00010-new"
                if self.ready:
                    self.service["latestReadyRevision"] = REVISIONS + "search-00010-new"
            return httpx.Response(200, json={"name": "operations/o1", "done": False})
        if url == "https://search.run.app/health":
            digest = NEW_DIGEST if self.serves_new else "o" * 64
            return httpx.Response(200, json={"status": "ok", "manifest_sha256": digest})
        return httpx.Response(404, text=f"unexpected {request.method} {url}")


def reports(tmp_path: Path, published: str | None = "p" * 40) -> Path:
    """The top-up's reports, with the running package and what was published."""
    directory = tmp_path / "reports"
    directory.mkdir()
    deployed = {"repo": "owner/index", "revision": "r" * 40, "manifest_sha256": "o" * 64}
    (directory / "deployed.json").write_text(json.dumps(deployed), encoding="utf-8")
    if published is not None:
        record = {"repo": "owner/index", "revision": published, "manifest_sha256": NEW_DIGEST}
        (directory / "published.json").write_text(json.dumps(record), encoding="utf-8")
    return directory


def run(fake: FakeCloud, directory: Path, built: str = NEW_DIGEST) -> dict[str, Any] | None:
    """One release against *fake*, without waiting, of a run that built *built*."""
    client = httpx.Client(transport=httpx.MockTransport(fake.handle))
    cloud = deploy_script.Cloud(client, "token")
    return deploy_script.release_package(
        client,
        cloud,
        RELEASE,
        directory,
        built,
        CONFIG,
        datetime.date(2027, 1, 2),
        sleep=lambda _: None,
    )


def test_a_published_package_is_built_from_the_branch_and_deployed(tmp_path):
    fake = FakeCloud()
    directory = reports(tmp_path)

    record = run(fake, directory)

    created = next(body for method, url, body in fake.requests if url == BUILDS_URL)
    assert created["source"] == {"gitSource": {"url": RELEASE.source, "revision": "c" * 40}}
    assert created["substitutions"] == {
        "_TAG": "refresh-20270102-pppppppp",
        "_INDEX_REVISION": "p" * 40,
        "_INDEX_MANIFEST_SHA256": NEW_DIGEST,
    }
    assert created["steps"] == CONFIG["steps"]
    assert created["serviceAccount"].endswith("/serviceAccounts/" + RELEASE.build_account)
    patched = next(body for method, url, body in fake.requests if method == "PATCH")
    assert patched["template"]["containers"][0]["image"] == RELEASE.image + "@sha256:d1"
    assert "revision" not in patched["template"]
    assert record is not None
    assert record["revision"] == "p" * 40
    assert record["commit"] == "c" * 40
    assert record["cloud_run_revision"] == "search-00010-new"
    written = json.loads((directory / "deployed.json").read_text(encoding="utf-8"))
    assert written == record


def test_nothing_is_built_when_the_service_runs_the_published_package(tmp_path):
    fake = FakeCloud()

    assert run(fake, reports(tmp_path, published="r" * 40)) is None
    assert fake.requests == []


def test_a_package_published_by_an_earlier_run_is_not_deployed(tmp_path):
    fake = FakeCloud()

    assert run(fake, reports(tmp_path), built="e" * 64) is None
    assert fake.requests == []


def test_the_deploy_never_asks_for_an_operation(tmp_path):
    fake = FakeCloud()

    run(fake, reports(tmp_path))

    assert not any("/operations/" in url for _, url, _ in fake.requests)


def test_a_change_cloud_run_does_not_apply_stops_the_run(tmp_path):
    fake = FakeCloud(settles=False)
    directory = reports(tmp_path)

    with pytest.raises(SystemExit, match="did not apply"):
        run(fake, directory)
    assert json.loads((directory / "deployed.json").read_text())["revision"] == "r" * 40


def test_the_rollback_goes_to_the_revision_that_held_the_traffic(tmp_path):
    fake = FakeCloud(serves_new=False)
    # A rollback by hand left the traffic on an older revision than the newest ready one.
    fake.service["latestReadyRevision"] = REVISIONS + "search-00010-bad"
    fake.service["latestCreatedRevision"] = REVISIONS + "search-00010-bad"
    fake.service["trafficStatuses"] = [
        {
            "type": "TRAFFIC_TARGET_ALLOCATION_TYPE_REVISION",
            "revision": "search-00009-old",
            "percent": 100,
        }
    ]

    with pytest.raises(SystemExit, match="search-00009-old"):
        run(fake, reports(tmp_path))
    patches = [body for method, _, body in fake.requests if method == "PATCH"]
    assert patches[-1]["traffic"][0]["revision"] == "search-00009-old"


def test_nothing_is_built_before_anything_is_published(tmp_path):
    fake = FakeCloud()

    assert run(fake, reports(tmp_path, published=None)) is None
    assert fake.requests == []


def test_a_failed_build_deploys_nothing(tmp_path):
    fake = FakeCloud(build_status="FAILURE")
    directory = reports(tmp_path)

    with pytest.raises(SystemExit, match="FAILURE"):
        run(fake, directory)
    assert not any(method == "PATCH" for method, _, _ in fake.requests)
    assert json.loads((directory / "deployed.json").read_text())["revision"] == "r" * 40


def test_a_revision_that_does_not_start_leaves_the_old_one_serving(tmp_path):
    fake = FakeCloud(ready=False)
    directory = reports(tmp_path)

    with pytest.raises(SystemExit, match="not ready"):
        run(fake, directory)
    assert json.loads((directory / "deployed.json").read_text())["revision"] == "r" * 40


def test_a_revision_with_the_wrong_manifest_loses_its_traffic(tmp_path):
    fake = FakeCloud(serves_new=False)
    directory = reports(tmp_path)

    with pytest.raises(SystemExit, match="search-00009-old"):
        run(fake, directory)
    patches = [body for method, _, body in fake.requests if method == "PATCH"]
    assert patches[-1]["traffic"] == [
        {
            "type": "TRAFFIC_TARGET_ALLOCATION_TYPE_REVISION",
            "revision": "search-00009-old",
            "percent": 100,
        }
    ]
    health = [url for _, url, _ in fake.requests if url.endswith("/health")]
    assert len(health) == RELEASE.health_attempts
    assert json.loads((directory / "deployed.json").read_text())["revision"] == "r" * 40


def test_the_build_config_stops_without_a_package():
    assert CONFIG["substitutions"]["_INDEX_REVISION"] == "unpublished"
    assert CONFIG["substitutions"]["_INDEX_MANIFEST_SHA256"] == "unpublished"
