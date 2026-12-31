"""Publish the top-up's package as a new revision of the search's dataset.

Run by the top-up's job when ``REFRESH_PUBLISH`` is ``on``, or by hand. It
sets the package step 09 built against the one the search service runs, which
``deployed.json`` beside the top-up's reports names. If a setting differs, it
publishes nothing and fails, so that the change waits for a person. If the
speeches, the passages and the vectors are the same, there is nothing new, and
it publishes nothing. Otherwise it uploads the package to the dataset the
service's image is built from, in one commit, and writes the revision and the
hash of the package's manifest to ``published.json``, which holds nothing from
an earlier run. Those two values pin
the next image of the service (``search/refresh_job/deploy.py``).
huggingface_hub reads the token from ``HF_TOKEN`` or from a login, and never
prints it.

Usage::

    python search/refresh_job/publish.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from search.cli import add_data_root_argument, configure_logging, settings_from
from search.corpus.refresh import REPORTS_DIR

logger = logging.getLogger("publish")

#: The package's directory below the live directory, as step 09 writes it.
PACKAGES_DIR = "package"
#: The package's manifest, whose hash pins the image.
MANIFEST_NAME = "package.json"
#: What was published, beside the top-up's reports.
PUBLISHED_NAME = "published.json"
#: The package the service runs, beside the top-up's reports.
DEPLOYED_NAME = "deployed.json"
#: The parts of a package's manifest that the test split measured. A package
#: that differs from the running one in any of them is not published.
SETTINGS = ("retrieval", "embedding", "answer")
#: The hashes of the reports those settings come from.
SETTING_SOURCES = ("bm25_tuning_sha256", "hybrid_tuning_sha256", "answer_run_sha256")
#: The hashes of what a package holds. A top-up changes only these.
DATA_SOURCES = ("speeches_sha256", "passages_sha256", "vectors_sha256")


class Uploader(Protocol):
    """The part of ``huggingface_hub.HfApi`` that uploads a folder."""

    def upload_folder(self, **kwargs: Any) -> Any:
        """Upload a folder in one commit and return the commit's info."""


def publish(api: Uploader, package_dir: Path, repo: str, message: str) -> dict[str, str]:
    """Upload *package_dir* to the dataset *repo* in one commit.

    Args:
        api: The uploader, ``HfApi()`` outside the tests.
        package_dir: The package step 09 built.
        repo: The dataset, for example ``MartinBlomqvist/fraga-protokollet-index``.
        message: The commit's message.

    Returns:
        The dataset, the revision of the new commit and the SHA-256 of the
        package's manifest, as the service's image is pinned to them.

    Raises:
        FileNotFoundError: If the package has no manifest.
    """
    manifest = package_dir / MANIFEST_NAME
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    commit = api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(package_dir),
        commit_message=message,
    )
    return {"repo": repo, "revision": str(commit.oid), "manifest_sha256": digest}


def changed_settings(new: dict[str, Any], running: dict[str, Any]) -> list[str]:
    """The settings in which the manifest *new* differs from *running*.

    Args:
        new: The manifest of the package step 09 built.
        running: The manifest of the package the service runs.

    Returns:
        The names of the parts that differ, empty if none does.
    """
    changed = [name for name in SETTINGS if new.get(name) != running.get(name)]
    new_sources, running_sources = new.get("sources", {}), running.get("sources", {})
    changed += [
        f"sources.{name}"
        for name in SETTING_SOURCES
        if new_sources.get(name) != running_sources.get(name)
    ]
    return changed


def holds_the_same(new: dict[str, Any], running: dict[str, Any]) -> bool:
    """Whether the two manifests' packages hold the same speeches, passages and vectors."""
    new_sources, running_sources = new.get("sources", {}), running.get("sources", {})
    return all(new_sources.get(name) == running_sources.get(name) for name in DATA_SOURCES)


def fetch_manifest(repo: str, revision: str) -> dict[str, Any]:
    """The manifest of the package at *revision* of the dataset *repo*."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, MANIFEST_NAME, repo_type="dataset", revision=revision)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def release(
    api: Uploader,
    live: Path,
    package_dir: Path,
    repo: str,
    fetch: Callable[[str, str], dict[str, Any]] = fetch_manifest,
) -> dict[str, str] | None:
    """Publish the package in *package_dir* if it is new and has the running settings.

    Args:
        api: Uploads the folder.
        live: The top-up's directory, whose reports name the running package.
        package_dir: The package step 09 built.
        repo: The dataset to publish to.
        fetch: Reads the manifest at a revision of the dataset.

    Returns:
        The repository, the revision and the manifest's hash, as written to
        ``published.json``, or None when there was nothing new.

    Raises:
        SystemExit: If no record names the running package, or if a setting
            differs from it.
    """
    deployed_path = live / REPORTS_DIR / DEPLOYED_NAME
    published_path = live / REPORTS_DIR / PUBLISHED_NAME
    # A record from an earlier run must not pass for this run's.
    published_path.unlink(missing_ok=True)
    if not deployed_path.is_file():
        raise SystemExit(f"{deployed_path} does not say which package the service runs.")
    deployed = json.loads(deployed_path.read_text(encoding="utf-8"))
    manifest = json.loads((package_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    running = fetch(deployed["repo"], deployed["revision"])
    changed = changed_settings(manifest, running)
    if changed:
        raise SystemExit(
            "The package differs from the one the service runs in "
            + ", ".join(changed)
            + ". It is not published; that change needs a person."
        )
    if holds_the_same(manifest, running):
        logger.info("The package holds what the running one holds; nothing to publish.")
        return None
    message = f"Top-up: speeches to {manifest['last_date']}"
    published = publish(api, package_dir, repo, message)
    published_path.write_text(
        json.dumps(published, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return published


def main() -> None:
    """Publish the package of the last top-up and write what was published."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    args = parser.parse_args()

    configure_logging()
    settings = settings_from(args)
    if settings.refresh is None:
        raise SystemExit("The settings have no refresh section.")
    live = settings.refresh.dir
    package_dir = live / PACKAGES_DIR / settings.service.package

    from huggingface_hub import HfApi

    published = release(HfApi(), live, package_dir, settings.service.dataset)
    if published is not None:
        logger.info(
            "%s at revision %s, manifest %s",
            published["repo"],
            published["revision"],
            published["manifest_sha256"],
        )


if __name__ == "__main__":
    main()
