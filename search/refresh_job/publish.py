"""Publish the top-up's package as a new revision of the search's dataset.

Run by the top-up's job when ``REFRESH_PUBLISH`` is ``on``, or by hand. It
uploads the package step 09 built to the dataset the search service's image is
built from, in one commit, and writes the revision and the hash of the
package's manifest beside the top-up's reports, in ``published.json``. Those
two values pin the next image of the service
(``search/refresh_job/cloudbuild-search.yaml``). huggingface_hub reads the
token from ``HF_TOKEN`` or from a login, and never prints it.

Usage::

    python search/refresh_job/publish.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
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
    manifest = json.loads((package_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    message = f"Top-up: speeches to {manifest['last_date']}"

    from huggingface_hub import HfApi

    published = publish(HfApi(), package_dir, settings.service.dataset, message)
    (live / REPORTS_DIR / PUBLISHED_NAME).write_text(
        json.dumps(published, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info(
        "%s at revision %s, manifest %s",
        published["repo"],
        published["revision"],
        published["manifest_sha256"],
    )


if __name__ == "__main__":
    main()
