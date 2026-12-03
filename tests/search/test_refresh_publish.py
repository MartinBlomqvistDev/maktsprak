"""Tests for search/refresh_job/publish.py, the upload of a top-up's package."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "search" / "refresh_job" / "publish.py"


def load_publish() -> ModuleType:
    """Import the script, which is not in a package."""
    spec = importlib.util.spec_from_file_location("refresh_publish", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


publish_script = load_publish()


@dataclass
class Commit:
    oid: str


class FakeApi:
    """Records the upload it is asked for, as ``HfApi`` would make it."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def upload_folder(self, **kwargs: Any) -> Commit:
        self.calls.append(kwargs)
        return Commit(oid="a" * 40)


def test_the_package_goes_up_in_one_commit_with_its_manifests_hash(tmp_path):
    package = tmp_path / "full-200-qwen3-8b"
    package.mkdir()
    (package / "package.json").write_bytes(b'{"last_date": "2026-12-02"}\n')
    api = FakeApi()

    published = publish_script.publish(api, package, "owner/index", "Top-up")

    assert published == {
        "repo": "owner/index",
        "revision": "a" * 40,
        "manifest_sha256": hashlib.sha256(b'{"last_date": "2026-12-02"}\n').hexdigest(),
    }
    assert api.calls == [
        {
            "repo_id": "owner/index",
            "repo_type": "dataset",
            "folder_path": str(package),
            "commit_message": "Top-up",
        }
    ]


def test_a_package_without_a_manifest_is_not_uploaded(tmp_path):
    api = FakeApi()

    with pytest.raises(FileNotFoundError):
        publish_script.publish(api, tmp_path, "owner/index", "Top-up")
    assert api.calls == []
