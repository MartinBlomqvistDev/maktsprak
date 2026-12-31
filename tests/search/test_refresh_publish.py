"""Tests for search/refresh_job/publish.py, the upload of a top-up's package."""

from __future__ import annotations

import hashlib
import importlib.util
import json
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


SETTINGS = {
    "retrieval": {"k1": 1.2},
    "embedding": {"name": "qwen3-8b", "provider": "primeintellect"},
    "answer": {"model": "claude"},
}


def manifest(speeches: str = "s1", **changed: Any) -> dict[str, Any]:
    """A package's manifest with the running settings, and *changed* on top."""
    sources = {
        "speeches_sha256": speeches,
        "passages_sha256": "p-" + speeches,
        "vectors_sha256": "v-" + speeches,
        "bm25_tuning_sha256": "bm25",
        "hybrid_tuning_sha256": "hybrid",
        "answer_run_sha256": "run",
    }
    sources.update(changed.pop("sources", {}))
    return {**SETTINGS, "last_date": "2026-12-21", "sources": sources, **changed}


def top_up(tmp_path: Path, new: dict[str, Any], deployed: bool = True) -> tuple[Path, Path]:
    """A top-up's directory with a package and a record of the running one."""
    live = tmp_path / "live"
    reports = live / "reports"
    reports.mkdir(parents=True)
    package = live / "package" / "full-200-qwen3-8b"
    package.mkdir(parents=True)
    (package / "package.json").write_text(json.dumps(new), encoding="utf-8")
    if deployed:
        (reports / "deployed.json").write_text(
            json.dumps({"repo": "owner/index", "revision": "r" * 40}), encoding="utf-8"
        )
    return live, package


def test_a_new_package_with_the_running_settings_is_published(tmp_path):
    live, package = top_up(tmp_path, manifest("s2"))
    api = FakeApi()
    asked: list[tuple[str, str]] = []

    def fetch(repo: str, revision: str) -> dict[str, Any]:
        asked.append((repo, revision))
        return manifest("s1")

    published = publish_script.release(api, live, package, "owner/index", fetch)

    assert asked == [("owner/index", "r" * 40)]
    assert published is not None and published["revision"] == "a" * 40
    assert api.calls[0]["commit_message"] == "Top-up: speeches to 2026-12-21"
    written = json.loads((live / "reports" / "published.json").read_text(encoding="utf-8"))
    assert written == published


def test_a_package_that_holds_nothing_new_is_not_published(tmp_path):
    live, package = top_up(tmp_path, manifest("s1", created="later"))
    api = FakeApi()

    published = publish_script.release(api, live, package, "owner/index", lambda *_: manifest("s1"))

    assert published is None
    assert api.calls == []
    assert not (live / "reports" / "published.json").exists()


def test_a_record_from_an_earlier_run_is_cleared_when_nothing_is_published(tmp_path):
    live, package = top_up(tmp_path, manifest("s1"))
    stale = {"repo": "owner/index", "revision": "o" * 40, "manifest_sha256": "o" * 64}
    (live / "reports" / "published.json").write_text(json.dumps(stale), encoding="utf-8")

    published = publish_script.release(
        FakeApi(), live, package, "owner/index", lambda *_: manifest("s1")
    )

    assert published is None
    assert not (live / "reports" / "published.json").exists()


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        ({"embedding": {"name": "qwen3-8b", "provider": "deepinfra"}}, "embedding"),
        ({"answer": {"model": "other"}}, "answer"),
        ({"sources": {"hybrid_tuning_sha256": "new"}}, "sources.hybrid_tuning_sha256"),
    ],
)
def test_a_package_whose_settings_differ_is_not_published(tmp_path, changed, named):
    live, package = top_up(tmp_path, manifest("s2", **changed))
    api = FakeApi()

    with pytest.raises(SystemExit, match=named):
        publish_script.release(api, live, package, "owner/index", lambda *_: manifest("s1"))
    assert api.calls == []


def test_nothing_is_published_without_a_record_of_the_running_package(tmp_path):
    live, package = top_up(tmp_path, manifest("s2"), deployed=False)
    api = FakeApi()

    with pytest.raises(SystemExit, match="deployed.json"):
        publish_script.release(api, live, package, "owner/index", lambda *_: manifest("s1"))
    assert api.calls == []
