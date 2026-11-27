"""Tests for the weekly top-up of the search corpus."""

from __future__ import annotations

import asyncio
import hashlib
import os
from datetime import date
from pathlib import Path

import httpx
import pytest

from search.corpus.fetch import FetchedFile, Manifest
from search.corpus.links import HostThrottle
from search.corpus.passages import pack
from search.corpus.refresh import (
    CorpusPaths,
    changed_sessions,
    compare_corpora,
    dataset_sizes,
    seed_datasets,
    session_of,
    sessions_to_fetch,
    summarize,
)
from search.corpus.store import PASSAGES_NAME, SPEECHES_NAME, write_passages, write_speeches
from tests.search.corpus_kit import speech

TEMPLATE = "https://example.org/anforande-{session}.json.zip"


def entry(session: str, size: int, sha256: str = "0" * 64) -> FetchedFile:
    """One dataset in a manifest."""
    name = f"anforande-{session.replace('/', '')}.json.zip"
    return FetchedFile(
        session=session,
        file=name,
        url=f"https://example.org/{name}",
        bytes=size,
        sha256=sha256,
        fetched=date(2026, 11, 20),
    )


def write_corpus(directory: Path, speeches: list) -> CorpusPaths:
    """Write a corpus's speeches, and the passages packed from them."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = CorpusPaths(speeches=directory / SPEECHES_NAME, passages=directory / PASSAGES_NAME)
    write_speeches(paths.speeches, [speeches])
    write_passages(paths.passages, [[passage for item in speeches for passage in pack(item, 200)]])
    return paths


class TestSessions:
    @pytest.mark.parametrize(
        ("day", "session"),
        [
            (date(2026, 11, 27), "2026/27"),
            (date(2027, 6, 30), "2026/27"),
            (date(2027, 8, 31), "2026/27"),
            (date(2027, 9, 1), "2027/28"),
        ],
    )
    def test_a_session_runs_from_september(self, day, session):
        assert session_of(day) == session


class TestWhatToFetch:
    known = Manifest(files=(entry("2025/26", 10), entry("2026/27", 20)))

    def test_the_newest_session_is_fetched_even_at_the_same_size(self):
        assert sessions_to_fetch(self.known, {"2025/26": 10, "2026/27": 20}) == ["2026/27"]

    def test_an_older_session_is_fetched_when_its_size_changes(self):
        sizes = {"2025/26": 11, "2026/27": 20}

        assert sessions_to_fetch(self.known, sizes) == ["2025/26", "2026/27"]

    def test_a_new_session_is_fetched(self):
        sizes = {"2025/26": 10, "2026/27": 20, "2027/28": 5}

        assert sessions_to_fetch(self.known, sizes) == ["2027/28"]

    def test_a_session_not_yet_published_is_passed_over(self):
        sizes = {"2025/26": 10, "2026/27": 20, "2027/28": None}

        assert sessions_to_fetch(self.known, sizes) == ["2026/27"]

    def test_a_dataset_the_host_no_longer_has_stops_the_run(self):
        with pytest.raises(ValueError, match="2025/26"):
            sessions_to_fetch(self.known, {"2025/26": None, "2026/27": 20})

    def test_a_gap_before_the_newest_session_stops_the_run(self):
        sizes = {"2025/26": 10, "2026/27": None, "2027/28": 5}

        with pytest.raises(ValueError, match="2026/27"):
            sessions_to_fetch(self.known, sizes)

    def test_a_host_with_no_dataset_stops_the_run(self):
        with pytest.raises(ValueError, match="none"):
            sessions_to_fetch(self.known, {"2025/26": None})

    def test_only_the_datasets_with_other_bytes_count_as_changed(self):
        after = Manifest(files=(entry("2025/26", 10), entry("2026/27", 21, "1" * 64)))

        assert changed_sessions(self.known, after) == ["2026/27"]


class TestSizes:
    def sizes(self, handler, sessions):
        async def ask():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await dataset_sizes(
                    sessions,
                    url_template=TEMPLATE,
                    client=client,
                    throttle=HostThrottle(0.0),
                    backoff_seconds=0.0,
                )

        return asyncio.run(ask())

    def test_the_host_gives_each_size_and_lacks_a_session_not_yet_published(self):
        def handler(request):
            assert request.method == "HEAD"
            if request.url.path.endswith("202728.json.zip"):
                return httpx.Response(404)
            return httpx.Response(200, headers={"content-length": "1124392"})

        sizes = self.sizes(handler, ["2026/27", "2027/28"])

        assert sizes == {"2026/27": 1124392, "2027/28": None}

    def test_a_server_error_is_asked_again(self):
        answers = iter([httpx.Response(503), httpx.Response(200, headers={"content-length": "7"})])

        assert self.sizes(lambda request: next(answers), ["2026/27"]) == {"2026/27": 7}

    def test_an_answer_without_a_size_stops_the_run(self):
        with pytest.raises(ValueError, match="size"):
            self.sizes(lambda request: httpx.Response(200), ["2026/27"])

    def test_a_refusal_stops_the_run(self):
        with pytest.raises(httpx.HTTPStatusError):
            self.sizes(lambda request: httpx.Response(403), ["2026/27"])


class TestSeeding:
    def measured(self, tmp_path: Path) -> tuple[Manifest, Path]:
        base = tmp_path / "raw_anforanden"
        base.mkdir()
        body = b"the measured bytes"
        (base / "anforande-202627.json.zip").write_bytes(body)
        manifest = Manifest(files=(entry("2026/27", len(body), hashlib.sha256(body).hexdigest()),))
        return manifest, base

    def test_the_live_datasets_start_as_the_measured_ones(self, tmp_path):
        manifest, base = self.measured(tmp_path)
        live = tmp_path / "live" / "raw"

        assert seed_datasets(manifest, base, live) == manifest
        assert (live / "anforande-202627.json.zip").read_bytes() == b"the measured bytes"

    def test_a_dataset_fetched_again_leaves_the_measured_file_as_it_was(self, tmp_path):
        manifest, base = self.measured(tmp_path)
        live = tmp_path / "live" / "raw"
        seed_datasets(manifest, base, live)
        fetched = live / "anforande-202627.json.zip.part"
        fetched.write_bytes(b"new bytes")

        os.replace(fetched, live / "anforande-202627.json.zip")

        assert (live / "anforande-202627.json.zip").read_bytes() == b"new bytes"
        assert (base / "anforande-202627.json.zip").read_bytes() == b"the measured bytes"

    def test_a_file_no_manifest_vouches_for_stops_the_seeding(self, tmp_path):
        manifest, base = self.measured(tmp_path)
        live = tmp_path / "live" / "raw"
        live.mkdir(parents=True)
        (live / "anforande-202627.json.zip").write_bytes(b"stray")

        with pytest.raises(FileExistsError):
            seed_datasets(manifest, base, live)


class TestComparison:
    autumn = date(2025, 11, 12)
    now = date(2026, 11, 25)

    def corpora(self, tmp_path: Path) -> tuple[CorpusPaths, CorpusPaths]:
        kept = speech("H30920", 1, ["Fru talman! Vi står fast."], day=self.autumn)
        deployed = [
            kept,
            speech("H30920", 2, ["Det gäller skolan."], day=self.autumn),
            speech("H30920", 3, ["Jag yrkar bifall."], day=self.autumn),
        ]
        live = [
            kept,
            speech("H30920", 2, ["Det gäller skolan och vården."], day=self.autumn),
            speech("HE0912", 4, ["Herr talman! Ny debatt."], day=self.now),
            speech("HE0912", 5, ["Fru talman! Vi står fast."], day=self.now),
        ]
        return write_corpus(tmp_path / "deployed", deployed), write_corpus(tmp_path / "live", live)

    def test_counts_what_was_added_changed_and_removed_by_session(self, tmp_path):
        delta, _ = compare_corpora(*self.corpora(tmp_path))

        assert (delta.speeches.added, delta.speeches.changed, delta.speeches.removed) == (2, 1, 1)
        assert (delta.passages.added, delta.passages.changed, delta.passages.removed) == (2, 1, 1)
        by_session = {item.session: item for item in delta.sessions}
        assert set(by_session) == {"2025/26", "2026/27"}
        assert by_session["2025/26"].speeches.changed == 1
        assert by_session["2025/26"].speeches.removed == 1
        assert by_session["2026/27"].speeches.added == 2

    def test_only_a_text_the_service_lacks_needs_a_vector(self, tmp_path):
        delta, needed = compare_corpora(*self.corpora(tmp_path))

        assert delta.new_vectors == 2
        assert [(position, text) for position, _, text in needed] == [
            (1, "Det gäller skolan och vården."),
            (2, "Herr talman! Ny debatt."),
        ]

    def test_a_corpus_set_against_itself_changes_nothing(self, tmp_path):
        deployed, _ = self.corpora(tmp_path)
        delta, needed = compare_corpora(deployed, deployed)

        assert delta.sessions == () and needed == []

    def test_a_summary_gives_the_last_speech_date(self, tmp_path):
        _, live = self.corpora(tmp_path)
        summary = summarize(live)

        assert (summary.speeches, summary.passages) == (4, 4)
        assert (summary.first_date, summary.last_date) == (self.autumn, self.now)
