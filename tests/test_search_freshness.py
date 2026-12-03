"""Tests for scripts/check_search_freshness.py, the daily check of the search's index."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, datetime
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_search_freshness.py"


def load_check() -> ModuleType:
    """Import the script, which is not in a package."""
    spec = importlib.util.spec_from_file_location("check_search_freshness", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = load_check()
NOW = datetime(2026, 12, 3, 10, 17)
LAST = date(2026, 11, 25)


def record(party: str, dated: str, published: str) -> dict:
    """One of the Riksdag's speech records."""
    return {
        "dok_id": "HE0925",
        "anforande_nummer": "1",
        "parti": party,
        "dok_datum": dated,
        "systemdatum": published,
    }


class TestOverdue:
    def test_a_speech_published_within_the_grace_is_not_late(self):
        fresh = record("S", "2026-11-30", "2026-11-30 16:02:11")

        assert check.overdue([fresh], LAST, NOW, 9) == []

    def test_a_speech_published_before_the_grace_is_late(self):
        old = record("M", "2026-11-24", "2026-11-23 09:00:00")
        late = record("SD", "2026-11-26", "2026-11-24 09:35:41")

        assert check.overdue([old, late], LAST, NOW, 9) == [late]

    def test_the_speaker_and_members_without_a_party_are_left_out(self):
        speaker = record("", "2026-11-26", "2026-11-24 09:35:41")
        outside = record("-", "2026-11-26", "2026-11-24 09:35:41")

        assert check.overdue([speaker, outside], LAST, NOW, 9) == []

    def test_a_speech_the_index_holds_is_never_late(self):
        held = record("V", "2026-11-25", "2026-11-01 09:00:00")

        assert check.overdue([held], LAST, NOW, 9) == []


class TestReading:
    def test_the_last_day_comes_from_the_search_line(self):
        first = {"type": "search", "index": {"last_date": "2026-11-25"}, "hits": []}
        answer = (json.dumps(first) + "\n" + json.dumps({"type": "done"}) + "\n").encode()

        assert check.index_last_date(answer) == LAST

    def test_another_first_line_stops_the_check(self):
        with pytest.raises(RuntimeError, match="not a search line"):
            check.index_last_date(b'{"type": "error"}\n')

    @pytest.mark.parametrize(
        ("day", "session"),
        [
            (date(2026, 12, 3), "2026/27"),
            (date(2027, 8, 31), "2026/27"),
            (date(2027, 9, 1), "2027/28"),
        ],
    )
    def test_the_session_runs_from_september(self, day, session):
        assert check.session_of(day) == session


def test_the_parties_are_the_pipelines():
    from src.maktsprak_pipeline.config import VALID_PARTIES

    assert frozenset(VALID_PARTIES) == check.VALID_PARTIES
