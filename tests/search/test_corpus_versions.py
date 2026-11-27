"""Tests for the scripts that measure corpus v2: the sample of final protocols, the comparison."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from search.config import load_settings
from search.corpus.passages import pack
from search.corpus.store import (
    CHANGE_LOG_NAME,
    PASSAGES_NAME,
    SPEECH_SCHEMA_V2,
    SPEECHES_NAME,
    write_change_log,
    write_passages,
    write_speeches,
)
from tests.search.corpus_kit import speech

PIPELINE = Path(__file__).resolve().parents[2] / "search" / "pipeline"


def load_script(name: str) -> ModuleType:
    """Import a pipeline script, whose file name is not a module name."""
    spec = importlib.util.spec_from_file_location(name, PIPELINE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    if spec.name in sys.modules:
        return sys.modules[spec.name]
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compare_script = load_script("compare_corpus_versions")
sample_script = load_script("check_final_protocols")


class TestTextChange:
    @pytest.mark.parametrize(
        ("v1", "v2", "kind"),
        [
            (["Tack."], ["Tack."], None),
            (
                ["Statens finanser", "uppvisar ett underskott."],
                ["Statens finanser uppvisar ett underskott."],
                "paragraphing",
            ),
            (["2017-2018 - ja"], ["2017\u20132018 \u2013 ja"], "typography"),
            (
                ["Om bistånd till exempel vet jag."],
                ["Om bistånd, till exempel, vet jag."],
                "punctuation",
            ),
            (["Det har sagt en hel del."], ["Det har sagts en hel del."], "wording"),
        ],
    )
    def test_names_the_most_a_text_changed_in(self, v1, v2, kind):
        assert compare_script.text_change(v1, v2) == kind

    def test_aligned_paragraphs_count_as_changed_added_or_removed(self):
        assert compare_script.paragraph_changes(["a", "b", "c"], ["a", "B", "c", "d"]) == (1, 1, 0)
        assert compare_script.paragraph_changes(["a", "b"], ["ab"]) == (1, 0, 1)
        assert compare_script.paragraph_changes(["a", "b"], ["b"]) == (0, 0, 1)


def write_version(
    directory: Path, speeches: list, log: list[tuple[str, str, str, str]] | None = None
) -> None:
    """Write a corpus version's speeches, passages and, for v2, its change log."""
    directory.mkdir(parents=True, exist_ok=True)
    schema = SPEECH_SCHEMA_V2 if log is not None else None
    if schema is None:
        write_speeches(directory / SPEECHES_NAME, [speeches])
    else:
        write_speeches(directory / SPEECHES_NAME, [speeches], schema)
    write_passages(
        directory / PASSAGES_NAME, [[passage for item in speeches for passage in pack(item, 200)]]
    )
    if log is not None:
        write_change_log(directory / CHANGE_LOG_NAME, log)


class TestComparison:
    def test_counts_each_change_under_its_finding_and_session(self, tmp_path, monkeypatch):
        settings = load_settings(data_root=tmp_path)
        v2_settings = settings.model_copy(
            update={"corpus": settings.corpus.model_copy(update={"version": "v2"})}
        )
        kept = {"protocol_version": "final", "text_source": "record"}
        v1 = [
            speech("H10950", 29, ["Det har sagt en hel del."], speaker="A (FP)"),
            speech("H10950", 30, ["Tack."], speaker="B (M)"),
            speech("H50938", 86, ["Fru talman! Jag delar."], speaker="C (MP)"),
        ]
        v2 = [
            speech("H10950", 29, ["Det har sagts en hel del."], speaker="A (FP)").model_copy(
                update={"protocol_version": "final", "text_source": "protocol"}
            ),
            speech("H10950", 30, ["Tack."], speaker="B (M)").model_copy(update=kept),
        ]
        log = [
            ("H10950-29", "2014/15", "F06", "rebuilt 0.9000"),
            ("H50938-86", "2014/15", "F38", "left out, a stale copy of H50938-84"),
        ]
        write_version(settings.corpus_data, v1)
        write_version(v2_settings.corpus_data, v2, log)
        monkeypatch.setattr(
            compare_script, "price_embedding", lambda settings, changed, every: len(changed)
        )
        monkeypatch.setattr(compare_script, "ComparisonReport", lambda **fields: fields)

        report = compare_script.compare(settings, v2_settings)

        total = report["total"]
        assert (total.speeches_v1, total.speeches_v2) == (3, 2)
        assert (total.speeches_changed, total.speeches_added, total.speeches_removed) == (1, 0, 1)
        assert total.text_changes == {"wording": 1}
        assert (total.passages_changed, total.passages_removed) == (1, 1)
        assert report["by_finding"]["F06"].speeches_changed == 1
        assert report["by_finding"]["F38"].speeches_removed == 1
        assert report["unexplained"] == ()
        assert report["embedding"] == 1
        (session,) = report["sessions"]
        assert session.protocol_versions == {"final/protocol": 1, "final/record": 1}

    def test_a_change_with_no_finding_behind_it_is_listed(self, tmp_path, monkeypatch):
        settings = load_settings(data_root=tmp_path)
        v2_settings = settings.model_copy(
            update={"corpus": settings.corpus.model_copy(update={"version": "v2"})}
        )
        kept = {"protocol_version": "final", "text_source": "record"}
        write_version(settings.corpus_data, [speech("H10950", 30, ["Tack."])])
        write_version(
            v2_settings.corpus_data,
            [speech("H10950", 30, ["Tack så mycket."]).model_copy(update=kept)],
            [],
        )
        monkeypatch.setattr(compare_script, "price_embedding", lambda *args: None)
        monkeypatch.setattr(compare_script, "ComparisonReport", lambda **fields: fields)

        assert compare_script.compare(settings, v2_settings)["unexplained"] == ("H10950-30",)


class TestSample:
    def test_the_summary_counts_each_way_a_speech_can_differ(self):
        def drawn(anf_id: str, **fields: object):
            base = {
                "anf_id": anf_id,
                "session": "2013/14",
                "outcome": "rebuilt",
                "likeness": 1.0,
                "v1_paragraphs": 2,
                "final_paragraphs": 2,
                "v1_words": 100,
                "final_words": 100,
                "identical": False,
                "differ_in_words": False,
                "differ_in_punctuation": False,
                "edits": 0,
                "v1_words_changed": 0,
                "final_words_changed": 0,
                "examples": (),
            }
            return sample_script.SampledSpeech(**{**base, **fields})

        speeches = [
            drawn("H1-1", identical=True),
            drawn("H1-2"),
            drawn("H1-3", differ_in_punctuation=True),
            drawn(
                "H2-1",
                differ_in_words=True,
                differ_in_punctuation=True,
                edits=2,
                v1_words_changed=3,
            ),
            drawn("H2-2", outcome="other_speaker", identical=None, final_paragraphs=None),
        ]

        report = sample_script.summarise(20261127, 38706, speeches)

        assert (report.drawn, report.compared, report.protocols) == (5, 4, 2)
        assert (report.identical, report.differ_only_in_typography) == (1, 1)
        assert (report.differ_in_punctuation_only, report.differ_in_words) == (1, 1)
        assert report.share_differ_in_words == 0.25
        assert report.changed_per_thousand_words == 7.5
        assert report.outcomes == {"other_speaker": 1, "rebuilt": 4}
