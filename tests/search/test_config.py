"""Tests for search/config.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
from pydantic import ValidationError

from search.cli import settings_from
from search.config import DATA_ROOT_ENV, REPO_ROOT, load_settings

VALID_YAML = (
    "source:\n"
    "  dataset_url: https://example.org/anforande-{session}.json.zip\n"
    '  first_session: "2002/03"\n'
    '  last_session: "2003/04"\n'
    "corpus:\n"
    '  first_session: "2003/04"\n'
    "data:\n"
    "  raw_anforanden: data/raw_anforanden\n"
    "  search: data/search\n"
    "  legacy_corpus: data/parquet/speeches_full.parquet\n"
    "  party_classifier: data/models/party_classifier\n"
    "tracked:\n"
    "  reports: data/reports/search\n"
    "  questions: data/reports/search/questions\n"
    "passages:\n"
    "  target_words: 200\n"
    "  trial_targets: [120, 320]\n"
    "reconcile:\n"
    "  coverage_threshold: 0.99\n"
    "  edge_tokens: 8\n"
    "  min_sequence_share: 0.6\n"
    "  min_shared_tokens: 5\n"
    "  missing_tokens: 5\n"
    "  surplus_tokens: 20\n"
    "  listed_ids: 60\n"
    "  listed_deviations: 50\n"
    "  listed_missing: 25\n"
    "  listed_tokens: 30\n"
    "links:\n"
    "  seed: 2026\n"
    "  max_requests: 60\n"
    "questions:\n"
    "  seed: 11\n"
    "  pilot_seed: 12\n"
    "  review_seed: 13\n"
    "  sizes: {natural: 30, filtered: 10, stance: 5}\n"
    "  pilot_sizes: {natural: 2, stance: 1}\n"
    "  unanswerable: {off_topic: 5, unknown_speaker: 2, sd_before_2010: 2, after_index: 5}\n"
    "  unanswerable_asked: {off_topic: 6, unknown_speaker: 3, sd_before_2010: 3, after_index: 6}\n"
    "  pilot_unanswerable_asked: 2\n"
    "  rare_share: 0.001\n"
    "  max_passages_per_slot: 12\n"
    "  interpellation_sessions_per_period: 1\n"
    "  pilot_budget_usd: 1.0\n"
    "generation:\n"
    "  model: claude-opus-5-5\n"
    "  effort: low\n"
    "  max_tokens: 8000\n"
    "  batch_discount: 0.5\n"
    "  prices:\n"
    "    claude-opus-5-5: {input: 4.0, output: 20.0}\n"
    "judge:\n"
    "  model: claude-opus-5-5\n"
    "  effort: low\n"
    "  max_tokens: 4000\n"
    "  seed: 14\n"
    "baseline:\n"
    "  k1: [0.9, 1.2]\n"
    "  b: [0.5, 0.75]\n"
    "  resamples: 1000\n"
    "  bootstrap_seed: 15\n"
    "answer:\n"
    "  model: claude-opus-5-5\n"
    "  effort: low\n"
    "  max_tokens: 8000\n"
    "  analyzer: stem-nostop\n"
    "  k1: 1.2\n"
    "  b: 0.9\n"
    "  monthly_budget_usd: 2.0\n"
    "  dev_budget_usd: 38.0\n"
    "  resamples: 1000\n"
    "  bootstrap_seed: 16\n"
    "service:\n"
    "  package: full-200-remote\n"
    "  dataset: someone/index\n"
    "  vector_wait_s: 30\n"
    "  vector_ask_again_s: 4\n"
    "  vector_asks: 3\n"
    "  question_chars: 400\n"
    "  rate_window_s: 3600\n"
    "  searches_per_window: 60\n"
    "  answers_per_window: 10\n"
    "  embedding_cap_usd: 1.0\n"
    "vectors:\n"
    "  candidates:\n"
    "    - name: small\n"
    "      kind: sentence_transformers\n"
    "      model: org/small\n"
    "      revision: abc\n"
    "      dimension: 8\n"
    '      query_prompt: "query: "\n'
    '      document_prompt: ""\n'
    "      max_tokens: 64\n"
    "      licensed: true\n"
    "    - name: remote\n"
    "      kind: openrouter\n"
    "      model: org/remote\n"
    "      revision: def\n"
    "      dimension: 16\n"
    '      query_prompt: ""\n'
    '      document_prompt: ""\n'
    "      provider: someone\n"
    "      quantization: bf16\n"
    "      price_per_million_usd: 0.01\n"
    "      licensed: true\n"
    "  tie_margin: 0.01\n"
    "  api_budget_usd: 10.0\n"
    "  run_cap_usd: 1.0\n"
    "  subset_seed: 16\n"
    "  subset_size: 100\n"
    "  shard_rows: 4\n"
    "  window: 50\n"
    "  rrf_k: [10, 60]\n"
    "  rrf_k_preferred: 60\n"
    "  api_batch_inputs: 8\n"
    "  api_concurrency: 2\n"
)


def _key_rows(key: str, section: str | None) -> tuple[list[str], list[bool]]:
    """The rows of the valid settings, and which of them hold ``  key:``, in *section* if given."""
    rows = VALID_YAML.splitlines(keepends=True)
    current = ""
    marks = []
    for row in rows:
        if not row.startswith(" "):
            current = row.split(":")[0]
        marks.append(row.startswith(f"  {key}:") and section in (None, current))
    assert sum(marks) == 1
    return rows, marks


def without_key(key: str, section: str | None = None) -> str:
    """The valid settings without the row ``  key:``, looked for in *section* if given."""
    rows, marks = _key_rows(key, section)
    return "".join(row for row, marked in zip(rows, marks, strict=True) if not marked)


def with_line_replaced(key: str, line: str, section: str | None = None) -> str:
    """The valid settings with the row ``  key:`` replaced by ``line``, in *section* if given."""
    rows, marks = _key_rows(key, section)
    return "".join(line if marked else row for row, marked in zip(rows, marks, strict=True))


def error_places(error: ValidationError) -> list[tuple[tuple[int | str, ...], str]]:
    """The place and the kind of every problem a validation error holds."""
    return [(item["loc"], item["type"]) for item in error.errors()]


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """A directory standing in for a checkout that holds the bulk data."""
    return tmp_path.resolve()


class TestDataRoot:
    def test_bulk_data_resolves_against_the_data_root(self, data_root):
        settings = load_settings(data_root=data_root)
        assert settings.data.raw_anforanden == data_root / "data" / "raw_anforanden"
        assert settings.data.search == data_root / "data" / "search"
        assert settings.data.legacy_corpus == (
            data_root / "data" / "parquet" / "speeches_full.parquet"
        )
        assert settings.data.party_classifier == (
            data_root / "data" / "models" / "party_classifier"
        )

    def test_tracked_output_stays_in_the_repository(self, data_root):
        settings = load_settings(data_root=data_root)
        assert settings.tracked.reports == REPO_ROOT / "data" / "reports" / "search"

    def test_environment_sets_the_data_root(self, data_root, monkeypatch):
        monkeypatch.setenv(DATA_ROOT_ENV, str(data_root))
        assert load_settings().data.search == data_root / "data" / "search"

    def test_argument_wins_over_the_environment(self, data_root, tmp_path, monkeypatch):
        other = tmp_path / "other"
        other.mkdir()
        monkeypatch.setenv(DATA_ROOT_ENV, str(other))
        assert load_settings(data_root=data_root).data.search == data_root / "data" / "search"

    def test_defaults_to_the_repository_root(self, monkeypatch):
        monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
        assert load_settings().data.search == REPO_ROOT / "data" / "search"

    def test_a_missing_data_root_raises(self, data_root):
        with pytest.raises(FileNotFoundError):
            load_settings(data_root=data_root / "absent")


class TestCorpusVersion:
    def test_the_shipped_settings_build_corpus_v1(self):
        assert load_settings().corpus.version == "v1"

    def test_settings_that_name_no_version_build_corpus_v1(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        settings = load_settings(config_file=config, data_root=data_root)

        assert settings.corpus.version == "v1"
        assert settings.final_protocols is None

    def test_corpus_v1_keeps_its_files_where_they_have_always_been(self, data_root):
        settings = load_settings(data_root=data_root)

        assert settings.corpus_data == settings.data.search
        assert settings.corpus_reports == settings.tracked.reports

    def test_a_later_version_writes_its_files_beside_v1s(self, data_root):
        settings = load_settings(data_root=data_root)
        v2 = settings.model_copy(
            update={"corpus": settings.corpus.model_copy(update={"version": "v2"})}
        )

        assert v2.corpus_data == data_root / "data" / "search" / "v2"
        assert v2.corpus_reports == REPO_ROOT / "data" / "reports" / "search" / "v2"

    def test_an_unknown_version_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace(
            '  first_session: "2003/04"\n', '  first_session: "2003/04"\n  version: v3\n'
        )
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError):
            load_settings(config_file=config, data_root=data_root)

    def test_the_command_line_overrides_the_version(self, data_root):
        args = argparse.Namespace(data_root=data_root, corpus_version="v2")

        assert settings_from(args).corpus.version == "v2"
        assert settings_from(argparse.Namespace(data_root=data_root)).corpus.version == "v1"

    def test_the_shipped_final_protocols_are_fetched_calmly(self):
        final = load_settings().final_protocols

        assert final is not None
        assert final.status_url.startswith("https://data.riksdagen.se/dokumentstatus/")
        assert final.min_interval_s >= 1.0
        assert (final.sample_seed, final.sample_size) == (20261127, 50)


class TestRefresh:
    def test_the_live_corpus_goes_under_the_data_root(self, data_root):
        refresh = load_settings(data_root=data_root).refresh

        assert refresh is not None
        assert refresh.dir == data_root / "data" / "search" / "live"
        assert refresh.min_interval_s >= 1.0
        assert 0 < refresh.cap_usd <= 1.0

    def test_settings_without_a_refresh_section_have_none(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")

        assert load_settings(config_file=config, data_root=data_root).refresh is None

    def test_an_unknown_refresh_setting_raises(self, data_root):
        config = data_root / "config.yaml"
        extra = "refresh:\n  dir: live\n  min_interval_s: 2.0\n  cap_usd: 0.5\n  push: true\n"
        config.write_text(VALID_YAML + extra, encoding="utf-8")
        with pytest.raises(ValidationError):
            load_settings(config_file=config, data_root=data_root)


class TestValidation:
    def test_an_unknown_section_raises(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML + "surprise: 1\n", encoding="utf-8")
        with pytest.raises(ValidationError):
            load_settings(config_file=config, data_root=data_root)

    def test_an_unknown_path_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace(
            "  reports: data/reports/search\n",
            "  reports: data/reports/search\n  extra: data/extra\n",
        )
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError):
            load_settings(config_file=config, data_root=data_root)

    def test_a_missing_path_raises(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML.replace("  search: data/search\n", ""), encoding="utf-8")
        with pytest.raises(ValidationError):
            load_settings(config_file=config, data_root=data_root)

    def test_the_sessions_fetched_and_the_sessions_kept_are_read(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        settings = load_settings(config_file=config, data_root=data_root)
        assert (settings.source.first_session, settings.source.last_session) == (
            "2002/03",
            "2003/04",
        )
        assert settings.corpus.first_session == "2003/04"

    def test_the_shipped_corpus_starts_with_the_2003_04_session(self, data_root):
        settings = load_settings(data_root=data_root)
        assert settings.source.first_session == "2002/03"
        assert settings.corpus.first_session == "2003/04"

    def test_a_missing_corpus_section_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace('corpus:\n  first_session: "2003/04"\n', "")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("corpus",), "missing")]

    def test_an_unknown_corpus_setting_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace(
            'corpus:\n  first_session: "2003/04"\n',
            'corpus:\n  first_session: "2003/04"\n  last_session: "2026/27"\n',
        )
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("corpus", "last_session"), "extra_forbidden")]

    def test_the_passage_settings_are_read(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        settings = load_settings(config_file=config, data_root=data_root)
        assert settings.passages.target_words == 200
        assert settings.passages.trial_targets == (120, 320)

    def test_the_shipped_settings_pack_towards_200_words(self, data_root):
        assert load_settings(data_root=data_root).passages.target_words == 200

    def test_an_unknown_passage_setting_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace(
            "  trial_targets: [120, 320]\n", "  trial_targets: [120, 320]\n  overlap_words: 20\n"
        )
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("passages", "overlap_words"), "extra_forbidden")]

    def test_a_missing_passages_section_raises(self, data_root):
        config = data_root / "config.yaml"
        before, after = VALID_YAML.split("passages:")
        config.write_text(before + "reconcile:" + after.split("reconcile:")[1], encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("passages",), "missing")]

    @pytest.mark.parametrize(
        "key, line",
        [
            ("target_words", "  target_words: 0\n"),
            ("target_words", "  target_words: -5\n"),
            ("trial_targets", "  trial_targets: [120, 0]\n"),
        ],
    )
    def test_a_passage_size_below_one_word_raises(self, data_root, key, line):
        config = data_root / "config.yaml"
        config.write_text(with_line_replaced(key, line), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        places = {place for place, _ in error_places(raised.value)}
        assert places and all(place[:2] == ("passages", key) for place in places)

    @pytest.mark.parametrize(
        "key, line",
        [
            ("target_words", "  target_words: 200\n"),
            ("trial_targets", "  trial_targets: [120, 320]\n"),
            ("target_words", "  target_words: 1\n"),
            ("trial_targets", "  trial_targets: [1]\n"),
        ],
    )
    def test_a_passage_size_of_at_least_one_word_loads(self, data_root, key, line):
        config = data_root / "config.yaml"
        config.write_text(with_line_replaced(key, line), encoding="utf-8")
        assert load_settings(config_file=config, data_root=data_root).passages.target_words >= 1

    def test_the_reconcile_settings_are_read(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        reconcile = load_settings(config_file=config, data_root=data_root).reconcile
        assert reconcile.coverage_threshold == 0.99
        assert (reconcile.edge_tokens, reconcile.min_sequence_share) == (8, 0.6)
        assert (reconcile.min_shared_tokens, reconcile.missing_tokens) == (5, 5)
        assert reconcile.surplus_tokens == 20
        assert (reconcile.listed_ids, reconcile.listed_deviations) == (60, 50)
        assert (reconcile.listed_missing, reconcile.listed_tokens) == (25, 30)

    def test_the_shipped_coverage_threshold_is_the_pre_registered_99_percent(self, data_root):
        assert load_settings(data_root=data_root).reconcile.coverage_threshold == 0.99

    def test_the_shipped_alignment_and_listing_settings(self, data_root):
        reconcile = load_settings(data_root=data_root).reconcile
        assert (reconcile.edge_tokens, reconcile.min_sequence_share) == (8, 0.6)
        assert (reconcile.min_shared_tokens, reconcile.missing_tokens) == (5, 5)
        assert reconcile.surplus_tokens == 20
        assert (reconcile.listed_ids, reconcile.listed_deviations) == (60, 50)
        assert (reconcile.listed_missing, reconcile.listed_tokens) == (25, 30)

    def test_a_missing_reconcile_section_raises(self, data_root):
        config = data_root / "config.yaml"
        before, after = VALID_YAML.split("reconcile:")
        config.write_text(before + "links:" + after.split("links:")[1], encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("reconcile",), "missing")]

    @pytest.mark.parametrize(
        "key",
        [
            "coverage_threshold",
            "edge_tokens",
            "min_sequence_share",
            "min_shared_tokens",
            "missing_tokens",
            "surplus_tokens",
            "listed_ids",
            "listed_deviations",
            "listed_missing",
            "listed_tokens",
        ],
    )
    def test_a_missing_reconcile_key_raises(self, data_root, key):
        config = data_root / "config.yaml"
        config.write_text(without_key(key), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("reconcile", key), "missing")]

    def test_an_unknown_reconcile_key_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace(
            "  listed_tokens: 30\n", "  listed_tokens: 30\n  min_overlap: 3\n"
        )
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("reconcile", "min_overlap"), "extra_forbidden")]

    @pytest.mark.parametrize(
        "key, value",
        [
            ("coverage_threshold", "0"),
            ("coverage_threshold", "1.5"),
            ("coverage_threshold", "-0.1"),
            ("min_sequence_share", "0"),
            ("min_sequence_share", "1.01"),
            ("min_sequence_share", "-0.6"),
            ("edge_tokens", "0"),
            ("min_shared_tokens", "-1"),
            ("missing_tokens", "0"),
            ("surplus_tokens", "-20"),
            ("listed_ids", "0"),
            ("listed_deviations", "-50"),
            ("listed_missing", "0"),
            ("listed_tokens", "0"),
        ],
    )
    def test_a_reconcile_value_out_of_range_raises(self, data_root, key, value):
        config = data_root / "config.yaml"
        config.write_text(with_line_replaced(key, f"  {key}: {value}\n"), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert [place for place, _ in error_places(raised.value)] == [("reconcile", key)]

    def test_a_share_of_exactly_one_is_allowed(self, data_root):
        config = data_root / "config.yaml"
        text = with_line_replaced("min_sequence_share", "  min_sequence_share: 1\n")
        config.write_text(text, encoding="utf-8")
        settings = load_settings(config_file=config, data_root=data_root)
        assert settings.reconcile.min_sequence_share == 1.0

    def test_the_link_settings_are_read(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        links = load_settings(config_file=config, data_root=data_root).links
        assert (links.seed, links.max_requests) == (2026, 60)

    def test_the_shipped_link_settings_are_seed_2026_and_60_requests(self, data_root):
        links = load_settings(data_root=data_root).links
        assert (links.seed, links.max_requests) == (2026, 60)

    def test_a_missing_links_section_raises(self, data_root):
        config = data_root / "config.yaml"
        before, after = VALID_YAML.split("links:")
        config.write_text(before + "questions:" + after.split("questions:")[1], encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("links",), "missing")]

    @pytest.mark.parametrize("key", ["seed", "max_requests"])
    def test_a_missing_link_key_raises(self, data_root, key):
        config = data_root / "config.yaml"
        config.write_text(without_key(key, "links"), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("links", key), "missing")]

    def test_an_unknown_link_key_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace("  max_requests: 60\n", "  max_requests: 60\n  per_session: 2\n")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("links", "per_session"), "extra_forbidden")]

    @pytest.mark.parametrize("value", ["0", "-3"])
    def test_a_request_limit_below_one_raises(self, data_root, value):
        config = data_root / "config.yaml"
        text = with_line_replaced("max_requests", f"  max_requests: {value}\n")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert [place for place, _ in error_places(raised.value)] == [("links", "max_requests")]

    def test_settings_cannot_be_mutated(self, data_root):
        settings = load_settings(data_root=data_root)
        with pytest.raises(ValidationError):
            settings.data.search = data_root  # type: ignore[misc]


class TestEvaluationSettings:
    def test_the_question_settings_are_read(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        questions = load_settings(config_file=config, data_root=data_root).questions
        assert (questions.seed, questions.pilot_seed, questions.review_seed) == (11, 12, 13)
        assert questions.sizes == {"natural": 30, "filtered": 10, "stance": 5}
        assert questions.rare_share == 0.001

    def test_the_shipped_sizes_are_the_pre_registered_ones(self, data_root):
        questions = load_settings(data_root=data_root).questions
        assert questions.sizes == {"natural": 300, "filtered": 100, "stance": 50}
        assert sum(questions.unanswerable.values()) == 150
        assert all(
            questions.unanswerable_asked[kind] >= count
            for kind, count in questions.unanswerable.items()
        )

    def test_the_tracked_questions_stay_in_the_repository(self, data_root):
        settings = load_settings(data_root=data_root)
        assert settings.tracked.questions == REPO_ROOT / "data" / "reports" / "search" / "questions"

    def test_a_count_below_one_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace("{natural: 30, filtered: 10, stance: 5}", "{natural: 0}")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert [place for place, _ in error_places(raised.value)] == [("questions", "sizes")]

    def test_an_unknown_set_in_the_sizes_raises(self, data_root):
        config = data_root / "config.yaml"
        text = VALID_YAML.replace("{natural: 30, filtered: 10, stance: 5}", "{essay: 3}")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError):
            load_settings(config_file=config, data_root=data_root)

    def test_a_generation_model_without_a_price_raises(self, data_root):
        config = data_root / "config.yaml"
        text = with_line_replaced("model", "  model: claude-haiku-5-5\n", "generation")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert "has no price" in str(raised.value)

    def test_a_judge_model_without_a_price_raises(self, data_root):
        config = data_root / "config.yaml"
        text = with_line_replaced("model", "  model: claude-haiku-5-5\n", "judge")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert "judge's model" in str(raised.value)

    def test_an_unknown_effort_raises(self, data_root):
        config = data_root / "config.yaml"
        text = with_line_replaced("effort", "  effort: extreme\n", "judge")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert [place for place, _ in error_places(raised.value)] == [("judge", "effort")]

    @pytest.mark.parametrize(
        ("key", "line"),
        [("b", "  b: [0.5, 1.5]\n"), ("b", "  b: []\n"), ("k1", "  k1: [-0.1]\n")],
    )
    def test_a_bm25_value_out_of_bounds_raises(self, data_root, key, line):
        config = data_root / "config.yaml"
        config.write_text(with_line_replaced(key, line, "baseline"), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert [place for place, _ in error_places(raised.value)] == [("baseline", key)]

    def test_the_shipped_grid_holds_lucenes_defaults(self, data_root):
        baseline = load_settings(data_root=data_root).baseline
        assert 1.2 in baseline.k1 and 0.75 in baseline.b
        assert baseline.resamples == 10_000


class TestAnswerSettings:
    def test_the_shipped_selector_is_the_one_the_addendum_fixes(self, data_root):
        answer = load_settings(data_root=data_root).answer
        assert (answer.model, answer.effort) == ("claude-opus-5-5", "low")
        assert (answer.analyzer, answer.k1, answer.b) == ("stem-nostop", 1.2, 0.9)
        assert answer.monthly_budget_usd == 2.0 and answer.resamples == 10_000

    def test_a_selector_model_without_a_price_raises(self, data_root):
        config = data_root / "config.yaml"
        text = with_line_replaced("model", "  model: claude-haiku-5-5\n", "answer")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert "selector's model" in str(raised.value)

    def test_an_unknown_analyzer_raises(self, data_root):
        config = data_root / "config.yaml"
        text = with_line_replaced("analyzer", "  analyzer: stem-only\n", "answer")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert [place for place, _ in error_places(raised.value)] == [("answer", "analyzer")]


def _candidate_rows(name: str) -> tuple[int, int]:
    """Where the candidate called *name* starts and ends among the rows of the valid settings."""
    rows = VALID_YAML.splitlines(keepends=True)
    start = rows.index(f"    - name: {name}\n")
    end = start + 1
    while end < len(rows) and rows[end].startswith("      "):
        end += 1
    return start, end


def with_candidate_line(name: str, key: str, line: str | None) -> str:
    """The valid settings with one row of a candidate replaced, or dropped when *line* is None."""
    rows = VALID_YAML.splitlines(keepends=True)
    start, end = _candidate_rows(name)
    for number in range(start, end):
        if rows[number].lstrip(" -").startswith(f"{key}:"):
            rows[number] = "" if line is None else line
            return "".join(rows)
    raise AssertionError(f"{name} has no row {key}.")


class TestVectorSettings:
    def test_the_vector_settings_are_read(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        vectors = load_settings(config_file=config, data_root=data_root).vectors
        assert [candidate.name for candidate in vectors.candidates] == ["small", "remote"]
        assert vectors.candidate("remote").price_per_million_usd == 0.01
        assert vectors.candidate("small").query_prompt == "query: "
        assert (vectors.subset_seed, vectors.subset_size, vectors.shard_rows) == (16, 100, 4)
        assert vectors.rrf_k == (10, 60)

    def test_an_unknown_candidate_name_raises(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        vectors = load_settings(config_file=config, data_root=data_root).vectors
        with pytest.raises(KeyError):
            vectors.candidate("absent")

    def test_the_shipped_candidates_are_the_addendums_in_its_order(self, data_root):
        vectors = load_settings(data_root=data_root).vectors
        assert [(c.name, c.kind, c.model) for c in vectors.candidates] == [
            ("bekko-a25m", "sentence_transformers", "hotchpotch/bekko-embedding-v1-a25m"),
            ("saga-embed", "sentence_transformers", "SagaEmbed/saga-embed_v1"),
            ("arctic-l-v2", "sentence_transformers", "Snowflake/snowflake-arctic-embed-l-v2.0"),
            ("qwen3-8b", "openrouter", "qwen/qwen3-embedding-8b"),
        ]
        assert [c.dimension for c in vectors.candidates] == [384, 1024, 1024, 1024]
        assert [c.licensed for c in vectors.candidates] == [True, False, True, True]

    def test_the_shipped_prompts_are_the_model_cards(self, data_root):
        vectors = load_settings(data_root=data_root).vectors
        assert vectors.candidate("saga-embed").query_prompt == "task: retrieval | query: "
        assert vectors.candidate("saga-embed").document_prompt == "title: none | text: "
        assert vectors.candidate("arctic-l-v2").query_prompt == "query: "
        assert vectors.candidate("qwen3-8b").query_prompt == (
            "Instruct: Given a web search query, retrieve relevant passages that answer "
            "the query\nQuery:"
        )
        assert all(c.document_prompt in ("", "title: none | text: ") for c in vectors.candidates)

    def test_the_shipped_rules_are_the_addendums(self, data_root):
        vectors = load_settings(data_root=data_root).vectors
        assert (vectors.tie_margin, vectors.api_budget_usd) == (0.01, 10.0)
        assert (vectors.subset_seed, vectors.subset_size) == (20261125, 60000)
        assert vectors.rrf_k == (10, 20, 30, 60, 100)
        assert vectors.rrf_k_preferred == 60
        assert vectors.window == 1000

    @pytest.mark.parametrize("key", ["provider", "quantization", "price_per_million_usd"])
    def test_an_api_model_without_its_terms_raises(self, data_root, key):
        config = data_root / "config.yaml"
        config.write_text(with_candidate_line("remote", key, None), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert "an API model needs" in str(raised.value)

    def test_a_local_model_without_a_token_limit_raises(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(with_candidate_line("small", "max_tokens", None), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert "a local model needs" in str(raised.value)

    def test_a_local_model_with_a_price_raises(self, data_root):
        config = data_root / "config.yaml"
        text = with_candidate_line(
            "small", "max_tokens", "      max_tokens: 64\n      price_per_million_usd: 0.1\n"
        )
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert "a local model needs" in str(raised.value)

    def test_an_api_model_counts_its_earlier_providers_as_its_own(self, data_root):
        config = data_root / "config.yaml"
        text = with_candidate_line(
            "remote", "provider", "      provider: someone\n      same_vectors_as: [earlier]\n"
        )
        config.write_text(text, encoding="utf-8")
        remote = load_settings(config_file=config, data_root=data_root).vectors.candidate("remote")
        assert remote.providers == {"someone", "earlier"}

    @pytest.mark.parametrize(
        ("name", "key", "line"),
        [
            ("remote", "provider", "      provider: someone\n      same_vectors_as: [someone]\n"),
            ("small", "max_tokens", "      max_tokens: 64\n      same_vectors_as: [earlier]\n"),
        ],
    )
    def test_earlier_providers_belong_to_an_api_model_and_exclude_its_own(
        self, data_root, name, key, line
    ):
        config = data_root / "config.yaml"
        config.write_text(with_candidate_line(name, key, line), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert "earlier providers" in str(raised.value)

    def test_a_candidate_named_twice_raises(self, data_root):
        config = data_root / "config.yaml"
        text = with_candidate_line("remote", "name", "    - name: small\n")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert "each name once" in str(raised.value)

    def test_an_unknown_kind_raises(self, data_root):
        config = data_root / "config.yaml"
        text = with_candidate_line("small", "kind", "      kind: onnx\n")
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError):
            load_settings(config_file=config, data_root=data_root)

    @pytest.mark.parametrize("line", ["  rrf_k: []\n", "  rrf_k: [0, 60]\n"])
    def test_an_rrf_constant_not_above_zero_raises(self, data_root, line):
        config = data_root / "config.yaml"
        config.write_text(with_line_replaced("rrf_k", line, "vectors"), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert [place for place, _ in error_places(raised.value)] == [("vectors", "rrf_k")]

    def test_a_missing_vectors_section_raises(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML.split("vectors:\n")[0], encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("vectors",), "missing")]


class TestServiceSettings:
    def test_the_service_settings_are_read(self, data_root):
        config = data_root / "config.yaml"
        config.write_text(VALID_YAML, encoding="utf-8")
        service = load_settings(config_file=config, data_root=data_root).service
        assert (service.package, service.vector_wait_s, service.answers_per_window) == (
            "full-200-remote",
            30,
            10,
        )

    def test_the_shipped_service_waits_30_seconds_for_a_vector(self):
        assert load_settings().service.vector_wait_s == 30

    def test_the_shipped_service_asks_again_after_4_seconds_up_to_3_asks(self):
        service = load_settings().service
        assert (service.vector_ask_again_s, service.vector_asks) == (4, 3)

    def test_asking_again_must_come_before_the_wait_ends(self, data_root):
        config = data_root / "config.yaml"
        line = "  vector_ask_again_s: 30\n"
        config.write_text(
            with_line_replaced("vector_ask_again_s", line, "service"), encoding="utf-8"
        )
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert error_places(raised.value) == [(("service",), "value_error")]

    @pytest.mark.parametrize(
        "line",
        [
            "  answers_per_window: 0\n",
            "  dataset: no-owner\n",
            "  vector_asks: 0\n",
            "  vector_ask_again_s: 0\n",
        ],
    )
    def test_a_service_value_out_of_range_raises(self, data_root, line):
        config = data_root / "config.yaml"
        key = line.split(":")[0].strip()
        config.write_text(with_line_replaced(key, line, "service"), encoding="utf-8")
        with pytest.raises(ValidationError) as raised:
            load_settings(config_file=config, data_root=data_root)
        assert [place for place, _ in error_places(raised.value)] == [("service", key)]
