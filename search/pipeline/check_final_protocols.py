"""Measure how speeches published from a snabbprotokoll differ in wording from the final protocol.

Draws ``final_protocols.sample_size`` of corpus v1's speeches whose record names
its protocol a snabbprotokoll, with ``final_protocols.sample_seed``, from all
such speeches in key order. Fetches the status records of their protocols from
data.riksdagen.se, at most one request per ``final_protocols.min_interval_s``
seconds, into corpus v2's directory of final protocols, and records them in its
manifest; a record already there is not fetched again. Each drawn speech is then
looked up in its final protocol as corpus v2 looks it up, see
:func:`search.corpus.final.final_speech`.

Where the final protocol gives the speech, its paragraphs go through the rules
by which corpus v1 sets the record's own paragraphs aside, and the speaker's
paragraphs are compared with the speech's paragraphs in corpus v1. Three
comparisons are made, each stricter than the next:

* the words, punctuation at their ends left out, after the characters that the
  two sources write in two ways are written one way (:func:`fold`);
* the whole text after that folding, which adds punctuation;
* the text as it stands, which adds the dashes and quotation marks themselves.

Writes ``final_protocols_sample.json`` to corpus v2's reports. The report is
description; it decides nothing.

Usage::

    python search/pipeline/check_final_protocols.py
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import logging
import random
import statistics
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

from search.cli import add_data_root_argument, configure_logging, settings_from
from search.config import Settings
from search.corpus.build import RawRecord, iter_records
from search.corpus.fetch import MANIFEST_NAME, load_manifest
from search.corpus.final import (
    FINAL_PROTOCOLS_DIR,
    PROTOCOL_MANIFEST_NAME,
    FinalProtocol,
    fetch_protocols,
    final_speech,
    fold,
    is_preliminary,
    load_protocol_manifest,
    load_protocols,
    words_of,
    write_protocol_manifest,
)
from search.corpus.links import HostThrottle
from search.corpus.parse import normalise, read_paragraphs, split_speech_from_record
from search.corpus.store import SPEECHES_NAME, write_report

logger = logging.getLogger("check_final_protocols")

REPORT_NAME = "final_protocols_sample.json"
TIMEOUT_SECONDS = 60.0
#: How many of a speech's differences in wording the report quotes.
EXAMPLES = 3
#: How many words on either side of a difference a quoted example shows.
CONTEXT_WORDS = 3


class Example(BaseModel):
    """One difference in wording, with a few words around it.

    Attributes:
        v1: The words in corpus v1.
        final: The words in the final protocol.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    v1: str
    final: str


class SampledSpeech(BaseModel):
    """One drawn speech and how its final protocol compares.

    Attributes:
        anf_id: The speech.
        session: Its session.
        outcome: What its final protocol gave, see :data:`search.corpus.final.FinalOutcome`.
        likeness: How alike the record and the final protocol are, by words in
            order, when both were read.
        v1_paragraphs: The speaker's paragraphs in corpus v1.
        final_paragraphs: The speaker's paragraphs in the final protocol.
        v1_words: The words of the speech in corpus v1.
        final_words: The words of the speech in the final protocol.
        identical: Whether the two texts are the same character for character.
        differ_in_words: Whether the words differ.
        differ_in_punctuation: Whether the folded texts differ, words or punctuation.
        edits: How many runs of words differ.
        v1_words_changed: How many of corpus v1's words are in those runs.
        final_words_changed: How many of the final protocol's words are in them.
        examples: The first runs, with words around them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    anf_id: str
    session: str
    outcome: str
    likeness: float | None
    v1_paragraphs: int
    final_paragraphs: int | None
    v1_words: int
    final_words: int | None
    identical: bool | None
    differ_in_words: bool | None
    differ_in_punctuation: bool | None
    edits: int | None
    v1_words_changed: int | None
    final_words_changed: int | None
    examples: tuple[Example, ...]


class SampleReport(BaseModel):
    """How the wording of the drawn speeches differs from their final protocols.

    Attributes:
        seed: The seed of the draw.
        population: The speeches of corpus v1 whose record names a snabbprotokoll.
        drawn: How many were drawn.
        protocols: How many protocols the drawn speeches come from.
        outcomes: The drawn speeches by what their final protocol gave.
        compared: How many could be compared with their final protocol.
        identical: Of them, those whose text is the same.
        differ_only_in_typography: Those that differ only in dashes, quotation
            marks and spaces.
        differ_in_punctuation_only: Those whose words agree and whose
            punctuation differs.
        differ_in_words: Those whose words differ.
        share_differ_in_words: That count as a share of those compared.
        edits_per_speech: The runs of words that differ, per speech compared:
            the median, the mean and the most.
        v1_words: The words of the speeches compared, in corpus v1.
        v1_words_changed: How many of them are in a run that differs.
        changed_per_thousand_words: That count per thousand words.
        paragraph_counts_differ: The speeches compared whose number of
            paragraphs differs.
        speeches: Each drawn speech.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    population: int
    drawn: int
    protocols: int
    outcomes: dict[str, int]
    compared: int
    identical: int
    differ_only_in_typography: int
    differ_in_punctuation_only: int
    differ_in_words: int
    share_differ_in_words: float
    edits_per_speech: dict[str, float]
    v1_words: int
    v1_words_changed: int
    changed_per_thousand_words: float
    paragraph_counts_differ: int
    speeches: tuple[SampledSpeech, ...]


def _records(settings: Settings) -> Iterator[tuple[str, RawRecord]]:
    """Yield every record of the datasets in the manifest, with its key as corpus v1 writes it."""
    manifest = load_manifest(settings.tracked.reports / MANIFEST_NAME)
    for entry in manifest.files:
        for record in iter_records(settings.data.raw_anforanden / entry.file):
            yield f"{record['dok_id']}-{int(record['anforande_nummer'])}", record


def compare(
    anf_id: str, v1: list[str], record: RawRecord, protocol: FinalProtocol | None
) -> SampledSpeech:
    """Compare one drawn speech in corpus v1 with the same speech in its final protocol."""
    speaker = normalise(record["talare"])
    number = int(record["anforande_nummer"])
    record_paragraphs = read_paragraphs(record.get("anforandetext") or "") or []
    found = final_speech(protocol, number, speaker, record_paragraphs)
    v1_words = words_of(" ".join(v1))
    empty = {
        "final_paragraphs": None,
        "final_words": None,
        "identical": None,
        "differ_in_words": None,
        "differ_in_punctuation": None,
        "edits": None,
        "v1_words_changed": None,
        "final_words_changed": None,
        "examples": (),
    }
    base = {
        "anf_id": anf_id,
        "session": record["dok_rm"],
        "outcome": found.outcome,
        "likeness": None if found.likeness is None else round(found.likeness, 4),
        "v1_paragraphs": len(v1),
        "v1_words": len(v1_words),
    }
    if found.outcome != "rebuilt":
        return SampledSpeech(**base, **empty)
    final = list(split_speech_from_record(found.paragraphs, "html").paragraphs)
    final_words = words_of(" ".join(final))
    ops = [
        op
        for op in difflib.SequenceMatcher(a=v1_words, b=final_words, autojunk=False).get_opcodes()
        if op[0] != "equal"
    ]
    examples = tuple(
        Example(
            v1=" ".join(v1_words[max(a1 - CONTEXT_WORDS, 0) : a2 + CONTEXT_WORDS]),
            final=" ".join(final_words[max(b1 - CONTEXT_WORDS, 0) : b2 + CONTEXT_WORDS]),
        )
        for _, a1, a2, b1, b2 in ops[:EXAMPLES]
    )
    return SampledSpeech(
        **base,
        final_paragraphs=len(final),
        final_words=len(final_words),
        identical="\n".join(v1) == "\n".join(final),
        differ_in_words=bool(ops),
        differ_in_punctuation=fold(" ".join(v1)) != fold(" ".join(final)),
        edits=len(ops),
        v1_words_changed=sum(a2 - a1 for _, a1, a2, _, _ in ops),
        final_words_changed=sum(b2 - b1 for _, _, _, b1, b2 in ops),
        examples=examples,
    )


def summarise(seed: int, population: int, speeches: list[SampledSpeech]) -> SampleReport:
    """Add the drawn speeches up into the report."""
    compared = [speech for speech in speeches if speech.outcome == "rebuilt"]
    words_differ = [speech for speech in compared if speech.differ_in_words]
    punctuation_only = [
        speech for speech in compared if not speech.differ_in_words and speech.differ_in_punctuation
    ]
    typography_only = [
        speech for speech in compared if not speech.differ_in_punctuation and not speech.identical
    ]
    edits = [speech.edits or 0 for speech in compared]
    v1_words = sum(speech.v1_words for speech in compared)
    changed = sum(speech.v1_words_changed or 0 for speech in compared)
    return SampleReport(
        seed=seed,
        population=population,
        drawn=len(speeches),
        protocols=len({speech.anf_id.split("-")[0] for speech in speeches}),
        outcomes=dict(sorted(Counter(speech.outcome for speech in speeches).items())),
        compared=len(compared),
        identical=sum(bool(speech.identical) for speech in compared),
        differ_only_in_typography=len(typography_only),
        differ_in_punctuation_only=len(punctuation_only),
        differ_in_words=len(words_differ),
        share_differ_in_words=round(len(words_differ) / len(compared), 4) if compared else 0.0,
        edits_per_speech=(
            {
                "median": statistics.median(edits),
                "mean": round(statistics.fmean(edits), 2),
                "max": max(edits),
            }
            if edits
            else {}
        ),
        v1_words=v1_words,
        v1_words_changed=changed,
        changed_per_thousand_words=round(1000 * changed / v1_words, 3) if v1_words else 0.0,
        paragraph_counts_differ=sum(
            speech.v1_paragraphs != speech.final_paragraphs for speech in compared
        ),
        speeches=tuple(speeches),
    )


async def fetch(settings: Settings, dok_ids: set[str]) -> None:
    """Fetch the status records of *dok_ids* that corpus v2's manifest does not hold yet."""
    final = settings.final_protocols
    if final is None:
        raise SystemExit("The settings have no final_protocols section.")
    manifest_path = settings.corpus_reports / PROTOCOL_MANIFEST_NAME
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, follow_redirects=False) as client:
        manifest = await fetch_protocols(
            dok_ids,
            url_template=final.status_url,
            raw_dir=settings.corpus_data / FINAL_PROTOCOLS_DIR,
            known=load_protocol_manifest(manifest_path),
            client=client,
            throttle=HostThrottle(final.min_interval_s),
            on_fetched=lambda current: write_protocol_manifest(current, manifest_path),
        )
    write_protocol_manifest(manifest, manifest_path)


def main() -> None:
    """Parse the command line, draw the speeches and compare them with their final protocols."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    args = parser.parse_args()

    configure_logging()
    loaded = settings_from(args)
    settings = loaded.model_copy(
        update={"corpus": loaded.corpus.model_copy(update={"version": "v2"})}
    )
    final = settings.final_protocols
    if final is None:
        raise SystemExit("The settings have no final_protocols section.")
    table = pq.read_table(
        settings.data.search / SPEECHES_NAME, columns=["anf_id", "paragraphs"]
    ).to_pylist()
    v1 = {row["anf_id"]: row["paragraphs"] for row in table}
    population = sorted(
        key for key, record in _records(settings) if key in v1 and is_preliminary(record)
    )
    drawn = set(random.Random(final.sample_seed).sample(population, final.sample_size))
    records = {key: record for key, record in _records(settings) if key in drawn}
    dok_ids = {record["dok_id"] for record in records.values()}
    logger.info(
        "%d of %d speeches come from a snabbprotokoll; %d drawn from %d protocols",
        len(population),
        len(v1),
        len(drawn),
        len(dok_ids),
    )
    asyncio.run(fetch(settings, dok_ids))
    manifest = load_protocol_manifest(settings.corpus_reports / PROTOCOL_MANIFEST_NAME)
    protocols = load_protocols(manifest, settings.corpus_data / FINAL_PROTOCOLS_DIR, dok_ids)

    def place(key: str) -> tuple[str, int]:
        return records[key]["dok_id"], int(records[key]["anforande_nummer"])

    speeches = [
        compare(key, list(v1[key]), records[key], protocols.get(records[key]["dok_id"]))
        for key in sorted(drawn, key=place)
    ]
    report = summarise(final.sample_seed, len(population), speeches)
    path = settings.corpus_reports / REPORT_NAME
    write_report(report, path)
    logger.info(
        "%d of %d compared differ in their words (%d drawn); %.3f words changed per thousand",
        report.differ_in_words,
        report.compared,
        report.drawn,
        report.changed_per_thousand_words,
    )
    logger.info("Report written to %s", path)


if __name__ == "__main__":
    main()
