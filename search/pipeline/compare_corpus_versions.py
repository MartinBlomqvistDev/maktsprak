"""Count what corpus v2 changes against corpus v1, by finding of the review and by session.

Reads both versions' speeches and passages, built by steps 02 and 04, and corpus
v2's change log, ``corpus_changes.parquet``, which names the findings behind
each speech it changed. Counts the speeches, paragraphs and passages that
change, that v2 adds and that v2 leaves out, by session and by finding. A speech
counts under every finding the change log names for it, so the counts by
finding can add up to more than the total. Every changed speech must have a
finding behind it; the report lists any that has none.

A speech's text changes in one of four ways, from the least to the most: only
in where its paragraphs break; only in the dashes, quotation marks and spaces
that the two sources write in two ways; in punctuation; in its words. The
report counts each way.

The passages that need a new vector are those of corpus v2 whose id or text is
not in v1. Their tokens are counted with the published tokenizer of the
model the search runs, at the revision the vectors were made with, and priced at
its listed price; nothing is sent anywhere. The run that embedded corpus v1 was
billed one token more per text than the tokenizer counts, so the estimate adds
one per passage.

Writes ``corpus_comparison.json`` to corpus v2's reports.

Usage::

    python search/pipeline/compare_corpus_versions.py
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import logging
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

from search.cli import add_data_root_argument, configure_logging, settings_from
from search.config import Settings
from search.corpus.final import fold, words_of
from search.corpus.store import CHANGE_LOG_NAME, PASSAGES_NAME, SPEECHES_NAME, write_report
from search.index.lexical import passage_texts
from search.index.price import TOKENIZER_REPO, count_billed, load_tokenizer, package_candidate

logger = logging.getLogger("compare_corpus_versions")

REPORT_NAME = "corpus_comparison.json"

#: The ways a speech's text can change, from the least to the most.
KINDS = ("paragraphing", "typography", "punctuation", "wording")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Counts(_Frozen):
    """What changes in one body of speeches, such as a session, or a finding in a session.

    Attributes:
        speeches_v1: The speeches of corpus v1.
        speeches_v2: The speeches of corpus v2.
        speeches_changed: Speeches in both whose text or party differs.
        speeches_added: Speeches only corpus v2 holds.
        speeches_removed: Speeches only corpus v1 holds.
        text_changes: The speeches whose text changed, by the most the text
            changed in: ``paragraphing``, ``typography``, ``punctuation`` or
            ``wording``.
        party_changed: Speeches in both whose party differs.
        paragraphs_v1: The paragraphs of corpus v1.
        paragraphs_v2: The paragraphs of corpus v2.
        paragraphs_changed: Paragraphs of a speech in both whose text differs,
            where the two lists of paragraphs, aligned, put one paragraph of
            each against the other.
        paragraphs_added: Paragraphs that only corpus v2 holds, in the
            alignment or in a speech v1 lacks.
        paragraphs_removed: Paragraphs that only corpus v1 holds, in the
            alignment or in a speech v2 lacks.
        passages_v1: The passages of corpus v1.
        passages_v2: The passages of corpus v2.
        passages_changed: Passages with the same id in both whose text differs.
        passages_added: Passages whose id only corpus v2 holds.
        passages_removed: Passages whose id only corpus v1 holds.
    """

    speeches_v1: int = 0
    speeches_v2: int = 0
    speeches_changed: int = 0
    speeches_added: int = 0
    speeches_removed: int = 0
    text_changes: dict[str, int] = {}
    party_changed: int = 0
    paragraphs_v1: int = 0
    paragraphs_v2: int = 0
    paragraphs_changed: int = 0
    paragraphs_added: int = 0
    paragraphs_removed: int = 0
    passages_v1: int = 0
    passages_v2: int = 0
    passages_changed: int = 0
    passages_added: int = 0
    passages_removed: int = 0


class SessionComparison(_Frozen):
    """What changes in one session.

    Attributes:
        session: The session.
        total: Every change in the session.
        by_finding: The changes by the finding behind them.
        protocol_versions: Corpus v2's speeches by the version of the protocol
            their paragraphs come from and where they were read, as
            ``final/record``, ``final/protocol`` or ``preliminary/record``.
    """

    session: str
    total: Counts
    by_finding: dict[str, Counts]
    protocol_versions: dict[str, int]


class Embedding(_Frozen):
    """What a new vector for the passages of corpus v2 that v1 lacks would cost.

    Attributes:
        model: The model the search runs.
        tokenizer: The tokenizer counted with, as ``repo@revision``.
        price_per_million_usd: The model's listed price per million input tokens.
        passages: The passages that need a new vector: changed or added.
        tokens: Their tokens, as the tokenizer counts them.
        billed_tokens: The tokens a run would be billed, one more per passage.
        cost_usd: What that would cost at the listed price.
        all_passages: Every passage of corpus v2.
        all_billed_tokens: The tokens a run over all of them would be billed.
        all_cost_usd: What embedding all of corpus v2 would cost.
    """

    model: str
    tokenizer: str
    price_per_million_usd: float
    passages: int
    tokens: int
    billed_tokens: int
    cost_usd: float
    all_passages: int
    all_billed_tokens: int
    all_cost_usd: float


class ComparisonReport(_Frozen):
    """What corpus v2 changes against corpus v1.

    Attributes:
        speeches_v1_sha256: The SHA-256 of corpus v1's ``anforanden.parquet``.
        speeches_v2_sha256: The SHA-256 of corpus v2's.
        passages_v1_sha256: The SHA-256 of corpus v1's ``passages.parquet``.
        passages_v2_sha256: The SHA-256 of corpus v2's.
        total: Every change.
        by_finding: The changes by the finding behind them.
        unexplained: Speeches that changed, were added or were left out with no
            finding behind them in the change log.
        sessions: The same account for each session.
        embedding: What a new vector for the passages v1 lacks would cost.
    """

    speeches_v1_sha256: str
    speeches_v2_sha256: str
    passages_v1_sha256: str
    passages_v2_sha256: str
    total: Counts
    by_finding: dict[str, Counts]
    unexplained: tuple[str, ...]
    sessions: tuple[SessionComparison, ...]
    embedding: Embedding


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file, in hex."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def text_change(v1: list[str], v2: list[str]) -> str | None:
    """Name the most a speech's text changed in, see ``KINDS``, or ``None`` if it did not."""
    if v1 == v2:
        return None
    joined_v1, joined_v2 = " ".join(v1), " ".join(v2)
    if joined_v1 == joined_v2:
        return "paragraphing"
    if fold(joined_v1) == fold(joined_v2):
        return "typography"
    if words_of(joined_v1) == words_of(joined_v2):
        return "punctuation"
    return "wording"


def paragraph_changes(v1: list[str], v2: list[str]) -> tuple[int, int, int]:
    """Align a speech's two lists of paragraphs and count what changed.

    Where the alignment puts a run of paragraphs of one version against a run
    of the other, the shorter run's paragraphs count as changed and the rest
    of the longer run as added or removed.

    Returns:
        The paragraphs changed, added and removed.
    """
    changed = added = removed = 0
    matcher = difflib.SequenceMatcher(a=v1, b=v2, autojunk=False)
    for tag, first, last, start, end in matcher.get_opcodes():
        old, new = last - first, end - start
        if tag == "replace":
            changed += min(old, new)
            added += max(new - old, 0)
            removed += max(old - new, 0)
        elif tag == "insert":
            added += new
        elif tag == "delete":
            removed += old
    return changed, added, removed


def _key_table(path: Path, columns: list[str]) -> dict[str, dict]:
    """Read the named columns of a speeches file by key, with each speech's paragraph count."""
    table = pq.read_table(path, columns=["anf_id", "paragraphs", *columns])
    counts = pc.list_value_length(table.column("paragraphs")).to_pylist()
    rows = table.drop_columns(["paragraphs"]).to_pylist()
    return {
        row["anf_id"]: {**row, "paragraph_count": count}
        for row, count in zip(rows, counts, strict=True)
    }


def _paragraphs(path: Path, keys: set[str]) -> dict[str, list[str]]:
    """Read the paragraphs of the speeches named in *keys*."""
    if not keys:
        return {}
    table = pq.read_table(path, columns=["anf_id", "paragraphs"])
    wanted = pc.is_in(table.column("anf_id"), value_set=pa.array(sorted(keys), pa.string()))
    return {row["anf_id"]: row["paragraphs"] for row in table.filter(wanted).to_pylist()}


def _digest(text: str) -> bytes:
    """Hash a passage's text, to compare the two versions without holding both texts."""
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).digest()


class _Tally:
    """The running counts, by session and finding."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.kinds: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    def add(self, session: str, findings: Iterable[str], field: str, amount: int = 1) -> None:
        for finding in ("total", *findings):
            self.counts[(session, finding)][field] += amount
            self.counts[("all", finding)][field] += amount

    def kind(self, session: str, findings: Iterable[str], kind: str) -> None:
        for finding in ("total", *findings):
            self.kinds[(session, finding)][kind] += 1
            self.kinds[("all", finding)][kind] += 1

    def counts_of(self, session: str, finding: str) -> Counts:
        kinds = self.kinds[(session, finding)]
        return Counts(
            **self.counts[(session, finding)],
            text_changes={kind: kinds[kind] for kind in KINDS if kinds[kind]},
        )


def compare(settings: Settings, v2_settings: Settings) -> ComparisonReport:
    """Count what corpus v2 changes against corpus v1."""
    v1_speeches = settings.corpus_data / SPEECHES_NAME
    v2_speeches = v2_settings.corpus_data / SPEECHES_NAME
    v1_passages = settings.corpus_data / PASSAGES_NAME
    v2_passages = v2_settings.corpus_data / PASSAGES_NAME
    columns = ["rm", "party", "text_sha256"]
    v1 = _key_table(v1_speeches, columns)
    v2 = _key_table(v2_speeches, [*columns, "protocol_version", "text_source"])
    log = pq.read_table(v2_settings.corpus_data / CHANGE_LOG_NAME).to_pylist()
    findings: dict[str, set[str]] = defaultdict(set)
    for row in log:
        findings[row["anf_id"]].add(row["finding"])
    session_of = {key: row["rm"] for key, row in v1.items()} | {
        key: row["rm"] for key, row in v2.items()
    }
    logger.info("Read %d speeches of v1 and %d of v2", len(v1), len(v2))

    tally = _Tally()
    versions: dict[str, Counter[str]] = defaultdict(Counter)
    for row in v1.values():
        tally.add(row["rm"], (), "speeches_v1")
        tally.add(row["rm"], (), "paragraphs_v1", row["paragraph_count"])
    for row in v2.values():
        tally.add(row["rm"], (), "speeches_v2")
        tally.add(row["rm"], (), "paragraphs_v2", row["paragraph_count"])
        versions[row["rm"]][f"{row['protocol_version']}/{row['text_source']}"] += 1
    differ = {
        key
        for key in set(v1) & set(v2)
        if v1[key]["text_sha256"] != v2[key]["text_sha256"] or v1[key]["party"] != v2[key]["party"]
    }
    old_text, new_text = _paragraphs(v1_speeches, differ), _paragraphs(v2_speeches, differ)
    unexplained: list[str] = []
    for key in sorted(differ | (set(v1) ^ set(v2))):
        session, behind = session_of[key], sorted(findings.get(key, ()))
        if not behind:
            unexplained.append(key)
        if key not in v2:
            tally.add(session, behind, "speeches_removed")
            tally.add(session, behind, "paragraphs_removed", v1[key]["paragraph_count"])
            continue
        if key not in v1:
            tally.add(session, behind, "speeches_added")
            tally.add(session, behind, "paragraphs_added", v2[key]["paragraph_count"])
            continue
        tally.add(session, behind, "speeches_changed")
        if v1[key]["party"] != v2[key]["party"]:
            tally.add(session, behind, "party_changed")
        kind = text_change(old_text[key], new_text[key])
        if kind is not None:
            tally.kind(session, behind, kind)
            changed, added, removed = paragraph_changes(old_text[key], new_text[key])
            tally.add(session, behind, "paragraphs_changed", changed)
            tally.add(session, behind, "paragraphs_added", added)
            tally.add(session, behind, "paragraphs_removed", removed)

    logger.info("Comparing the passages")
    old_passages = {
        passage_id: _digest(text) for passage_id, text in passage_texts(v1_speeches, v1_passages)
    }
    to_embed: list[str] = []
    seen: set[str] = set()
    for passage_id, text in passage_texts(v2_speeches, v2_passages):
        key = passage_id.split(":")[0]
        session, behind = session_of[key], sorted(findings.get(key, ()))
        seen.add(passage_id)
        tally.add(session, (), "passages_v2")
        digest = old_passages.get(passage_id)
        if digest is None:
            tally.add(session, behind, "passages_added")
            to_embed.append(text)
        elif digest != _digest(text):
            tally.add(session, behind, "passages_changed")
            to_embed.append(text)
    for passage_id in old_passages:
        key = passage_id.split(":")[0]
        tally.add(session_of[key], (), "passages_v1")
        if passage_id not in seen:
            tally.add(session_of[key], sorted(findings.get(key, ())), "passages_removed")

    every = (text for _, text in passage_texts(v2_speeches, v2_passages))
    embedding = price_embedding(settings, to_embed, every)
    finding_names = sorted({finding for _, finding in tally.counts} - {"total"})
    sessions = sorted({session for session, _ in tally.counts} - {"all"}, key=str)
    return ComparisonReport(
        speeches_v1_sha256=file_sha256(v1_speeches),
        speeches_v2_sha256=file_sha256(v2_speeches),
        passages_v1_sha256=file_sha256(v1_passages),
        passages_v2_sha256=file_sha256(v2_passages),
        total=tally.counts_of("all", "total"),
        by_finding={name: tally.counts_of("all", name) for name in finding_names},
        unexplained=tuple(unexplained),
        sessions=tuple(
            SessionComparison(
                session=session,
                total=tally.counts_of(session, "total"),
                by_finding={
                    name: tally.counts_of(session, name)
                    for name in finding_names
                    if (session, name) in tally.counts
                },
                protocol_versions=dict(sorted(versions[session].items())),
            )
            for session in sessions
        ),
        embedding=embedding,
    )


def price_embedding(settings: Settings, changed: list[str], every: Iterable[str]) -> Embedding:
    """Count the tokens of the passages that need a new vector, and of all, and price them.

    The model is the candidate whose name ends the name of the package the
    service runs, ``full-200-qwen3-8b``.
    """
    candidate = package_candidate(settings)
    price = candidate.price_per_million_usd
    if price is None:
        raise ValueError(f"{candidate.name} has no listed price.")
    tokenizer = load_tokenizer(settings.data.search, candidate)
    new = count_billed(changed, tokenizer)
    whole = count_billed(every, tokenizer)
    return Embedding(
        model=candidate.model,
        tokenizer=f"{TOKENIZER_REPO}@{candidate.revision}",
        price_per_million_usd=price,
        passages=new.texts,
        tokens=new.tokens,
        billed_tokens=new.billed,
        cost_usd=new.cost_usd(price),
        all_passages=whole.texts,
        all_billed_tokens=whole.billed,
        all_cost_usd=whole.cost_usd(price),
    )


def main() -> None:
    """Parse the command line and compare the two corpus versions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    args = parser.parse_args()

    configure_logging()
    loaded = settings_from(args)
    v1 = loaded.model_copy(update={"corpus": loaded.corpus.model_copy(update={"version": "v1"})})
    v2 = loaded.model_copy(update={"corpus": loaded.corpus.model_copy(update={"version": "v2"})})
    report = compare(v1, v2)
    path = v2.corpus_reports / REPORT_NAME
    write_report(report, path)
    total = report.total
    logger.info(
        "Speeches: %d changed, %d added, %d left out. Passages: %d changed, %d added, %d left out.",
        total.speeches_changed,
        total.speeches_added,
        total.speeches_removed,
        total.passages_changed,
        total.passages_added,
        total.passages_removed,
    )
    logger.info(
        "A new vector for %d passages: %d tokens billed, %.4f USD",
        report.embedding.passages,
        report.embedding.billed_tokens,
        report.embedding.cost_usd,
    )
    logger.info("Report written to %s", path)


if __name__ == "__main__":
    main()
