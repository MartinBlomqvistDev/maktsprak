"""Step 04: check a sample of votes against their published results.

Draws a seeded sample of counted votes in every session and checks each one
against two published records:

- the vote's published document on data.riksdagen.se, whose party table is
  compared row by row with the party-position table, and whose caption is
  compared with the counter-proposal;
- the chamber's protocol of the day, cached as a PDF for the classifier's
  corpus, whose party breakdown of the vote is compared party by party. The
  protocol is written apart from the vote database, so this is the check that
  does not lean on the same source.

The published pages are stored gzipped beside the session's other replies.

Usage::

    python votes/pipeline/04_reconcile_sample.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import pdfplumber

from votes.cli import add_data_root_argument, configure_logging, settings_from
from votes.config import session_slug
from votes.documents import counter_parties_of, counterproposal_of
from votes.fetch import Fetcher
from votes.positions import party_position
from votes.protocol import breakdown, item_block
from votes.published import parse_published
from votes.raw import published_file, write_raw

logger = logging.getLogger("reconcile_sample")

REPORT_NAME = "reconcile_sample.json"
COUNTS = ["yes", "no", "abstain", "absent"]


def sample(votes: pd.DataFrame, settings) -> pd.DataFrame:
    """The seeded sample: counted, contested votes with a published document."""
    pool = votes[
        votes["contested"]
        & (votes["vote_kind"] == settings.analysis.vote_kind)
        & votes["subject"].isin(settings.analysis.subjects)
        & votes["document_id"].notna()
    ]
    n = settings.analysis.reconcile_per_session
    drawn = [
        group.sample(min(n, len(group)), random_state=settings.analysis.seed)
        for _, group in pool.groupby("session")
    ]
    return pd.concat(drawn).sort_values(["date", "designation", "item"])


def check_published(vote, ours: pd.DataFrame, settings, fetcher: Fetcher) -> tuple[list, int, str]:
    """Differences against the published document, party rows compared, caption."""
    path = settings.raw_dir / session_slug(vote.session) / published_file(vote.document_id)
    if not path.exists():
        content, _ = fetcher.get(
            settings.source.published_vote_url.format(doc_id=vote.document_id), {}
        )
        write_raw(path, content)
    published = parse_published(gzip.decompress(path.read_bytes()).decode("utf-8"))
    problems = []
    if set(ours.index) != set(published.parties):
        problems.append(f"parties {sorted(ours.index)} against {sorted(published.parties)}")
    for party, counts in published.parties.items():
        if party not in ours.index:
            continue
        mine = tuple(int(ours.at[party, c]) for c in COUNTS)
        if mine != counts:
            problems.append(f"{party}: ours {mine}, published {counts}")
        elif ours.at[party, "position"] != party_position(*counts[:3]):
            problems.append(f"{party}: position differs")
    total = tuple(int(getattr(vote, c)) for c in COUNTS)
    if total != published.total:
        problems.append(f"total: ours {total}, published {published.total}")
    if vote.counterproposal:
        theirs = counterproposal_of(published.question)
        same_reservation = bool(theirs) and theirs.split()[:2] == vote.counterproposal.split()[:2]
        if not same_reservation or counter_parties_of(theirs) != vote.counter_parties:
            problems.append(f"counter-proposal {vote.counterproposal!r} against {theirs!r}")
    return problems, len(published.parties), published.caption


class Protocols:
    """The protocols of a day, read from the cached PDFs once each."""

    def __init__(self, settings) -> None:
        index = pd.read_parquet(settings.protocol_index, columns=["protocol_id", "protocol_date"])
        self._by_date: dict[str, set[str]] = defaultdict(set)
        for pid, date in zip(index["protocol_id"], index["protocol_date"].astype(str), strict=True):
            self._by_date[date[:10]].add(pid)
        self._dir = settings.protocols_dir
        self._text: dict[str, str] = {}

    def texts(self, date: str) -> dict[str, str]:
        """Protocol id to text, for every cached protocol of *date*."""
        out = {}
        for pid in sorted(self._by_date.get(date, ())):
            path = self._dir / f"{pid}.pdf"
            if not path.exists():
                continue
            if pid not in self._text:
                with pdfplumber.open(path) as pdf:
                    self._text[pid] = "\n".join(page.extract_text() or "" for page in pdf.pages)
            out[pid] = self._text[pid]
        return out


def check_protocol(vote, ours: pd.DataFrame, protocols: Protocols) -> dict:
    """Differences against the protocol's party breakdown of the vote."""
    if pd.isna(vote.item):
        return {"located": None, "problems": []}
    for pid, text in protocols.texts(str(vote.date)).items():
        block = item_block(text, vote.designation, int(vote.item))
        printed = breakdown(block) if block else None
        if printed is None:
            continue
        problems = []
        for party in sorted(set(ours.index) | set().union(*printed.values())):
            mine = tuple(int(ours.at[party, c]) if party in ours.index else 0 for c in COUNTS)
            theirs = tuple(printed[c].get(party, 0) for c in COUNTS)
            if mine != theirs:
                problems.append(f"{party}: ours {mine}, protocol {theirs}")
        return {"located": pid, "problems": problems}
    return {"located": None, "problems": []}


def main() -> int:
    """Check the sample and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    args = parser.parse_args()
    configure_logging()
    settings = settings_from(args)

    votes = pd.read_parquet(settings.tables_dir / "votes.parquet")
    positions = pd.read_parquet(settings.tables_dir / "party_positions.parquet")
    fetcher = Fetcher(settings)
    protocols = Protocols(settings)
    checked, party_rows = [], 0
    for vote in sample(votes, settings).itertuples():
        ours = positions[positions["vote_key"] == vote.vote_key].set_index("party")
        ours = ours[ours[COUNTS].sum(axis=1) > 0]
        problems, rows, caption = check_published(vote, ours, settings, fetcher)
        party_rows += rows
        protocol = check_protocol(vote, ours, protocols)
        checked.append(
            {
                "vote_key": vote.vote_key,
                "document_id": vote.document_id,
                "session": vote.session,
                "date": str(vote.date),
                "designation": vote.designation,
                "item": None if pd.isna(vote.item) else int(vote.item),
                "caption": caption,
                "published_problems": problems,
                "protocol": protocol["located"],
                "protocol_problems": protocol["problems"],
            }
        )
        for kind, found in (("published", problems), ("protocol", protocol["problems"])):
            if found:
                logger.warning("%s %s: %s", vote.document_id, kind, found)

    located = [c for c in checked if c["protocol"]]
    report = {
        "published_source": settings.source.published_vote_url,
        "protocol_source": str(settings.protocols_dir),
        "per_session": settings.analysis.reconcile_per_session,
        "seed": settings.analysis.seed,
        "votes_checked": len(checked),
        "published_party_rows_checked": party_rows,
        "votes_differing_from_published": sum(bool(c["published_problems"]) for c in checked),
        "votes_located_in_protocol": len(located),
        "votes_differing_from_protocol": sum(bool(c["protocol_problems"]) for c in located),
        "votes": checked,
    }
    path = settings.reports_dir / REPORT_NAME
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    logger.info(
        "checked %d votes: %d differ from the published page; %d found in a protocol, %d differ",
        len(checked),
        report["votes_differing_from_published"],
        len(located),
        report["votes_differing_from_protocol"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
