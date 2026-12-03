"""Step 03: how often each pair of parties votes the same way.

Counted are the contested main votes on the decision itself: ``votering`` is
``huvud``, ``avser`` is ``sakfrågan`` or ``frågan``, and at least one party took
Ja and at least one took Nej. Two parties agree when both took a position and it
is the same. Members without a party are left out.

A second measure counts only the votes where both parties took a side, Ja or
Nej. A party usually abstains in the main vote when its own counter-proposal
lost the preliminary vote, so in the first measure two opposition parties with
reservations of their own disagree whenever one of them abstains; the second
shows how often they took the same side when both took one.

Writes tracked CSV tables per electoral term, per term and committee, and per
session, and a summary of how many votes each figure rests on.

Usage::

    python votes/pipeline/03_agreement.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from votes.cli import add_data_root_argument, configure_logging, settings_from
from votes.committees import COMMITTEES
from votes.positions import ABSTAIN, agreement
from votes.raw import NO_PARTY

logger = logging.getLogger("agreement")

PARTY_ORDER = ["V", "S", "MP", "C", "L", "KD", "M", "SD"]


def counted_votes(votes: pd.DataFrame, positions: pd.DataFrame, settings) -> pd.DataFrame:
    """The counted votes, one row each, with one position column per party."""
    keep = (
        votes["contested"]
        & (votes["vote_kind"] == settings.analysis.vote_kind)
        & votes["subject"].isin(settings.analysis.subjects)
    )
    wide = (
        positions[positions["party"] != NO_PARTY]
        .pivot(index="vote_key", columns="party", values="position")
        .reindex(columns=PARTY_ORDER)
    )
    columns = ["vote_key", "vote_id", "session", "period", "date", "committee"]
    return votes.loc[keep, columns].merge(wide, left_on="vote_key", right_index=True, how="left")


def main() -> int:
    """Compute the agreement tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    args = parser.parse_args()
    configure_logging()
    settings = settings_from(args)

    votes = pd.read_parquet(settings.tables_dir / "votes.parquet")
    positions = pd.read_parquet(settings.tables_dir / "party_positions.parquet")
    counted = counted_votes(votes, positions, settings)
    sides_only = counted.copy()
    sides_only[PARTY_ORDER] = sides_only[PARTY_ORDER].where(sides_only[PARTY_ORDER] != ABSTAIN)

    def both_measures(by: list[str]) -> pd.DataFrame:
        strict = agreement(counted, PARTY_ORDER, by=by)
        sides = agreement(sides_only, PARTY_ORDER, by=by).rename(
            columns={
                "votes": "votes_both_sides",
                "agreed": "agreed_both_sides",
                "share": "share_both_sides",
            }
        )
        return strict.merge(sides, on=[*by, "a", "b"])

    by_period = both_measures(["period"])
    by_committee = both_measures(["period", "committee"])
    by_session = both_measures(["session"])
    by_committee["committee_name"] = by_committee["committee"].map(COMMITTEES)

    out = settings.reports_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("agreement_by_period.csv", by_period),
        ("agreement_by_committee.csv", by_committee),
        ("agreement_by_session.csv", by_session),
    ):
        frame.round({"share": 4, "share_both_sides": 4}).to_csv(out / name, index=False)

    summary = {
        "definition": (
            "Contested main votes on the decision (votering huvud, avser sakfrågan or frågan, "
            "at least one party Ja and one Nej). Agreement: both parties took a position and it "
            "was the same; abstaining against voting counts as disagreement."
        ),
        "counted_votes": len(counted),
        "by_period": counted.groupby("period").size().to_dict(),
        "by_session": counted.groupby("session").size().to_dict(),
        "by_period_and_committee": {
            f"{period} {committee}": int(n)
            for (period, committee), n in counted.groupby(["period", "committee"]).size().items()
        },
    }
    (out / "agreement_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    logger.info("counted %d contested main votes: %s", len(counted), summary["by_period"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
