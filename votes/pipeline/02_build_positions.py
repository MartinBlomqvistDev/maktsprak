"""Step 02: build each party's position per vote, from the raw replies.

Writes two Parquet tables under the tables directory and a tracked build report:

- ``votes.parquet``: one row per vote, with its date, report, item, kind,
  subject, counter-proposal, the chamber's counts and whether it was contested.
- ``party_positions.parquet``: one row per vote and party, with the party's
  Ja, Nej, Avstår and Frånvarande, its position (the largest of the first three)
  and the share of its members present who took that position.

Usage::

    python votes/pipeline/02_build_positions.py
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
from votes.config import session_slug
from votes.raw import SUFFIX, TOTALS
from votes.tables import build_session

logger = logging.getLogger("build_positions")

VOTES_NAME = "votes.parquet"
POSITIONS_NAME = "party_positions.parquet"
REPORT_NAME = "build_report.json"


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write through a temporary file so a failed run leaves no partial table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    frame.to_parquet(partial, index=False, compression="zstd")
    partial.replace(path)


def main() -> int:
    """Build the tables from every session on disk."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    args = parser.parse_args()
    configure_logging()
    settings = settings_from(args)

    all_votes, all_positions, report = [], [], {}
    for session in settings.sessions:
        directory = settings.raw_dir / session_slug(session)
        if not (directory / (TOTALS + SUFFIX)).exists():
            logger.warning("%s: not fetched, left out", session)
            continue
        votes, positions, report[session] = build_session(directory, session, settings.source.seats)
        votes.insert(2, "period", [settings.analysis.period_of(session)] * len(votes))
        all_votes.append(votes)
        all_positions.append(positions)
        logger.info("%s: %s", session, json.dumps(report[session], ensure_ascii=False))

    votes = pd.concat(all_votes, ignore_index=True).sort_values(["date", "designation", "item"])
    positions = pd.concat(all_positions, ignore_index=True)
    if votes["vote_key"].duplicated().any():
        raise RuntimeError("a vote appears twice")
    _write_parquet(votes, settings.tables_dir / VOTES_NAME)
    _write_parquet(positions, settings.tables_dir / POSITIONS_NAME)

    report["all"] = {
        "votes": len(votes),
        "party_rows": len(positions),
        "contested_counted": int(
            (
                votes["contested"]
                & (votes["vote_kind"] == settings.analysis.vote_kind)
                & votes["subject"].isin(settings.analysis.subjects)
            ).sum()
        ),
    }
    path = settings.reports_dir / REPORT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    logger.info("wrote %d votes and %d party rows", len(votes), len(positions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
