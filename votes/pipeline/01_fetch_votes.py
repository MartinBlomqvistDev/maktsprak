"""Step 01: fetch the Riksdag's votes per party and record them in the manifest.

Every reply is stored gzipped under the raw directory, one directory per
session, and the tracked manifest records each file's address, size, SHA-256 and
fetch date. A session already on disk is skipped unless ``--force`` is given;
the running session needs ``--force`` to pick up new votes. The published pages
of votes whose summary is cut short are fetched for every session, skipping
those already on disk.

Usage::

    python votes/pipeline/01_fetch_votes.py
    python votes/pipeline/01_fetch_votes.py --session 2026/27 --force
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from votes.cli import add_data_root_argument, configure_logging, settings_from
from votes.config import check_session, session_slug
from votes.fetch import Fetcher, fetch_captions, fetch_session
from votes.raw import SUFFIX, TOTALS

logger = logging.getLogger("fetch_votes")

MANIFEST_NAME = "fetch_manifest.json"


def main() -> int:
    """Fetch the sessions asked for and update the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    parser.add_argument("--session", action="append", type=check_session, default=None)
    parser.add_argument("--force", action="store_true", help="Fetch again what is on disk.")
    args = parser.parse_args()
    configure_logging()
    settings = settings_from(args)

    manifest_path = settings.reports_dir / MANIFEST_NAME
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    fetcher = Fetcher(settings)
    for session in args.session or settings.sessions:
        on_disk = (settings.raw_dir / session_slug(session) / (TOTALS + SUFFIX)).exists()
        if on_disk and session in manifest and not args.force:
            logger.info("%s: on disk, skipped", session)
            entries = manifest[session]
        else:
            records = fetch_session(fetcher, settings, session)
            entries = {name: record.model_dump() for name, record in records.items()}
        captions = fetch_captions(fetcher, settings, session)
        entries |= {name: record.model_dump() for name, record in captions.items()}
        manifest[session] = dict(sorted(entries.items()))
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(dict(sorted(manifest.items())), ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
