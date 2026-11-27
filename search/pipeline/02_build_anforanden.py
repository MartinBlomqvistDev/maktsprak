"""Step 02: build the speech corpus from the fetched datasets.

Reads the dataset of every session from ``source.first_session`` to
``source.last_session`` in the settings, after checking that the manifest
holds them all and that each file matches its recorded hash. The speeches of
the sessions from ``corpus.first_session`` are written to
``anforanden.parquet`` in the corpus version's data directory. The report,
which is tracked, accounts for every record that was left out, for every
paragraph set aside by the rule that set it aside, and for the speeches kept
with a known defect of the source.

Corpus v2 also reads the final protocols that step 01 fetched, and writes
``corpus_changes.json`` beside its report and ``corpus_changes.parquet`` beside
its speeches: what each correction of the review changed, in sum and speech by
speech. Corpus v1 is built exactly as before, and nothing of v2 touches its files.

Usage::

    python search/pipeline/02_build_anforanden.py
    python search/pipeline/02_build_anforanden.py --corpus-version v2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from search.cli import (
    add_corpus_version_argument,
    add_data_root_argument,
    configure_logging,
    settings_from,
)
from search.config import Settings
from search.corpus.build import BUILD_REPORT_NAME, BuildReport, build_corpus, build_corpus_v2
from search.corpus.fetch import MANIFEST_NAME, Manifest, load_manifest, sessions_between, sha256_of
from search.corpus.final import (
    FINAL_PROTOCOLS_DIR,
    PROTOCOL_MANIFEST_NAME,
    load_protocol_manifest,
    load_protocols,
)
from search.corpus.store import CHANGE_LOG_NAME, SPEECHES_NAME, write_change_log, write_report

logger = logging.getLogger("build_anforanden")

#: Corpus v2's report of what each correction of the review changed.
CHANGES_REPORT_NAME = "corpus_changes.json"


def build_v2(settings: Settings, manifest: Manifest, destination: Path) -> BuildReport:
    """Build corpus v2, with the final protocols step 01 fetched, and write what it changed."""
    protocol_manifest_path = settings.corpus_reports / PROTOCOL_MANIFEST_NAME
    if not protocol_manifest_path.is_file():
        raise SystemExit(
            f"{protocol_manifest_path} does not exist. Run 01_fetch_anforanden.py "
            "--corpus-version v2 first."
        )
    protocol_manifest = load_protocol_manifest(protocol_manifest_path)
    raw_protocols = settings.corpus_data / FINAL_PROTOCOLS_DIR
    protocols = load_protocols(
        protocol_manifest, raw_protocols, (entry.dok_id for entry in protocol_manifest.files)
    )
    logger.info("%d final protocols read from %s", len(protocols), raw_protocols)
    built = build_corpus_v2(
        manifest,
        settings.data.raw_anforanden,
        destination,
        sessions=sessions_between(settings.source.first_session, settings.source.last_session),
        first_session=settings.corpus.first_session,
        protocols=protocols,
        protocol_manifest_sha256=sha256_of(protocol_manifest_path),
    )
    write_report(built.changes, settings.corpus_reports / CHANGES_REPORT_NAME)
    rows = write_change_log(settings.corpus_data / CHANGE_LOG_NAME, built.change_log)
    for session in built.changes.sessions:
        if session.preliminary:
            logger.info(
                "  %s: %d of %d speeches from a snabbprotokoll read from the final protocol",
                session.session,
                session.rebuilt,
                session.preliminary,
            )
    logger.info("%d rows of changes written", rows)
    return built.report


def main() -> None:
    """Parse the command line and build the corpus."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    add_corpus_version_argument(parser)
    args = parser.parse_args()

    configure_logging()
    settings = settings_from(args)
    manifest = load_manifest(settings.tracked.reports / MANIFEST_NAME)
    if not manifest.files:
        raise SystemExit("The manifest is empty. Run 01_fetch_anforanden.py first.")

    destination = settings.corpus_data / SPEECHES_NAME
    if settings.corpus.version == "v1":
        report = build_corpus(
            manifest,
            settings.data.raw_anforanden,
            destination,
            sessions=sessions_between(settings.source.first_session, settings.source.last_session),
            first_session=settings.corpus.first_session,
        )
    else:
        report = build_v2(settings, manifest, destination)
    write_report(report, settings.corpus_reports / BUILD_REPORT_NAME)

    logger.info("%d source records, %d speeches kept", report.source_records, report.speeches)
    for reason, count in report.excluded.items():
        logger.info("  left out, %s: %d", reason, count)
    for rule, count in report.set_aside.items():
        logger.info("  paragraphs set aside, %s: %d", rule, count)
    for flag, keys in report.flagged.items():
        logger.info("  speeches kept with a known defect of the source, %s: %d", flag, len(keys))
    logger.info("Speeches written to %s", destination)


if __name__ == "__main__":
    main()
