"""Step 01: fetch the Riksdag's speech datasets and record them in the manifest.

One zip per parliamentary session goes to the raw-data directory. The manifest,
which is tracked, records the size, the SHA-256 and the fetch date of each.

Corpus v2 is built from the same datasets, so for it this step fetches no
dataset. It checks the datasets against the manifest and fetches the final
protocols: the status record of every protocol that a record of the sessions
the corpus keeps names a snabbprotokoll, at most one request per
``final_protocols.min_interval_s`` seconds. They go to ``final_protocols`` in
corpus v2's data directory, and their manifest to corpus v2's reports. A
record already there is not fetched again.

Usage::

    python search/pipeline/01_fetch_anforanden.py
    python search/pipeline/01_fetch_anforanden.py --session 2026/27 --force
    python search/pipeline/01_fetch_anforanden.py --corpus-version v2
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx

from search.cli import (
    add_corpus_version_argument,
    add_data_root_argument,
    configure_logging,
    settings_from,
)
from search.config import Settings
from search.corpus.build import iter_records
from search.corpus.fetch import (
    MANIFEST_NAME,
    Manifest,
    fetch_datasets,
    load_manifest,
    sessions_between,
    verify_raw_files,
    write_manifest,
)
from search.corpus.final import (
    FINAL_PROTOCOLS_DIR,
    PROTOCOL_MANIFEST_NAME,
    ProtocolManifest,
    fetch_protocols,
    is_preliminary,
    load_protocol_manifest,
    write_protocol_manifest,
)
from search.corpus.links import HostThrottle
from search.models import session_start_year

logger = logging.getLogger("fetch_anforanden")

TIMEOUT_SECONDS = 120.0


async def run(settings: Settings, sessions: list[str], force: bool) -> Manifest:
    """Fetch *sessions* and write the updated manifest.

    The manifest is written after every file that arrives, so a run that fails
    or is interrupted leaves it describing every file on disk.

    Args:
        settings: The loaded settings.
        sessions: The session labels to fetch.
        force: Fetch again even when the file is already on disk.

    Returns:
        The manifest as written.
    """
    manifest_path = settings.tracked.reports / MANIFEST_NAME
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, follow_redirects=True) as client:
        manifest = await fetch_datasets(
            sessions,
            url_template=settings.source.dataset_url,
            raw_dir=settings.data.raw_anforanden,
            known=load_manifest(manifest_path),
            client=client,
            force=force,
            on_fetched=lambda current: write_manifest(current, manifest_path),
        )
    write_manifest(manifest, manifest_path)
    return manifest


def preliminary_protocols(settings: Settings, manifest: Manifest) -> set[str]:
    """Name the protocols that a record of the sessions the corpus keeps names a snabbprotokoll."""
    first_year = session_start_year(settings.corpus.first_session)
    return {
        record["dok_id"]
        for entry in manifest.files
        if session_start_year(entry.session) >= first_year
        for record in iter_records(settings.data.raw_anforanden / entry.file)
        if is_preliminary(record)
    }


async def run_final_protocols(settings: Settings) -> tuple[set[str], ProtocolManifest]:
    """Check the datasets, then fetch the final protocols that corpus v2 reads.

    Returns:
        The protocols wanted, and the manifest of those fetched, as written.

    Raises:
        SystemExit: If the settings have no ``final_protocols`` section.
    """
    final = settings.final_protocols
    if final is None:
        raise SystemExit("The settings have no final_protocols section, which corpus v2 needs.")
    datasets = load_manifest(settings.tracked.reports / MANIFEST_NAME)
    verify_raw_files(datasets, settings.data.raw_anforanden)
    wanted = preliminary_protocols(settings, datasets)
    logger.info("%d protocols are named a snabbprotokoll in the records", len(wanted))
    manifest_path = settings.corpus_reports / PROTOCOL_MANIFEST_NAME
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, follow_redirects=False) as client:
        manifest = await fetch_protocols(
            wanted,
            url_template=final.status_url,
            raw_dir=settings.corpus_data / FINAL_PROTOCOLS_DIR,
            known=load_protocol_manifest(manifest_path),
            client=client,
            throttle=HostThrottle(final.min_interval_s),
            on_fetched=lambda current: write_protocol_manifest(current, manifest_path),
        )
    write_protocol_manifest(manifest, manifest_path)
    return wanted, manifest


def main() -> None:
    """Parse the command line and fetch the datasets, or corpus v2's final protocols."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    add_corpus_version_argument(parser)
    parser.add_argument(
        "--session",
        action="append",
        default=None,
        help="Fetch only this session, for example 2026/27. Repeat for several.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fetch again even when the file is already on disk.",
    )
    args = parser.parse_args()

    configure_logging()
    settings = settings_from(args)
    if settings.corpus.version != "v1":
        if args.session or args.force:
            parser.error("--session and --force fetch datasets, which corpus v2 shares with v1.")
        wanted, protocols = asyncio.run(run_final_protocols(settings))
        missing = sorted(wanted - {entry.dok_id for entry in protocols.files})
        final = sum(entry.final for entry in protocols.files)
        logger.info(
            "%d of %d protocols fetched, %d of them final; no status record for %d: %s",
            len(protocols.files),
            len(wanted),
            final,
            len(missing),
            ", ".join(missing) or "-",
        )
        return
    sessions = args.session or sessions_between(
        settings.source.first_session, settings.source.last_session
    )
    manifest = asyncio.run(run(settings, sessions, args.force))

    total_mb = sum(entry.bytes for entry in manifest.files) / 1e6
    logger.info(
        "%d files in the manifest, %.1f MB, under %s",
        len(manifest.files),
        total_mb,
        settings.data.raw_anforanden,
    )


if __name__ == "__main__":
    main()
