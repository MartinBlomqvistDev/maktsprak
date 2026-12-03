"""Command-line plumbing shared by the numbered pipeline scripts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import get_args

from search.config import DATA_ROOT_ENV, CorpusVersion, Settings, load_settings


def add_data_root_argument(parser: argparse.ArgumentParser) -> None:
    """Add the ``--data-root`` option every pipeline script takes."""
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help=(
            "Where the gitignored bulk data lives. Defaults to "
            f"{DATA_ROOT_ENV}, then to the repository root."
        ),
    )


def add_corpus_version_argument(parser: argparse.ArgumentParser) -> None:
    """Add the ``--corpus-version`` option of the steps that build the corpus, 01 to 04."""
    parser.add_argument(
        "--corpus-version",
        choices=get_args(CorpusVersion),
        default=None,
        help="The corpus version to build. Defaults to corpus.version in config.yaml.",
    )


def settings_from(args: argparse.Namespace) -> Settings:
    """Load the settings with the data root, and any corpus version, the command line asked for."""
    settings = load_settings(data_root=args.data_root)
    version = getattr(args, "corpus_version", None)
    if version is None:
        return settings
    corpus = settings.corpus.model_copy(update={"version": version})
    return settings.model_copy(update={"corpus": corpus})


def configure_logging() -> None:
    """Send progress messages to the terminal, one plain line each."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
