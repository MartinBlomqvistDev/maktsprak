"""Settings for the votes package, read from ``config.yaml``.

Bulk data (the raw API responses and the Parquet tables) is gitignored and lives
under the *data root*. Tracked reports live in the repository the code runs
from, so a result is committed on the branch that produced it.

The data root is the repository root unless an argument or the
``MAKTSPRAK_DATA_ROOT`` environment variable says otherwise. In a git worktree,
point it at the main checkout.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_FILE: Path = Path(__file__).resolve().with_name("config.yaml")
DATA_ROOT_ENV: str = "MAKTSPRAK_DATA_ROOT"

_SESSION = re.compile(r"^(\d{4})/(\d{2})$")


def check_session(label: str) -> str:
    """Return *label* if it is a session label such as ``2018/19``.

    Raises:
        ValueError: If the label is malformed or its years do not follow.
    """
    match = _SESSION.match(label)
    if not match or (int(match.group(1)) + 1) % 100 != int(match.group(2)):
        raise ValueError(f"not a session label: {label!r}")
    return label


def sessions_between(first: str, last: str) -> list[str]:
    """Every session label from *first* to *last*, both included."""
    start, end = int(check_session(first)[:4]), int(check_session(last)[:4])
    if end < start:
        raise ValueError(f"{last} comes before {first}")
    return [f"{year}/{(year + 1) % 100:02d}" for year in range(start, end + 1)]


def session_slug(label: str) -> str:
    """The session label as a directory name: ``2018/19`` becomes ``201819``."""
    return check_session(label).replace("/", "")


class _Frozen(BaseModel):
    """Base for settings: immutable, and unknown keys are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Source(_Frozen):
    """Where and how the vote data is fetched.

    Attributes:
        vote_list_url: The vote list endpoint (``voteringlista``).
        document_list_url: The document list endpoint, which lists one
            document per vote with its date and counter-proposal.
        vote_document_url: One vote's document, with a ``{vote_id}`` slot.
        published_vote_url: The published result of one vote, with a
            ``{doc_id}`` slot.
        first_session: The earliest session fetched.
        last_session: The latest session fetched.
        metadata_constituency: The constituency whose rows carry the metadata.
        seats: Seats in the chamber; every vote has one row per seat.
        page_size: Documents per page of the document list (the API's cap).
        max_rows: Rows asked for in one vote-list call; a reply this long may
            be cut short and is refused.
        pause_seconds: Pause between calls.
        user_agent: The User-Agent header sent with every call.
    """

    vote_list_url: str
    document_list_url: str
    vote_document_url: str
    published_vote_url: str
    first_session: str
    last_session: str
    metadata_constituency: str
    seats: int
    page_size: int
    max_rows: int
    pause_seconds: float
    user_agent: str

    @field_validator("first_session", "last_session")
    @classmethod
    def _session(cls, value: str) -> str:
        return check_session(value)


class Period(_Frozen):
    """An electoral term as a run of sessions."""

    label: str
    first_session: str
    last_session: str

    @property
    def sessions(self) -> list[str]:
        """The session labels of the term."""
        return sessions_between(self.first_session, self.last_session)


class Analysis(_Frozen):
    """Which votes the agreement figures count, and the sampling settings.

    Attributes:
        vote_kind: The kind of vote counted (``huvud``, the main vote).
        subjects: The ``avser`` values counted; votes on the reasoning
            (``motivfrågan``) are left out.
        periods: The electoral terms.
        reconcile_per_session: Votes per session checked against their
            published result.
        seed: Seed for the reconciliation sample.
    """

    vote_kind: str
    subjects: tuple[str, ...]
    periods: tuple[Period, ...]
    reconcile_per_session: int
    seed: int

    def period_of(self, session: str) -> str | None:
        """The label of the term *session* belongs to, if any."""
        for period in self.periods:
            if session in period.sessions:
                return period.label
        return None


class Settings(_Frozen):
    """All settings, with paths resolved.

    Attributes:
        source: Where the data comes from.
        analysis: What the figures count.
        raw_dir: The raw API responses, one directory per session.
        tables_dir: The Parquet tables built from them.
        protocols_dir: The chamber's protocols as PDFs, by protocol id.
        protocol_index: A Parquet table with ``protocol_id`` and
            ``protocol_date``, which finds the protocols of a day.
        reports_dir: Tracked reports and manifests.
    """

    source: Source
    analysis: Analysis
    raw_dir: Path
    tables_dir: Path
    protocols_dir: Path
    protocol_index: Path
    reports_dir: Path

    @property
    def sessions(self) -> list[str]:
        """Every session the settings cover."""
        return sessions_between(self.source.first_session, self.source.last_session)


def load_settings(data_root: Path | None = None, config_file: Path = CONFIG_FILE) -> Settings:
    """Read the settings and resolve their paths.

    Args:
        data_root: Root for the bulk data. Defaults to ``MAKTSPRAK_DATA_ROOT``,
            then to the repository root.
        config_file: The YAML file to read.

    Returns:
        The settings.
    """
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    root = data_root or Path(os.environ.get(DATA_ROOT_ENV) or REPO_ROOT)
    return Settings(
        source=Source(**raw["source"]),
        analysis=Analysis(**raw["analysis"]),
        raw_dir=root / raw["data"]["raw"],
        tables_dir=root / raw["data"]["tables"],
        protocols_dir=root / raw["data"]["protocols"],
        protocol_index=root / raw["data"]["protocol_index"],
        reports_dir=REPO_ROOT / raw["tracked"]["reports"],
    )
