"""The raw API replies on disk: names, gzip, and the rows inside them.

Every reply is stored exactly as it arrived, gzipped, one file per call, so the
tables can be rebuilt offline and a figure can be traced to the bytes it came
from.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

TOTALS = "totals"
PARTIES = "parties"
METADATA = "metadata"
PARTY_PREFIX = "party_"
DOCUMENTS_PREFIX = "documents_"
VOTE_PREFIX = "vote_"
SPLIT_PREFIX = "split_"
PUBLISHED_PREFIX = "published_"
SUFFIX = ".json.gz"
PUBLISHED_SUFFIX = ".html.gz"

# The vote list writes members without a party as "-".
NO_PARTY = "-"
_NO_PARTY_NAME = "none"


def party_file(code: str) -> str:
    """The file name for one party's grouped counts."""
    return f"{PARTY_PREFIX}{_NO_PARTY_NAME if code == NO_PARTY else code}{SUFFIX}"


def party_of_file(name: str) -> str:
    """The party code a grouped-count file holds; the inverse of :func:`party_file`."""
    code = name[len(PARTY_PREFIX) : -len(SUFFIX)]
    return NO_PARTY if code == _NO_PARTY_NAME else code


def documents_file(page: int) -> str:
    """The file name for one page of the document list."""
    return f"{DOCUMENTS_PREFIX}{page:03d}{SUFFIX}"


def vote_file(vote_id: str) -> str:
    """The file name for one vote's own document."""
    return f"{VOTE_PREFIX}{vote_id}{SUFFIX}"


def split_file(vote_id: str) -> str:
    """The file name for the member rows of a vote id two votes share."""
    return f"{SPLIT_PREFIX}{vote_id}{SUFFIX}"


def published_file(doc_id: str) -> str:
    """The file name for the published page of one vote document."""
    return f"{PUBLISHED_PREFIX}{doc_id}{PUBLISHED_SUFFIX}"


def seat_rows(row: dict) -> int:
    """How many seats a grouped row counts: its Ja, Nej, Avstår and Frånvarande."""
    return sum(int(row.get(key) or 0) for key in ("Ja", "Nej", "Avstår", "Frånvarande"))


def write_raw(path: Path, content: bytes) -> None:
    """Write *content* gzipped, through a temporary file so no half file is left."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(gzip.compress(content, mtime=0))
    partial.replace(path)


def read_raw(path: Path) -> Any:
    """The JSON a raw file holds."""
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def as_list(value: Any) -> list[dict]:
    """The API gives one row as an object and none as null; always a list here."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    return list(value)


def vote_list_rows(payload: dict) -> list[dict]:
    """The rows of a vote-list reply."""
    return as_list(payload["voteringlista"].get("votering"))


def document_list_rows(payload: dict) -> list[dict]:
    """The documents of one document-list page."""
    return as_list(payload["dokumentlista"].get("dokument"))


def document_list_pages(payload: dict) -> int:
    """How many pages the document list has."""
    return int(payload["dokumentlista"]["@sidor"])
