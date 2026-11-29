"""Fetching the Riksdag's vote data, one session at a time.

A session takes a few dozen calls, and every reply is kept as it arrived:

- ``totals``: every vote's Ja, Nej, Avstår and Frånvarande for the chamber.
- ``parties``: the party codes that sat in the session.
- ``party_<code>``: the same four counts for one party, per vote.
- ``metadata``: the rows of one small constituency's seats, which carry each
  vote's designation, item, kind and subject.
- ``documents_<page>``: the document list, one document per vote with its date
  and counter-proposal.
- ``vote_<id>``: the own document of a vote the document list leaves out, for
  its date.
- ``split_<id>``: the member rows of a vote id that two votes share, the vote
  on the decision and the vote on its reasoning, so the two can be told apart.
  The grouped counts of such an id add up to twice the seats.
- ``published_<document id>``: the published page of a vote whose summary in
  the document list is cut before it says what the vote stood between.
"""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import requests
from pydantic import BaseModel, ConfigDict

from votes.config import Settings, session_slug
from votes.documents import question_of
from votes.raw import (
    DOCUMENTS_PREFIX,
    METADATA,
    PARTIES,
    SUFFIX,
    TOTALS,
    document_list_pages,
    document_list_rows,
    documents_file,
    party_file,
    published_file,
    read_raw,
    seat_rows,
    split_file,
    vote_file,
    vote_list_rows,
    write_raw,
)

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 120.0
ATTEMPTS = 4


class FetchedFile(BaseModel):
    """One stored reply, as the manifest records it.

    Attributes:
        url: The address called.
        params: The query parameters sent.
        bytes: Size of the reply as it arrived, before gzip.
        sha256: SHA-256 of the reply as it arrived.
        fetched_at: When it arrived, in UTC.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    params: dict[str, str | int]
    bytes: int
    sha256: str
    fetched_at: str


class Fetcher:
    """A polite client: one call at a time, a pause between calls, retries.

    Args:
        settings: The loaded settings.
        session: An HTTP session; one is created if none is given.
    """

    def __init__(self, settings: Settings, session: requests.Session | None = None) -> None:
        self._source = settings.source
        self._http = session or requests.Session()
        self._http.headers["User-Agent"] = settings.source.user_agent

    def get(self, url: str, params: dict[str, str | int]) -> tuple[bytes, FetchedFile]:
        """Fetch *url* and describe the reply for the manifest.

        Raises:
            requests.HTTPError: If every attempt fails.
        """
        for attempt in range(1, ATTEMPTS + 1):
            time.sleep(self._source.pause_seconds)
            try:
                reply = self._http.get(url, params=params, timeout=TIMEOUT_SECONDS)
                reply.raise_for_status()
                break
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as error:
                if attempt == ATTEMPTS:
                    raise
                logger.warning("attempt %d of %s failed: %s", attempt, url, error)
                time.sleep(5 * attempt)
        content = reply.content
        return content, FetchedFile(
            url=url,
            params=params,
            bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )


def _vote_list(
    fetcher: Fetcher, settings: Settings, directory: Path, name: str, params: dict
) -> tuple[list[dict], FetchedFile]:
    """One vote-list call, stored under *name*; refuses a reply that may be cut short."""
    full = {**params, "utformat": "json", "sz": settings.source.max_rows}
    content, record = fetcher.get(settings.source.vote_list_url, full)
    write_raw(directory / name, content)
    rows = vote_list_rows(read_raw(directory / name))
    if len(rows) >= settings.source.max_rows:
        raise RuntimeError(f"{name}: {len(rows)} rows, the reply may be cut short")
    return rows, record


def fetch_session(fetcher: Fetcher, settings: Settings, session: str) -> dict[str, FetchedFile]:
    """Fetch every reply one session needs and store them under the raw directory.

    Args:
        fetcher: The client.
        settings: The loaded settings.
        session: The session label, for example ``2025/26``.

    Returns:
        The manifest entries of the stored files, by file name.
    """
    directory = settings.raw_dir / session_slug(session)
    records: dict[str, FetchedFile] = {}
    base = {"rm": session}

    totals, records[TOTALS + SUFFIX] = _vote_list(
        fetcher, settings, directory, TOTALS + SUFFIX, {**base, "gruppering": "votering_id"}
    )
    parties, records[PARTIES + SUFFIX] = _vote_list(
        fetcher, settings, directory, PARTIES + SUFFIX, {**base, "gruppering": "parti"}
    )
    for code in sorted(row["parti"] for row in parties):
        name = party_file(code)
        _, records[name] = _vote_list(
            fetcher,
            settings,
            directory,
            name,
            {**base, "parti": code, "gruppering": "votering_id"},
        )
    metadata, records[METADATA + SUFFIX] = _vote_list(
        fetcher,
        settings,
        directory,
        METADATA + SUFFIX,
        {**base, "valkrets": settings.source.metadata_constituency},
    )

    shared = sorted(row["votering_id"] for row in totals if seat_rows(row) != settings.source.seats)
    where = {row["votering_id"]: (row["beteckning"], row["punkt"]) for row in metadata}
    for vote_id in shared:
        designation, item = where[vote_id]
        _, records[split_file(vote_id)] = _vote_list(
            fetcher,
            settings,
            directory,
            split_file(vote_id),
            {**base, "bet": designation, "punkt": item},
        )

    listed: set[str] = set()
    page, pages = 1, 1
    while page <= pages:
        name = documents_file(page)
        params = {
            **base,
            "doktyp": "votering",
            "utformat": "json",
            "sz": settings.source.page_size,
            "p": page,
            "sort": "datum",
            "sortorder": "asc",
        }
        content, records[name] = fetcher.get(settings.source.document_list_url, params)
        write_raw(directory / name, content)
        payload = read_raw(directory / name)
        pages = document_list_pages(payload)
        listed |= {doc["kall_id"] for doc in document_list_rows(payload)}
        page += 1

    unlisted = sorted({row["votering_id"] for row in metadata} - listed)
    for vote_id in unlisted:
        url = settings.source.vote_document_url.format(vote_id=vote_id)
        content, records[vote_file(vote_id)] = fetcher.get(url, {})
        write_raw(directory / vote_file(vote_id), content)

    logger.info(
        "%s: %d vote ids, %d shared by two votes, %d parties, %d listed documents, "
        "%d fetched one by one",
        session,
        len(totals),
        len(shared),
        len(parties),
        len(listed),
        len(unlisted),
    )
    return records


def fetch_captions(fetcher: Fetcher, settings: Settings, session: str) -> dict[str, FetchedFile]:
    """Fetch the published page of every listed vote whose summary is cut short.

    Pages already on disk are not fetched again.

    Returns:
        The manifest entries of the pages fetched now, by file name.
    """
    directory = settings.raw_dir / session_slug(session)
    records: dict[str, FetchedFile] = {}
    for path in sorted(directory.glob(f"{DOCUMENTS_PREFIX}*{SUFFIX}")):
        for doc in document_list_rows(read_raw(path)):
            # A document no vote id points to cannot serve any vote.
            if not doc["kall_id"] or question_of(doc["summary"])[1]:
                continue
            name = published_file(doc["dok_id"])
            if (directory / name).exists():
                continue
            url = settings.source.published_vote_url.format(doc_id=doc["dok_id"])
            content, records[name] = fetcher.get(url, {})
            write_raw(directory / name, content)
    logger.info("%s: %d published pages fetched", session, len(records))
    return records
