"""The final protocols, which corpus v2 reads in place of speeches published from a snabbprotokoll.

The Riksdag first publishes a protocol as a snabbprotokoll, the protocol as it
stands before it is checked, and later as the final protocol. The speech
datasets of some sessions were built from the snabbprotokoll and never built
again. Such a record names its protocol a snabbprotokoll in ``dok_titel``:
"Riksdagens snabbprotokoll 2013/14:50 Onsdagen den 18 december". In corpus v1,
38 706 of the 301 358 speeches come from such records, most of them in
2010/11, 2012/13 and 2013/14.

The final protocol is a document of its own at data.riksdagen.se. Its status
record, ``https://data.riksdagen.se/dokumentstatus/<dok_id>.json``, holds its
title, its status and its whole text as HTML. In 369 of the 372 protocols that
the records name a snabbprotokoll, every speech opens with a heading that
carries an anchor named after its number, ``<h2><a name="anf29"></a>...Anf.  29
FREDRIK MALM (FP):</h2>``, and runs to the next heading. Its paragraphs are
``<div>`` elements, or runs of text that ``<br>`` breaks, and emphasis is
``<i>`` inside a paragraph, so the text has no break inside a word. Two of the
other three give the number only in the heading's text, and one, 2012/13:75,
prints its speeches' headings as ordinary paragraphs.

Corpus v2 reads a speech published from a snabbprotokoll from the final
protocol when the protocol's title no longer names a snabbprotokoll, the
heading of the speech with the same number names the same speaker, and the two
texts are alike enough to be one speech, see :func:`final_speech`. Otherwise the
speech is kept as published, and the build counts why.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal, NamedTuple

import httpx
from pydantic import BaseModel, ConfigDict, model_validator

from search.corpus.fetch import sha256_of
from search.corpus.links import HostThrottle
from search.corpus.parse import normalise

logger = logging.getLogger(__name__)

#: The word a protocol's title holds while the protocol is the preliminary one.
PRELIMINARY = "snabbprotokoll"

#: The manifest of the protocols fetched, a tracked report of corpus v2.
PROTOCOL_MANIFEST_NAME = "final_protocols_manifest.json"

#: How alike a speech's two versions must be, by their words, to be one speech.
#: The versions of a speech differ in a few words, so the share of words in
#: order that they have in common, :func:`likeness`, is far above it; a speech
#: numbered as another speech's number in the other version is far below it.
MIN_LIKENESS = 0.6

#: Elements that end a paragraph of the protocol's text.
_BLOCKS = frozenset({"div", "p", "br", "table", "tr", "td", "th", "li", "ul", "ol"})
#: Headings, which end a speech; one with an anchor ``anf<number>``, or whose
#: text opens with ``Anf. <number>``, opens one.
_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
#: Elements inside a paragraph, which leave no trace in its text. Of the 372
#: protocols, 369 use ``i`` and ``a`` alone; three are written in other forms,
#: with ``span``, ``nobr`` and the empty ``ingenbild`` where a picture was.
_INLINE = frozenset(
    {"i", "b", "em", "strong", "u", "sup", "sub", "span", "a", "font", "nobr", "ingenbild"}
)
#: Elements whose content is no text of the protocol: the style sheet of the
#: three protocols written in other forms.
_SKIPPED = frozenset({"style", "script"})
#: The anchor of a speech's heading: ``anf29``.
_ANCHOR_PREFIX = "anf"
#: What opens a speech's heading before the speaker: ``Anf.  29``.
_HEADING_PREFIX = "Anf."
#: The marker of a reply after the speaker's name in a speech record.
_REPLY_MARKS = ("(replik)", "replik")
#: What the reading says of an element it does not know.
_UNKNOWN_ELEMENT = "Unknown element {tag} in the protocol: it could join or split words."

#: The directory, under the corpus version's data, that the protocols are fetched to.
FINAL_PROTOCOLS_DIR = "final_protocols"

#: Characters that the protocol and the datasets write in two ways, and the one
#: way the comparison of wording writes them: the en dash and the em dash as a
#: hyphen, typographic quotation marks as plain ones, the no-break space as a space.
_TYPOGRAPHY = str.maketrans(
    {
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u201d": '"',
        "\u201c": '"',
        "\u201e": '"',
        "\u00bb": '"',
        "\u00ab": '"',
        "\u2019": "'",
        "\u2018": "'",
        "\u00a0": " ",
        "\u2026": "...",
    }
)
#: Punctuation taken off the ends of a word when only the words are compared.
_PUNCTUATION = ".,;:!?()[]\"'"


class FetchedProtocol(BaseModel):
    """One protocol's status record as it was fetched.

    Attributes:
        dok_id: The protocol's id, for example ``H10950``.
        file: The file name under the directory of final protocols.
        url: Where the record was fetched from.
        bytes: The size of the file.
        sha256: The SHA-256 of the file, in hex.
        fetched: The date it was fetched.
        title: The protocol's title, as the record gives it.
        status: The protocol's status, as the record gives it, such as ``justerat``.
        system_date: When the Riksdag last changed the protocol, as the record gives it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dok_id: str
    file: str
    url: str
    bytes: int
    sha256: str
    fetched: date
    title: str
    status: str
    system_date: str

    @model_validator(mode="after")
    def _check_invariants(self) -> FetchedProtocol:
        if self.file != f"{self.dok_id}.json":
            raise ValueError(f"{self.file!r} is not the file of protocol {self.dok_id}.")
        return self

    @property
    def final(self) -> bool:
        """Whether the protocol is the final one: its title no longer names a snabbprotokoll."""
        return PRELIMINARY not in self.title.lower()


class ProtocolManifest(BaseModel):
    """Every protocol fetched, ordered by id, each once."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[FetchedProtocol, ...] = ()

    @model_validator(mode="after")
    def _check_invariants(self) -> ProtocolManifest:
        ids = [entry.dok_id for entry in self.files]
        if ids != sorted(set(ids)):
            raise ValueError("The protocols must be ordered by id, each listed once.")
        return self

    def by_id(self) -> dict[str, FetchedProtocol]:
        """Return the entries keyed by protocol id."""
        return {entry.dok_id: entry for entry in self.files}


class ProtocolSpeech(NamedTuple):
    """One speech of a final protocol.

    Attributes:
        number: The speech's number in the protocol.
        heading: The heading above it, normalised: ``Anf. 29 FREDRIK MALM (FP):``.
        paragraphs: Its text, paragraph by paragraph, normalised, the record's
            own paragraphs included.
    """

    number: int
    heading: str
    paragraphs: tuple[str, ...]


class FinalProtocol(NamedTuple):
    """A protocol read from its status record.

    Attributes:
        dok_id: The protocol's id.
        title: Its title.
        status: Its status.
        speeches: Its speeches by number.
    """

    dok_id: str
    title: str
    status: str
    speeches: dict[int, ProtocolSpeech]

    @property
    def final(self) -> bool:
        """Whether the protocol is the final one, by the rule of :attr:`FetchedProtocol.final`."""
        return PRELIMINARY not in self.title.lower()


def is_preliminary(record: Mapping[str, Any]) -> bool:
    """Tell whether a speech record was published from a snabbprotokoll, by its protocol's title."""
    return PRELIMINARY in str(record.get("dok_titel") or "").lower()


class _ProtocolParser(HTMLParser):
    """Collect the speeches of a protocol's HTML, each with its heading and paragraphs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.speeches: dict[int, ProtocolSpeech] = {}
        self._heading: list[str] | None = None
        self._anchor: int | None = None
        self._number: int | None = None
        self._title = ""
        self._paragraphs: list[str] = []
        self._text: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIPPED:
            self._skipping += 1
        elif tag in _HEADINGS:
            self._end_speech()
            self._heading, self._anchor = [], None
        elif tag == "a" and self._heading is not None:
            name = dict(attrs).get("name") or ""
            digits = name.removeprefix(_ANCHOR_PREFIX)
            if name.startswith(_ANCHOR_PREFIX) and digits.isdigit():
                self._anchor = int(digits)
        elif tag in _BLOCKS:
            self._end_paragraph()
        elif tag not in _INLINE:
            raise ValueError(_UNKNOWN_ELEMENT.format(tag=f"<{tag}>"))

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED:
            self._skipping = max(self._skipping - 1, 0)
        elif tag in _HEADINGS:
            heading = normalise("".join(self._heading or ()))
            number = self._anchor if self._anchor is not None else _number_in(heading)
            if number is not None:
                self._number, self._title = number, heading
            self._heading, self._anchor = None, None
        elif tag in _BLOCKS:
            self._end_paragraph()
        elif tag not in _INLINE:
            raise ValueError(_UNKNOWN_ELEMENT.format(tag=f"</{tag}>"))

    def handle_data(self, data: str) -> None:
        if self._skipping:
            return
        if self._heading is not None:
            self._heading.append(data)
        else:
            self._text.append(data)

    def close(self) -> None:
        """Read what is left, and end the last speech."""
        super().close()
        self._end_speech()

    def _end_paragraph(self) -> None:
        paragraph = normalise("".join(self._text))
        self._text = []
        if paragraph and self._number is not None:
            self._paragraphs.append(paragraph)

    def _end_speech(self) -> None:
        self._end_paragraph()
        if self._number is not None:
            if self._number in self.speeches:
                raise ValueError(f"The protocol holds speech {self._number} twice.")
            self.speeches[self._number] = ProtocolSpeech(
                self._number, self._title, tuple(self._paragraphs)
            )
        self._number, self._title, self._paragraphs = None, "", []


def _number_in(heading: str) -> int | None:
    """Read the speech's number from a heading that opens with it: ``Anf. 1 ULF BERG (M):``."""
    words = heading.split()
    if len(words) >= 2 and words[0] == _HEADING_PREFIX and words[1].isdigit():
        return int(words[1])
    return None


def protocol_speeches(text: str) -> dict[int, ProtocolSpeech]:
    """Read the speeches of a protocol's HTML.

    A speech opens with a heading that carries an anchor ``anf<number>``, or
    whose text opens with ``Anf.`` and a number, and runs to the next heading.
    Text before the first such heading, and under a heading without one, such
    as the heading of an item of business, belongs to no speech. One protocol,
    2012/13:75, prints its speeches' headings as ordinary paragraphs, and so
    gives no speech.

    Args:
        text: The protocol's HTML.

    Returns:
        The speeches by number.

    Raises:
        ValueError: If an element occurs that the reading does not know, which
            could join or split words, or if a number opens two speeches.
    """
    parser = _ProtocolParser()
    parser.feed(text)
    parser.close()
    return parser.speeches


def read_status_record(path: Path, dok_id: str) -> FinalProtocol:
    """Read a protocol from its status record as fetched.

    Args:
        path: The status record, as JSON.
        dok_id: The protocol the record must be of.

    Returns:
        The protocol, with its speeches.

    Raises:
        ValueError: If the record is of another protocol, lacks its text, or
            holds HTML that :func:`protocol_speeches` refuses.
    """
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    document = (record.get("dokumentstatus") or {}).get("dokument") or {}
    if document.get("dok_id") != dok_id:
        raise ValueError(f"{path} is not the status record of protocol {dok_id}.")
    text = document.get("html") or ""
    if not text.strip():
        raise ValueError(f"{path}: the status record of protocol {dok_id} holds no text.")
    return FinalProtocol(
        dok_id=dok_id,
        title=normalise(document.get("titel") or ""),
        status=normalise(document.get("status") or ""),
        speeches=protocol_speeches(text),
    )


def speaker_in_heading(heading: str) -> str:
    """Take the speaker out of a speech's heading: ``Anf. 29 FREDRIK MALM (FP):`` gives the name."""
    words = heading.split()
    if len(words) >= 2 and words[0] == _HEADING_PREFIX and words[1].isdigit():
        words = words[2:]
    return " ".join(words).removesuffix(":").strip()


def name_words(speaker: str) -> tuple[str, ...]:
    """Reduce a speaker to the words of the name before the party, in lower case.

    The protocols up to 2014/15 print the name in capitals and a title before
    it in ordinary case, and the record and the final protocol can differ in
    the title alone: ``"MAUD OLOFSSON (c)"`` and ``"Näringsminister MAUD
    OLOFSSON (c):"``. Where a word is in capitals, only such words are kept, so
    both give ``("maud", "olofsson")``. A speaker in ordinary case keeps every
    word: ``"Jeppe Johnsson (M):"`` gives ``("jeppe", "johnsson")``.
    """
    name = speaker.split("(")[0]
    for mark in _REPLY_MARKS:
        name = name.replace(mark, " ")
    words = normalise(name).removesuffix(":").split()
    capitals = [word for word in words if word.isupper()]
    return tuple(word.lower() for word in capitals or words)


def fold(text: str) -> str:
    """Write the characters that the protocol and the datasets write differently in one way."""
    return " ".join(text.translate(_TYPOGRAPHY).split())


def words_of(text: str) -> list[str]:
    """Split a text into its words for a comparison of wording, punctuation left off their ends."""
    return [word for word in (raw.strip(_PUNCTUATION) for raw in fold(text).split()) if word]


def likeness(first: Sequence[str], second: Sequence[str]) -> float:
    """Measure how alike two sequences of words are: twice the words in order they share, over both.

    Returns:
        A share from 0 to 1, as :meth:`difflib.SequenceMatcher.ratio` gives it.
    """
    return difflib.SequenceMatcher(a=first, b=second, autojunk=False).ratio()


FinalOutcome = Literal[
    "rebuilt",
    "protocol_missing",
    "protocol_not_final",
    "speech_missing",
    "other_speaker",
    "other_text",
]


class FinalSpeech(NamedTuple):
    """What the final protocol gives for one speech.

    Attributes:
        outcome: ``rebuilt`` when the speech is read from the final protocol;
            otherwise why it is not: the protocol was not fetched, is still
            the preliminary one, lacks the speech's number, names another
            speaker under it, or holds a text too unlike the record's.
        paragraphs: The speech's paragraphs in the final protocol, the
            record's own included, when it is rebuilt.
        likeness: How alike the record's words and the final protocol's are,
            when both were read.
    """

    outcome: FinalOutcome
    paragraphs: tuple[str, ...] = ()
    likeness: float | None = None


def final_speech(
    protocol: FinalProtocol | None,
    number: int,
    speaker: str,
    record_paragraphs: Sequence[str],
) -> FinalSpeech:
    """Find a speech of a record published from a snabbprotokoll in its final protocol.

    Args:
        protocol: The final protocol, or ``None`` when it was not fetched.
        number: The speech's number in its protocol.
        speaker: The speaker field of the speech's record.
        record_paragraphs: The record's paragraphs, the record's own
            included, to compare the final text with.

    Returns:
        The final paragraphs, or why the speech is kept as published.
    """
    if protocol is None:
        return FinalSpeech("protocol_missing")
    if not protocol.final:
        return FinalSpeech("protocol_not_final")
    found = protocol.speeches.get(number)
    if found is None:
        return FinalSpeech("speech_missing")
    if name_words(speaker_in_heading(found.heading)) != name_words(speaker):
        return FinalSpeech("other_speaker")
    alike = likeness(words_of(" ".join(record_paragraphs)), words_of(" ".join(found.paragraphs)))
    if alike < MIN_LIKENESS:
        return FinalSpeech("other_text", likeness=alike)
    return FinalSpeech("rebuilt", found.paragraphs, alike)


def load_protocol_manifest(path: Path) -> ProtocolManifest:
    """Read the manifest of protocols, or return an empty one if it has not been written yet."""
    if not path.exists():
        return ProtocolManifest()
    return ProtocolManifest.model_validate_json(path.read_text(encoding="utf-8"))


def write_protocol_manifest(manifest: ProtocolManifest, path: Path) -> None:
    """Write the manifest of protocols beside its destination, then move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_text(
            manifest.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def verify_protocols(manifest: ProtocolManifest, raw_dir: Path) -> None:
    """Check that every protocol in the manifest is on disk with the recorded hash.

    Raises:
        FileNotFoundError: If a file is missing.
        ValueError: If a file's SHA-256 differs from the manifest.
    """
    for entry in manifest.files:
        path = raw_dir / entry.file
        if not path.exists():
            raise FileNotFoundError(f"{path} is in the manifest but not on disk.")
        if sha256_of(path) != entry.sha256:
            raise ValueError(f"{path} does not match the SHA-256 in the manifest.")


def load_protocols(
    manifest: ProtocolManifest, raw_dir: Path, wanted: Iterable[str]
) -> dict[str, FinalProtocol]:
    """Read the protocols named in *wanted* that the manifest holds.

    Args:
        manifest: The protocols fetched; each file must match its hash.
        raw_dir: The directory they were fetched to.
        wanted: The protocol ids to read.

    Returns:
        The protocols read, by id. An id the manifest lacks is left out.

    Raises:
        FileNotFoundError: If a file is missing.
        ValueError: If a file does not match its hash or cannot be read.
    """
    entries = manifest.by_id()
    found = [entries[dok_id] for dok_id in sorted(set(wanted)) if dok_id in entries]
    verify_protocols(ProtocolManifest(files=tuple(found)), raw_dir)
    return {entry.dok_id: read_status_record(raw_dir / entry.file, entry.dok_id) for entry in found}


def _status_fields(body: bytes, dok_id: str, url: str) -> dict[str, str]:
    """Check that a body is the status record of *dok_id*, and read the fields kept of it."""
    try:
        record = json.loads(body.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"The body fetched from {url} is not JSON: {error}") from error
    document = (record.get("dokumentstatus") or {}).get("dokument") or {}
    if document.get("dok_id") != dok_id or not (document.get("html") or "").strip():
        raise ValueError(f"The body fetched from {url} is not the status record of {dok_id}.")
    return {
        "title": normalise(document.get("titel") or ""),
        "status": normalise(document.get("status") or ""),
        "system_date": normalise(document.get("systemdatum") or ""),
    }


def _is_transient(status: int) -> bool:
    """Tell a status worth another try from one that will not change."""
    return status == httpx.codes.TOO_MANY_REQUESTS or status >= httpx.codes.INTERNAL_SERVER_ERROR


async def _fetch_one(
    client: httpx.AsyncClient,
    url: str,
    throttle: HostThrottle,
    attempts: int,
    backoff_seconds: float,
) -> bytes | None:
    """Fetch one status record, trying again after a failure that may not recur.

    Returns:
        The body, or ``None`` when the host answers that the record does not exist.
    """
    for attempt in range(1, attempts + 1):
        await throttle.wait()
        try:
            response = await client.get(url)
        except httpx.TransportError as error:
            failure = f"{type(error).__name__}"
        else:
            if response.status_code == httpx.codes.OK:
                return response.content
            if response.status_code == httpx.codes.NOT_FOUND:
                return None
            if not _is_transient(response.status_code):
                response.raise_for_status()
            failure = f"HTTP {response.status_code}"
        if attempt == attempts:
            raise httpx.HTTPError(f"{url}: {failure} after {attempts} attempts.")
        logger.warning("Attempt %d of %d failed for %s: %s", attempt, attempts, url, failure)
        await asyncio.sleep(backoff_seconds * attempt)
    raise AssertionError("unreachable: the loop returns or raises")


async def fetch_protocols(
    dok_ids: Iterable[str],
    *,
    url_template: str,
    raw_dir: Path,
    known: ProtocolManifest,
    client: httpx.AsyncClient,
    throttle: HostThrottle,
    today: date | None = None,
    attempts: int = 3,
    backoff_seconds: float = 5.0,
    on_fetched: Callable[[ProtocolManifest], None] | None = None,
) -> ProtocolManifest:
    """Fetch the status records of protocols, one at a time, and return the updated manifest.

    A record on disk that matches its manifest entry is left alone, so a second
    run fetches nothing. A file on disk that the manifest does not vouch for
    stops the run. Each record is checked to be the status record of its
    protocol before it is moved into place, and *on_fetched* is called with the
    manifest after each one, so the caller can keep the manifest in step with
    the disk.

    Args:
        dok_ids: The protocols to fetch.
        url_template: The address of a status record, with a ``{dok_id}`` placeholder.
        raw_dir: The directory to fetch to.
        known: The manifest as it stands before this run.
        client: The HTTP client to use.
        throttle: Spaces the requests to the host.
        today: The date to record, defaulting to the current date.
        attempts: How many times to try each record.
        backoff_seconds: The pause after the first failed attempt; it grows
            linearly with each further attempt.
        on_fetched: Called with the manifest after each record that was fetched.

    Returns:
        The manifest with one entry per protocol, old and new, ordered by id.
        A protocol whose status record the host answers 404 for has none.

    Raises:
        ValueError: If a file is on disk but not vouched for by the manifest,
            or a body is not the status record of its protocol.
        httpx.HTTPError: If a record cannot be fetched.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    fetched_on = today or date.today()
    entries = known.by_id()

    def current() -> ProtocolManifest:
        return ProtocolManifest(files=tuple(entries[dok_id] for dok_id in sorted(entries)))

    for dok_id in sorted(set(dok_ids)):
        destination = raw_dir / f"{dok_id}.json"
        entry = entries.get(dok_id)
        if destination.exists():
            if entry is None or sha256_of(destination) != entry.sha256:
                raise ValueError(f"{destination} is on disk but does not match the manifest.")
            continue
        url = url_template.format(dok_id=dok_id)
        logger.info("Fetching %s", url)
        body = await _fetch_one(client, url, throttle, attempts, backoff_seconds)
        if body is None:
            logger.warning("%s: the host has no status record of %s.", url, dok_id)
            continue
        fields = _status_fields(body, dok_id, url)
        partial = destination.with_name(destination.name + ".part")
        try:
            partial.write_bytes(body)
            partial.replace(destination)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        entries[dok_id] = FetchedProtocol(
            dok_id=dok_id,
            file=destination.name,
            url=url,
            bytes=len(body),
            sha256=hashlib.sha256(body).hexdigest(),
            fetched=fetched_on,
            **fields,
        )
        if on_fetched is not None:
            on_fetched(current())
    return current()
