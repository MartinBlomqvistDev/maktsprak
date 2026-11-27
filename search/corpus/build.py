"""Building the speech corpus from the raw datasets.

Every record in the source ends up in exactly one place: as a speech in the
corpus, or in a count under the reason it was left out. Nothing is dropped
without being counted.

Two versions of the corpus are built from the same datasets. Corpus v1 is the
corpus every measurement up to the launch of the search was made on, and its
rules stay as they were. Corpus v2 corrects the errors that the review of
2026-11-26 found, each under the number the review gave it:

* F06: a speech whose record was published from a snabbprotokoll is read from
  the final protocol, see :mod:`search.corpus.final`, and every speech records
  which version of its protocol its paragraphs come from;
* F21: a break in the ``lines`` layout that sits inside a word or a sentence is
  joined where the clean text says how, see
  :class:`search.corpus.parse.WordEvidence`, and every break left is counted;
* F22: a note of the record's inside one of the speaker's paragraphs is cut
  out, or the paragraph set aside, see
  :func:`search.corpus.parse.split_speech_from_record`;
* F36: a speech whose party contradicts every other speech of the same member
  gets the member's party, from ``PARTY_CORRECTIONS``;
* F38: an older record that repeats a later one's text in the same protocol,
  under the same speaker and debate, is left out as stale.

F39 concerns the reconciliation, step 03. Two more errors came to light while
corpus v2 was built, and the change log names them N01 and N02:

* N01: the short form of the note of concurrence, ``"I anförandet instämde
  ..."``, which corpus v1 keeps as the speaker's last paragraph in 17
  speeches, closes the speech in v2;
* N02: a speech whose final protocol names another speaker above the same
  text gets that speaker, from ``SPEAKER_CORRECTIONS``.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict

from search.corpus.fetch import Manifest, verify_raw_files
from search.corpus.final import MIN_LIKENESS, FinalProtocol, final_speech, is_preliminary
from search.corpus.parse import (
    FIELD_CODE_PREFIX,
    INLINE_NOTE_RULES,
    SHORT_CONCURRENCE_PREFIX,
    Headings,
    LineBreak,
    SetAside,
    SourceLayout,
    SpeechText,
    WordEvidence,
    detect_layout,
    html_paragraphs,
    index_headings,
    line_breaks,
    lost_emphasis_boundaries,
    margin_heading,
    normalise,
    read_lines,
    read_paragraphs,
    split_speech_from_record,
)
from search.corpus.store import SPEECH_SCHEMA_V2, write_speeches
from search.models import Anforande, deep_link, session_start_year, text_sha256
from search.parties import canonical_party

RawRecord = dict[str, Any]

BUILD_REPORT_NAME = "anforanden_build.json"

OUTSIDE_THE_EIGHT = "outside_the_eight_parties"
NO_TEXT = "no_text"
HARD_WRAPPED = "hard_wrapped_source"
ONLY_RECORD_TEXT = "only_record_text"
TEST_RECORD = "test_record"

#: A record whose speaker field names another party in parentheses than its
#: party field, so that the record contradicts itself on whose speech it is.
ANOTHER_PARTY_IN_SPEAKER = "speaker_names_another_party"

#: A speech kept whose text has a break inside a sentence where the source lost
#: the spaces around an emphasised run; see ``parse.lost_emphasis_boundaries``.
LOST_EMPHASIS_BOUNDARY = "lost_emphasis_boundary"

#: A speech kept whose speaker field names none of the eight parties in
#: parentheses, so that only the party field gives its party.
NO_PARTY_IN_SPEAKER = "speaker_without_party_label"

# Corpus v2.

#: A record left out of corpus v2 as a stale copy of a later record in the same
#: protocol (F38).
STALE_DUPLICATE = "stale_duplicate"
#: A speech of corpus v2 kept as published from a snabbprotokoll, because its
#: final protocol could not give it (F06).
KEPT_FROM_SNABBPROTOKOLL = "kept_from_snabbprotokoll"
#: A speech of corpus v2 kept from its record with a break inside a word or a
#: sentence that the clean text could not resolve (F21).
LINE_BREAK_KEPT = "line_break_kept"
#: A speech of corpus v2 whose party comes from ``PARTY_CORRECTIONS`` (F36).
PARTY_FROM_PERSON = "party_from_person"
#: A speech of corpus v2 whose party contradicts the party of the same member's
#: speeches before and after it, which ``PARTY_CORRECTIONS`` does not correct (F36).
PARTY_CONTRADICTS_PERSON = "party_contradicts_person"
#: Speeches of corpus v2 that share their text, speaker and debate in one
#: protocol and were published at the same time, so that none is known to be a
#: stale copy (F38).
IDENTICAL_TEXT_IN_PROTOCOL = "identical_text_in_protocol"
#: A speech whose record was published from a snabbprotokoll and whose final
#: protocol gives the speech's number and speaker but none of the speaker's own
#: paragraphs, so that it is kept as published (F06).
FINAL_HOLDS_NO_SPEECH = "final_holds_no_speech"

#: The speeches whose party corpus v2 corrects, each with the party its record
#: gives and the party it gets (F36). Both records give the same party in the
#: party field and in the speaker field, and the member's id gives another in
#: every other speech of the member, so the record contradicts itself on its
#: member. The build lists every speech whose party differs from that of the
#: same member's speeches before and after it, and stops if one of these is not
#: among them.
PARTY_CORRECTIONS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        # "JEPPE JOHNSSON (s) replik", 2005-10-26. The id 0879055385113 is M in
        # the member's 162 other speeches, from 2003-10-15 to 2009-04-29, and
        # the reply addresses "Christer Adelsbo!" about "24 socialdemokrater".
        "GT0921-34": ("S", "M"),
        # "STAFFAN DANIELSSON (m)", 2005-11-17. The id 0352254228107 is C in the
        # member's 734 other speeches, from 2003-10-17 to 2018-06-04.
        "GT0932-91": ("M", "C"),
    }
)


class SpeakerCorrection(NamedTuple):
    """The speaker that a speech's final protocol gives, in place of its record's (N02).

    Attributes:
        published: The speaker field of the record.
        speaker: The speaker the final protocol's heading names.
        party: That speaker's party.
        person_id: That speaker's id, as the member's other records give it.
    """

    published: str
    speaker: str
    party: str
    person_id: str


#: The speeches whose final protocol names another speaker than their record
#: above the same text, so that the record, published from a snabbprotokoll,
#: names the wrong member (N02). Corpus v2 takes the speaker from the final
#: protocol, and stops unless the final protocol gives the speech under that
#: speaker.
SPEAKER_CORRECTIONS: Mapping[str, SpeakerCorrection] = MappingProxyType(
    {
        # 2010/11:19, the answer to interpellation 2010/11:42, "om Sveriges
        # stöd till kolkraftverk i Sydafrika". The record names Maria Larsson,
        # id 0331967573912; the final protocol names Gunilla Carlsson above
        # the same text, word for word. The id is the one her 504 speeches in
        # corpus v1 carry, all of them under M.
        "GY0919-25": SpeakerCorrection(
            published="Statsrådet MARIA LARSSON (KD)",
            speaker="Statsrådet GUNILLA CARLSSON (M)",
            party="M",
            person_id="0977860675311",
        ),
    }
)

#: A speech of corpus v2 whose speaker comes from ``SPEAKER_CORRECTIONS`` (N02).
SPEAKER_FROM_FINAL_PROTOCOL = "speaker_from_final_protocol"

#: Protocols that are tests of the publishing system. H909999 is protocol
#: 2021/22:999, dated 2022-03-29, while the session's other protocols are
#: numbered up to 142. Each of its 6 records carries the name and id of a
#: member who speaks elsewhere in the session. Records 2 to 5 hold keyboard
#: mash only, 13 to 24 words each, such as "Sdf lksjdklf". Record 1 holds a
#: variant of the speech H90989-42, which a member of another party held the
#: same day: 1 020 of the record's 1 232 words occur in that speech in the same
#: order, and its last three paragraphs are one word of keyboard mash each,
#: such as "Askjdhajksdhjka". Record 6 holds the 12 paragraphs of H90988-1 and
#: then the 7 of H90988-2, field-code residue apart, word for word, under the
#: name of a member who held neither of them.
TEST_PROTOCOLS = frozenset({"H909999"})

#: A heading field that opens like a speech is a speaker's sentence: the 23
#: records GU09126-230 to -252 carry the avsnittsrubrik "Fru talman! Jag vill
#: börja med att yrka bifall till reservationerna 1, 2, 4 och 5."
_ADDRESSES = ("Herr talman", "Fru talman")

_REPLY = {"Y": True, "N": False}
_NO_ACTIVITY = frozenset({"", "-"})
_TOP_HEADINGS = 20


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SessionTally(_Frozen):
    """What the build made of one session's dataset.

    Attributes:
        session: The parliamentary session, for example ``2014/15``.
        source_records: How many speech records the dataset holds.
        speeches: How many of them became speeches in the corpus.
        excluded: How many were left out, by reason.
        layouts: How many records use each text layout, among those with text
            from one of the eight parties.
        first_date: The date of the earliest speech kept.
        last_date: The date of the latest speech kept.
        paragraphs: How many of the speaker's paragraphs the speeches kept hold.
        words: How many words those paragraphs hold.
    """

    session: str
    source_records: int
    speeches: int
    excluded: dict[str, int]
    layouts: dict[str, int]
    first_date: date | None
    last_date: date | None
    paragraphs: int
    words: int


class BuildReport(_Frozen):
    """What the build made of the whole source.

    The speaker field of a record names the member's party in parentheses, and
    the build holds it against the record's party field, both read through
    :func:`search.parties.canonical_party`. A record whose speaker field names
    another party is left out and counted in ``excluded`` under
    ``speaker_names_another_party``. A speech whose speaker field names none of
    the eight parties is kept and listed in ``flagged`` under
    ``speaker_without_party_label``. Every other speech kept has a speaker
    field that names its party and no other.

    Attributes:
        inputs_sha256: A hash over the name and SHA-256 of every dataset file.
        source_records: How many speech records the datasets hold.
        speeches: How many of them became speeches in the corpus.
        excluded: How many were left out, by reason.
        excluded_party_labels: The party labels of the records outside the
            eight parties, as published, with their counts.
        hyphenated_line_ends_in_wrapped: How many lines end in a hyphen in the
            records left out for being hard-wrapped.
        set_aside: How many paragraphs are not the speaker's, by the rule that
            set them aside.
        flagged: The speeches kept with a known defect of the source that the
            build keeps as published, by kind, with their keys.
        speeches_with_notes: How many speeches kept carry at least one note.
        headings: How many distinct headings of the record were collected.
        dropped_headings: The paragraphs most often dropped for being a
            heading, with their counts.
        paragraphs: How many of the speaker's paragraphs the corpus holds.
        words: How many words those paragraphs hold.
        words_per_speech: The mean, median, ninth decile and maximum.
        speeches_by_party: The speeches kept, by party.
        sessions: The same account for each session.
    """

    inputs_sha256: str
    source_records: int
    speeches: int
    excluded: dict[str, int]
    excluded_party_labels: dict[str, int]
    hyphenated_line_ends_in_wrapped: int
    set_aside: dict[str, int]
    flagged: dict[str, tuple[str, ...]]
    speeches_with_notes: int
    headings: int
    dropped_headings: dict[str, int]
    paragraphs: int
    words: int
    words_per_speech: dict[str, float]
    speeches_by_party: dict[str, int]
    sessions: tuple[SessionTally, ...]


class Outcome(NamedTuple):
    """What became of one source record.

    Attributes:
        speech: The speech, if the record became one.
        excluded_as: The reason the record was left out, if it was.
        layout: The text layout, when the record had text to read.
        set_aside: The paragraphs that are not the speaker's.
        flags: The known defects of the source the speech keeps as published.
        changes: In corpus v2, what the speech owes to each correction of the
            review, by finding: ``F06`` with the outcome of looking the speech
            up in its final protocol, ``F21`` with the decisions taken at
            breaks inside a word or a sentence, ``F22`` with the notes cut out
            or the paragraphs set aside, ``F36`` with the party corrected.
        likeness: In corpus v2, how alike the record's words and the final
            protocol's were, when the record was looked up in it.
        breaks: In corpus v2, the decisions taken at the breaks inside a word
            or a sentence of a text read from its record, by decision.
    """

    speech: Anforande | None
    excluded_as: str | None
    layout: str | None
    set_aside: tuple[SetAside, ...]
    flags: tuple[str, ...] = ()
    changes: Mapping[str, str] = MappingProxyType({})
    likeness: float | None = None
    breaks: Mapping[str, int] = MappingProxyType({})


class V2Inputs(NamedTuple):
    """What corpus v2 reads beyond the datasets.

    Attributes:
        evidence: What the clean text says about the breaks of the ``lines``
            layout, see :class:`search.corpus.parse.WordEvidence`.
        protocols: The final protocols fetched, by id.
    """

    evidence: WordEvidence
    protocols: Mapping[str, FinalProtocol]


class SessionChanges(_Frozen):
    """What corpus v2 corrected in one session, by finding.

    Attributes:
        session: The session.
        speeches: The speeches kept.
        preliminary: Of them, those whose record names its protocol a
            snabbprotokoll (F06).
        rebuilt: Of those, the speeches read from the final protocol.
        kept_preliminary: The rest, by why the final protocol could not give
            them: ``protocol_missing``, ``protocol_not_final``,
            ``speech_missing``, ``other_speaker``, ``other_text`` or
            ``final_holds_no_speech``.
        breaks: The breaks inside a word or a sentence in the ``lines``
            layout, in the speeches read from their record, by decision:
            ``join``, ``space`` or ``keep`` (F21).
        speeches_with_breaks_joined: The speeches with at least one break
            joined, as it stands or with a space.
        notes_cut: The speeches with a note of the record's cut out of a
            paragraph, or a paragraph set aside for one (F22).
        party_corrected: The speeches whose party was corrected (F36).
        stale_duplicates: The records left out as stale copies (F38).
        concurrences_set_aside: The speeches whose last paragraph is the
            short form of the note of concurrence, now set aside (N01).
        speaker_corrected: The speeches whose speaker was corrected (N02).
    """

    session: str
    speeches: int
    preliminary: int
    rebuilt: int
    kept_preliminary: dict[str, int]
    breaks: dict[str, int]
    speeches_with_breaks_joined: int
    notes_cut: int
    party_corrected: int
    stale_duplicates: int
    concurrences_set_aside: int
    speaker_corrected: int


class PartyCorrection(_Frozen):
    """One speech whose party corpus v2 corrects (F36).

    Attributes:
        anf_id: The speech.
        published: The party its record gives.
        corrected: The party it gets: the party of every other speech of the member.
        person_id: The member's id.
        other_speeches: The member's other speeches in the corpus.
    """

    anf_id: str
    published: str
    corrected: str
    person_id: str
    other_speeches: int


class StaleDuplicate(_Frozen):
    """Records of one protocol that share their text, speaker and debate (F38).

    Attributes:
        kept: The record kept, the one published last.
        left_out: The older records, left out as stale copies of it.
        system_dates: When the Riksdag last changed each record, by key.
    """

    kept: tuple[str, ...]
    left_out: tuple[str, ...]
    system_dates: dict[str, str]


class CorpusChanges(_Frozen):
    """What corpus v2 changed against the rules of corpus v1, by finding of the review.

    Attributes:
        version: The corpus version, ``v2``.
        protocols: How many final protocols were read (F06).
        protocol_manifest_sha256: The SHA-256 of the manifest of those protocols.
        min_likeness: The least share of words in order that a speech's record
            and its final protocol must share for the speech to be read from
            the final protocol, see :data:`search.corpus.final.MIN_LIKENESS`.
        likeness: How alike the two versions were, over the speeches read
            from the final protocol: the lowest share, the 1st percentile and
            the median.
        notes_cut: The speeches with a note of the record's cut out (F22).
        party_corrections: The speeches whose party was corrected (F36).
        party_contradictions: Speeches whose party contradicts the same
            member's speeches before and after them, left as published (F36).
        stale_duplicates: The records left out as stale copies (F38).
        identical_text_in_protocol: Records that share text, speaker and
            debate in one protocol but were published together, all kept.
        concurrence_notes: The speeches whose short note of concurrence is
            set aside (N01).
        speaker_corrections: The speeches whose speaker was taken from the
            final protocol (N02).
        sessions: The same account for each session.
    """

    version: str
    protocols: int
    protocol_manifest_sha256: str
    min_likeness: float
    likeness: dict[str, float]
    notes_cut: tuple[str, ...]
    party_corrections: tuple[PartyCorrection, ...]
    party_contradictions: tuple[str, ...]
    stale_duplicates: tuple[StaleDuplicate, ...]
    identical_text_in_protocol: tuple[tuple[str, ...], ...]
    concurrence_notes: tuple[str, ...]
    speaker_corrections: tuple[str, ...]
    sessions: tuple[SessionChanges, ...]


def iter_records(dataset: Path) -> Iterator[RawRecord]:
    """Yield the speech records in one dataset file, in the order of the archive.

    Args:
        dataset: The zip of one session's dataset.

    Yields:
        Each record's ``anforande`` object as published.
    """
    with zipfile.ZipFile(dataset) as archive:
        for name in archive.namelist():
            yield json.loads(archive.read(name).decode("utf-8-sig"))["anforande"]


def heading_field(record: RawRecord, field: str) -> str | None:
    """Read a heading field of a record.

    Args:
        record: The record as published.
        field: The name of the field, ``avsnittsrubrik`` or ``underrubrik``.

    Returns:
        The normalised heading, or ``None`` if the field is empty or opens like
        a speech.
    """
    heading = normalise(record.get(field) or "")
    return None if not heading or heading.startswith(_ADDRESSES) else heading


def record_key(record: RawRecord) -> str:
    """Return the key of a record: its protocol's id and its number in the protocol.

    Args:
        record: The record as published.

    Returns:
        The key, for example ``H209100-7``.
    """
    return f"{record['dok_id']}-{record['anforande_nummer']}"


@contextmanager
def _naming(record: RawRecord) -> Iterator[None]:
    """Name the record in a ``ValueError`` raised while its text is read.

    The speech model's own messages carry the key already; those errors pass
    as they are, so the key stands once in the message.

    Args:
        record: The record whose text is read inside the block.

    Raises:
        ValueError: The error raised inside the block. Its message is given
            ``<key>: `` in front when it does not carry the key.
    """
    try:
        yield
    except ValueError as error:
        key = record_key(record)
        if key in str(error):
            raise
        raise ValueError(f"{key}: {error}") from error


def headings_in(records: Iterable[RawRecord]) -> set[str]:
    """Gather the record's headings: debate titles, and the margin headings of its pages.

    A paragraph that is identical to one of them is page furniture. A margin
    heading is read from the residue of a field code, which names it after
    ``MERGEFORMAT``: ``STYLEREF Kantrubrik \\* MERGEFORMAT Svar på
    interpellationer``. In the source, every record that holds such residue has
    the ``html`` layout, the one layout headings are matched in.

    Args:
        records: The source records to read.

    Returns:
        The distinct headings.

    Raises:
        ValueError: If the text of a record that holds field-code residue
            cannot be read into paragraphs. The message opens with the
            record's key.
    """
    headings: set[str] = set()
    for record in records:
        for field in ("avsnittsrubrik", "underrubrik"):
            if heading := heading_field(record, field):
                headings.add(heading)
        text = record.get("anforandetext") or ""
        if FIELD_CODE_PREFIX in text:
            with _naming(record):
                paragraphs = read_paragraphs(text) or ()
            for paragraph in paragraphs:
                if heading := margin_heading(paragraph):
                    headings.add(heading)
    return headings


def heading_pairs_in(records: Iterable[RawRecord]) -> set[tuple[str, str]]:
    """Gather the debate titles that come with a subtitle, each with its subtitle.

    The margin heading of a page can print a title and its subtitle as one
    line, which no single heading equals: ``"Gransknings-betänkandeRegeringens
    ansvarför förvaltningen (kapitel 4)"``. It can name another debate than the
    speech's own, in 3 speeches.

    Args:
        records: The source records to read.

    Returns:
        The distinct pairs of a title and its subtitle.
    """
    pairs: set[tuple[str, str]] = set()
    for record in records:
        title = heading_field(record, "avsnittsrubrik")
        subtitle = heading_field(record, "underrubrik")
        if title and subtitle:
            pairs.add((title, subtitle))
    return pairs


def parties_in_speaker(speaker: str) -> frozenset[str]:
    """Read the parties a speaker field names in parentheses.

    The field gives the member's party after the name, in either case and
    under the label of its time, with or without a title before the name and a
    reply marker after the label: ``"Andre vice talman KERSTIN HEINEMANN
    (fp)"``, ``"FREDRIK REINFELDT (m) replik"``, ``"ANNA KINBERG BATRA (M)
    (replik)"``.

    Args:
        speaker: The speaker field of a record.

    Returns:
        The canonical codes of the eight parties that stand in parentheses in
        the field. Empty if no pair of parentheses holds one of them.
    """
    named: set[str] = set()
    for opened in speaker.split("(")[1:]:
        label, closed, _ = opened.partition(")")
        party = canonical_party(label) if closed else None
        if party is not None:
            named.add(party)
    return frozenset(named)


def read_record(
    record: RawRecord,
    headings: Headings,
    *,
    first_session: str,
    v2: V2Inputs | None = None,
) -> Outcome:
    """Turn one source record into a speech, or name the reason it is left out.

    Args:
        record: The record as published.
        headings: The record's headings, see :func:`headings_in`,
            :func:`heading_pairs_in` and
            :func:`search.corpus.parse.index_headings`.
        first_session: The earliest session the corpus keeps, for example
            ``2003/04``. A record of an earlier session is left out as
            hard-wrapped.
        v2: What corpus v2 reads beyond the datasets, to read the record by
            the rules of corpus v2; ``None`` for corpus v1.

    Returns:
        The speech, or the reason it was excluded, with what was set aside.

    Raises:
        ValueError: If the record breaks a rule the corpus depends on, see
            :func:`_read_speech`. The message carries the record's key.
    """
    party = canonical_party(record.get("parti") or "")
    if party is None:
        return Outcome(None, OUTSIDE_THE_EIGHT, None, ())
    text = record.get("anforandetext") or ""
    if not text.strip():
        return Outcome(None, NO_TEXT, None, ())
    layout = detect_layout(text)
    if record["dok_id"] in TEST_PROTOCOLS:
        return Outcome(None, TEST_RECORD, layout, ())
    with _naming(record):
        return _read_speech(record, party, text, layout, headings, first_session, v2)


class _Reading(NamedTuple):
    """How corpus v2 read a speech's text.

    Attributes:
        split: The speaker's paragraphs and the record's own.
        version: The version of the protocol the paragraphs come from.
        source: Where they were read: the record or the final protocol.
        lost: The lost boundaries kept, in a text read from its record.
        decisions: The decisions taken at breaks inside a word or a sentence.
        changes: What the reading owes to the corrections, by finding.
        likeness: How alike the record and the final protocol were, when the
            record was looked up in it.
    """

    split: SpeechText
    version: str
    source: str
    lost: int
    decisions: Counter[str]
    changes: dict[str, str]
    likeness: float | None


def _read_v2(
    record: RawRecord,
    text: str,
    layout: SourceLayout,
    headings: Headings,
    titles: tuple[str, str],
    speaker: str,
    inputs: V2Inputs,
) -> _Reading:
    """Read a speech's text by the rules of corpus v2 (F06, F21, F22)."""
    if layout == "lines":
        lines = read_lines(text, inputs.evidence.decide)
        paragraphs, lost, decisions = lines.paragraphs, lines.lost, lines.decisions
    else:
        paragraphs, lost, decisions = html_paragraphs(text), 0, Counter()
    split = split_speech_from_record(paragraphs, layout, headings, titles, v2=True)
    changes: dict[str, str] = {}
    version, source, alike = "final", "record", None
    if is_preliminary(record):
        version = "preliminary"
        number = int(record["anforande_nummer"])
        found = final_speech(inputs.protocols.get(record["dok_id"]), number, speaker, paragraphs)
        outcome, alike = found.outcome, found.likeness
        if found.outcome == "rebuilt":
            rebuilt = split_speech_from_record(found.paragraphs, "html", v2=True)
            if rebuilt.paragraphs:
                split, version, source = rebuilt, "final", "protocol"
                lost, decisions = 0, Counter()
            else:
                outcome = FINAL_HOLDS_NO_SPEECH
        changes["F06"] = outcome if alike is None else f"{outcome} {alike:.4f}"
    joined = decisions.get("join", 0) + decisions.get("space", 0)
    if joined:
        changes["F21"] = f"join {decisions.get('join', 0)}, space {decisions.get('space', 0)}"
    cut = [item for item in split.set_aside if item.rule in INLINE_NOTE_RULES]
    if cut:
        changes["F22"] = ", ".join(f"{item.rule}: {item.text[:60]}" for item in cut)
    short = [
        item
        for item in split.set_aside
        if item.rule == "concurrence" and item.text.startswith(SHORT_CONCURRENCE_PREFIX)
    ]
    if short:
        changes["N01"] = f"concurrence: {short[0].text[:60]}"
    return _Reading(split, version, source, lost, decisions, changes, alike)


def _read_speech(
    record: RawRecord,
    party: str,
    text: str,
    layout: SourceLayout,
    headings: Headings,
    first_session: str,
    v2: V2Inputs | None = None,
) -> Outcome:
    """Read a record of one of the eight parties that has text and is no test.

    Args:
        record: The record as published.
        party: The canonical code of the record's party field.
        text: The record's text as published.
        layout: The layout of the text.
        headings: The record's headings.
        first_session: The earliest session the corpus keeps.
        v2: What corpus v2 reads beyond the datasets, or ``None`` for corpus v1.

    Returns:
        The speech, or the reason it was excluded, with what was set aside.

    Raises:
        ValueError: If the record is of a session before *first_session* and
            its text has another layout than ``wrapped``, if it is of a later
            session and its layout is ``wrapped``, if its text cannot be read
            or split, if its reply flag is unknown, if the speech model
            refuses one of its fields, or, in corpus v2, if the record gives
            another party than ``PARTY_CORRECTIONS`` expects of it.
    """
    session = record["dok_rm"]
    if session_start_year(session) < session_start_year(first_session):
        if layout != "wrapped":
            raise ValueError(
                f"the text has the {layout} layout in {session}, a session before "
                f"{first_session}. The corpus leaves those sessions out because their text "
                "is hard-wrapped, which does not hold for this record."
            )
        return Outcome(None, HARD_WRAPPED, layout, ())
    if layout == "wrapped":
        raise ValueError(
            f"the text is hard-wrapped in {session}, a session the corpus keeps. "
            "Its paragraphs cannot be told apart."
        )
    speaker = normalise(record["talare"])
    named = parties_in_speaker(speaker)
    if named - {party}:
        return Outcome(None, ANOTHER_PARTY_IN_SPEAKER, layout, ())
    title = heading_field(record, "avsnittsrubrik")
    titles = (title or "", heading_field(record, "underrubrik") or "")
    person_id = record.get("intressent_id") or None
    speaker_correction = None
    if v2 is not None:
        key = f"{record['dok_id']}-{int(record['anforande_nummer'])}"
        speaker_correction = SPEAKER_CORRECTIONS.get(key)
    if speaker_correction is not None:
        if speaker != speaker_correction.published:
            raise ValueError(
                f"the record names {speaker!r}, where the correction of its speaker expects "
                f"{speaker_correction.published!r}."
            )
        speaker, party = speaker_correction.speaker, speaker_correction.party
        person_id, named = speaker_correction.person_id, parties_in_speaker(speaker)
    if v2 is None:
        reading = None
        split = split_speech_from_record(read_paragraphs(text) or (), layout, headings, titles)
    else:
        reading = _read_v2(record, text, layout, headings, titles, speaker, v2)
        split = reading.split
        if speaker_correction is not None and reading.source != "protocol":
            raise ValueError(
                "the final protocol does not give the speech under the speaker its correction "
                f"names, {speaker_correction.speaker!r}."
            )
    if not split.paragraphs:
        return Outcome(None, ONLY_RECORD_TEXT, layout, split.set_aside)

    dok_id = record["dok_id"]
    number = int(record["anforande_nummer"])
    if record["replik"] not in _REPLY:
        raise ValueError(f"unknown reply flag {record['replik']!r}.")
    activity = normalise(record.get("kammaraktivitet") or "")
    anf_id = f"{dok_id}-{number}"
    recorded: dict[str, str] = {}
    changes: dict[str, str] = {}
    if reading is not None:
        recorded = {"protocol_version": reading.version, "text_source": reading.source}
        changes = dict(reading.changes)
        if speaker_correction is not None:
            changes["N02"] = f"{speaker_correction.published} to {speaker_correction.speaker}"
        correction = PARTY_CORRECTIONS.get(anf_id)
        if correction is not None:
            published, corrected = correction
            if party != published:
                raise ValueError(
                    f"the record gives the party {party}, where the correction of its party "
                    f"expects {published}."
                )
            party = corrected
            changes["F36"] = f"{published} to {corrected}"
    speech = Anforande(
        anf_id=anf_id,
        dok_id=dok_id,
        rm=record["dok_rm"],
        dok_nummer=int(record["dok_nummer"]),
        anf_nummer=number,
        date=date.fromisoformat(record["dok_datum"][:10]),
        speaker_raw=speaker,
        person_id=person_id,
        party=party,
        is_reply=_REPLY[record["replik"]],
        title=title,
        activity=None if activity in _NO_ACTIVITY else activity,
        rel_dok_id=record.get("rel_dok_id") or None,
        layout=layout,
        paragraphs=split.paragraphs,
        notes=split.notes,
        text_sha256=text_sha256(split.paragraphs),
        url=deep_link(dok_id, number),
        **recorded,
    )
    if reading is None:
        lost_boundary = bool(lost_emphasis_boundaries(text))
        found = ((LOST_EMPHASIS_BOUNDARY, lost_boundary), (NO_PARTY_IN_SPEAKER, not named))
        flags = tuple(flag for flag, holds in found if holds)
        return Outcome(speech, None, layout, split.set_aside, flags)
    found = (
        (KEPT_FROM_SNABBPROTOKOLL, reading.version == "preliminary"),
        (LINE_BREAK_KEPT, reading.decisions.get("keep", 0) > 0),
        (LOST_EMPHASIS_BOUNDARY, reading.lost > 0),
        (NO_PARTY_IN_SPEAKER, not named),
        (PARTY_FROM_PERSON, "F36" in changes),
        (SPEAKER_FROM_FINAL_PROTOCOL, "N02" in changes),
    )
    flags = tuple(flag for flag, holds in found if holds)
    return Outcome(
        speech,
        None,
        layout,
        split.set_aside,
        flags,
        MappingProxyType(changes),
        reading.likeness,
        MappingProxyType(dict(reading.decisions)),
    )


def _hyphenated_line_ends(text: str) -> int:
    """Count the lines of a hard-wrapped text that end in a hyphen."""
    return sum(line.rstrip().endswith("-") for line in text.split("\n"))


def _spread(values: list[int]) -> dict[str, float]:
    """Summarise a list of counts: mean, median, ninth decile and maximum."""
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(ordered), 1),
        "median": statistics.median(ordered),
        "p90": ordered[int(0.9 * (len(ordered) - 1))],
        "max": ordered[-1],
    }


class _Read(NamedTuple):
    """One record as read, with what accounting for it needs from the record."""

    outcome: Outcome
    party_label: str
    hyphenated_line_ends: int
    system_date: str


#: A speech of corpus v2 for the check of its party against its member's other
#: speeches: the member's id, the date, the protocol's and the speech's
#: numbers, the party its record gives and its key.
_Member = tuple[str, date, int, int, str, str]


def _duplicates(
    read: Sequence[_Read],
) -> tuple[dict[str, str], list[StaleDuplicate], list[tuple[str, ...]]]:
    """Find the records of a session that share text, speaker and debate in one protocol (F38).

    The record that the Riksdag changed last is kept, with any published at the
    same moment, and the older ones are stale copies. Records all published at
    the same moment are kept, since none of them is known to be a copy.

    Returns:
        The stale records, each with the key of the record it copies; each
        group with stale records; and each group without.
    """
    groups: dict[tuple[str, str, str, str], list[tuple[int, str, str]]] = defaultdict(list)
    for item in read:
        speech = item.outcome.speech
        if speech is None:
            continue
        key = (speech.dok_id, speech.text_sha256, speech.person_id or speech.speaker_raw)
        groups[(*key, speech.title or "")].append(
            (speech.anf_nummer, speech.anf_id, item.system_date)
        )
    stale: dict[str, str] = {}
    found: list[StaleDuplicate] = []
    identical: list[tuple[str, ...]] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort()
        latest = max(system_date for _, _, system_date in members)
        kept = tuple(anf_id for _, anf_id, system_date in members if system_date == latest)
        left_out = tuple(anf_id for _, anf_id, system_date in members if system_date != latest)
        if not left_out:
            identical.append(kept)
            continue
        found.append(
            StaleDuplicate(
                kept=kept,
                left_out=left_out,
                system_dates={anf_id: system_date for _, anf_id, system_date in members},
            )
        )
        stale.update(dict.fromkeys(left_out, kept[0]))
    return stale, found, identical


def isolated_contradictions(members: Iterable[_Member]) -> set[str]:
    """Find the speeches whose party differs from that of the same member's speeches around them.

    A member's speeches are put in order by date, protocol and number. A
    speech contradicts its member when the speeches before and after it agree
    on a party and it gives another. A member who changes party, such as from
    V to MP, gives a run of speeches under the new party, which this does not
    catch. The placeholder id ``0000000000000`` names no member.

    Args:
        members: The speeches, as ``(person_id, date, protocol number, speech
            number, party, key)``.

    Returns:
        The keys of the speeches that contradict their member.
    """
    by_person: dict[str, list[tuple[date, int, int, str, str]]] = defaultdict(list)
    for person_id, day, protocol, number, party, anf_id in members:
        if person_id and set(person_id) != {"0"}:
            by_person[person_id].append((day, protocol, number, party, anf_id))
    found: set[str] = set()
    for rows in by_person.values():
        rows.sort()
        for before, current, after in zip(rows, rows[1:], rows[2:], strict=False):
            if current[3] != before[3] and before[3] == after[3]:
                found.add(current[4])
    return found


class _Tally:
    """The running account of a build, turned into a report at the end."""

    def __init__(self) -> None:
        self.excluded: Counter[str] = Counter()
        self.party_labels: Counter[str] = Counter()
        self.set_aside: Counter[str] = Counter()
        self.flagged: dict[str, list[str]] = {}
        self.dropped_headings: Counter[str] = Counter()
        self.by_party: Counter[str] = Counter()
        self.words_per_speech: list[int] = []
        self.speeches_with_notes = 0
        self.hyphenated_line_ends = 0
        self.sessions: list[SessionTally] = []
        self.seen: set[str] = set()
        # Corpus v2 only.
        self.changes: list[SessionChanges] = []
        self.change_log: list[tuple[str, str, str, str]] = []
        self.members: list[_Member] = []
        self.likeness: list[float] = []
        self.notes_cut: list[str] = []
        self.concurrence_notes: list[str] = []
        self.speaker_corrections: list[str] = []
        self.party_corrections: list[str] = []
        self.stale: list[StaleDuplicate] = []
        self.identical: list[tuple[str, ...]] = []
        self.contradictions: tuple[str, ...] = ()

    def read_session(
        self,
        session: str,
        records: Iterable[RawRecord],
        headings: Headings,
        first_session: str,
        v2: V2Inputs | None = None,
    ) -> list[Anforande]:
        """Read one session's records into speeches, sorted, and account for the rest.

        The records are read first and accounted for after, in the order they
        came, so that corpus v2 can leave out a stale copy that comes before
        the record it copies (F38). Corpus v1 leaves nothing out at that point,
        so its account is the one a single pass gives.

        Args:
            session: The session of the dataset.
            records: The dataset's records.
            headings: The record's headings.
            first_session: The earliest session the corpus keeps.
            v2: What corpus v2 reads beyond the datasets, or ``None`` for corpus v1.

        Returns:
            The speeches kept, by date, protocol and number.

        Raises:
            ValueError: If the dataset holds no record, if a record names
                another session than the dataset's, if a key occurs twice, or
                if a record breaks a rule the corpus depends on, see
                :func:`read_record`.
        """
        read: list[_Read] = []
        for record in records:
            if record.get("dok_rm") != session:
                raise ValueError(
                    f"{record_key(record)}: the record names session {record.get('dok_rm')} "
                    f"in the dataset of session {session}."
                )
            outcome = read_record(record, headings, first_session=first_session, v2=v2)
            label = ""
            if outcome.excluded_as == OUTSIDE_THE_EIGHT:
                label = normalise(record.get("parti") or "") or "(none)"
            hyphens = 0
            if outcome.excluded_as == HARD_WRAPPED:
                hyphens = _hyphenated_line_ends(record["anforandetext"])
            read.append(_Read(outcome, label, hyphens, str(record.get("systemdatum") or "")))
        if not read:
            raise ValueError(f"The dataset of session {session} holds no record.")
        stale: dict[str, str] = {}
        if v2 is not None:
            stale, found, identical = _duplicates(read)
            self.stale.extend(found)
            self.identical.extend(identical)

        speeches: list[Anforande] = []
        excluded: Counter[str] = Counter()
        layouts: Counter[str] = Counter()
        paragraphs = words = 0
        for item in read:
            outcome = item.outcome
            if outcome.layout:
                layouts[outcome.layout] += 1
            for aside in outcome.set_aside:
                self.set_aside[aside.rule] += 1
                if aside.rule == "heading":
                    self.dropped_headings[aside.text] += 1
            if outcome.speech is not None and outcome.speech.anf_id in stale:
                excluded[STALE_DUPLICATE] += 1
                anf_id = outcome.speech.anf_id
                self.change_log.append(
                    (anf_id, session, "F38", f"left out, a stale copy of {stale[anf_id]}")
                )
                continue
            if outcome.speech is None:
                excluded[outcome.excluded_as or ""] += 1
                if outcome.excluded_as == OUTSIDE_THE_EIGHT:
                    self.party_labels[item.party_label] += 1
                if outcome.excluded_as == HARD_WRAPPED:
                    self.hyphenated_line_ends += item.hyphenated_line_ends
                continue
            speech = outcome.speech
            if speech.anf_id in self.seen:
                raise ValueError(f"{speech.anf_id} occurs twice. The key must be unique.")
            self.seen.add(speech.anf_id)
            for flag in outcome.flags:
                self.flagged.setdefault(flag, []).append(speech.anf_id)
            speeches.append(speech)
            speech_words = sum(len(paragraph.split()) for paragraph in speech.paragraphs)
            self.words_per_speech.append(speech_words)
            self.by_party[speech.party] += 1
            self.speeches_with_notes += bool(speech.notes)
            paragraphs += len(speech.paragraphs)
            words += speech_words
        speeches.sort(key=lambda speech: (speech.date, speech.dok_nummer, speech.anf_nummer))
        self.excluded.update(excluded)
        self.sessions.append(
            SessionTally(
                session=session,
                source_records=len(read),
                speeches=len(speeches),
                excluded=dict(sorted(excluded.items())),
                layouts=dict(sorted(layouts.items())),
                first_date=speeches[0].date if speeches else None,
                last_date=speeches[-1].date if speeches else None,
                paragraphs=paragraphs,
                words=words,
            )
        )
        if v2 is not None:
            self._account_v2(session, read, stale, speeches)
        return speeches

    def _account_v2(
        self,
        session: str,
        read: Sequence[_Read],
        stale: Mapping[str, str],
        speeches: Sequence[Anforande],
    ) -> None:
        """Account for what corpus v2 changed in one session's speeches kept."""
        outcomes = [
            item.outcome
            for item in read
            if item.outcome.speech is not None and item.outcome.speech.anf_id not in stale
        ]
        kept_preliminary: Counter[str] = Counter()
        breaks: Counter[str] = Counter()
        preliminary = rebuilt = joined = cut = corrected = concurrences = speakers = 0
        for outcome in outcomes:
            speech = outcome.speech
            assert speech is not None
            for finding, detail in sorted(outcome.changes.items()):
                self.change_log.append((speech.anf_id, session, finding, detail))
            published = speech.party
            if "N01" in outcome.changes:
                concurrences += 1
                self.concurrence_notes.append(speech.anf_id)
            if "N02" in outcome.changes:
                speakers += 1
                self.speaker_corrections.append(speech.anf_id)
            if "F06" in outcome.changes:
                preliminary += 1
                result = outcome.changes["F06"].split()[0]
                if result == "rebuilt":
                    rebuilt += 1
                    if outcome.likeness is not None:
                        self.likeness.append(outcome.likeness)
                else:
                    kept_preliminary[result] += 1
            breaks.update(outcome.breaks)
            joined += "F21" in outcome.changes
            if "F22" in outcome.changes:
                cut += 1
                self.notes_cut.append(speech.anf_id)
            if "F36" in outcome.changes:
                corrected += 1
                self.party_corrections.append(speech.anf_id)
                published = PARTY_CORRECTIONS[speech.anf_id][0]
            self.members.append(
                (
                    speech.person_id or "",
                    speech.date,
                    speech.dok_nummer,
                    speech.anf_nummer,
                    published,
                    speech.anf_id,
                )
            )
        self.changes.append(
            SessionChanges(
                session=session,
                speeches=len(speeches),
                preliminary=preliminary,
                rebuilt=rebuilt,
                kept_preliminary=dict(sorted(kept_preliminary.items())),
                breaks=dict(sorted(breaks.items())),
                speeches_with_breaks_joined=joined,
                notes_cut=cut,
                party_corrected=corrected,
                stale_duplicates=len(stale),
                concurrences_set_aside=concurrences,
                speaker_corrected=speakers,
            )
        )

    def finish_v2(self) -> None:
        """Check the corrections of party against the speeches read, and flag what is left (F36).

        Raises:
            ValueError: If a speech that ``PARTY_CORRECTIONS`` corrects is kept
                but does not contradict its member's other speeches.
        """
        found = isolated_contradictions(self.members)
        unfounded = sorted(set(self.party_corrections) - found)
        if unfounded:
            raise ValueError(
                "The correction of the party is no longer borne out by the member's other "
                f"speeches: {', '.join(unfounded)}."
            )
        self.contradictions = tuple(sorted(found - set(self.party_corrections)))
        for anf_id in self.contradictions:
            self.flagged.setdefault(PARTY_CONTRADICTS_PERSON, []).append(anf_id)
        for group in self.identical:
            for anf_id in group:
                self.flagged.setdefault(IDENTICAL_TEXT_IN_PROTOCOL, []).append(anf_id)

    def changes_report(self, protocols: int, protocol_manifest_sha256: str) -> CorpusChanges:
        """Freeze what corpus v2 changed into its report."""
        ordered = sorted(self.likeness)
        likeness = {}
        if ordered:
            likeness = {
                "minimum": round(ordered[0], 4),
                "p01": round(ordered[int(0.01 * (len(ordered) - 1))], 4),
                "median": round(statistics.median(ordered), 4),
            }
        members = Counter(person_id for person_id, *_ in self.members)
        person_of = {anf_id: person_id for person_id, *_, anf_id in self.members}
        return CorpusChanges(
            version="v2",
            protocols=protocols,
            protocol_manifest_sha256=protocol_manifest_sha256,
            min_likeness=MIN_LIKENESS,
            likeness=likeness,
            notes_cut=tuple(sorted(self.notes_cut)),
            party_corrections=tuple(
                PartyCorrection(
                    anf_id=anf_id,
                    published=PARTY_CORRECTIONS[anf_id][0],
                    corrected=PARTY_CORRECTIONS[anf_id][1],
                    person_id=person_of[anf_id],
                    other_speeches=members[person_of[anf_id]] - 1,
                )
                for anf_id in sorted(self.party_corrections)
            ),
            party_contradictions=self.contradictions,
            stale_duplicates=tuple(self.stale),
            identical_text_in_protocol=tuple(self.identical),
            concurrence_notes=tuple(sorted(self.concurrence_notes)),
            speaker_corrections=tuple(sorted(self.speaker_corrections)),
            sessions=tuple(self.changes),
        )

    def report(self, inputs_sha256: str, headings: int) -> BuildReport:
        """Freeze the account into the report."""
        return BuildReport(
            inputs_sha256=inputs_sha256,
            source_records=sum(session.source_records for session in self.sessions),
            speeches=len(self.seen),
            excluded=dict(sorted(self.excluded.items())),
            excluded_party_labels=dict(self.party_labels.most_common()),
            hyphenated_line_ends_in_wrapped=self.hyphenated_line_ends,
            set_aside=dict(sorted(self.set_aside.items())),
            flagged={flag: tuple(sorted(keys)) for flag, keys in sorted(self.flagged.items())},
            speeches_with_notes=self.speeches_with_notes,
            headings=headings,
            dropped_headings=dict(self.dropped_headings.most_common(_TOP_HEADINGS)),
            paragraphs=sum(session.paragraphs for session in self.sessions),
            words=sum(session.words for session in self.sessions),
            words_per_speech=_spread(self.words_per_speech),
            speeches_by_party=dict(sorted(self.by_party.items())),
            sessions=tuple(self.sessions),
        )


def inputs_digest(manifest: Manifest) -> str:
    """Hash the name and SHA-256 of every dataset file, to tie a build to its inputs.

    Args:
        manifest: The datasets the build reads.

    Returns:
        The SHA-256 over one ``file:sha256`` line per dataset, in hex.
    """
    lines = "\n".join(f"{entry.file}:{entry.sha256}" for entry in manifest.files)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def check_sessions(manifest: Manifest, sessions: Sequence[str]) -> None:
    """Check that the manifest holds the dataset of every session, and of no other.

    Args:
        manifest: The datasets that were fetched.
        sessions: The sessions the build reads.

    Raises:
        ValueError: If the manifest lacks one of the sessions, or holds a
            session that is not among them.
    """
    fetched = manifest.by_session()
    missing = [session for session in sessions if session not in fetched]
    if missing:
        raise ValueError(
            f"The manifest lacks: {', '.join(missing)}. "
            "Run step 01, 01_fetch_anforanden.py, to fetch the missing datasets."
        )
    unexpected = sorted(set(fetched) - set(sessions))
    if unexpected:
        raise ValueError(
            "The manifest holds a dataset outside the sessions the settings name: "
            f"{', '.join(unexpected)}."
        )


def _prepare(
    manifest: Manifest, raw_dir: Path, sessions: Sequence[str], first_session: str
) -> tuple[list[tuple[str, Path]], Headings]:
    """Check the datasets against the settings and the manifest, and gather the record's headings.

    Returns:
        Each session with its dataset, in the manifest's order, and the headings.
    """
    if first_session not in sessions:
        raise ValueError(
            f"The corpus's first session, {first_session}, is not one of the sessions "
            "the build reads."
        )
    check_sessions(manifest, sessions)
    verify_raw_files(manifest, raw_dir)
    datasets = [(entry.session, raw_dir / entry.file) for entry in manifest.files]
    headings: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    for _, dataset in datasets:
        headings |= headings_in(iter_records(dataset))
        pairs |= heading_pairs_in(iter_records(dataset))
    return datasets, index_headings(headings, pairs)


def build_corpus(
    manifest: Manifest,
    raw_dir: Path,
    destination: Path,
    *,
    sessions: Sequence[str],
    first_session: str,
) -> BuildReport:
    """Build corpus v1 from the datasets of the sessions the settings name.

    The datasets are read for the record's headings, and for its titles with
    their subtitles, before they are read for the speeches: telling a heading
    from a paragraph of speech needs them all.

    Args:
        manifest: The datasets that were fetched.
        raw_dir: The directory they were fetched to.
        destination: The Parquet file to write the speeches to.
        sessions: Every session the build reads, from the first one fetched to
            the last, see :func:`search.corpus.fetch.sessions_between`.
        first_session: The earliest session the corpus keeps. The records of
            the sessions before it are read, counted and left out.

    Returns:
        The account of what was kept and what was left out.

    Raises:
        FileNotFoundError: If a dataset file is missing.
        ValueError: If *first_session* is not one of *sessions*, the manifest
            does not hold exactly the sessions given, a file does not match
            the manifest, a session's dataset holds no record, a record names
            another session than its dataset's, a key occurs twice, or a
            record breaks a rule the corpus depends on. Nothing is written in
            that case.
    """
    datasets, known_headings = _prepare(manifest, raw_dir, sessions, first_session)
    tally = _Tally()
    write_speeches(
        destination,
        (
            tally.read_session(session, iter_records(dataset), known_headings, first_session)
            for session, dataset in datasets
        ),
    )
    return tally.report(inputs_digest(manifest), len(known_headings.exact))


def gather_evidence(datasets: Sequence[tuple[str, Path]], first_session: str) -> WordEvidence:
    """Count what the clean text says about the breaks that corpus v2 can join (F21).

    The breaks are those of the ``lines`` layout in the sessions the corpus
    keeps, see :func:`search.corpus.parse.line_breaks`. The clean text is the
    paragraphs of every record in the ``html`` layout that the build reads:
    of one of the eight parties, and no test.

    Args:
        datasets: Each session with its dataset.
        first_session: The earliest session the corpus keeps.

    Returns:
        The counts the decisions on the breaks need.

    Raises:
        ValueError: If a record of the ``html`` layout cannot be read into
            paragraphs, which would stop the build as well.
    """
    first_year = session_start_year(first_session)
    kept = [dataset for session, dataset in datasets if session_start_year(session) >= first_year]
    breaks: list[LineBreak] = []
    for dataset in kept:
        for record in iter_records(dataset):
            breaks.extend(line_breaks(record.get("anforandetext") or ""))
    words, pairs = WordEvidence.needed(breaks)

    def clean_paragraphs() -> Iterator[str]:
        for dataset in kept:
            for record in iter_records(dataset):
                text = record.get("anforandetext") or ""
                if canonical_party(record.get("parti") or "") is None:
                    continue
                if record["dok_id"] in TEST_PROTOCOLS or detect_layout(text) != "html":
                    continue
                with _naming(record):
                    paragraphs = html_paragraphs(text)
                yield from paragraphs

    return WordEvidence.count(clean_paragraphs(), words, pairs)


class V2Build(NamedTuple):
    """What a build of corpus v2 gives.

    Attributes:
        report: The account of what was kept and what was left out.
        changes: What corpus v2 changed, by finding of the review.
        change_log: One row per speech and finding: the speech's key, its
            session, the finding and what was done.
    """

    report: BuildReport
    changes: CorpusChanges
    change_log: list[tuple[str, str, str, str]]


def build_corpus_v2(
    manifest: Manifest,
    raw_dir: Path,
    destination: Path,
    *,
    sessions: Sequence[str],
    first_session: str,
    protocols: Mapping[str, FinalProtocol],
    protocol_manifest_sha256: str,
) -> V2Build:
    """Build corpus v2 from the same datasets, with the corrections of the review.

    Reads as :func:`build_corpus` does, and in between counts what the clean
    text says about the breaks of the ``lines`` layout, see
    :func:`gather_evidence`. The speeches carry the version of the protocol
    their paragraphs come from and where they were read, in the columns of
    ``SPEECH_SCHEMA_V2``.

    Args:
        manifest: The datasets that were fetched.
        raw_dir: The directory they were fetched to.
        destination: The Parquet file to write the speeches to.
        sessions: Every session the build reads.
        first_session: The earliest session the corpus keeps.
        protocols: The final protocols fetched, by id (F06).
        protocol_manifest_sha256: The SHA-256 of the manifest of those
            protocols, which ties the report to them.

    Returns:
        The account of the build, and what corpus v2 changed.

    Raises:
        FileNotFoundError: If a dataset file is missing.
        ValueError: For any reason :func:`build_corpus` raises, if a record
            gives another party than ``PARTY_CORRECTIONS`` expects of it, or if
            a correction of party is not borne out by the member's other
            speeches. Nothing is written in that case.
    """
    datasets, known_headings = _prepare(manifest, raw_dir, sessions, first_session)
    inputs = V2Inputs(gather_evidence(datasets, first_session), protocols)
    tally = _Tally()

    def batches() -> Iterator[list[Anforande]]:
        for session, dataset in datasets:
            yield tally.read_session(
                session, iter_records(dataset), known_headings, first_session, inputs
            )
        tally.finish_v2()

    write_speeches(destination, batches(), SPEECH_SCHEMA_V2)
    changes = tally.changes_report(len(protocols), protocol_manifest_sha256)
    return V2Build(
        tally.report(inputs_digest(manifest), len(known_headings.exact)),
        changes,
        tally.change_log,
    )
