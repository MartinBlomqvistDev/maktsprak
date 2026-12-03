"""What a vote document says the vote stood between.

The document list gives each vote's document with a summary that reads, line by
line, the title, the date with the subject (``Datum: 2025-09-17  Omröstning i
sakfrågan``), what was put against what (``Utskottets förslag mot reservation 4
(MP)``) and the party table. Older documents drop the brackets and glue the
table header ``Parti`` onto the line before it, and every summary is cut at a
fixed length, sometimes inside that line. A line that is cut is read from the
published page instead.
"""

from __future__ import annotations

from votes.raw import NO_PARTY

TABLE_HEADER = "Parti"
COUNTER_PREFIX = "Utskottets förslag mot "
PARTY_CODES = frozenset({"S", "M", "SD", "C", "V", "KD", "L", "MP", NO_PARTY})


def subject_of(summary: str) -> str | None:
    """The subject a vote document names: ``sakfrågan`` in ``Omröstning i sakfrågan``."""
    for line in (summary or "").splitlines():
        if line.strip().startswith("Datum:") and "Omröstning i " in line:
            return line.split("Omröstning i ", 1)[1].split()[0]
    return None


def question_of(summary: str) -> tuple[str | None, bool]:
    """The line saying what the vote stood between, and whether it is whole.

    Returns:
        The line, or ``None`` when the document has none, and whether the line
        is known to be whole: the table header follows it.
    """
    lines = [line.strip() for line in (summary or "").splitlines()]
    for index, line in enumerate(lines):
        if not (line.startswith("Datum:") and "Omröstning" in line):
            continue
        if index + 1 == len(lines):
            return None, False
        following = lines[index + 1]
        if following == TABLE_HEADER:
            return None, True
        if following.endswith(" " + TABLE_HEADER):
            return following[: -len(TABLE_HEADER) - 1].rstrip(), True
        whole = index + 2 < len(lines) and lines[index + 2] == TABLE_HEADER
        return following or None, whole
    return None, False


def counterproposal_of(question: str | None) -> str | None:
    """What the committee's proposal was put against, such as ``reservation 4 (MP)``."""
    if question and question.startswith(COUNTER_PREFIX):
        return question[len(COUNTER_PREFIX) :].strip()
    return None


def counter_parties_of(counterproposal: str | None) -> str | None:
    """The parties behind a counter-proposal, as ``S,V,C,MP``.

    Read from the last brackets (``reservation 1 (S, V, C, MP)``), or, where
    older documents drop the brackets, from the party codes that end the text
    (``reservation 1 S, C``).
    """
    if not counterproposal:
        return None
    if "(" in counterproposal:
        inside = counterproposal[counterproposal.rindex("(") + 1 :]
        if ")" not in inside:
            return None
        tokens = inside[: inside.index(")")].replace(",", " ").split()
    else:
        tokens = []
        for token in reversed(counterproposal.replace(",", " ").split()):
            if token not in PARTY_CODES:
                break
            tokens.insert(0, token)
    parties = [token for token in tokens if token in PARTY_CODES]
    return ",".join(parties) or None
