"""The published result of one vote: the party table of its vote document.

Each vote has a document on data.riksdagen.se, the page riksdagen.se shows as
"Omröstning", whose first table gives every party's Ja, Nej, Avstående and
Frånvarande, and whose caption says what was put against what. Pages from before
about 2022 put that text in the table's first row instead, as a heading and a
paragraph; both forms are read as the caption.
"""

from __future__ import annotations

from html.parser import HTMLParser

from pydantic import BaseModel, ConfigDict

RESULT_TABLE_CLASS = "vottabell"
SUBJECT_PREFIX = "Omröstning i "
# The caption, or in older pages the heading and paragraph of the first row.
CAPTION_TAGS = ("caption", "h4", "p")


class PublishedResult(BaseModel):
    """The party table and caption of one published vote.

    Attributes:
        caption_lines: The caption, line by line, such as ``Omröstning i
            sakfrågan`` and ``Utskottets förslag mot reservation 4 (MP)``.
        parties: Party code to ``[Ja, Nej, Avstående, Frånvarande]``.
        total: The table's ``Totalt`` row.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    caption_lines: tuple[str, ...]
    parties: dict[str, tuple[int, int, int, int]]
    total: tuple[int, int, int, int]

    @property
    def caption(self) -> str:
        """The caption on one line."""
        return " ".join(self.caption_lines)

    @property
    def question(self) -> str | None:
        """What the vote stood between: the caption's line after the subject."""
        rest = [line for line in self.caption_lines if not line.startswith(SUBJECT_PREFIX)]
        return rest[0] if rest else None


class _TableParser(HTMLParser):
    """Collects the caption and the rows of the first result table."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.done = False
        self.in_caption = False
        self.caption: list[str] = []
        self.rows: list[list[str]] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.done:
            return
        if tag == "table" and (
            self.depth or RESULT_TABLE_CLASS in (dict(attrs).get("class") or "")
        ):
            self.depth += 1
        elif self.depth and tag in CAPTION_TAGS:
            self.in_caption = True
        elif self.depth and tag == "tr":
            self.rows.append([])
        elif self.depth and tag in ("td", "th"):
            self.cell = []

    def handle_endtag(self, tag: str) -> None:
        if self.done or not self.depth:
            return
        if tag == "table":
            self.depth -= 1
            self.done = self.depth == 0
        elif tag in CAPTION_TAGS:
            self.in_caption = False
        elif tag in ("td", "th") and self.cell is not None and self.rows:
            self.rows[-1].append("".join(self.cell).strip())
            self.cell = None

    def handle_data(self, data: str) -> None:
        if self.in_caption:
            self.caption.append(data.strip())
        elif self.cell is not None:
            self.cell.append(data)


def parse_published(html: str) -> PublishedResult:
    """Read the party table of a published vote document.

    Raises:
        ValueError: If the page has no result table or no ``Totalt`` row.
    """
    parser = _TableParser()
    parser.feed(html)
    parties: dict[str, tuple[int, int, int, int]] = {}
    total = None
    for row in parser.rows:
        if len(row) != 5 or not all(cell.isdigit() for cell in row[1:]):
            continue
        counts = (int(row[1]), int(row[2]), int(row[3]), int(row[4]))
        if row[0] == "Totalt":
            total = counts
        else:
            parties[row[0]] = counts
    if not parties or total is None:
        raise ValueError("no result table on the page")
    lines = tuple(part for part in parser.caption if part)
    return PublishedResult(caption_lines=lines, parties=parties, total=total)
