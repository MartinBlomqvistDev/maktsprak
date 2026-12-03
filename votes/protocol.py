"""A vote's party breakdown as the chamber's protocol prints it.

The protocol of the day records each decision under the report's designation,
item by item::

    JuU2 Hemliga och preventiva tvångsmedel när barn under 15 år
    begår brott
    Punkt 1 (Lagförslagen)
    1. utskottet
    2. res. 1 (V)
    Votering:
    268 för utskottet
    ...
    Partivis fördelning av rösterna:
    För utskottet: 93 S, 62 SD, 60 M, 21 C, 17 KD, 13 L, 2 -
    För res. 1: 18 V, 3 MP
    Avstod: 13 MP
    Frånvarande: 13 S, 10 SD, 8 M, 6 V, 3 C, 2 KD, 2 MP, 3 L

The side for the committee is Ja in the vote data, the other side Nej. A
preliminary vote between two counter-proposals (``Förberedande votering``) has
no party breakdown in the protocol and no record in the vote data; the main vote
after one is printed as ``Huvudvotering``. Members without a party are printed
with a hyphen in some years and a dash in others. The page header and the
date in the margin can run into a heading (``Prot. 2018/19:93 KrU10 Idrott och
friluftsliv``, ``Prot. 2023/24:92 Punkt 9``), so a report's heading and an
item's are found anywhere on a line.
"""

from __future__ import annotations

import re

COMMITTEE_SIDE = "För utskottet"
BREAKDOWN = "Partivis fördelning av rösterna:"
MAIN_VOTES = ("Votering:", "Huvudvotering:")
LABELS = {"Avstod": "abstain", "Frånvarande": "absent"}
NO_PARTY = "-"
_COUNT = re.compile(r"(\d+)\s+([A-ZÅÄÖ]{1,2}|[-\u2013\u2212])(?=,|\s|$)")
_HEADING = re.compile(r"^[A-ZÅÄÖ][A-Za-zÅÄÖåäö]{0,4}\d+\s")
_ITEM = re.compile(r"(?:^|\s)Punkt (\d+)\b")


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()]


def item_block(text: str, designation: str, item: int) -> str | None:
    """The protocol's lines on one item of one report, up to the next item.

    Args:
        text: The protocol's text.
        designation: The report's designation, such as ``JuU2``.
        item: The item number.

    Returns:
        The lines, or ``None`` when the protocol does not record the item.
    """
    lines = _lines(text)
    for start, line in enumerate(lines):
        if not re.search(rf"(?:^|\s){re.escape(designation)}\s+[A-ZÅÄÖ]", line):
            continue
        end = next(
            (
                i
                for i in range(start + 1, len(lines))
                if _HEADING.match(lines[i]) or lines[i].startswith("§ ")
            ),
            len(lines),
        )
        block = lines[start:end]
        if not any(line in MAIN_VOTES for line in block):
            continue
        items = [(i, int(m.group(1))) for i, line in enumerate(block) if (m := _ITEM.search(line))]
        if not items:
            return "\n".join(block) if item == 1 else None
        for n, (i, number) in enumerate(items):
            if number == item:
                stop = items[n + 1][0] if n + 1 < len(items) else len(block)
                return "\n".join(block[i:stop])
    return None


def breakdown(block: str) -> dict[str, dict[str, int]] | None:
    """The party breakdown of the main vote in an item block.

    Returns:
        Side (``yes``, ``no``, ``abstain``, ``absent``) to party to count, or
        ``None`` when the block has no main vote with a breakdown.
    """
    lines = _lines(block)
    if not any(line in MAIN_VOTES for line in lines) or BREAKDOWN not in lines:
        return None
    sides: dict[str, list[str]] = {}
    current = None
    for line in lines[lines.index(BREAKDOWN) + 1 :]:
        label, _, rest = line.partition(":")
        if rest and (label.startswith("För ") or label in LABELS):
            if label == COMMITTEE_SIDE:
                current = "yes"
            elif label.startswith("För "):
                current = "no"
            else:
                current = LABELS[label]
            sides.setdefault(current, []).append(rest)
        elif current and _COUNT.match(line):
            sides[current].append(line)
        else:
            break
    out: dict[str, dict[str, int]] = {side: {} for side in ("yes", "no", "abstain", "absent")}
    for side, parts in sides.items():
        for count, party in _COUNT.findall(" ".join(parts)):
            code = party if party.isalpha() else NO_PARTY
            out[side][code] = out[side].get(code, 0) + int(count)
    return out
