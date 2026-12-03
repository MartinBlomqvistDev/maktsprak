"""A party's position in a vote, which votes are contested, and agreement.

A party's position is what most of its members present took: Ja, Nej or Avstår.
Absent members do not count. When no member was present, or the largest count
is shared, the party has no position in that vote.

A vote is contested when at least one party took Ja and at least one took Nej.
Two parties agree in a vote when both have a position and it is the same, so a
party that abstains disagrees with one that votes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations

import pandas as pd

YES, NO, ABSTAIN, ABSENT = "Ja", "Nej", "Avstår", "Frånvarande"
POSITIONS: tuple[str, ...] = (YES, NO, ABSTAIN)


def party_position(yes: int, no: int, abstain: int) -> str | None:
    """The position most of a party's members present took.

    Args:
        yes: Members voting Ja.
        no: Members voting Nej.
        abstain: Members abstaining.

    Returns:
        ``Ja``, ``Nej`` or ``Avstår``; ``None`` when no member was present or
        the largest count is shared.
    """
    counts = {YES: yes, NO: no, ABSTAIN: abstain}
    top = max(counts.values())
    if top <= 0:
        return None
    leaders = [position for position, count in counts.items() if count == top]
    return leaders[0] if len(leaders) == 1 else None


def is_contested(positions: Iterable[str | None]) -> bool:
    """Whether at least one party took Ja and at least one took Nej."""
    taken = {position for position in positions if position}
    return YES in taken and NO in taken


def agreement(
    positions: pd.DataFrame,
    parties: Sequence[str],
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Agreement between every pair of *parties*, per group.

    Args:
        positions: One row per vote, one column per party holding its
            position (``None`` where it has none), plus the *by* columns.
        parties: The parties to pair, in display order.
        by: Columns to group the votes by, such as the electoral term.

    Returns:
        One row per group and pair: ``a``, ``b``, ``votes`` where both took a
        position, ``agreed`` and ``share``.
    """
    frames = []
    for a, b in combinations(parties, 2):
        both = positions[a].notna() & positions[b].notna()
        agreed = both & (positions[a] == positions[b])
        frame = pd.DataFrame(
            {**{col: positions[col] for col in by}, "votes": both, "agreed": agreed}
        )
        grouped = frame.groupby(list(by), dropna=False) if by else frame.groupby(lambda _: 0)
        summed = grouped[["votes", "agreed"]].sum().reset_index()
        if not by:
            summed = summed.drop(columns=summed.columns[0])
        summed.insert(len(by), "a", a)
        summed.insert(len(by) + 1, "b", b)
        frames.append(summed)
    result = pd.concat(frames, ignore_index=True)
    result["votes"] = result["votes"].astype(int)
    result["agreed"] = result["agreed"].astype(int)
    result["share"] = (result["agreed"] / result["votes"]).where(result["votes"] > 0)
    return result
