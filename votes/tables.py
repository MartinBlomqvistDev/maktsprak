"""The vote and party-position tables, built from one session's raw replies.

The build refuses a session whose replies do not add up: every vote must have
one row per seat, the parties' counts must sum to the chamber's, and every vote
must have metadata and a date. Each check's outcome goes into the build report.

A few vote ids are shared by two votes on the same item, one on the decision
(``sakfrågan``) and one on its reasoning (``motivfrågan``), so their grouped
counts add up to twice the seats. Those are rebuilt from their member rows, one
vote per subject, keyed ``<vote id>/<subject>``; every other vote is keyed by
its own id.
"""

from __future__ import annotations

import gzip
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from votes.committees import committee_of
from votes.documents import counter_parties_of, counterproposal_of, question_of, subject_of
from votes.positions import ABSENT, ABSTAIN, NO, YES, is_contested, party_position
from votes.published import parse_published
from votes.raw import (
    DOCUMENTS_PREFIX,
    METADATA,
    NO_PARTY,
    PARTY_PREFIX,
    PUBLISHED_PREFIX,
    PUBLISHED_SUFFIX,
    SPLIT_PREFIX,
    SUFFIX,
    TOTALS,
    VOTE_PREFIX,
    document_list_rows,
    party_of_file,
    read_raw,
    vote_list_rows,
)

COUNT_KEYS: dict[str, str] = {YES: "yes", NO: "no", ABSTAIN: "abstain", ABSENT: "absent"}
METADATA_FIELDS = ("rm", "beteckning", "punkt", "avser", "votering", "dok_id")

Counts = dict[str, int]


class BuildError(RuntimeError):
    """A session's replies do not add up."""


def _zeros() -> Counts:
    return dict.fromkeys(COUNT_KEYS.values(), 0)


def _counts(row: dict) -> Counts:
    """The four counts of a grouped row as integers; the API leaves zeros empty."""
    return {column: int(row.get(key) or 0) for key, column in COUNT_KEYS.items()}


def _add(target: Counts, extra: Counts) -> None:
    for column, value in extra.items():
        target[column] += value


def split_member_rows(rows: list[dict]) -> dict[str, tuple[Counts, dict[str, Counts]]]:
    """Per subject, the chamber's counts and each party's, from member rows."""
    out: dict[str, tuple[Counts, dict[str, Counts]]] = {}
    for row in rows:
        total, parties = out.setdefault(row["avser"], (_zeros(), defaultdict(_zeros)))
        column = COUNT_KEYS[row["rost"]]
        total[column] += 1
        parties[row["parti"]][column] += 1
    return {subject: (total, dict(parties)) for subject, (total, parties) in out.items()}


def _read_session(directory: Path) -> dict:
    """Every raw reply of one session, parsed."""
    totals = {
        row["votering_id"]: _counts(row)
        for row in vote_list_rows(read_raw(directory / (TOTALS + SUFFIX)))
    }
    by_party = {
        party_of_file(path.name): {
            row["votering_id"]: _counts(row) for row in vote_list_rows(read_raw(path))
        }
        for path in sorted(directory.glob(f"{PARTY_PREFIX}*{SUFFIX}"))
    }
    split = {}
    for path in sorted(directory.glob(f"{SPLIT_PREFIX}*{SUFFIX}")):
        vote_id = path.name[len(SPLIT_PREFIX) : -len(SUFFIX)]
        rows = [r for r in vote_list_rows(read_raw(path)) if r["votering_id"] == vote_id]
        split[vote_id] = split_member_rows(rows)
    metadata = defaultdict(list)
    for row in vote_list_rows(read_raw(directory / (METADATA + SUFFIX))):
        metadata[row["votering_id"]].append(row)
    documents = {}
    for path in sorted(directory.glob(f"{DOCUMENTS_PREFIX}*{SUFFIX}")):
        documents |= {doc["kall_id"]: doc for doc in document_list_rows(read_raw(path))}
    own_dates = {}
    for path in sorted(directory.glob(f"{VOTE_PREFIX}*{SUFFIX}")):
        document = read_raw(path)["votering"]["dokument"]
        # A vote id two votes share, and a few others, return the report's own
        # document instead, whose date is the report's, not the vote's.
        if document.get("doktyp") == "votering":
            own_dates[document["sourceid"]] = str(document["datum"])[:10]
    # Read when a vote needs one: a few pages are plain-text documents with no
    # result table, for votes no vote id points to.
    published = {
        path.name[len(PUBLISHED_PREFIX) : -len(PUBLISHED_SUFFIX)]: path
        for path in sorted(directory.glob(f"{PUBLISHED_PREFIX}*{PUBLISHED_SUFFIX}"))
    }
    # Documents listed under an id the vote list does not have, by what they
    # name: a vote whose own id is missing from the list is matched on these.
    orphans = defaultdict(list)
    for doc in documents.values():
        if doc["kall_id"] not in totals:
            key = (doc["beteckning"], doc["tempbeteckning"], subject_of(doc["summary"]))
            orphans[key].append(doc)
    return {
        "totals": totals,
        "by_party": by_party,
        "split": split,
        "metadata": metadata,
        "documents": documents,
        "orphans": orphans,
        "own_dates": own_dates,
        "published": published,
    }


def _units(raw: dict, session: str, seats: int) -> list[tuple[str, str, str | None, Counts, dict]]:
    """Every vote of the session as (key, vote id, subject, counts, party counts).

    Raises:
        BuildError: If the counts do not add up.
    """
    totals, by_party, split = raw["totals"], raw["by_party"], raw["split"]
    shared = {vote_id for vote_id, counts in totals.items() if sum(counts.values()) != seats}
    if shared != set(split):
        raise BuildError(
            f"{session}: {len(shared)} vote ids without {seats} rows, {len(split)} split"
        )
    unknown = set().union(*(set(v) for v in by_party.values())) - set(totals)
    if unknown:
        raise BuildError(
            f"{session}: party counts for {len(unknown)} votes missing from the totals"
        )

    units = []
    for vote_id, total in totals.items():
        summed = _zeros()
        for votes in by_party.values():
            _add(summed, votes.get(vote_id, _zeros()))
        if summed != total:
            raise BuildError(f"{session}: party counts do not sum to the chamber's in {vote_id}")
        if vote_id not in split:
            parties = {party: votes.get(vote_id, _zeros()) for party, votes in by_party.items()}
            units.append((vote_id, vote_id, None, total, parties))
            continue
        halves = _zeros()
        for subject, (half, parties) in split[vote_id].items():
            if sum(half.values()) != seats:
                raise BuildError(f"{session}: {vote_id} {subject} has {sum(half.values())} rows")
            _add(halves, half)
            units.append((f"{vote_id}/{subject}", vote_id, subject, half, parties))
        if halves != total:
            raise BuildError(f"{session}: the halves of {vote_id} do not sum to its counts")
    return units


def _metadata_of(raw: dict, session: str, vote_id: str, subject: str | None) -> dict:
    """The one metadata row of a vote, checked for consistency.

    Raises:
        BuildError: If the vote has no metadata or its rows disagree.
    """
    rows = [r for r in raw["metadata"].get(vote_id, []) if subject is None or r["avser"] == subject]
    if not rows:
        raise BuildError(f"{session}: vote {vote_id} {subject or ''} has no metadata")
    if len({tuple(r[f] for f in METADATA_FIELDS) for r in rows}) > 1:
        raise BuildError(f"{session}: metadata rows disagree within {vote_id}")
    return rows[0]


def _document_of(raw: dict, vote_id: str, meta: dict) -> tuple[dict | None, str]:
    """The listed document of a vote, and how it was found.

    Returns:
        The document and ``id``, ``designation`` or ``none``: by the vote's own
        id, by its report, item and subject among documents listed under an id
        the vote list lacks, or not at all.
    """
    if vote_id in raw["documents"]:
        return raw["documents"][vote_id], "id"
    found = raw["orphans"].get((meta["beteckning"], meta["punkt"], meta["avser"]), [])
    if len(found) == 1:
        return found[0], "designation"
    return None, "none"


def _date_of(
    raw: dict,
    vote_id: str,
    meta: dict,
    doc: dict | None,
    sibling_dates: dict[str, str],
    report_dates: dict[str, set[str]],
) -> tuple[str, str]:
    """A vote's date and where it came from, best source first.

    ``document``: the vote's listed document. ``own_document``: the vote's own
    document, when it is a vote document. ``sibling``: the other vote behind a
    shared id, held together with this one. ``report``: the one date of every
    listed vote on the same report. ``system``: the date the vote's rows were
    written, which the build report compares with the listed dates.
    """
    if doc:
        return doc["datum"][:10], "document"
    if vote_id in raw["own_dates"]:
        return raw["own_dates"][vote_id], "own_document"
    if vote_id in sibling_dates:
        return sibling_dates[vote_id], "sibling"
    dates = report_dates.get(meta["beteckning"], set())
    if len(dates) == 1:
        return next(iter(dates)), "report"
    return meta["systemdatum"][:10], "system"


def _question(raw: dict, doc: dict | None) -> tuple[str | None, str]:
    """What the vote stood between, and where it was read.

    Returns:
        The line and ``summary`` (whole in the document list), ``published``
        (cut there, read from the published page), ``cut`` (cut there, and no
        readable page on disk) or ``none`` (no document).
    """
    if not doc:
        return None, "none"
    question, whole = question_of(doc["summary"])
    if whole:
        return question, "summary"
    path = raw["published"].get(doc["dok_id"])
    if path is not None:
        try:
            page = parse_published(gzip.decompress(path.read_bytes()).decode("utf-8"))
        except ValueError:
            return question, "cut"
        return page.question, "published"
    return question, "cut"


def build_session(
    directory: Path, session: str, seats: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build one session's vote table and party-position table.

    Args:
        directory: The session's raw directory.
        session: The session label.
        seats: Seats in the chamber.

    Returns:
        The vote table, the party-position table and the session's build
        report.

    Raises:
        BuildError: If a check fails.
    """
    raw = _read_session(directory)
    found_by: Counter = Counter()
    units = []
    sibling_dates: dict[str, str] = {}
    for key, vote_id, subject, total, parties in _units(raw, session, seats):
        meta = _metadata_of(raw, session, vote_id, subject)
        doc, how = _document_of(raw, vote_id, meta)
        found_by[how] += 1
        if doc:
            sibling_dates[vote_id] = doc["datum"][:10]
        units.append((key, vote_id, total, parties, meta, doc))

    report_dates: dict[str, set[str]] = defaultdict(set)
    for doc in raw["documents"].values():
        report_dates[doc["beteckning"]].add(doc["datum"][:10])
    system_agrees: Counter = Counter()
    for vote_id, rows in raw["metadata"].items():
        if vote_id in raw["documents"]:
            same = rows[0]["systemdatum"][:10] == raw["documents"][vote_id]["datum"][:10]
            system_agrees[same] += 1

    vote_rows, position_rows = [], []
    date_sources: Counter = Counter()
    question_sources: Counter = Counter()
    differs_from_list = 0
    for key, vote_id, total, parties, meta, doc in units:
        date, date_source = _date_of(raw, vote_id, meta, doc, sibling_dates, report_dates)
        date_sources[date_source] += 1
        if doc and (doc["beteckning"], doc["tempbeteckning"]) != (
            meta["beteckning"],
            meta["punkt"],
        ):
            differs_from_list += 1
        question, question_source = _question(raw, doc)
        question_sources[question_source] += 1
        counterproposal = counterproposal_of(question)
        positions = {}
        for party, counts in sorted(parties.items()):
            present = counts["yes"] + counts["no"] + counts["abstain"]
            positions[party] = party_position(counts["yes"], counts["no"], counts["abstain"])
            top = max(counts["yes"], counts["no"], counts["abstain"])
            position_rows.append(
                {
                    "vote_key": key,
                    "vote_id": vote_id,
                    "session": session,
                    "party": party,
                    **counts,
                    "present": present,
                    "position": positions[party],
                    "tied": present > 0 and positions[party] is None,
                    "cohesion": top / present if present else None,
                }
            )
        vote_rows.append(
            {
                "vote_key": key,
                "vote_id": vote_id,
                "session": session,
                "date": date,
                "date_source": date_source,
                "designation": meta["beteckning"],
                "committee": committee_of(meta["beteckning"]),
                "item": int(meta["punkt"]) if str(meta["punkt"]).isdigit() else None,
                "vote_kind": meta["votering"],
                "subject": meta["avser"],
                "report_id": meta["dok_id"],
                "document_id": doc["dok_id"] if doc else None,
                "title": doc["titel"] if doc else None,
                "question": question,
                "question_source": question_source,
                "counterproposal": counterproposal,
                "counter_parties": counter_parties_of(counterproposal),
                **total,
                "contested": is_contested(p for party, p in positions.items() if party != NO_PARTY),
            }
        )

    votes = pd.DataFrame(vote_rows)
    votes["date"] = pd.to_datetime(votes["date"]).dt.date
    votes["item"] = votes["item"].astype("Int64")
    positions = pd.DataFrame(position_rows)
    kinds = Counter(zip(votes["vote_kind"], votes["subject"], strict=True))
    report = {
        "votes": len(votes),
        "vote_ids_shared_by_two_votes": len(raw["split"]),
        "parties": sorted(raw["by_party"]),
        "by_kind_and_subject": {f"{k} / {s}": n for (k, s), n in sorted(kinds.items())},
        "listed_documents": len(raw["documents"]),
        "document_found_by": dict(sorted(found_by.items())),
        "date_source": dict(sorted(date_sources.items())),
        "listed_votes_whose_system_date_is_the_vote_date": (
            f"{system_agrees[True]} of {system_agrees[True] + system_agrees[False]}"
        ),
        "designation_or_item_differs_from_document_list": differs_from_list,
        "question_source": dict(sorted(question_sources.items())),
        "with_counterproposal": int(votes["counterproposal"].notna().sum()),
        "with_counter_parties": int(votes["counter_parties"].notna().sum()),
        "contested": int(votes["contested"].sum()),
        "first_date": str(min(votes["date"])),
        "last_date": str(max(votes["date"])),
        "tied_party_positions": int((positions["tied"] & (positions["party"] != NO_PARTY)).sum()),
    }
    return votes, positions, report
