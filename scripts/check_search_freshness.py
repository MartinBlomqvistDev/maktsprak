"""Check that the search's index keeps up with what the Riksdag publishes.

Run daily by ``.github/workflows/search-freshness.yml``. The weekly top-up of
the search corpus runs as a job in the cloud, and a run that fails, or never
starts, shows only there. This check compares outcomes instead. It asks the
search behind maktsprak.se/fraga a question and reads how far the index that
answers goes. Then it asks the Riksdag for the speeches of the current session
dated after that day. When a speech by a party member was published more than
nine days ago and the index still ends before it, the check exits non-zero and
GitHub emails about the failed run. Nine days is the week between top-ups plus
two. During the Riksdag's breaks no speech is published, and the check passes.

Standard library only, so the workflow installs nothing.

Usage::

    python scripts/check_search_freshness.py [--grace-days 9]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

#: A copy of ``VALID_PARTIES`` in ``src/maktsprak_pipeline/config.py``, so that
#: the check needs no install. A test keeps the two equal.
VALID_PARTIES = frozenset({"C", "KD", "L", "M", "MP", "S", "SD", "V"})

SEARCH_URL = "https://maktsprak.se/api/fraga"
#: One of the page's examples, the question the daily check of the search asks.
QUESTION = "Vad har sagts om att avveckla kärnkraften?"
RIKSDAG = "https://data.riksdagen.se"
GRACE_DAYS = 9
#: The Riksdag's ``systemdatum`` is local time in Stockholm.
STOCKHOLM = "Europe/Stockholm"


def _request(url: str, body: dict | None = None, attempts: int = 2, pause: float = 30) -> bytes:
    """GET *url*, or POST *body* to it as JSON, and return the answer's body.

    The first request may wake the search service, so a failed one is tried
    again after a pause.
    """
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    attempt = 1
    while True:
        try:
            request = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except OSError as exc:  # URLError and HTTPError are both OSErrors
            if attempt >= attempts:
                raise RuntimeError(f"No answer after {attempts} attempts: {url}") from exc
            time.sleep(pause)
            attempt += 1


def session_of(day: date) -> str:
    """Name the session a day falls in, counting each session from the first of September."""
    start = day.year if day.month >= 9 else day.year - 1
    return f"{start}/{(start + 1) % 100:02d}"


def index_last_date(answer: bytes) -> date:
    """Read the last day of the index from the first line of the search's answer.

    Raises:
        RuntimeError: If the first line is not the search's.
    """
    line = json.loads(answer.split(b"\n", 1)[0])
    if line.get("type") != "search":
        raise RuntimeError(f"The first line of the answer is not a search line: {line}")
    return date.fromisoformat(line["index"]["last_date"])


def overdue(records: list[dict], last: date, now: datetime, grace_days: int) -> list[dict]:
    """Keep the speeches by party members dated after *last* and published before the grace.

    Args:
        records: The Riksdag's speech records, with ``parti``, ``dok_datum``
            and ``systemdatum``.
        last: The last day the index holds.
        now: The time in Stockholm, without a zone.
        grace_days: How many days a published speech may wait for the index.

    Returns:
        The records the index should hold by now.
    """
    cutoff = now - timedelta(days=grace_days)
    late = []
    for record in records:
        if (record.get("parti") or "").upper() not in VALID_PARTIES:
            continue
        if date.fromisoformat(record["dok_datum"][:10]) <= last:
            continue
        if datetime.fromisoformat(record["systemdatum"]) <= cutoff:
            late.append(record)
    return late


def speeches_after(last: date, session: str) -> list[dict]:
    """The Riksdag's speech records of *session* dated after *last*."""
    query = urllib.parse.urlencode(
        {"rm": session, "d": last.isoformat(), "sz": 500, "utformat": "json"}
    )
    listing = json.loads(_request(f"{RIKSDAG}/anforandelista/?{query}"))["anforandelista"]
    records = listing.get("anforande") or []
    return [records] if isinstance(records, dict) else records


def main() -> int:
    """Compare the index's last day with the Riksdag's speeches; 1 when the index lags."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grace-days", type=int, default=GRACE_DAYS)
    args = parser.parse_args()

    body = {"question": QUESTION, "filters": {}, "mode": "search"}
    last = index_last_date(_request(SEARCH_URL, body))
    now = datetime.now(ZoneInfo(STOCKHOLM)).replace(tzinfo=None)
    session = session_of(now.date())
    late = overdue(speeches_after(last, session), last, now, args.grace_days)
    print(f"The index goes to {last}. Session {session}: {len(late)} speeches by party members")
    print(f"after that day were published more than {args.grace_days} days ago.")
    if not late:
        return 0
    for record in late[:10]:
        print(
            f"  {record['dok_id']}-{record['anforande_nummer']}: dated {record['dok_datum']}, "
            f"published {record['systemdatum']}"
        )
    print("::error::The search's index has not been topped up with what the Riksdag published.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
