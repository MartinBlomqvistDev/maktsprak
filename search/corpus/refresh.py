"""The weekly top-up of the search corpus, built beside the corpus that was measured.

The Riksdag updates the dataset of the current session every day, and now and
then issues an older session's again, for instance with the final wording of
protocols first published as preliminary. The top-up asks the host for the
size of every session's dataset, fetches those whose size differs from the live
manifest's and always the newest session's, and builds the whole corpus again
from the result. Telling a heading from a paragraph of speech needs every
session, so a corpus is never patched in place. The live corpus is then set
against the base, speech by speech and passage by passage, and the passages
whose text the base does not hold are listed for new vectors. The base is the
corpus of the last package built, with its vector index; before the first
package it is the corpus the service runs. A package gives every live passage
the base's vector for its text, or the new one, and its corpus becomes the
next base.

Everything is written under the live directory. Its datasets start as links to
the measured corpus's files. A dataset fetched again is moved into place over
its link, which leaves the measured file as it was.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import httpx
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

from search.corpus.fetch import Manifest, dataset_url, sha256_of, verify_raw_files
from search.corpus.links import HostThrottle
from search.corpus.store import PASSAGES_NAME, SPEECHES_NAME
from search.index.analyzer import Analyzer
from search.index.embed import (
    RUN_MANIFEST,
    InputsManifest,
    _texts_sha256,
    ids_sha256,
    now,
    read_inputs,
    read_run_manifest,
    read_shards,
    save_array,
    write_json,
)
from search.index.lexical import (
    IndexManifest,
    build_index,
    passage_ids_sha256,
    passage_texts,
    tokenize_corpus,
)
from search.index.vector import (
    INDEX_MANIFEST,
    POSITIONS_NAME,
    VECTORS_NAME,
    VectorIndexManifest,
    load_vector_index,
)
from search.models import session_label, session_start_year

logger = logging.getLogger(__name__)

#: The live datasets, under the live directory.
RAW_DIR = "raw"
#: The manifest of the live datasets, under the live directory.
LIVE_MANIFEST_NAME = "anforanden_manifest.json"
#: The reports of the last run, under the live directory.
REPORTS_DIR = "reports"
#: The report of a run, in the reports directory.
REPORT_NAME = "refresh.json"
#: The input set of the passages that need a vector.
INPUTS_NAME = "new-passages"
#: The corpus and vector index of the last package, under the live directory.
BASE_DIR = "base"
#: The record of the base, in its directory.
BASE_MANIFEST_NAME = "base.json"
#: The base's vector index, in its directory.
BASE_INDEX_DIR = "index"
_BATCH_ROWS = 2000


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def session_of(day: date) -> str:
    """Name the session a day falls in, counting each session from the first of September.

    A session opens in September, so the summer belongs to the session before.
    The days of September before the opening are counted to the new session,
    whose dataset may not exist yet; :func:`sessions_to_fetch` allows that.
    """
    return session_label(day.year if day.month >= 9 else day.year - 1)


async def _head(
    client: httpx.AsyncClient,
    url: str,
    throttle: HostThrottle,
    attempts: int,
    backoff_seconds: float,
) -> httpx.Response:
    """Send a HEAD request, and again after a dropped connection, a rate limit or a server error."""
    for attempt in range(1, attempts + 1):
        await throttle.wait()
        try:
            response = await client.head(url)
        except httpx.TransportError:
            if attempt == attempts:
                raise
        else:
            status = response.status_code
            transient = status == httpx.codes.TOO_MANY_REQUESTS or status >= 500
            if not transient or attempt == attempts:
                return response
        logger.warning("Attempt %d of %d failed for %s", attempt, attempts, url)
        await asyncio.sleep(backoff_seconds * attempt)
    raise AssertionError("unreachable: the loop returns or raises")


async def dataset_sizes(
    sessions: Sequence[str],
    *,
    url_template: str,
    client: httpx.AsyncClient,
    throttle: HostThrottle,
    attempts: int = 4,
    backoff_seconds: float = 5.0,
) -> dict[str, int | None]:
    """Ask the host for the size of each session's dataset, one request at a time.

    Args:
        sessions: The session labels to ask for.
        url_template: The dataset address with a ``{session}`` placeholder.
        client: The HTTP client to use.
        throttle: Keeps the requests apart.
        attempts: How many times to ask for each.
        backoff_seconds: The pause after the first failed attempt; it grows
            linearly with each further attempt.

    Returns:
        The size in bytes by session, or ``None`` where the host has no dataset.

    Raises:
        httpx.HTTPError: If the host answers other than 200 or 404, or cannot
            be reached.
        ValueError: If an answer does not give the size of its file.
    """
    sizes: dict[str, int | None] = {}
    for session in sessions:
        url = dataset_url(url_template, session)
        response = await _head(client, url, throttle, attempts, backoff_seconds)
        if response.status_code == httpx.codes.NOT_FOUND:
            sizes[session] = None
            continue
        response.raise_for_status()
        length = response.headers.get("content-length", "")
        if not length.isdigit():
            raise ValueError(f"{url} answered without the size of its file.")
        sizes[session] = int(length)
    return sizes


def sessions_to_fetch(known: Manifest, sizes: Mapping[str, int | None]) -> list[str]:
    """Pick the datasets to fetch: the newest session's, and every one whose size has changed.

    The newest session's dataset is fetched whatever its size, since a file can
    change and keep its size. A session whose dataset the host lacks is passed
    over when it is later than every session the host has and the manifest
    does not hold it: a new session's dataset appears after the session opens.

    Args:
        known: The manifest of the live datasets.
        sizes: What the host said, from :func:`dataset_sizes`.

    Returns:
        The sessions to fetch, in order.

    Raises:
        ValueError: If the host has no dataset at all, or lacks one that the
            manifest holds or one older than the newest it has.
    """
    entries = known.by_session()
    present = sorted(
        (name for name, size in sizes.items() if size is not None), key=session_start_year
    )
    if not present:
        raise ValueError("The host has none of the datasets asked for.")
    newest = present[-1]
    lacking = sorted(
        name
        for name, size in sizes.items()
        if size is None
        and (name in entries or session_start_year(name) < session_start_year(newest))
    )
    if lacking:
        raise ValueError(f"The host has no dataset for {', '.join(lacking)}.")
    wanted = {newest} | {
        name for name in present if name not in entries or entries[name].bytes != sizes[name]
    }
    return sorted(wanted, key=session_start_year)


def seed_datasets(base: Manifest, base_dir: Path, live_dir: Path) -> Manifest:
    """Start the live datasets from the measured ones, as links where the disk allows.

    A link takes no space, and a fetch never writes into a file: it moves a new
    file into place, which replaces the link and leaves the measured file as it
    was. Where a link cannot be made the file is copied. Every file is checked
    against the manifest afterwards.

    Args:
        base: The manifest of the measured datasets.
        base_dir: The directory they were fetched to.
        live_dir: The directory of the live datasets; created if missing.

    Returns:
        The manifest of the live datasets, which is the measured one.

    Raises:
        FileExistsError: If a file is already there, which no manifest vouches for.
    """
    live_dir.mkdir(parents=True, exist_ok=True)
    for entry in base.files:
        source, target = base_dir / entry.file, live_dir / entry.file
        if target.exists():
            raise FileExistsError(f"{target} is there, but the live datasets have no manifest.")
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    verify_raw_files(base, live_dir)
    return base


def changed_sessions(before: Manifest, after: Manifest) -> list[str]:
    """Name the sessions whose dataset is new, or holds other bytes than before."""
    old = before.by_session()
    return [
        entry.session
        for entry in after.files
        if entry.session not in old or old[entry.session].sha256 != entry.sha256
    ]


@dataclass(frozen=True)
class CorpusPaths:
    """The two files of a corpus: its speeches, and the passages packed from them."""

    speeches: Path
    passages: Path


class Counts(_Frozen):
    """What the live corpus adds, holds otherwise, or lacks, beside the deployed one."""

    added: int = 0
    changed: int = 0
    removed: int = 0


class SessionDelta(_Frozen):
    """The changes in one session.

    Attributes:
        session: The session.
        speeches: Speeches added, changed in any field, and removed.
        passages: Passages added, changed in their text, and removed.
        new_vectors: Passages whose text the deployed corpus does not hold.
    """

    session: str
    speeches: Counts
    passages: Counts
    new_vectors: int


class CorpusDelta(_Frozen):
    """The changes in all, and in each session that has any."""

    speeches: Counts
    passages: Counts
    new_vectors: int
    sessions: tuple[SessionDelta, ...]


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _speeches(path: Path) -> dict[str, tuple[str, bytes]]:
    """Read each speech's session and a digest of all its fields, by key."""
    speeches: dict[str, tuple[str, bytes]] = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=_BATCH_ROWS):
        for row in batch.to_pylist():
            fields = json.dumps(row, sort_keys=True, default=str, ensure_ascii=False)
            speeches[row["anf_id"]] = (row["rm"], _digest(fields))
    return speeches


def _passage_speeches(path: Path) -> list[str]:
    """Read each passage's speech, in the order of the passages file."""
    return pq.read_table(path, columns=["anf_id"]).column("anf_id").to_pylist()


def compare_corpora(
    deployed: CorpusPaths, live: CorpusPaths
) -> tuple[CorpusDelta, list[tuple[int, str, str]]]:
    """Set the live corpus against the deployed one, and list the passages that need a vector.

    A speech has changed when any of its fields differs, and a passage when it
    keeps its id and its text differs. A passage needs a vector when no passage
    of the deployed corpus holds its text, since a vector depends on the text
    alone. A change counts under the session of the speech, as the live corpus
    gives it, or as the deployed one does for what was removed.

    Args:
        deployed: The corpus the service runs.
        live: The corpus built from the datasets as they stand.

    Returns:
        The counts, in all and by session, and ``(position, passage_id, text)``
        for each passage that needs a vector, in the order of the live passages.
    """
    old_speeches, new_speeches = _speeches(deployed.speeches), _speeches(live.speeches)
    old_ids: list[str] = []
    old_texts: dict[str, bytes] = {}
    for passage_id, text in passage_texts(deployed.speeches, deployed.passages):
        old_ids.append(passage_id)
        old_texts[passage_id] = _digest(text)
    known = set(old_texts.values())

    tally: defaultdict[str, Counter[str]] = defaultdict(Counter)
    needed: list[tuple[int, str, str]] = []
    new_ids: set[str] = set()
    new_keys = _passage_speeches(live.passages)
    for position, (passage_id, text) in enumerate(passage_texts(live.speeches, live.passages)):
        new_ids.add(passage_id)
        counts = tally[new_speeches[new_keys[position]][0]]
        digest = _digest(text)
        before = old_texts.get(passage_id)
        if before is None:
            counts["passages_added"] += 1
        elif before != digest:
            counts["passages_changed"] += 1
        if digest not in known:
            counts["new_vectors"] += 1
            needed.append((position, passage_id, text))
    old_keys = _passage_speeches(deployed.passages)
    for position, passage_id in enumerate(old_ids):
        if passage_id not in new_ids:
            tally[old_speeches[old_keys[position]][0]]["passages_removed"] += 1
    for key, (session, digest) in new_speeches.items():
        old = old_speeches.get(key)
        if old is None:
            tally[session]["speeches_added"] += 1
        elif old[1] != digest:
            tally[session]["speeches_changed"] += 1
    for key, (session, _) in old_speeches.items():
        if key not in new_speeches:
            tally[session]["speeches_removed"] += 1

    def counts(of: Counter[str], kind: str) -> Counts:
        return Counts(
            added=of[f"{kind}_added"], changed=of[f"{kind}_changed"], removed=of[f"{kind}_removed"]
        )

    total = sum(tally.values(), Counter())
    sessions = tuple(
        SessionDelta(
            session=session,
            speeches=counts(of, "speeches"),
            passages=counts(of, "passages"),
            new_vectors=of["new_vectors"],
        )
        for session, of in sorted(tally.items(), key=lambda item: session_start_year(item[0]))
        if any(of.values())
    )
    delta = CorpusDelta(
        speeches=counts(total, "speeches"),
        passages=counts(total, "passages"),
        new_vectors=total["new_vectors"],
        sessions=sessions,
    )
    return delta, needed


class CorpusSummary(_Frozen):
    """A corpus's two files, how much they hold and the dates of its first and last speech."""

    speeches_sha256: str
    passages_sha256: str
    speeches: int
    passages: int
    first_date: date
    last_date: date


def summarize(paths: CorpusPaths) -> CorpusSummary:
    """Describe a corpus by its files."""
    dates = pc.min_max(pq.read_table(paths.speeches, columns=["date"]).column("date")).as_py()
    return CorpusSummary(
        speeches_sha256=sha256_of(paths.speeches),
        passages_sha256=sha256_of(paths.passages),
        speeches=pq.ParquetFile(paths.speeches).metadata.num_rows,
        passages=pq.ParquetFile(paths.passages).metadata.num_rows,
        first_date=dates["min"],
        last_date=dates["max"],
    )


def build_lexical(paths: CorpusPaths, analyzer: Analyzer, directory: Path) -> IndexManifest:
    """Build the BM25 index of one analyzer over a corpus's passages, as step 05 builds it.

    Args:
        paths: The corpus.
        analyzer: How text becomes terms.
        directory: Where the index goes.

    Returns:
        The index's manifest, as written beside it.
    """
    corpus = tokenize_corpus(passage_texts(paths.speeches, paths.passages))
    index = build_index(corpus, analyzer)
    manifest = IndexManifest(
        analyzer=analyzer,
        passages=index.passages,
        passage_ids_sha256=passage_ids_sha256(corpus.passage_ids),
        passages_sha256=sha256_of(paths.passages),
        speeches_sha256=sha256_of(paths.speeches),
        terms=len(index.terms),
        postings=len(index.doc_ids),
        tokens=int(index.doc_lengths.sum()),
        mean_passage_terms=round(index.mean_length, 3),
    )
    index.save(directory, manifest)
    return manifest


class DatasetCheck(_Frozen):
    """One session's dataset, as a run found it.

    Attributes:
        session: The session.
        bytes_before: Its size in the live manifest before the run, if it was there.
        bytes_now: Its size as the host gave it.
        fetched: Whether the run fetched it.
        changed: Whether it holds other bytes than before.
    """

    session: str
    bytes_before: int | None
    bytes_now: int
    fetched: bool
    changed: bool


class VectorCost(_Frozen):
    """What vectors for the passages that need one would cost, counted without a call.

    Attributes:
        model: The service's model.
        tokenizer: The tokenizer that counted, with its revision.
        price_per_million_usd: The listed price of a million input tokens.
        passages: How many passages need a vector.
        tokens: Their tokens, as the tokenizer counts them.
        billed_tokens: The tokens the API would bill.
        cost_usd: What that comes to.
        cap_usd: The most a run may spend.
        inputs: The input set that holds the passages, if any need a vector.
        texts_sha256: The hash of the input set's texts, which the paid run
            checks before it sends them.
    """

    model: str
    tokenizer: str
    price_per_million_usd: float
    passages: int
    tokens: int
    billed_tokens: int
    cost_usd: float
    cap_usd: float
    inputs: str | None
    texts_sha256: str | None


class RefreshReport(_Frozen):
    """What one run of the top-up found, built and priced.

    Attributes:
        run_on: The day of the run.
        corpus_version: The rules the live corpus was built by.
        datasets: Every session's dataset, as the run found it.
        deployed: The corpus the live one was set against: the base, see
            :func:`load_base`, or at the first run the corpus the service runs.
        live: The corpus built from the datasets as they stand.
        delta: What the live corpus changes beside that one.
        vectors: What the vectors for the new passages would cost.
        lexical: The BM25 index built over the live passages.
    """

    run_on: date
    corpus_version: str
    datasets: tuple[DatasetCheck, ...]
    deployed: CorpusSummary
    live: CorpusSummary
    delta: CorpusDelta
    vectors: VectorCost
    lexical: IndexManifest


def _passage_ids(path: Path) -> list[str]:
    """Read each passage's id, in the order of the passages file."""
    return pq.read_table(path, columns=["passage_id"]).column("passage_id").to_pylist()


def assemble_vector_index(
    base: CorpusPaths,
    base_index: Path,
    live: CorpusPaths,
    run: tuple[Path, Path] | None,
    out_dir: Path,
    *,
    target_words: int,
    providers: frozenset[str] = frozenset(),
    chunk_rows: int = 16384,
) -> VectorIndexManifest:
    """Give every passage of the live corpus a vector, in the order of its passages file.

    A passage that keeps its id and its text keeps its own vector, so the part
    of the index that did not change stays as it was, byte for byte. The API
    gives one text slightly different vectors from one call to another, which
    the passages of a repeated text show. Any other passage gets the base's
    vector for its text where the base holds the text, and otherwise its vector
    from the run over the passages the top-up listed. The result is an index
    as step 07 writes one, with a vector for every passage at its own position,
    which is what the service's store is built from.

    Args:
        base: The corpus the base index holds the vectors of.
        base_index: The base index, as step 07 writes one.
        live: The live corpus.
        run: The run over the listed passages and its input set, or ``None``
            when no passage needed a vector.
        out_dir: Where to write the index; created if missing.
        target_words: The size the passages were packed towards.
        providers: The providers whose vectors count as the same model's, so a
            run at one of them may join a base embedded at another.
        chunk_rows: How many rows to copy at a time.

    Returns:
        The index's manifest, as written beside it.

    Raises:
        ValueError: If the base index does not hold the base corpus's passages,
            the run is not whole or not of its input set, the run's model
            differs from the base index's, or a live passage has no vector.
    """
    held, base_manifest = load_vector_index(base_index, _passage_ids(base.passages))
    row_of_position = {int(position): row for row, position in enumerate(held.positions)}
    own_rows: dict[str, tuple[bytes, int]] = {}
    base_rows: dict[bytes, int] = {}
    for position, (passage_id, text) in enumerate(passage_texts(base.speeches, base.passages)):
        row = row_of_position.get(position)
        if row is not None:
            digest = _digest(text)
            own_rows[passage_id] = (digest, row)
            base_rows.setdefault(digest, row)

    dimension = base_manifest.dimension
    new_vectors = np.zeros((0, dimension), dtype=np.float32)
    new_rows: dict[bytes, int] = {}
    run_sha256 = base_manifest.run_manifest_sha256
    if run is not None:
        run_dir, inputs_dir = run
        run_manifest = read_run_manifest(run_dir)
        inputs = read_inputs(inputs_dir)
        if (
            not run_manifest.complete
            or run_manifest.inputs.passage_ids_sha256 != inputs.manifest.passage_ids_sha256
        ):
            raise ValueError(f"{run_dir} is not a whole run over {inputs_dir}.")
        if not base_manifest.embedder.same_vectors(run_manifest.embedder, providers):
            raise ValueError(f"{run_dir} was embedded with another model than {base_index}.")
        new_vectors = read_shards(run_dir, run_manifest)
        for row, text in enumerate(inputs.texts):
            new_rows.setdefault(_digest(text), row)
        run_sha256 = sha256_of(run_dir / RUN_MANIFEST)

    ids = _passage_ids(live.passages)
    # The base's row for each passage, or -1 less the run's row.
    sources = np.empty(len(ids), dtype=np.int64)
    for position, (passage_id, text) in enumerate(passage_texts(live.speeches, live.passages)):
        digest = _digest(text)
        own = own_rows.get(passage_id)
        if own is not None and own[0] == digest:
            sources[position] = own[1]
        elif digest in base_rows:
            sources[position] = base_rows[digest]
        elif digest in new_rows:
            sources[position] = -1 - new_rows[digest]
        else:
            raise ValueError(f"Passage {passage_id} has no vector in {base_index} or the run.")

    out_dir.mkdir(parents=True, exist_ok=True)
    vectors_path = out_dir / VECTORS_NAME
    matrix = np.lib.format.open_memmap(
        vectors_path, mode="w+", dtype=np.float32, shape=(len(ids), dimension)
    )
    for start in range(0, len(ids), chunk_rows):
        rows = sources[start : start + chunk_rows]
        block = np.empty((len(rows), dimension), dtype=np.float32)
        from_base = rows >= 0
        block[from_base] = held.vectors[rows[from_base]]
        block[~from_base] = new_vectors[-1 - rows[~from_base]]
        matrix[start : start + len(rows)] = block
    matrix.flush()
    del matrix
    positions_sha256 = save_array(out_dir / POSITIONS_NAME, np.arange(len(ids), dtype=np.int64))
    inputs_manifest = InputsManifest(
        name=f"full-{target_words}",
        target_words=target_words,
        passages=len(ids),
        passage_ids_sha256=ids_sha256(ids),
        positions_sha256=ids_sha256([str(position) for position in range(len(ids))]),
        texts_sha256=_texts_sha256(text for _, text in passage_texts(live.speeches, live.passages)),
        queries=0,
        query_ids_sha256=ids_sha256([]),
        source={
            "base_index_vectors": base_manifest.vectors_sha256,
            SPEECHES_NAME: sha256_of(live.speeches),
            PASSAGES_NAME: sha256_of(live.passages),
        },
        created=now(),
    )
    manifest = VectorIndexManifest(
        embedder=base_manifest.embedder,
        inputs=inputs_manifest,
        run_manifest_sha256=run_sha256,
        rows=len(ids),
        dimension=dimension,
        vectors_sha256=sha256_of(vectors_path),
        positions_sha256=positions_sha256,
        built=now(),
    )
    write_json(out_dir / INDEX_MANIFEST, manifest)
    return manifest


class BaseCorpus(_Frozen):
    """The corpus of the last package built, which the next run sets the live one against.

    Attributes:
        speeches_sha256: The hash of its speeches file.
        passages_sha256: The hash of its passages file.
        index_vectors_sha256: The hash of its vector index's matrix.
        package_manifest_sha256: The hash of the manifest of the package built from it.
        built: When the package was built.
    """

    speeches_sha256: str
    passages_sha256: str
    index_vectors_sha256: str
    package_manifest_sha256: str
    built: datetime


def load_base(live_dir: Path) -> tuple[CorpusPaths, Path] | None:
    """Return the base corpus and its vector index, or ``None`` before the first package.

    Raises:
        ValueError: If a file of the base does not match its record.
    """
    directory = live_dir / BASE_DIR
    record_path = directory / BASE_MANIFEST_NAME
    if not record_path.is_file():
        return None
    record = BaseCorpus.model_validate_json(record_path.read_text(encoding="utf-8"))
    paths = CorpusPaths(speeches=directory / SPEECHES_NAME, passages=directory / PASSAGES_NAME)
    index = directory / BASE_INDEX_DIR
    for path, recorded in (
        (paths.speeches, record.speeches_sha256),
        (paths.passages, record.passages_sha256),
        (index / VECTORS_NAME, record.index_vectors_sha256),
    ):
        if sha256_of(path) != recorded:
            raise ValueError(f"{path} does not match the record of the base.")
    return paths, index


def promote_base(
    live_dir: Path, paths: CorpusPaths, index_dir: Path, package_manifest_sha256: str
) -> BaseCorpus:
    """Make the corpus a package was just built from the base of the next run.

    The corpus files are copied and the index is moved into a new directory,
    which then takes the old base's place, so a run that stops leaves one base
    or the other whole.

    Returns:
        The record of the new base.
    """
    staging = live_dir / f"{BASE_DIR}.new"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    shutil.copyfile(paths.speeches, staging / SPEECHES_NAME)
    shutil.copyfile(paths.passages, staging / PASSAGES_NAME)
    shutil.move(str(index_dir), str(staging / BASE_INDEX_DIR))
    record = BaseCorpus(
        speeches_sha256=sha256_of(staging / SPEECHES_NAME),
        passages_sha256=sha256_of(staging / PASSAGES_NAME),
        index_vectors_sha256=sha256_of(staging / BASE_INDEX_DIR / VECTORS_NAME),
        package_manifest_sha256=package_manifest_sha256,
        built=now(),
    )
    (staging / BASE_MANIFEST_NAME).write_text(
        record.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    current, old = live_dir / BASE_DIR, live_dir / f"{BASE_DIR}.old"
    if old.exists():
        shutil.rmtree(old)
    if current.exists():
        current.rename(old)
    staging.rename(current)
    if old.exists():
        shutil.rmtree(old)
    return record
