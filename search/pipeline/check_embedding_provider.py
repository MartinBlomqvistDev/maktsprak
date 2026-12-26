"""Check that another provider of the API model gives the vectors the index was built from.

The API candidate's run over the full input set holds a vector for every passage
and question, from the provider the settings named when it was made. This
script asks another provider of the same model, in the same precision and
without fallback, for the vectors of passages drawn at random and of every
question, and compares them with the stored ones. For each question it also
compares the ten nearest passages of the whole run under the two question
vectors. The addendum of 2026-12-26 in ``docs/search/PREREGISTRATION.md``
reads the report. It is a paid call of about a tenth of a cent.

Usage::

    python search/pipeline/check_embedding_provider.py --provider primeintellect --paid
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from pydantic import BaseModel, ConfigDict

from search.cli import add_data_root_argument, configure_logging, settings_from
from search.config import Settings
from search.corpus.store import write_report
from search.index.embed import (
    EmbedderSpec,
    OpenRouterEmbedder,
    load_openrouter_key,
    read_inputs,
    read_query_vectors,
    read_run_manifest,
    shard_path,
)
from search.index.vector import inputs_path, run_path

logger = logging.getLogger("provider")

REPORT_NAME = "embedding_provider_check.json"
INPUTS = "full-200"
CAP_USD = 0.10
NEAREST = 10


class Similarity(BaseModel):
    """The cosine similarity of new vectors to the stored ones, one per text.

    Attributes:
        texts: How many texts were compared.
        min: The lowest similarity.
        p01: Its first percentile.
        median: Its median.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    texts: int
    min: float
    p01: float
    median: float


class ProviderCheck(BaseModel):
    """What the check found.

    Attributes:
        model: The model's id.
        quantization: The precision both providers serve it in.
        stored_provider: The provider of the stored vectors.
        provider: The provider asked now.
        answered_by: The providers OpenRouter reports answering.
        inputs: The input set the run covers.
        seed: The seed of the passages' draw.
        passages: The passages' similarity.
        questions: The questions' similarity.
        nearest: How many nearest passages were compared per question.
        nearest_overlap_mean: The mean share of them found under both question vectors.
        nearest_overlap_min: The lowest such share.
        same_first: The share of questions whose nearest passage is the same.
        cost_usd: What the calls cost.
        checked: When the check ran.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    quantization: str
    stored_provider: str
    provider: str
    answered_by: tuple[str, ...]
    inputs: str
    seed: int
    passages: Similarity
    questions: Similarity
    nearest: int
    nearest_overlap_mean: float
    nearest_overlap_min: float
    same_first: float
    cost_usd: float
    checked: datetime


def similarity(stored: np.ndarray, new: np.ndarray) -> Similarity:
    """The row-wise cosine similarity of two matrices of unit vectors."""
    values = np.sum(stored * new, axis=1)
    return Similarity(
        texts=len(values),
        min=round(float(values.min()), 6),
        p01=round(float(np.quantile(values, 0.01)), 6),
        median=round(float(np.median(values)), 6),
    )


def nearest_rows(
    run_dir: Path, shard_rows: int, numbers: list[int], questions: np.ndarray, k: int
) -> np.ndarray:
    """The rows of the *k* passages nearest each question, nearest first, over every shard."""
    best_scores = np.full((len(questions), 0), -np.inf, dtype=np.float32)
    best_rows = np.zeros((len(questions), 0), dtype=np.int64)
    for number in numbers:
        block = np.load(shard_path(run_dir, number), mmap_mode="r")
        scores = questions @ np.asarray(block, dtype=np.float32).T
        top = np.argpartition(-scores, min(k, scores.shape[1] - 1), axis=1)[:, :k]
        scores = np.concatenate([best_scores, np.take_along_axis(scores, top, 1)], axis=1)
        rows = np.concatenate([best_rows, top + number * shard_rows], axis=1)
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        best_scores = np.take_along_axis(scores, order, 1)
        best_rows = np.take_along_axis(rows, order, 1)
    return best_rows


def check(settings: Settings, provider: str, passages: int, seed: int) -> ProviderCheck:
    """Ask *provider* for the vectors of *passages* drawn passages and of every question."""
    candidate = next(c for c in settings.vectors.candidates if c.kind == "openrouter")
    inputs = read_inputs(inputs_path(settings.data.search, INPUTS))
    run_dir = run_path(settings.data.search, INPUTS, candidate.name)
    manifest = read_run_manifest(run_dir)
    stored_spec = manifest.embedder
    spec = EmbedderSpec(**(stored_spec.model_dump() | {"provider": provider}))
    embedder = OpenRouterEmbedder(
        spec,
        load_openrouter_key(settings.data.search.parents[1] / ".env"),
        float(candidate.price_per_million_usd or 0.0),
        CAP_USD,
    )
    shard_rows = manifest.shard_rows

    rows = np.sort(np.random.default_rng(seed).choice(len(inputs.texts), passages, replace=False))
    stored = np.stack(
        [
            np.load(shard_path(run_dir, row // shard_rows), mmap_mode="r")[row % shard_rows]
            for row in rows
        ]
    )
    new = embedder.embed([inputs.texts[row] for row in rows], "document")
    stored_questions = read_query_vectors(run_dir, manifest)
    new_questions = embedder.embed(inputs.query_texts, "query")
    logger.info("Embedded %d passages and %d questions", len(rows), len(new_questions))

    numbers = [record.number for record in manifest.shards]
    before = nearest_rows(run_dir, shard_rows, numbers, stored_questions, NEAREST)
    after = nearest_rows(run_dir, shard_rows, numbers, new_questions, NEAREST)
    overlap = [len(set(a) & set(b)) / NEAREST for a, b in zip(before, after, strict=True)]
    return ProviderCheck(
        model=spec.model,
        quantization=str(spec.quantization),
        stored_provider=str(stored_spec.provider),
        provider=provider,
        answered_by=tuple(sorted(embedder.providers)),
        inputs=INPUTS,
        seed=seed,
        passages=similarity(stored, new),
        questions=similarity(stored_questions, new_questions),
        nearest=NEAREST,
        nearest_overlap_mean=round(float(np.mean(overlap)), 6),
        nearest_overlap_min=round(float(np.min(overlap)), 6),
        same_first=round(float(np.mean(before[:, 0] == after[:, 0])), 6),
        cost_usd=round(embedder.spent_usd, 6),
        checked=datetime.now().astimezone(),
    )


def main() -> None:
    """Parse the command line, run the check and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    parser.add_argument("--provider", required=True, help="The provider to ask now.")
    parser.add_argument("--passages", type=int, default=200, help="How many passages to draw.")
    parser.add_argument("--seed", type=int, default=20261226, help="The seed of the draw.")
    parser.add_argument("--paid", action="store_true", help="Make the paid call.")
    args = parser.parse_args()
    configure_logging()
    if not args.paid:
        raise SystemExit("The check is a paid call of about a tenth of a cent. Pass --paid.")
    settings: Settings = settings_from(args)
    report = check(settings, args.provider, args.passages, args.seed)
    write_report(report, settings.tracked.reports / REPORT_NAME)
    logger.info("Report written to %s", settings.tracked.reports / REPORT_NAME)


if __name__ == "__main__":
    main()
