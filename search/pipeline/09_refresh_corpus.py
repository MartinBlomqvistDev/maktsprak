"""Step 09: top up the search corpus with what the Riksdag has published since.

Four commands:

- ``run`` asks data.riksdagen.se for the size of every session's dataset, and
  fetches those whose size differs from the live manifest's, and always the
  newest session's. It builds the whole corpus from them by the rules of
  corpus v1 and packs it. It sets the corpus against the base: the corpus of
  the last package built, or before the first package the one the service
  runs. It writes the passages whose text the base does not hold as an input
  set, and prices their vectors with the model's own tokenizer. Last, it builds
  the BM25 index the service searches. Nothing is sent anywhere but
  data.riksdagen.se.
- ``balance`` asks OpenRouter what the key has left. The request costs
  nothing, and the key is never printed.
- ``embed`` embeds the input set that ``run`` wrote, with the service's model.
  It is a paid call: it needs ``--paid``, it refuses a set that would cost more
  than ``refresh.cap_usd``, and it stops before it spends more than that.
- ``package`` gives every live passage the base's vector for its text, or the
  new one, and builds the service's package from the live corpus with step
  08's settings and checks. The live corpus then becomes the base.

Everything goes under ``refresh.dir``. A run that fails ends the step with a
non-zero exit code, so that a scheduler shows it as failed.

Usage::

    python search/pipeline/09_refresh_corpus.py run
    python search/pipeline/09_refresh_corpus.py balance
    python search/pipeline/09_refresh_corpus.py embed --paid
    python search/pipeline/09_refresh_corpus.py package
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import logging
import shutil
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx

from search.cli import add_data_root_argument, configure_logging, settings_from
from search.config import RefreshSettings, Settings
from search.corpus.build import BUILD_REPORT_NAME, build_corpus
from search.corpus.fetch import (
    MANIFEST_NAME,
    Manifest,
    fetch_datasets,
    load_manifest,
    sessions_between,
    verify_raw_files,
    write_manifest,
)
from search.corpus.links import HostThrottle
from search.corpus.passages import PASSAGES_REPORT_NAME, CorpusTotals, build_passages
from search.corpus.refresh import (
    INPUTS_NAME,
    LIVE_MANIFEST_NAME,
    RAW_DIR,
    REPORT_NAME,
    REPORTS_DIR,
    CorpusPaths,
    CorpusSummary,
    DatasetCheck,
    RefreshReport,
    VectorCost,
    assemble_vector_index,
    build_lexical,
    changed_sessions,
    compare_corpora,
    dataset_sizes,
    load_base,
    promote_base,
    seed_datasets,
    session_of,
    sessions_to_fetch,
    summarize,
)
from search.corpus.store import PASSAGES_NAME, SPEECHES_NAME, write_report
from search.eval.hybrid import text_sha256
from search.index.analyzer import ANALYZERS
from search.index.embed import (
    build_embedder,
    embed_inputs,
    load_openrouter_key,
    read_inputs,
    write_inputs,
)
from search.index.lexical import lexical_dir
from search.index.price import (
    TOKENIZER_REPO,
    count_billed,
    load_tokenizer,
    openrouter_balance,
    package_candidate,
)
from search.index.vector import index_path, inputs_path, run_path
from search_service.package import MANIFEST_NAME as PACKAGE_MANIFEST_NAME
from search_service.package import build_package, read_manifest
from search_service.spike.inputs import TUNING_NAME, CorpusFiles

logger = logging.getLogger("refresh_corpus")

TIMEOUT_SECONDS = 120.0
#: The tracked copy of the manifest of the package the service runs.
PACKAGE_REPORT_NAME = "index_package.json"


def refresh_settings(settings: Settings) -> RefreshSettings:
    """Return the top-up's settings, or stop if the build would not follow the service's rules."""
    if settings.refresh is None:
        raise SystemExit("The settings have no refresh section, which step 09 needs.")
    if settings.corpus.version != "v1":
        raise SystemExit(
            "The top-up builds by the rules of corpus v1, which the service runs. "
            f"corpus.version is {settings.corpus.version}."
        )
    return settings.refresh


def deployed_corpus(settings: Settings) -> tuple[CorpusPaths, CorpusSummary]:
    """Return the corpus the service runs, checked against the package's tracked manifest."""
    paths = CorpusPaths(
        speeches=settings.data.search / SPEECHES_NAME,
        passages=settings.data.search / PASSAGES_NAME,
    )
    package = json.loads(
        (settings.tracked.reports / PACKAGE_REPORT_NAME).read_text(encoding="utf-8")
    )
    summary = summarize(paths)
    sources = package["sources"]
    if (summary.speeches_sha256, summary.passages_sha256) != (
        sources["speeches_sha256"],
        sources["passages_sha256"],
    ):
        raise SystemExit(
            f"{settings.data.search} does not hold the corpus the package was built from."
        )
    return paths, summary


def base_corpus(settings: Settings, live: Path) -> tuple[CorpusPaths, CorpusSummary, Path]:
    """Return the base: the corpus of the last package built, its summary and its vector index.

    Before the first package, the base is the corpus the service runs, with the
    vector index its package was built from.
    """
    found = load_base(live)
    if found is not None:
        paths, index = found
        return paths, summarize(paths), index
    paths, summary = deployed_corpus(settings)
    target_words = settings.passages.target_words
    return (
        paths,
        summary,
        index_path(settings.data.search, f"full-{target_words}", package_candidate(settings).name),
    )


async def fetch(
    settings: Settings, refresh: RefreshSettings, before: Manifest, today: date
) -> tuple[Manifest, list[DatasetCheck]]:
    """Ask for every session's size, fetch what changed, and say what each dataset did."""
    raw = refresh.dir / RAW_DIR
    manifest_path = refresh.dir / LIVE_MANIFEST_NAME
    sessions = sessions_between(settings.source.first_session, session_of(today))
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, follow_redirects=True) as client:
        sizes = await dataset_sizes(
            sessions,
            url_template=settings.source.dataset_url,
            client=client,
            throttle=HostThrottle(refresh.min_interval_s),
        )
        wanted = sessions_to_fetch(before, sizes)
        logger.info("Fetching %s", ", ".join(wanted))
        after = await fetch_datasets(
            wanted,
            url_template=settings.source.dataset_url,
            raw_dir=raw,
            known=before,
            client=client,
            force=True,
            today=today,
            concurrency=1,
            on_fetched=lambda current: write_manifest(current, manifest_path),
        )
    write_manifest(after, manifest_path)
    changed = set(changed_sessions(before, after))
    old = before.by_session()
    checks = [
        DatasetCheck(
            session=entry.session,
            bytes_before=old[entry.session].bytes if entry.session in old else None,
            bytes_now=entry.bytes,
            fetched=entry.session in wanted,
            changed=entry.session in changed,
        )
        for entry in after.files
    ]
    return after, checks


def run(settings: Settings) -> RefreshReport:
    """Fetch, build, pack, compare, price and index, and write the report."""
    refresh = refresh_settings(settings)
    live = refresh.dir
    raw = live / RAW_DIR
    reports = live / REPORTS_DIR
    manifest_path = live / LIVE_MANIFEST_NAME
    deployed, deployed_summary, _ = base_corpus(settings, live)
    if not manifest_path.is_file():
        base = load_manifest(settings.tracked.reports / MANIFEST_NAME)
        write_manifest(seed_datasets(base, settings.data.raw_anforanden, raw), manifest_path)
        logger.info(
            "The live datasets start from the %d measured ones, in %s", len(base.files), raw
        )
    before = load_manifest(manifest_path)
    verify_raw_files(before, raw)
    today = date.today()
    after, checks = asyncio.run(fetch(settings, refresh, before, today))
    for check in checks:
        if check.fetched:
            logger.info(
                "  %s: %s to %d bytes, %s",
                check.session,
                check.bytes_before,
                check.bytes_now,
                "changed" if check.changed else "the same bytes",
            )

    paths = CorpusPaths(speeches=live / SPEECHES_NAME, passages=live / PASSAGES_NAME)
    build = build_corpus(
        after,
        raw,
        paths.speeches,
        sessions=[entry.session for entry in after.files],
        first_session=settings.corpus.first_session,
    )
    write_report(build, reports / BUILD_REPORT_NAME)
    packed = build_passages(
        paths.speeches,
        paths.passages,
        settings.passages.target_words,
        settings.passages.trial_targets,
        CorpusTotals(speeches=build.speeches, paragraphs=build.paragraphs, words=build.words),
        build.inputs_sha256,
    )
    write_report(packed, reports / PASSAGES_REPORT_NAME)
    logger.info("%d speeches packed into %d passages", build.speeches, packed.passages)
    live_summary = summarize(paths)

    delta, needed = compare_corpora(deployed, paths)
    candidate = package_candidate(settings)
    if candidate.price_per_million_usd is None:
        raise SystemExit(f"{candidate.name} has no listed price.")
    inputs_name = f"{INPUTS_NAME}-{today.isoformat()}"
    inputs_dir = inputs_path(live, inputs_name)
    if inputs_dir.exists():
        shutil.rmtree(inputs_dir)
    texts_sha256 = None
    if needed:
        texts_sha256 = write_inputs(
            inputs_dir,
            inputs_name,
            settings.passages.target_words,
            needed,
            [],
            {
                SPEECHES_NAME: live_summary.speeches_sha256,
                PASSAGES_NAME: live_summary.passages_sha256,
            },
        ).texts_sha256
    billed = count_billed(
        (text for _, _, text in needed), load_tokenizer(settings.data.search, candidate)
    )
    vectors = VectorCost(
        model=candidate.model,
        tokenizer=f"{TOKENIZER_REPO}@{candidate.revision}",
        price_per_million_usd=candidate.price_per_million_usd,
        passages=billed.texts,
        tokens=billed.tokens,
        billed_tokens=billed.billed,
        cost_usd=billed.cost_usd(candidate.price_per_million_usd),
        cap_usd=refresh.cap_usd,
        inputs=inputs_name if needed else None,
        texts_sha256=texts_sha256,
    )

    analyzer = next(item for item in ANALYZERS if item.name == settings.answer.analyzer)
    lexical = build_lexical(paths, analyzer, lexical_dir(live, analyzer))
    report = RefreshReport(
        run_on=today,
        corpus_version=settings.corpus.version,
        datasets=tuple(checks),
        deployed=deployed_summary,
        live=live_summary,
        delta=delta,
        vectors=vectors,
        lexical=lexical,
    )
    write_report(report, reports / REPORT_NAME)
    write_report(report, reports / f"refresh-{today.isoformat()}.json")
    return report


def balance(settings: Settings, env_file: Path | None) -> None:
    """Log what the OpenRouter key has left, without the key."""
    key = load_openrouter_key(env_file or settings.data.search.parents[1] / ".env")
    account = openrouter_balance(key)
    logger.info(
        "OpenRouter: %.4f USD left of %.4f USD bought, %.4f USD used",
        account.left_usd,
        account.credits_usd,
        account.used_usd,
    )


def embed(settings: Settings, env_file: Path | None, paid: bool) -> None:
    """Embed the passages the last run listed, with the service's model, within the cap."""
    refresh = refresh_settings(settings)
    report = RefreshReport.model_validate_json(
        (refresh.dir / REPORTS_DIR / REPORT_NAME).read_text(encoding="utf-8")
    )
    if report.vectors.inputs is None:
        logger.info("The last run found no passage that needs a vector.")
        return
    if report.vectors.cost_usd > refresh.cap_usd:
        raise SystemExit(
            f"The vectors would cost {report.vectors.cost_usd:.4f} USD, "
            f"more than the cap of {refresh.cap_usd:.2f} USD."
        )
    if not paid:
        raise SystemExit(
            f"Embedding {report.vectors.passages} passages is a paid call of about "
            f"{report.vectors.cost_usd:.4f} USD. Pass --paid to make it."
        )
    inputs = read_inputs(inputs_path(refresh.dir, report.vectors.inputs))
    if inputs.manifest.texts_sha256 != report.vectors.texts_sha256:
        raise SystemExit("The input set is not the one the last run priced.")
    candidate = package_candidate(settings)
    embedder = build_embedder(
        candidate,
        key=load_openrouter_key(env_file or settings.data.search.parents[1] / ".env"),
        cap_usd=refresh.cap_usd,
        batch_inputs=settings.vectors.api_batch_inputs,
        concurrency=settings.vectors.api_concurrency,
    )
    directory = run_path(refresh.dir, report.vectors.inputs, candidate.name)
    manifest = embed_inputs(inputs, embedder, directory, settings.vectors.shard_rows)
    logger.info(
        "%d of %d shards, %.4f USD, in %s",
        len(manifest.shards),
        manifest.expected_shards,
        manifest.usage.cost_usd,
        directory,
    )


def load_step(name: str) -> ModuleType:
    """Import a pipeline step, whose file name is not a module name."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    if spec is None or spec.loader is None:
        raise SystemExit(f"Step {name} cannot be imported.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def as_packaged(settings: Settings, step: ModuleType) -> Callable[[Path], None]:
    """A check that a report is the one the service's package was built from.

    Step 08 asks that every report its settings come from is committed as it
    stands, which needs a checkout with git. A top-up builds a package of the
    same system, so it asks instead that each report hashes to the value the
    service's package recorded. That holds in a container without git too.
    """
    sources = json.loads(
        (settings.tracked.reports / PACKAGE_REPORT_NAME).read_text(encoding="utf-8")
    )["sources"]
    recorded = {
        TUNING_NAME: sources["bm25_tuning_sha256"],
        step.HYBRID_TUNING: sources["hybrid_tuning_sha256"],
        step.ANSWER_RUN: sources["answer_run_sha256"],
    }

    def check(path: Path) -> None:
        if not path.is_file():
            raise SystemExit(f"{path} does not exist.")
        expected = recorded.get(path.name)
        if expected is not None and text_sha256(path) != expected:
            raise SystemExit(f"{path.name} is not the report the service's package was built from.")

    return check


def package(settings: Settings) -> Path:
    """Build the service's package from the live corpus, and make that corpus the base.

    Returns:
        The package's directory.
    """
    refresh = refresh_settings(settings)
    live = refresh.dir
    report = RefreshReport.model_validate_json(
        (live / REPORTS_DIR / REPORT_NAME).read_text(encoding="utf-8")
    )
    paths = CorpusPaths(speeches=live / SPEECHES_NAME, passages=live / PASSAGES_NAME)
    live_summary = summarize(paths)
    if (live_summary.speeches_sha256, live_summary.passages_sha256) != (
        report.live.speeches_sha256,
        report.live.passages_sha256,
    ):
        raise SystemExit("The live corpus is not the one the last run compared and priced.")
    base, base_summary, base_index = base_corpus(settings, live)
    if base_summary.passages_sha256 != report.deployed.passages_sha256:
        raise SystemExit("The base has changed since the last run; run it again.")
    candidate = package_candidate(settings)
    run = None
    if report.vectors.inputs is not None:
        run = (
            run_path(live, report.vectors.inputs, candidate.name),
            inputs_path(live, report.vectors.inputs),
        )
    step = load_step("08_package_index")
    step.require_committed = as_packaged(settings, step)
    retrieval, embedding, answer, hashes, _, chunks, _ = step.configuration(settings)
    index_dir = index_path(live, f"full-{retrieval.target_words}", candidate.name)
    if index_dir.exists():
        shutil.rmtree(index_dir)
    assembled = assemble_vector_index(
        base,
        base_index,
        paths,
        run,
        index_dir,
        target_words=retrieval.target_words,
        providers=candidate.providers,
    )
    logger.info("%d vectors set in the order of the live passages", assembled.rows)
    out = live / step.PACKAGES_DIR / settings.service.package
    if out.exists():
        shutil.rmtree(out)
    manifest = build_package(
        out,
        name=settings.service.package,
        files=CorpusFiles.under(live, settings.tracked.reports / TUNING_NAME),
        vectors_from=index_dir,
        vectors=chunks,
        retrieval=retrieval,
        embedding=embedding,
        answer=answer,
        report_hashes=hashes,
    )
    _, digest = read_manifest(out)
    shutil.copyfile(out / PACKAGE_MANIFEST_NAME, live / REPORTS_DIR / PACKAGE_MANIFEST_NAME)
    promote_base(live, paths, index_dir, digest)
    size = sum(entry.bytes for entry in manifest.files.values())
    logger.info(
        "%d passages of %d speeches, %s to %s, %.2f GB; manifest %s, in %s",
        manifest.passages,
        manifest.speeches,
        manifest.first_date,
        manifest.last_date,
        size / 1e9,
        digest,
        out,
    )
    return out


def main() -> None:
    """Parse the command line and run one command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_root_argument(parser)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="Fetch, build, compare, price and index.")
    asking = commands.add_parser("balance", help="Ask OpenRouter what the key has left.")
    embedding = commands.add_parser("embed", help="Embed the passages the last run listed.")
    embedding.add_argument("--paid", action="store_true", help="Make the paid call.")
    commands.add_parser("package", help="Build the service's package from the live corpus.")
    for command in (asking, embedding):
        command.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args()

    configure_logging()
    settings = settings_from(args)
    if args.command == "balance":
        balance(settings, args.env_file)
        return
    if args.command == "embed":
        embed(settings, args.env_file, args.paid)
        return
    if args.command == "package":
        package(settings)
        return
    report = run(settings)
    delta = report.delta
    logger.info(
        "Live corpus: %d speeches, %d passages, the last speech of %s (the service's: %s)",
        report.live.speeches,
        report.live.passages,
        report.live.last_date,
        report.deployed.last_date,
    )
    logger.info(
        "Beside the service's corpus: speeches %d added, %d changed, %d removed; "
        "passages %d added, %d changed, %d removed",
        delta.speeches.added,
        delta.speeches.changed,
        delta.speeches.removed,
        delta.passages.added,
        delta.passages.changed,
        delta.passages.removed,
    )
    for session in delta.sessions:
        logger.info(
            "  %s: speeches +%d ~%d -%d, passages +%d ~%d -%d, %d new vectors",
            session.session,
            session.speeches.added,
            session.speeches.changed,
            session.speeches.removed,
            session.passages.added,
            session.passages.changed,
            session.passages.removed,
            session.new_vectors,
        )
    logger.info(
        "%d passages need a vector: %d billed tokens, %.4f USD (cap %.2f)",
        report.vectors.passages,
        report.vectors.billed_tokens,
        report.vectors.cost_usd,
        report.vectors.cap_usd,
    )


if __name__ == "__main__":
    main()
