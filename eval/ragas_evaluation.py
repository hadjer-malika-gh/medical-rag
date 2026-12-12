"""RAGAS faithfulness and context precision for the generated answers.

Reads the answers of one ``run_evaluation.py`` run
(``eval/results/runs/<run-name>/eval_<model>.jsonl``) and scores every
*generated* answer with two RAGAS metrics, computed by a
judge LLM:

* **faithfulness** - the judge splits the answer into atomic statements and
  checks each one against the evidence the generator was given (the
  validated passages, in [S#] order). Score = supported / total statements.
* **context precision** (RAGAS ``ContextPrecisionWithoutReference``) - for
  each of the top-k retrieved passages, in rank order, the judge decides
  whether it was useful for the answer; the score is the average precision
  of that ranking. No reference answers are needed.

Refusals and system errors have no answer to judge and are skipped; their
rates come from ``run_evaluation.py``.

The run stores the chunk IDs, not the passage texts: ``validated_chunk_ids``
(the evidence the generator saw, in [S#] order) and ``passages`` (all top-k
retrieved passages with their rank). The texts are looked up by ID in the
ChromaDB working copy, so the contexts are exactly the ones of that run and
no embedding or relevance model is loaded. The database guard runs first,
as in the other evaluation scripts.

Judge (any OpenAI-compatible chat API):
API keys are read only from environment variables, never from files.

* ``--judge-provider openai --judge-model gpt-4o-mini``: needs the
  ``OPENAI_API_KEY`` environment variable. Recommended: a whole run takes a
  few minutes and costs a few cents.
* ``--judge-provider groq --judge-model llama-3.3-70b-versatile``: free tier,
  needs ``GROQ_API_KEY``.
* ``--judge-provider ollama`` (default model ``llama3.1:8b``): fully local
  but impractical on a laptop CPU - about 10 minutes per judge call and ~7
  calls per answer. A model judging its own answers can also be lenient;
  always report the judge with the scores.

Scores are appended per question to ``ragas_<model>__<judge>.jsonl`` in the
run folder, so an interrupted run resumes where it stopped. A summary is
written next to it as ``ragas_summary_<model>__<judge>.md``.

Usage:
    $env:STETHOSCOPE_CHROMA_PATH = "data/chroma_db_work"
    venv/Scripts/python.exe eval/ragas_evaluation.py --run-name <run-name>
        [--model llama3.1:8b] [--judge-provider openai|groq|ollama]
        [--judge-model NAME] [--metrics faithfulness context_precision] [--limit N]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

RUNS_DIR = PROJECT_ROOT / "eval" / "results" / "runs"
# provider -> (base URL, API-key environment variable)
JUDGE_PROVIDERS = {
    "openai": (None, "AQ.Ab8RN6ISZvti0N6D04pUHkSUa1uS3bkIp_5EGnV9_zZN1NkiOA"),
    "groq": ("https://api.groq.com/openai/v1", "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"),
    "ollama": ("http://localhost:11434/v1", None),
}
DEFAULT_JUDGE_MODELS = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.1:8b",
}
JUDGE_HELP = (
    "judge LLM provider: openai (needs OPENAI_API_KEY, default model gpt-4o-mini), "
    "groq (needs GROQ_API_KEY, default model llama-3.3-70b-versatile) or "
    "ollama (local, no key, default model llama3.1:8b; very slow on CPU)"
)
# Fields of a run row that are needed to rebuild the RAGAS contexts.
REQUIRED_RUN_FIELDS = ("id", "question", "status", "answer", "validated_chunk_ids", "passages")

_CITATION = re.compile(r"\s*\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\](?:\s*,\s*(?=\[))?")


def _slug(name: str) -> str:
    """Make a model name safe for use in a file name."""
    return name.replace(":", "_").replace("/", "_")


def clean_answer(answer: str) -> str:
    """Drop the app-built Sources block and the [S#] markers.

    The Sources block is metadata written by the application, not a claim by
    the model, so it must not be split into statements and judged.
    """
    head, _, _ = answer.partition("\n\nSources:")
    return _CITATION.sub("", head).strip()


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON Lines file, returning an empty list if it does not exist."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def context_ids(record: dict) -> dict[str, list[str]]:
    """Return the chunk IDs of a run row's contexts.

    ``validated`` keeps the order the generator saw ([S1], [S2], ...);
    ``retrieved`` lists all top-k passages by rank.
    """
    passages = sorted(record["passages"], key=lambda passage: passage["rank"])
    return {
        "validated": list(record["validated_chunk_ids"]),
        "retrieved": [passage["chunk_id"] for passage in passages],
    }


def check_run_fields(records: list[dict], path: Path) -> None:
    """Stop with a clear message if run rows lack the fields needed for RAGAS."""
    missing = sorted({field for record in records for field in REQUIRED_RUN_FIELDS if field not in record})
    if missing:
        raise SystemExit(
            f"STOP: {path} does not store {', '.join(missing)}; the RAGAS contexts "
            "cannot be rebuilt from this run. Re-run run_evaluation.py to create a run that does."
        )
    for record in records:
        if any("chunk_id" not in p or "rank" not in p for p in record["passages"]):
            raise SystemExit(f"STOP: {path} row {record['id']} has passages without chunk_id or rank.")


def texts_by_id(collection, chunk_ids: list[str]) -> dict[str, str]:
    """Look up passage texts by chunk ID; stop if any ID is not in the database."""
    unique_ids = list(dict.fromkeys(chunk_ids))
    found = collection.get(ids=unique_ids, include=["documents"])
    texts = dict(zip(found["ids"], found["documents"]))
    missing = [chunk_id for chunk_id in unique_ids if not texts.get(chunk_id)]
    if missing:
        raise SystemExit(
            f"STOP: {len(missing)} chunk ID(s) of this run are not in the database, "
            f"for example {missing[0]}."
        )
    return texts


def build_contexts(records: list[dict], texts: dict[str, str]) -> dict[str, dict[str, list[str]]]:
    """Return id -> {"retrieved": [...], "validated": [...]} passage texts for each row."""
    contexts = {}
    for record in records:
        ids = context_ids(record)
        contexts[record["id"]] = {name: [texts[chunk_id] for chunk_id in ids[name]] for name in ids}
    return contexts


def make_judge(provider: str, model: str, timeout: float):
    """Instructor-based RAGAS LLM for an OpenAI-compatible endpoint."""
    import instructor
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    base_url, key_env = JUDGE_PROVIDERS[provider]
    api_key = os.environ.get(key_env) if key_env else "ollama"
    if not api_key:
        raise SystemExit(f"Set the {key_env} environment variable first.")
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
    return llm_factory(
        model,
        client=client,
        mode=instructor.Mode.JSON_SCHEMA if provider == "ollama" else instructor.Mode.JSON,
        temperature=0.0,
        max_tokens=1024,
    )


async def score_one(metrics: dict, question: str, answer: str, contexts: dict) -> dict:
    """Score one answer; a metric that fails is recorded as null with its error."""
    scores: dict = {}
    inputs = {
        "faithfulness": contexts["validated"],
        "context_precision": contexts["retrieved"],
    }
    for name, metric in metrics.items():
        if metric is None:  # metric not selected with --metrics
            scores[name] = None
            scores[f"{name}_seconds"] = 0.0
            continue
        started = time.perf_counter()
        try:
            result = await metric.ascore(
                user_input=question, response=answer, retrieved_contexts=inputs[name]
            )
            value = float(result.value)
            scores[name] = None if math.isnan(value) else round(value, 4)
        except Exception as error:  # noqa: BLE001 - judge failures are data
            scores[name] = None
            scores[f"{name}_error"] = f"{type(error).__name__}: {error}"[:500]
        scores[f"{name}_seconds"] = round(time.perf_counter() - started, 1)
    return scores


def _mean(values: list) -> str:
    """Return the mean of the non-missing values with two decimals, or "n/a"."""
    values = [v for v in values if v is not None]
    return f"{statistics.mean(values):.2f}" if values else "n/a"


def write_summary(path: Path, rows: list[dict], model: str, judge: str, n_skipped: int) -> None:
    """Write the Markdown summary of the RAGAS scores."""
    faith = [r["faithfulness"] for r in rows]
    precision = [r["context_precision"] for r in rows]
    # A metric that ran (seconds > 0) but has no value failed; skipped ones did not run.
    failed = sum(
        1
        for r in rows
        if any(r[m] is None and r[f"{m}_seconds"] > 0 for m in ("faithfulness", "context_precision"))
    )
    lines = [
        f"# RAGAS evaluation - generator `{model}`, judge `{judge}`",
        "",
        f"Generated answers scored: {len(rows)} "
        f"(refusals and errors skipped: {n_skipped}; rows with a failed metric: {failed})",
        "",
        "| Metric | Mean | Scored |",
        "|---|---|---|",
        f"| Faithfulness | {_mean(faith)} | {sum(v is not None for v in faith)} |",
        f"| Context precision (without reference) | {_mean(precision)} "
        f"| {sum(v is not None for v in precision)} |",
        "",
        "## Lowest faithfulness",
        "",
        "| ID | Faithfulness | Context precision | Question |",
        "|---|---|---|---|",
    ]
    worst = sorted(
        (r for r in rows if r["faithfulness"] is not None), key=lambda r: r["faithfulness"]
    )[:5]
    for r in worst:
        lines.append(
            f"| {r['id']} | {r['faithfulness']:.2f} | {r['context_precision']} | {r['question']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main_async(args: argparse.Namespace) -> None:
    """Score the generated answers of a run with the chosen RAGAS metrics and judge."""
    from ragas.metrics.collections import ContextPrecisionWithoutReference, Faithfulness

    run_dir = RUNS_DIR / args.run_name
    if not run_dir.is_dir():
        raise SystemExit(f"STOP: run folder not found: {run_dir}")
    args.model = args.model or _run_model(run_dir)
    eval_path = run_dir / f"eval_{_slug(args.model)}.jsonl"
    records = read_jsonl(eval_path)
    if not records:
        raise SystemExit(f"No answers found: run run_evaluation.py first ({eval_path}).")
    check_run_fields(records, eval_path)
    generated = [r for r in records if r["status"] == "generated"]
    n_skipped = len(records) - len(generated)
    if args.limit:
        generated = generated[: args.limit]

    # The database guard runs before anything that can open ChromaDB.
    from db_guard import require_working_copy

    require_working_copy()
    from src.retrieval.database.vector_store import get_collection

    all_ids = [chunk_id for r in generated for ids in context_ids(r).values() for chunk_id in ids]
    contexts = build_contexts(generated, texts_by_id(get_collection(), all_ids))

    args.judge_model = args.judge_model or DEFAULT_JUDGE_MODELS[args.judge_provider]
    judge_name = f"{args.judge_provider}_{_slug(args.judge_model)}{args.output_suffix}"
    out_path = run_dir / f"ragas_{_slug(args.model)}__{judge_name}.jsonl"
    done = {row["id"]: row for row in read_jsonl(out_path)}

    llm = make_judge(args.judge_provider, args.judge_model, args.timeout)
    metrics = {
        "faithfulness": Faithfulness(llm=llm) if "faithfulness" in args.metrics else None,
        "context_precision": (
            ContextPrecisionWithoutReference(llm=llm)
            if "context_precision" in args.metrics
            else None
        ),
    }

    with out_path.open("a", encoding="utf-8") as handle:
        for index, record in enumerate(generated, start=1):
            if record["id"] in done:
                continue
            answer = clean_answer(record["answer"])
            scores = await score_one(metrics, record["question"], answer, contexts[record["id"]])
            row = {"id": record["id"], "question": record["question"], **scores}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            done[record["id"]] = row
            print(
                f"[{index}/{len(generated)}] {record['id']} "
                f"faithfulness={row['faithfulness']} "
                f"context_precision={row['context_precision']} "
                f"({row['faithfulness_seconds'] + row['context_precision_seconds']:.0f}s)",
                flush=True,
            )

    rows = [done[r["id"]] for r in generated if r["id"] in done]
    summary_path = run_dir / f"ragas_summary_{_slug(args.model)}__{judge_name}.md"
    write_summary(summary_path, rows, args.model, f"{args.judge_provider}:{args.judge_model}", n_skipped)
    print(summary_path.read_text(encoding="utf-8"))


def _run_model(run_dir: Path) -> str:
    """Return the generator model recorded in the run's run_config.json, or llama3.1:8b."""
    config_path = run_dir / "run_config.json"
    if config_path.is_file():
        return json.loads(config_path.read_text(encoding="utf-8")).get("model") or "llama3.1:8b"
    return "llama3.1:8b"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the RAGAS evaluation."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--run-name",
        required=True,
        help="folder under eval/results/runs/ whose answers to score",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="generator whose answers to score (default: the model in the run's run_config.json)",
    )
    parser.add_argument(
        "--judge-provider", choices=sorted(JUDGE_PROVIDERS), default="openai", help=JUDGE_HELP
    )
    parser.add_argument("--judge-model", default=None, help="default depends on the provider")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=["faithfulness", "context_precision"],
        default=["faithfulness", "context_precision"],
    )
    parser.add_argument("--limit", type=int, default=0, help="score only the first N answers")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per judge call")
    parser.add_argument(
        "--output-suffix", default="", help="text added to the output file names (to keep earlier scores)"
    )
    return parser


def main() -> None:
    """Parse the command-line options and run the RAGAS evaluation."""
    asyncio.run(main_async(build_parser().parse_args()))


if __name__ == "__main__":
    main()
