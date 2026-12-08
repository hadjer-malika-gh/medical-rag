"""RAGAS faithfulness and context precision for the generated answers.

Reads the answers produced by ``run_evaluation.py`` (``eval_<model>.jsonl``)
and scores every *generated* answer with two RAGAS metrics, computed by a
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

The contexts are not stored in ``eval_<model>.jsonl``, so they are rebuilt by
re-running embedding, retrieval and validation (deterministic, no
generation) and cached in ``ragas_contexts.jsonl``.

Judge (any OpenAI-compatible chat API):
* ``--judge-provider openai --judge-model gpt-4o-mini``: needs the
  ``OPENAI_API_KEY`` environment variable. Recommended: a whole run takes a
  few minutes and costs a few cents.
* ``--judge-provider groq --judge-model llama-3.3-70b-versatile``: free tier,
  needs ``GROQ_API_KEY``.
* ``--judge-provider ollama`` (default model ``llama3.1:8b``): fully local
  but impractical on a laptop CPU - about 10 minutes per judge call and ~7
  calls per answer. A model judging its own answers can also be lenient;
  always report the judge with the scores.

Scores are appended per question to ``ragas_<model>__<judge>.jsonl``, so an
interrupted run resumes where it stopped. A summary is written to
``ragas_summary_<model>__<judge>.md``.

Usage:
    venv/Scripts/python.exe eval/ragas_evaluation.py [--model llama3.1:8b]
        [--judge-provider openai|groq|ollama] [--judge-model NAME]
        [--metrics faithfulness context_precision] [--limit N]
"""

from __future__ import annotations

import argparse
import asyncio
import gc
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

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
CONTEXTS_PATH = RESULTS_DIR / "ragas_contexts.jsonl"
# provider -> (base URL, API-key environment variable)
JUDGE_PROVIDERS = {
    "openai": (None, "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}
DEFAULT_JUDGE_MODELS = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.1:8b",
}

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


def build_contexts(questions: list[str], top_k: int) -> dict[str, dict]:
    """Rebuild retrieved and validated passages for each question (cached).

    Returns a mapping question -> {"retrieved": [...], "validated": [...]},
    each a list of passage texts in the order the pipeline used them.
    """
    cached = {row["question"]: row for row in read_jsonl(CONTEXTS_PATH)}
    missing = [q for q in questions if q not in cached]
    if missing:
        from src.retrieval.embedding.query_embedder import embed_question
        from src.retrieval.retrieval import retrieve_documents
        from src.validation.validator import validate_evidence

        print(f"Rebuilding contexts for {len(missing)} question(s)...")
        with CONTEXTS_PATH.open("a", encoding="utf-8") as handle:
            for question in missing:
                retrieved = retrieve_documents(embed_question(question), top_k=top_k)
                validation = validate_evidence(question, retrieved)
                row = {
                    "question": question,
                    "retrieved": [p["text"] for p in retrieved],
                    "validated": [p["text"] for p in validation.validated_evidence],
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                cached[question] = row
        # Free BGE-M3 / MedCPT before the judge model needs the memory.
        gc.collect()
    return cached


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

    run_dir = RESULTS_DIR / "runs" / args.run_name if args.run_name else RESULTS_DIR
    eval_path = run_dir / f"eval_{_slug(args.model)}.jsonl"
    records = read_jsonl(eval_path)
    if not records:
        raise SystemExit(f"No answers found: run run_evaluation.py first ({eval_path}).")
    generated = [r for r in records if r["status"] == "generated"]
    n_skipped = len(records) - len(generated)
    if args.limit:
        generated = generated[: args.limit]

    contexts = build_contexts([r["question"] for r in generated], args.top_k)

    args.judge_model = args.judge_model or DEFAULT_JUDGE_MODELS[args.judge_provider]
    judge_name = f"{args.judge_provider}_{_slug(args.judge_model)}{args.output_suffix}"
    out_path = RESULTS_DIR / f"ragas_{_slug(args.model)}__{judge_name}.jsonl"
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
            scores = await score_one(
                metrics, record["question"], answer, contexts[record["question"]]
            )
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
    summary_path = RESULTS_DIR / f"ragas_summary_{_slug(args.model)}__{judge_name}.md"
    write_summary(summary_path, rows, args.model, f"{args.judge_provider}:{args.judge_model}", n_skipped)
    print(summary_path.read_text(encoding="utf-8"))


def main() -> None:
    """Parse the command-line options and run the RAGAS evaluation."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="llama3.1:8b", help="generator whose answers to score")
    parser.add_argument("--judge-provider", choices=sorted(JUDGE_PROVIDERS), default="openai")
    parser.add_argument("--judge-model", default=None, help="default depends on the provider")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=["faithfulness", "context_precision"],
        default=["faithfulness", "context_precision"],
    )
    parser.add_argument("--run-name", default=None, help="folder under eval/results/runs/ to score")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N answers")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per judge call")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
