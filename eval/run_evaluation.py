"""Run the full online pipeline on the evaluation set and report metrics.

Metrics (per question, then aggregated):

* retrieval hit@k        - a top-k passage comes from an expected disease
                           (answerable questions only);
* context precision      - share of *validated* passages that come from an
                           expected disease (metadata-based proxy for the
                           RAGAS context-precision metric);
* answer rate            - answerable questions that got a generated answer;
* correct refusal rate   - out-of-scope questions that were refused;
* false refusal rate     - answerable questions that were refused;
* error rate             - questions that ended in a system error;
* citation coverage      - generated answers whose cited [S#] ids are all
                           valid (enforced by the generator) and how many
                           distinct ids they cite.

Questions: the repository's 30-question set (``data/processed/30_questions.json``,
loaded by ``question_set.py``). Faithfulness is measured by
``ragas_evaluation.py``; the CSV includes an empty ``human_score_1_5`` column
to fill in by hand.

Outputs (in ``eval/results/``): ``eval_<model>.jsonl`` (full records),
``eval_<model>.csv`` (one row per question) and ``summary_<model>.md``.

Usage:
    venv/Scripts/python.exe eval/run_evaluation.py [--model llama3.1:8b] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import src.generation.generator as generator_module  # noqa: E402
from src.generation.generator import extract_citation_ids  # noqa: E402
from src.pipeline import answer_question  # noqa: E402
from question_set import load_questions  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def evaluate_one(item: dict, top_k: int) -> dict:
    """Run one question and compute its per-question metrics."""
    expected = set(item["expected_disease"])
    started = time.perf_counter()
    result = answer_question(item["question"], top_k=top_k)
    elapsed = time.perf_counter() - started

    retrieved_diseases = [p["metadata"].get("disease") for p in result.retrieved]
    validated = result.validation.validated_evidence if result.validation else []
    validated_diseases = [p["metadata"].get("disease") for p in validated]
    cited = sorted(extract_citation_ids(result.answer))

    return {
        "id": item["id"],
        "question": item["question"],
        "answerable": item["answerable"],
        "status": result.status,
        "evidence_status": result.evidence_status,
        "stage": result.stage,
        "error": result.error,
        "hit_at_k": any(d in expected for d in retrieved_diseases) if item["answerable"] else None,
        "context_precision": (
            sum(d in expected for d in validated_diseases) / len(validated_diseases)
            if validated_diseases and item["answerable"]
            else None
        ),
        "n_retrieved": len(result.retrieved),
        "n_validated": len(validated),
        "retrieved_diseases": retrieved_diseases,
        "min_distance": min((p["distance"] for p in result.retrieved), default=None),
        "cited_ids": cited,
        "seconds": round(elapsed, 2),
        "answer": result.answer,
    }


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def summarise(rows: list[dict]) -> dict:
    """Aggregate per-question rows into the comparison-table metrics."""
    answerable = [r for r in rows if r["answerable"]]
    out_of_scope = [r for r in rows if not r["answerable"]]
    precisions = [r["context_precision"] for r in answerable if r["context_precision"] is not None]
    generated = [r for r in rows if r["status"] == "generated"]
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "out_of_scope": len(out_of_scope),
        "retrieval_hit_at_k": _rate([r["hit_at_k"] for r in answerable]),
        "context_precision": sum(precisions) / len(precisions) if precisions else None,
        "answer_rate": _rate([r["status"] == "generated" for r in answerable]),
        "partial_rate": _rate([r["evidence_status"] == "PARTIAL" for r in answerable]),
        "false_refusal_rate": _rate([r["status"] == "refused" for r in answerable]),
        "correct_refusal_rate": _rate([r["status"] == "refused" for r in out_of_scope]),
        "overall_refusal_rate": _rate([r["status"] == "refused" for r in rows]),
        "error_rate": _rate([r["status"] == "error" for r in rows]),
        "mean_cited_sources": (
            sum(len(r["cited_ids"]) for r in generated) / len(generated) if generated else None
        ),
        "mean_seconds": sum(r["seconds"] for r in rows) / len(rows) if rows else None,
    }


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def write_outputs(rows: list[dict], summary: dict, model: str) -> None:
    """Write JSONL, CSV and a Markdown summary for one model."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", model)

    with (RESULTS_DIR / f"eval_{tag}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    columns = [
        "id", "question", "answerable", "status", "evidence_status", "hit_at_k",
        "context_precision", "n_validated", "cited_ids", "seconds", "error",
        "human_score_1_5", "answer",
    ]
    with (RESULTS_DIR / f"eval_{tag}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "cited_ids": " ".join(row["cited_ids"]), "human_score_1_5": ""})

    lines = [f"# Evaluation summary - {model}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {key} | {_fmt(value)} |" for key, value in summary.items()]
    lines += ["", "## Per question", "", "| id | status | evidence | hit@k | ctx prec | cited |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['status']} | {_fmt(r['evidence_status'])} | {_fmt(r['hit_at_k'])} "
            f"| {_fmt(r['context_precision'])} | {' '.join(r['cited_ids'])} |"
        )
    (RESULTS_DIR / f"summary_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=generator_module.OLLAMA_MODEL_NAME,
                        help="Ollama model name used for generation.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions.")
    args = parser.parse_args()

    generator_module.OLLAMA_MODEL_NAME = args.model
    questions = load_questions()[: args.limit]

    # Rows are appended to a partial file as they finish, so an interrupted
    # run resumes instead of starting over (delete the file to start fresh).
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    partial = RESULTS_DIR / f"eval_{re.sub(r'[^A-Za-z0-9_.-]', '_', args.model)}.partial.jsonl"
    done = {}
    if partial.exists():
        with partial.open(encoding="utf-8") as handle:
            done = {r["id"]: r for r in map(json.loads, filter(str.strip, handle))}
    with partial.open("a", encoding="utf-8") as handle:
        for item in questions:
            if item["id"] in done:
                continue
            row = evaluate_one(item, args.top_k)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            done[row["id"]] = row
            print(f"{row['id']}: {row['status']:9} {_fmt(row['evidence_status']):12} {row['seconds']}s", flush=True)

    rows = [done[item["id"]] for item in questions]
    summary = summarise(rows)
    write_outputs(rows, summary, args.model)
    partial.unlink()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
