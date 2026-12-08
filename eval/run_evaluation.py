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

Every record also explains the decision: validation outcome, requested /
covered / missing aspects with their aspect queries, every retrieved passage
(distance, MedCPT question and aspect scores, kept or the exact rejection
reason), whether an answer was generated or refused, the citation-check
outcome and error details.

Questions: the repository's 30-question set (``data/processed/30_questions.json``,
loaded by ``question_set.py``). Faithfulness is measured by
``ragas_evaluation.py``; the CSV includes an empty ``human_score_1_5`` column
to fill in by hand.

Outputs: each run gets its own folder ``eval/results/runs/<run-name>/`` with
``eval_<model>.jsonl`` (full records), ``eval_<model>.csv``,
``summary_<model>.md`` and ``run_config.json``. Earlier results are never
overwritten: the script stops if the run folder already holds final outputs.
An interrupted run resumes when started again with the same ``--run-name``.

Database: the script stops unless ``STETHOSCOPE_CHROMA_PATH`` points to the
working copy ``data/chroma_db_work`` (see ``db_guard.py``).

Usage (PowerShell):
    $env:STETHOSCOPE_CHROMA_PATH = "data\\chroma_db_work"
    venv\\Scripts\\python.exe eval\\run_evaluation.py [--model llama3.1:8b]
        [--ids Q04 Q09] [--limit N] [--run-name NAME]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
RUNS_DIR = RESULTS_DIR / "runs"

# Error texts produced by the generator's citation check (generator.py).
_NO_CITATION_TEXT = "did not include an inline evidence citation"
_UNKNOWN_ID_TEXT = "cited unknown evidence ID"


def _slug(text: str) -> str:
    """Replace characters that are not safe in file names with underscores."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)


def citation_check(status: str, stage: str, error: str | None) -> str:
    """Classify the citation-validation outcome of one pipeline result.

    ``passed`` (answer generated, citations valid), ``no_citation`` or
    ``unknown_ids`` (generator rejected the answer), ``not_applicable``
    (refused, or failed before generation) and ``error`` (another
    generation failure, e.g. Ollama unreachable).
    """
    if status == "generated":
        return "passed"
    if status != "error" or stage != "generation":
        return "not_applicable"
    if error and _NO_CITATION_TEXT in error:
        return "no_citation"
    if error and _UNKNOWN_ID_TEXT in error:
        return "unknown_ids"
    return "error"


def body_citation_ids(answer: str) -> list[str]:
    """Evidence IDs cited in the answer text itself.

    The generator appends a "Sources:" list of every evidence passage it was
    given; IDs in that list are not citations and are excluded here.
    """
    from src.generation.generator import _remove_model_sources_section, extract_citation_ids

    return sorted(extract_citation_ids(_remove_model_sources_section(answer)))


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_NOTICE_PREFIX = "Not answered from the available documents:"
# Sentence the prompt asks the model to write for a part of the question the
# passages do not cover (system prompt rule 10). It states a gap, not a fact.
_GAP_PREFIX = "The available documents do not"


def gap_statements(answer: str) -> list[str]:
    """Sentences in which the model says a part of the question is not covered."""
    from src.generation.generator import _remove_model_sources_section

    body = _remove_model_sources_section(answer)
    found = []
    for line in body.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        found.extend(s for s in _SENTENCE_SPLIT.split(line) if s.startswith(_GAP_PREFIX))
    return found


def uncited_statements(answer: str) -> list[str]:
    """Answer sentences or bullets that carry no [S#] citation (measurement only).

    Ignores the Sources list, the application's missing-aspect notice, the
    model's "The available documents do not describe ..." gap sentences,
    headings (lines ending with ':') and fragments under four words. The
    generator does not reject on this; it is reported for review.
    """
    from src.generation.generator import _remove_model_sources_section, extract_citation_ids

    body = _remove_model_sources_section(answer)
    found = []
    for line in body.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line or line.startswith(_NOTICE_PREFIX) or line.endswith(":"):
            continue
        for sentence in _SENTENCE_SPLIT.split(line):
            if sentence.startswith(_GAP_PREFIX):
                continue
            if len(sentence.split()) >= 4 and not extract_citation_ids(sentence):
                found.append(sentence)
    return found


def passage_details(retrieved: list[dict], validation) -> list[dict]:
    """Explain every retrieved passage: scores, kept, exact rejection reason."""
    kept = set()
    reasons: dict[str, str] = {}
    q_scores: dict[str, float] = {}
    a_scores: dict[str, dict[str, float]] = {}
    if validation is not None:
        kept = {p["chunk_id"] for p in validation.validated_evidence}
        reasons = {r["chunk_id"]: r["reason"] for r in validation.rejected_passages}
        q_scores = validation.relevance_scores
        a_scores = validation.aspect_scores
    details = []
    for rank, passage in enumerate(retrieved, start=1):
        chunk_id = passage["chunk_id"]
        meta = passage.get("metadata") or {}
        q_score = q_scores.get(chunk_id)
        distance = passage.get("distance")
        details.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "disease": meta.get("disease"),
                "source": meta.get("source"),
                "page": meta.get("page"),
                "distance": None if distance is None else round(float(distance), 4),
                "medcpt_question_score": None if q_score is None else round(q_score, 3),
                "medcpt_aspect_scores": {
                    a: round(s, 3) for a, s in a_scores.get(chunk_id, {}).items()
                },
                "kept": chunk_id in kept,
                "rejection_reason": None
                if chunk_id in kept
                else reasons.get(chunk_id, "not_validated" if validation is None else None),
            }
        )
    return details


def evaluate_one(item: dict, top_k: int) -> dict:
    """Run one question and compute its per-question metrics and explanation."""
    from src.pipeline import answer_question
    from src.validation.aspects import aspect_query

    expected = set(item["expected_disease"])
    started = time.perf_counter()
    result = answer_question(item["question"], top_k=top_k)
    elapsed = time.perf_counter() - started

    validation = result.validation
    retrieved_diseases = [p["metadata"].get("disease") for p in result.retrieved]
    validated = validation.validated_evidence if validation else []
    validated_diseases = [p["metadata"].get("disease") for p in validated]
    cited = body_citation_ids(result.answer)
    requested = list(validation.requested_aspects) if validation else []

    return {
        "id": item["id"],
        "question": item["question"],
        "answerable": item["answerable"],
        "status": result.status,
        "evidence_status": result.evidence_status,
        "outcome": validation.outcome if validation else None,
        "stage": result.stage,
        "error": result.error,
        "citation_check": citation_check(result.status, result.stage, result.error),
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
        "requested_aspects": requested,
        "covered_aspects": list(validation.covered_aspects) if validation else [],
        "missing_aspects": list(validation.missing_aspects) if validation else [],
        "aspect_queries": {a: aspect_query(item["question"], a) for a in requested},
        "validated_chunk_ids": [p["chunk_id"] for p in validated],
        "passages": passage_details(result.retrieved, validation),
        "cited_ids": cited,
        "seconds": round(elapsed, 2),
        "timings": {k: round(v, 2) for k, v in result.timings.items()},
        "generation_attempts": result.generation.attempts if result.generation else 0,
        "first_attempt_error": result.generation.first_attempt_error if result.generation else None,
        "first_attempt_output": result.generation.first_attempt_output if result.generation else None,
        "missing_aspects_notice": _NOTICE_PREFIX in result.answer,
        "uncited_statements": uncited_statements(result.answer) if result.status == "generated" else [],
        "gap_statements": gap_statements(result.answer) if result.status == "generated" else [],
        "answer": result.answer,
    }


def _rate(values: list[bool]) -> float | None:
    """Return the share of True values, or None for an empty list."""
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
        "retried_answers": sum(r.get("generation_attempts", 0) > 1 for r in rows),
        "answers_with_uncited_statements": sum(bool(r.get("uncited_statements")) for r in generated),
        "citation_failures": sum(
            r.get("citation_check") in ("no_citation", "unknown_ids") for r in rows
        ),
    }


def _fmt(value) -> str:
    """Format a value for the summary: floats with two decimals, None as "n/a"."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def write_outputs(rows: list[dict], summary: dict, model: str, out_dir: Path) -> None:
    """Write JSONL, CSV and a Markdown summary for one model into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = _slug(model)

    with (out_dir / f"eval_{tag}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    columns = [
        "id", "question", "answerable", "status", "evidence_status", "outcome",
        "requested_aspects", "covered_aspects", "missing_aspects", "hit_at_k",
        "context_precision", "n_validated", "rejections", "citation_check", "generation_attempts",
        "n_uncited_statements", "cited_ids",
        "seconds", "error", "human_score_1_5", "answer",
    ]
    with (out_dir / f"eval_{tag}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "requested_aspects": " ".join(row["requested_aspects"]),
                    "covered_aspects": " ".join(row["covered_aspects"]),
                    "missing_aspects": " ".join(row["missing_aspects"]),
                    "rejections": " ".join(
                        f"{p['rank']}:{p['rejection_reason']}" for p in row["passages"] if not p["kept"]
                    ),
                    "cited_ids": " ".join(row["cited_ids"]),
                    "n_uncited_statements": len(row.get("uncited_statements", [])),
                    "human_score_1_5": "",
                }
            )

    lines = [f"# Evaluation summary - {model}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {key} | {_fmt(value)} |" for key, value in summary.items()]
    lines += [
        "", "## Per question", "",
        "| id | status | evidence | outcome | covered | missing | kept | citation | attempts | uncited | hit@k | ctx prec |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['status']} | {_fmt(r['evidence_status'])} | {_fmt(r['outcome'])} "
            f"| {' '.join(r['covered_aspects']) or '-'} | {' '.join(r['missing_aspects']) or '-'} "
            f"| {r['n_validated']}/{r['n_retrieved']} | {r['citation_check']} "
            f"| {r.get('generation_attempts', 0)} | {len(r.get('uncited_statements', []))} "
            f"| {_fmt(r['hit_at_k'])} | {_fmt(r['context_precision'])} |"
        )
    (out_dir / f"summary_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the question set through the pipeline and write the run's results and summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="Model name for the active provider (STETHOSCOPE_LLM_PROVIDER, default ollama).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions.")
    parser.add_argument("--ids", nargs="+", default=None, help="Only these question ids (e.g. Q04 Q09).")
    parser.add_argument("--run-name", default=None, help="Run folder name (default: timestamp_model).")
    args = parser.parse_args()

    # The database guard runs before anything that can open ChromaDB.
    from db_guard import require_working_copy

    database = require_working_copy()

    import src.generation.generator as generator_module
    from question_set import load_questions
    from src.validation.config import MAX_CHROMA_DISTANCE, MEDCPT_RELEVANCE_THRESHOLD

    provider, default_model = generator_module.active_llm()
    model = args.model or default_model
    generator_module.LLM_MODEL_NAME = model

    questions = load_questions()
    if args.ids:
        by_id = {q["id"]: q for q in questions}
        unknown = [qid for qid in args.ids if qid not in by_id]
        if unknown:
            raise SystemExit(f"Unknown question id(s): {', '.join(unknown)}")
        questions = [by_id[qid] for qid in args.ids]
    questions = questions[: args.limit]

    run_name = args.run_name or f"{datetime.now():%Y%m%d_%H%M%S}_{_slug(model)}"
    out_dir = RUNS_DIR / _slug(run_name)
    tag = _slug(model)
    if (out_dir / f"eval_{tag}.jsonl").exists():
        raise SystemExit(f"STOP: {out_dir} already holds results; choose another --run-name.")
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "run_name": run_name,
        "started": datetime.now().isoformat(timespec="seconds"),
        "provider": provider,
        "model": model,
        "temperature": generator_module.GENERATION_TEMPERATURE,
        "max_answer_tokens": generator_module.MAX_ANSWER_TOKENS,
        "top_k": args.top_k,
        "max_distance": MAX_CHROMA_DISTANCE,
        "medcpt_threshold": MEDCPT_RELEVANCE_THRESHOLD,
        "database": str(database),
        "question_ids": [q["id"] for q in questions],
    }
    config_path = out_dir / "run_config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Rows are appended to a partial file as they finish, so an interrupted
    # run resumes when restarted with the same --run-name.
    partial = out_dir / f"eval_{tag}.partial.jsonl"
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
            print(
                f"{row['id']}: {row['status']:9} {_fmt(row['evidence_status']):12} "
                f"kept={row['n_validated']} citation={row['citation_check']} {row['seconds']}s",
                flush=True,
            )

    rows = [done[item["id"]] for item in questions]
    summary = summarise(rows)
    write_outputs(rows, summary, model, out_dir)
    partial.unlink()
    print(f"Wrote {out_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
