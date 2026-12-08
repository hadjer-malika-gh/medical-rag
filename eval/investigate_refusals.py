"""Read-only diagnosis of false refusals and citation errors (Phase 2).

For each selected question the script runs the *existing* pipeline stages
(BGE-M3 embedding, ChromaDB top-5, ``validate_evidence`` with the configured
thresholds) and records why every passage was kept or rejected. It changes no
threshold and no logic: it only calls the production functions and reads the
``ValidationResult`` they return.

With ``--generation`` it also reproduces the generation step for the
citation-error questions: it builds the prompt exactly as ``generate_answer``
does and calls Ollama ``--repeats`` times, keeping the raw model output that
``generate_answer`` discards when the citation check fails.

Database protection: the script refuses to run unless
``STETHOSCOPE_CHROMA_PATH`` points to ``data/chroma_db_work`` (the working
copy). The original ``data/chroma_db`` is never opened.

Usage (PowerShell):
    $env:STETHOSCOPE_CHROMA_PATH = "data\\chroma_db_work"
    venv\\Scripts\\python.exe eval\\investigate_refusals.py [--generation] [--repeats 2]

Output: ``eval/results/refusal_investigation.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKING_COPY = (PROJECT_ROOT / "data" / "chroma_db_work").resolve()
ORIGINAL = (PROJECT_ROOT / "data" / "chroma_db").resolve()
OUTPUT_PATH = PROJECT_ROOT / "eval" / "results" / "refusal_investigation.json"

FALSE_REFUSALS = ["Q04", "Q09", "Q13", "Q15", "Q26", "Q29"]
# Answered questions with a similar shape (two-part questions, same kind of
# disease area) used as a comparison.
CONTROLS = ["Q03", "Q08", "Q14"]
CITATION_ERRORS = ["Q20", "Q28"]

# Citation-like forms the validator does NOT accept, to see what the model wrote.
ALTERNATIVE_CITATION_FORMS = {
    "parenthesised (S1)": r"\(\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\)",
    "bare S1 (no brackets)": r"(?<![\[\w])S\d+(?![\w\]])",
    "numeric [1]": r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]",
    "[Source 1] / [Evidence 1]": r"\[\s*(?:source|evidence|passage)\s*\d+\s*\]",
    "range [S1-S3]": r"\[\s*S\d+\s*[-–]\s*S?\d+\s*\]",
}


def guard_database_path() -> None:
    """Stop unless the pipeline is configured to use the working copy."""
    sys.path.insert(0, str(PROJECT_ROOT / "eval"))
    from db_guard import require_working_copy

    require_working_copy()


def diagnose(item: dict, top_k: int) -> dict:
    """Run embedding, retrieval and validation; explain every passage."""
    from src.retrieval.embedding.query_embedder import embed_question
    from src.retrieval.retrieval import retrieve_documents
    from src.validation.aspects import aspect_query, detect_aspects, passage_mentions_aspect
    from src.validation.config import MAX_CHROMA_DISTANCE, MEDCPT_RELEVANCE_THRESHOLD
    from src.validation.validator import validate_evidence

    question = item["question"]
    retrieved = retrieve_documents(embed_question(question), top_k=top_k)
    result = validate_evidence(question, retrieved)

    requested = detect_aspects(question)
    kept = {p["chunk_id"] for p in result.validated_evidence}
    reasons = {r["chunk_id"]: r["reason"] for r in result.rejected_passages}
    expected = set(item["expected_disease"])

    passages = []
    for rank, passage in enumerate(retrieved, start=1):
        chunk_id = passage["chunk_id"]
        meta = passage.get("metadata") or {}
        q_score = result.relevance_scores.get(chunk_id)
        a_scores = result.aspect_scores.get(chunk_id, {})
        passages.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "source": meta.get("source"),
                "source_type": meta.get("source_type"),
                "page": meta.get("page"),
                "disease": meta.get("disease"),
                "expected_disease": meta.get("disease") in expected,
                "distance": round(float(passage["distance"]), 4),
                "passes_distance": float(passage["distance"]) <= MAX_CHROMA_DISTANCE,
                "medcpt_question_score": None if q_score is None else round(q_score, 3),
                "passes_medcpt_question": None if q_score is None else q_score >= MEDCPT_RELEVANCE_THRESHOLD,
                "aspect_cues_present": [a for a in requested if passage_mentions_aspect(passage["text"], a)],
                "medcpt_aspect_scores": {a: round(s, 3) for a, s in a_scores.items()},
                "supports_aspects": [
                    a for a, s in a_scores.items() if s >= MEDCPT_RELEVANCE_THRESHOLD
                ],
                "kept": chunk_id in kept,
                "rejection_reason": None if chunk_id in kept else reasons.get(chunk_id),
                "text_excerpt": passage["text"].strip().replace("\n", " ")[:300],
            }
        )

    return {
        "id": item["id"],
        "question": question,
        "expected_disease": item["expected_disease"],
        "requested_aspects": list(requested),
        "aspect_queries": {a: aspect_query(question, a) for a in requested},
        "evidence_status": result.evidence_status,
        "outcome": result.outcome,
        "covered_aspects": list(result.covered_aspects),
        "missing_aspects": list(result.missing_aspects),
        "n_kept": len(kept),
        "passages": passages,
        "_validated": result.validated_evidence,  # used by --generation, dropped from JSON
    }


def reproduce_generation(record: dict, repeats: int) -> dict:
    """Rebuild the exact generation prompt and keep the raw model output."""
    from src.generation import generator as gen
    from src.generation.prompt import SYSTEM_PROMPT, build_user_prompt

    passages, _, _ = gen._prepare_evidence(record["_validated"])
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(record["question"], passages, record["evidence_status"])},
    ]
    runs = []
    for attempt in range(1, repeats + 1):
        started = time.perf_counter()
        raw = gen._chat(messages) or ""
        answer = gen._remove_model_sources_section(raw)
        cited = sorted(gen.extract_citation_ids(answer))
        runs.append(
            {
                "attempt": attempt,
                "seconds": round(time.perf_counter() - started, 1),
                "raw_output": raw,
                "accepted_citation_ids": cited,
                "would_pass_citation_check": bool(cited)
                and not (set(cited) - {pid for pid, _ in passages}),
                "alternative_citation_forms": {
                    name: re.findall(pattern, answer, flags=re.IGNORECASE)
                    for name, pattern in ALTERNATIVE_CITATION_FORMS.items()
                    if re.search(pattern, answer, flags=re.IGNORECASE)
                },
                "words": len(answer.split()),
            }
        )
        print(f"  {record['id']} run {attempt}: cited={cited} ({runs[-1]['seconds']}s)", flush=True)
    return {
        "model": gen.OLLAMA_MODEL_NAME,
        "temperature": gen.GENERATION_TEMPERATURE,
        "max_tokens": gen.MAX_ANSWER_TOKENS,
        "n_evidence_passages": len(passages),
        "evidence_words": sum(len(text.split()) for _, text in passages),
        "user_prompt": messages[1]["content"],
        "runs": runs,
    }


def main() -> None:
    """Re-run validation for the chosen questions (and optionally generation) and write the findings to JSON."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--generation", action="store_true", help="also reproduce Q20/Q28 generation")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="JSON file to write (use a new name to keep earlier investigations)",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"STOP: {args.output} exists; choose another --output to keep it.")

    guard_database_path()
    sys.path.insert(0, str(PROJECT_ROOT / "eval"))
    from question_set import load_questions
    from src.validation.config import MAX_CHROMA_DISTANCE, MEDCPT_RELEVANCE_THRESHOLD

    questions = {q["id"]: q for q in load_questions()}
    groups = {"false_refusals": FALSE_REFUSALS, "controls": CONTROLS, "citation_errors": CITATION_ERRORS}

    output = {
        "config": {
            "max_distance": MAX_CHROMA_DISTANCE,
            "medcpt_threshold": MEDCPT_RELEVANCE_THRESHOLD,
            "top_k": args.top_k,
            "database": str(WORKING_COPY),
        },
        **{name: [] for name in groups},
    }
    for name, ids in groups.items():
        for qid in ids:
            record = diagnose(questions[qid], args.top_k)
            print(f"{qid}: {record['evidence_status']:12} {record['outcome']} kept={record['n_kept']}", flush=True)
            if name == "citation_errors" and args.generation:
                record["generation"] = reproduce_generation(record, args.repeats)
            record.pop("_validated")
            output[name].append(record)

    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
