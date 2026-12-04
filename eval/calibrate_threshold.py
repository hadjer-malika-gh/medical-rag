"""Calibrate MEDCPT_RELEVANCE_THRESHOLD on the evaluation question set.

For every question in ``eval/questions.jsonl`` the script retrieves the top-k
passages (BGE-M3 + ChromaDB), scores them with the MedCPT Cross-Encoder, and
labels each (question, passage) pair:

* relevant      - answerable question and the passage's ``disease`` metadata
                  is one of the question's ``expected_disease`` values;
* not relevant  - any other pair (wrong disease, or out-of-scope question).

Aspect-focused pairs (e.g. "Symptoms of asthma" vs. a passage that mentions
symptoms) are scored the same way, because the validator applies the same
threshold to them.

The chosen threshold maximises Youden's J (TPR - FPR); the script also prints
the threshold that keeps precision >= 0.9 for a stricter, safety-first choice.
Results are written to ``eval/results/calibration.json``.

Usage:
    venv/Scripts/python.exe eval/calibrate_threshold.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.embedding.query_embedder import embed_question  # noqa: E402
from src.retrieval.retrieval import retrieve_documents  # noqa: E402
from src.validation.aspects import (  # noqa: E402
    aspect_query,
    detect_aspects,
    passage_mentions_aspect,
)
from src.validation.config import MAX_CHROMA_DISTANCE  # noqa: E402
from src.validation.validator import score_relevance  # noqa: E402

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """Read the JSONL evaluation set."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def collect_scored_pairs(questions: list[dict], top_k: int) -> list[dict]:
    """Retrieve, score and label every (query, passage) pair."""
    records = []
    for item in questions:
        question = item["question"]
        expected = set(item["expected_disease"])
        passages = retrieve_documents(embed_question(question), top_k=top_k)

        pairs, meta = [], []
        for rank, passage in enumerate(passages, start=1):
            disease = passage["metadata"].get("disease")
            relevant = bool(item["answerable"]) and disease in expected
            base = {
                "question_id": item["id"],
                "chunk_id": passage["chunk_id"],
                "rank": rank,
                "disease": disease,
                "distance": passage["distance"],
                "relevant": relevant,
            }
            pairs.append((question, passage["text"]))
            meta.append({**base, "kind": "question"})
            for aspect in detect_aspects(question):
                if passage_mentions_aspect(passage["text"], aspect):
                    pairs.append((aspect_query(question, aspect), passage["text"]))
                    meta.append({**base, "kind": f"aspect:{aspect}"})

        scores = score_relevance(pairs) if pairs else []
        for record, score in zip(meta, scores):
            records.append({**record, "score": float(score)})
        print(f"{item['id']}: {len(passages)} passages, {len(pairs)} pairs scored")
    return records


def sweep(records: list[dict]) -> list[dict]:
    """Confusion counts for every candidate threshold (each observed score)."""
    positives = sum(r["relevant"] for r in records)
    negatives = len(records) - positives
    rows = []
    for threshold in sorted({round(r["score"], 3) for r in records}):
        tp = sum(r["relevant"] and r["score"] >= threshold for r in records)
        fp = sum((not r["relevant"]) and r["score"] >= threshold for r in records)
        tpr = tp / positives if positives else 0.0
        fpr = fp / negatives if negatives else 0.0
        precision = tp / (tp + fp) if tp + fp else 1.0
        f1 = 2 * precision * tpr / (precision + tpr) if precision + tpr else 0.0
        rows.append(
            {
                "threshold": threshold,
                "tpr": tpr,
                "fpr": fpr,
                "precision": precision,
                "f1": f1,
                "youden_j": tpr - fpr,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--within-distance-only",
        action="store_true",
        help="Only use passages that pass the Stage A distance filter "
        f"(distance <= {MAX_CHROMA_DISTANCE}), as the validator does.",
    )
    args = parser.parse_args()

    records = collect_scored_pairs(load_questions(), args.top_k)
    if args.within_distance_only:
        records = [r for r in records if r["distance"] <= MAX_CHROMA_DISTANCE]
    rows = sweep(records)

    best_j = max(rows, key=lambda r: (r["youden_j"], r["threshold"]))
    precise = [r for r in rows if r["precision"] >= 0.9 and r["tpr"] > 0]
    best_precise = min(precise, key=lambda r: r["threshold"]) if precise else None

    pos = [r["score"] for r in records if r["relevant"]]
    neg = [r["score"] for r in records if not r["relevant"]]
    summary = {
        "pairs": len(records),
        "relevant_pairs": len(pos),
        "non_relevant_pairs": len(neg),
        "relevant_score_range": [min(pos), max(pos)] if pos else None,
        "non_relevant_score_range": [min(neg), max(neg)] if neg else None,
        "relevant_mean": sum(pos) / len(pos) if pos else None,
        "non_relevant_mean": sum(neg) / len(neg) if neg else None,
        "best_youden": best_j,
        "lowest_threshold_precision_0_9": best_precise,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "calibration.json"
    out.write_text(
        json.dumps({"summary": summary, "sweep": rows, "pairs": records}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
