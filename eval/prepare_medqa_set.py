"""Prepare a MedQA-based question set for human review (no model, no network).

Reads a MedQA JSONL file (one JSON object per line). The usual fields are
``question``, ``options``, ``answer``, ``answer_idx`` and ``meta_info``; only
the question text is needed, and ``Question`` or ``query`` are accepted as
other names for it. A record without a question is skipped and counted.
Records without an ``id`` (or ``qid``) get ``medqa_00001``, ``medqa_00002``...
in file order.

Each question is labelled with ``find_topics`` from
``src/validation/topics.py``: IN_SCOPE if it names a disease of the corpus,
OUT_OF_SCOPE if it names none. The label is only a proposal - naming a
disease does not mean the WHO / PubMed documents contain the answer - so the
script writes a CSV for a human reviewer with the columns

    id, question, detected_topic, proposed_answerable, expected_source,
    expected_page, reviewer_ok

``proposed_answerable`` is ``true`` for IN_SCOPE and ``false`` for
OUT_OF_SCOPE. ``expected_source``, ``expected_page`` and ``reviewer_ok`` stay
empty for the reviewer. After review, add an ``answerable`` column
(true/false) and load the file with ``question_set.load_reviewed_questions``.

Usage:
    venv/Scripts/python.exe eval/prepare_medqa_set.py --input <medqa.jsonl>
        --output eval/results/medqa_review.csv [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.topics import find_topics  # noqa: E402

REVIEW_COLUMNS = (
    "id",
    "question",
    "detected_topic",
    "proposed_answerable",
    "expected_source",
    "expected_page",
    "reviewer_ok",
)
IN_SCOPE = "IN_SCOPE"
OUT_OF_SCOPE = "OUT_OF_SCOPE"
_QUESTION_KEYS = ("question", "Question", "query")
_ID_KEYS = ("id", "qid")


def read_medqa(path: Path) -> tuple[list[dict], int]:
    """Read a MedQA JSONL file; return (records with id and question, number skipped).

    Raises ValueError with the line number when a line is not valid JSON.
    """
    records: list[dict] = []
    skipped = 0
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}: line {line_number} is not valid JSON ({error}).") from error
            question = next((item[k] for k in _QUESTION_KEYS if isinstance(item.get(k), str)), "")
            if not question.strip():
                skipped += 1
                continue
            record_id = next((str(item[k]) for k in _ID_KEYS if item.get(k) not in (None, "")), None)
            records.append(
                {
                    "id": record_id or f"medqa_{len(records) + skipped + 1:05d}",
                    "question": " ".join(question.split()),
                }
            )
    return records, skipped


def label_question(question: str) -> tuple[str, tuple[str, ...]]:
    """Return (IN_SCOPE or OUT_OF_SCOPE, corpus disease phrases found in the question)."""
    topics = find_topics(question)
    return (IN_SCOPE if topics else OUT_OF_SCOPE), topics


def build_review_rows(records: list[dict]) -> list[dict[str, str]]:
    """Build one review-CSV row per record, with the reviewer columns left empty."""
    rows = []
    for record in records:
        scope, topics = label_question(record["question"])
        rows.append(
            {
                "id": record["id"],
                "question": record["question"],
                "detected_topic": "; ".join(topics),
                "proposed_answerable": "true" if scope == IN_SCOPE else "false",
                "expected_source": "",
                "expected_page": "",
                "reviewer_ok": "",
            }
        )
    return rows


def write_review_csv(rows: list[dict[str, str]], path: Path) -> None:
    """Write the review rows as CSV (UTF-8 with BOM so Excel shows accents correctly)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """Read MedQA, label each question and write the review CSV; never overwrite."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="MedQA JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="review CSV to create")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"STOP: {args.output} exists; choose another --output to keep it.")

    records, skipped = read_medqa(args.input)
    records = records[: args.limit]
    rows = build_review_rows(records)
    write_review_csv(rows, args.output)
    in_scope = sum(row["proposed_answerable"] == "true" for row in rows)
    print(
        f"Wrote {len(rows)} questions to {args.output}: {in_scope} {IN_SCOPE}, "
        f"{len(rows) - in_scope} {OUT_OF_SCOPE}; skipped {skipped} without a question."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
