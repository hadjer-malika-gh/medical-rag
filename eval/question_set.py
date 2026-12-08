"""The project's evaluation question set (``data/processed/30_questions.json``).

The 30 questions come from the repository (notebook 05). Each has an
``expected_disease`` written in short form; ``DISEASE_ALIASES`` maps it to the
``disease`` values used in the ChromaDB metadata, so that a retrieved passage
can be checked automatically. Every question is answerable from the corpus.

``load_reviewed_questions`` loads a reviewed question set (for example the
MedQA review CSV from ``prepare_medqa_set.py`` after a human added an
``answerable`` column), where some questions are deliberately not answerable
from the corpus and are expected to be refused.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "30_questions.json"

# expected_disease in the question file -> disease names in the index metadata
DISEASE_ALIASES: dict[str, list[str]] = {
    "Polycystic ovary syndrome (PCOS)": ["Polycystic ovary syndrome"],
    "COPD": ["Chronic obstructive pulmonary disease (COPD)"],
    "COVID-19": ["Coronavirus disease (COVID-19)"],
    "Migraine and headache": ["Migraine and other headache disorders"],
    "Depression": ["Depressive disorder (depression)"],
    "Post-traumatic stress disorder (PTSD)": ["Post-traumatic stress disorder"],
    # One WHO document covers both diabetes types.
    "Diabetes Type 1": ["Diabetes Type 1", "Diabetes Type 1,2"],
    "Diabetes Type 2": ["Diabetes Type 2", "Diabetes Type 1,2"],
}


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """Read the question set in the format the evaluation scripts use.

    Returns dicts with ``id``, ``question``, ``expected_disease`` (list of
    index disease names), ``answerable`` (True unless the file says
    otherwise; always True for the 30-question set), ``category`` and
    ``expected_information``.
    """
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    questions = []
    for item in raw:
        name = item["expected_disease"]
        questions.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_disease": DISEASE_ALIASES.get(name, [name]),
                "answerable": parse_answerable(item.get("answerable", True), item["id"]),
                "category": item.get("category"),
                "expected_information": item.get("expected_information"),
            }
        )
    return questions


_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


def parse_answerable(value: object, question_id: str) -> bool:
    """Read an answerable flag (bool, or true/false/yes/no/1/0 text); raise ValueError otherwise."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"Question {question_id}: answerable must be true or false, got {value!r}.")


def _split_list(value: object) -> list[str]:
    """Split a "a; b" text (or take a list) into a list of non-empty names."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def load_reviewed_questions(path: Path) -> list[dict]:
    """Read a reviewed question set (CSV, JSON list or JSONL) with an ``answerable`` field.

    Every row needs ``id``, ``question`` and ``answerable`` (true/false); a
    missing or unreadable ``answerable`` raises ValueError instead of being
    guessed. ``expected_disease`` (index disease names, separated by ";") is
    optional and empty for out-of-scope questions. ``expected_source`` and
    ``expected_page`` are passed through for the reviewer's reference.
    Returns dicts in the same format as ``load_questions``.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            raw = list(csv.DictReader(handle))
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            raw = [json.loads(line) for line in handle if line.strip()]
    else:
        with path.open(encoding="utf-8-sig") as handle:
            raw = json.load(handle)

    questions = []
    for number, item in enumerate(raw, start=1):
        question_id = str(item.get("id") or "").strip()
        question = str(item.get("question") or "").strip()
        if not question_id or not question:
            raise ValueError(f"{path}: row {number} needs an id and a question.")
        if item.get("answerable") in (None, ""):
            raise ValueError(f"{path}: question {question_id} has no answerable value.")
        names = _split_list(item.get("expected_disease"))
        expected = [alias for name in names for alias in DISEASE_ALIASES.get(name, [name])]
        questions.append(
            {
                "id": question_id,
                "question": question,
                "expected_disease": expected,
                "answerable": parse_answerable(item["answerable"], question_id),
                "category": item.get("category") or None,
                "expected_information": item.get("expected_information") or None,
                "expected_source": item.get("expected_source") or None,
                "expected_page": item.get("expected_page") or None,
            }
        )
    return questions
