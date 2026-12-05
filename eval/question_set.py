"""The project's evaluation question set (``data/processed/30_questions.json``).

The 30 questions come from the repository (notebook 05). Each has an
``expected_disease`` written in short form; ``DISEASE_ALIASES`` maps it to the
``disease`` values used in the ChromaDB metadata, so that a retrieved passage
can be checked automatically. Every question is answerable from the corpus.
"""

from __future__ import annotations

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
    index disease names), ``answerable`` (always True for this set),
    ``category`` and ``expected_information``.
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
                "answerable": True,
                "category": item.get("category"),
                "expected_information": item.get("expected_information"),
            }
        )
    return questions
