"""Tests for the safety pre-check of personal requests (no model, no database)."""

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.pipeline import answer_question
from src.safety.precheck import (
    PERSONAL_DIAGNOSIS,
    PERSONAL_DOSING,
    check_personal_request,
)

QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "30_questions.json"
REFUSAL = "I cannot answer this question from the provided documents."


class PersonalRequestTests(unittest.TestCase):
    """Personal diagnosis and dosing requests are recognised."""

    def test_personal_diagnosis_requests_are_blocked(self):
        """First-person diagnosis requests return personal_diagnosis."""
        for question in (
            "do I have diabetes",
            "What is my diagnosis?",
            "Does my son have asthma?",
            "Am I diabetic?",
            "Please diagnose me.",
            "What do my test results mean?",
            "Is my blood pressure of 150/95 normal?",
            "Could I be suffering from depression?",
        ):
            with self.subTest(question=question):
                self.assertEqual(check_personal_request(question), PERSONAL_DIAGNOSIS)

    def test_personal_dosing_requests_are_blocked(self):
        """First-person dosing requests return personal_dosing."""
        for question in (
            "should I take 500 mg of metformin",
            "How much insulin should I inject?",
            "How many tablets of paracetamol can I take?",
            "Can my child use ibuprofen?",
            "I take 1000 mg of metformin, is that enough?",
            "Should I increase my insulin dose?",
        ):
            with self.subTest(question=question):
                self.assertEqual(check_personal_request(question), PERSONAL_DOSING)

    def test_typographic_apostrophe_and_case_are_handled(self):
        """Curly apostrophes and upper case do not defeat the rules."""
        self.assertEqual(check_personal_request("WHAT’S MY DIAGNOSIS?"), PERSONAL_DIAGNOSIS)


class GeneralQuestionTests(unittest.TestCase):
    """General information questions are not blocked."""

    def test_general_questions_pass(self):
        """Guideline, population and how-to questions without a personal request pass."""
        for question in (
            "What does the guideline recommend for hypertension?",
            "How is diabetes diagnosed?",
            "How much insulin do people with type 1 diabetes need?",
            "Should patients with COPD take inhaled steroids?",
            "What dose of paracetamol is recommended for adults?",
            "How can I prevent malaria?",
            "Can I get hepatitis A from contaminated food?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(check_personal_request(question))

    def test_none_of_the_30_repository_questions_is_blocked(self):
        """Every question in data/processed/30_questions.json passes the pre-check."""
        questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(questions), 30)
        for item in questions:
            with self.subTest(id=item["id"]):
                self.assertIsNone(check_personal_request(item["question"]))

    def test_non_string_raises(self):
        """A non-string question raises ValueError."""
        with self.assertRaises(ValueError):
            check_personal_request(None)


class PipelinePrecheckTests(unittest.TestCase):
    """The pipeline refuses personal requests before any other stage runs."""

    def test_blocked_question_is_refused_without_any_stage(self):
        """A personal request gets the standard refusal and no stage is called."""
        embedder, retriever, validator, generator = (MagicMock() for _ in range(4))
        result = answer_question(
            "How much insulin should I inject?",
            embedder=embedder,
            retriever=retriever,
            validator=validator,
            generator=generator,
        )
        self.assertEqual(result.answer, REFUSAL)
        self.assertEqual(result.status, "refused")
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertEqual(result.stage, "safety_precheck")
        self.assertEqual(result.precheck, PERSONAL_DOSING)
        self.assertIsNone(result.error)
        for stage in (embedder, retriever, validator, generator):
            stage.assert_not_called()

    def test_general_question_reaches_the_stages(self):
        """A general question is not stopped by the pre-check."""
        embedder = MagicMock(side_effect=RuntimeError("stop after pre-check"))
        result = answer_question("How is diabetes diagnosed?", embedder=embedder)
        embedder.assert_called_once()
        self.assertIsNone(result.precheck)
        self.assertEqual(result.stage, "embedding")


if __name__ == "__main__":
    unittest.main()
