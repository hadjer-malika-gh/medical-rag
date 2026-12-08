"""Tests for the evaluation logging helpers (no model, no database)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from run_evaluation import body_citation_ids, citation_check, passage_details, uncited_statements  # noqa: E402
from src.validation.validator import ValidationResult  # noqa: E402


class CitationCheckTests(unittest.TestCase):
    """Tests for classifying the citation-check outcome of a pipeline result."""
    def test_outcomes(self):
        """Each status, stage and error message maps to the expected citation-check label."""
        self.assertEqual(citation_check("generated", "generation", None), "passed")
        self.assertEqual(citation_check("refused", "validation", None), "not_applicable")
        self.assertEqual(citation_check("error", "retrieval", "RetrievalError: x"), "not_applicable")
        self.assertEqual(
            citation_check("error", "generation", "Ollama response did not include an inline evidence citation."),
            "no_citation",
        )
        self.assertEqual(
            citation_check("error", "generation", "Ollama response cited unknown evidence ID(s): S9."),
            "unknown_ids",
        )
        self.assertEqual(citation_check("error", "generation", "ConnectionError: refused"), "error")


class BodyCitationTests(unittest.TestCase):
    """Tests for collecting the citation ids used in the answer body."""
    def test_sources_list_is_not_counted_as_citations(self):
        """Ids that appear only in the Sources list are not counted as cited."""
        answer = (
            "Rehabilitation helps [S1]. Exercise is recommended [S1, S3].\n\n"
            "Sources:\n[S1] source: a.pdf\n[S2] source: b.pdf\n[S3] source: c.pdf\n[S4] source: d.pdf"
        )
        self.assertEqual(body_citation_ids(answer), ["S1", "S3"])


class UncitedStatementTests(unittest.TestCase):
    """Tests for finding answer sentences without a citation."""
    def test_uncited_sentences_are_listed(self):
        """Only the sentence without a citation is listed; the Sources list is ignored."""
        answer = (
            "Answer based on the evidence:\n"
            "- Rehabilitation improves function [S1].\n"
            "- Exercise reduces pain in most people. It is safe [S2].\n\n"
            "Not answered from the available documents: Lifestyle. The validated evidence does not cover it.\n\n"
            "Sources:\n[S1] a.pdf\n[S2] b.pdf"
        )
        self.assertEqual(uncited_statements(answer), ["Exercise reduces pain in most people."])


class PassageDetailsTests(unittest.TestCase):
    """Tests for the per-passage details written to the evaluation log."""
    def test_kept_and_rejected_passages_are_explained(self):
        """Kept and rejected passages are logged with their scores and rejection reasons."""
        retrieved = [
            {"chunk_id": "a", "distance": 0.31234, "metadata": {"disease": "copd", "source": "s.pdf", "page": 2}},
            {"chunk_id": "b", "distance": 0.4, "metadata": {"disease": "asthma"}},
            {"chunk_id": "c", "distance": 0.7, "metadata": {}},
        ]
        validation = ValidationResult(
            validated_evidence=[retrieved[0]],
            evidence_status="PARTIAL",
            outcome="partial_aspect_support",
            relevance_scores={"a": 1.2345, "b": -0.5},
            aspect_scores={"a": {"treatment": 3.0}},
            rejected_passages=[
                {"chunk_id": "b", "reason": "supports_no_requested_aspect"},
                {"chunk_id": "c", "reason": "distance_above_threshold", "distance": 0.7},
            ],
        )
        rows = passage_details(retrieved, validation)
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3])
        self.assertTrue(rows[0]["kept"])
        self.assertIsNone(rows[0]["rejection_reason"])
        self.assertEqual(rows[0]["distance"], 0.3123)
        self.assertEqual(rows[0]["medcpt_question_score"], 1.234)
        self.assertEqual(rows[0]["medcpt_aspect_scores"], {"treatment": 3.0})
        self.assertEqual(rows[1]["rejection_reason"], "supports_no_requested_aspect")
        self.assertEqual(rows[2]["rejection_reason"], "distance_above_threshold")
        self.assertIsNone(rows[2]["medcpt_question_score"])

    def test_validation_failure_marks_passages_not_validated(self):
        """Without a validation result, every passage is logged as not validated."""
        rows = passage_details([{"chunk_id": "a", "distance": 0.2, "metadata": {}}], None)
        self.assertFalse(rows[0]["kept"])
        self.assertEqual(rows[0]["rejection_reason"], "not_validated")


if __name__ == "__main__":
    unittest.main()
