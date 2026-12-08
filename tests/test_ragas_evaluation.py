"""Tests for the RAGAS evaluation helpers (no judge model is called)."""

import importlib.util
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "ragas_evaluation", Path(__file__).resolve().parents[1] / "eval" / "ragas_evaluation.py"
)
ragas_evaluation = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ragas_evaluation)


class CleanAnswerTests(unittest.TestCase):
    """Tests for removing citations and the Sources section before RAGAS scoring."""
    def test_sources_block_is_removed(self):
        """The Sources block and inline citation are removed from the answer."""
        answer = "Wheeze is a symptom [S1].\n\nSources:\n[S1] source: Asthma.pdf | page: 2"
        self.assertEqual(ragas_evaluation.clean_answer(answer), "Wheeze is a symptom.")

    def test_single_grouped_and_listed_citations_are_removed(self):
        """Single, grouped and listed citation markers are all removed."""
        answer = "A [S1]. B [S1, S3]. C [S2; S4]. D. [S1], [S3]"
        self.assertEqual(ragas_evaluation.clean_answer(answer), "A. B. C. D.")

    def test_text_without_citations_is_unchanged(self):
        """Text without citations is returned unchanged."""
        self.assertEqual(ragas_evaluation.clean_answer("Plain text."), "Plain text.")


if __name__ == "__main__":
    unittest.main()
