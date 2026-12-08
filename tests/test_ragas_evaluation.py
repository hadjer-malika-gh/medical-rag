"""Tests for the RAGAS evaluation helpers (no judge model is called)."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock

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


RUN_FILE = (
    Path(__file__).resolve().parents[1]
    / "eval" / "results" / "runs" / "task2.5_full30_20261206" / "eval_llama3.1_8b.jsonl"
)


def run_row(**overrides):
    """Build a minimal run row with two retrieved passages, one of them validated."""
    row = {
        "id": "Q01",
        "question": "Q?",
        "status": "generated",
        "answer": "A [S1].",
        "validated_chunk_ids": ["b"],
        "passages": [
            {"chunk_id": "b", "rank": 2, "kept": True},
            {"chunk_id": "a", "rank": 1, "kept": False},
        ],
    }
    row.update(overrides)
    return row


class RunContextTests(unittest.TestCase):
    """Tests for rebuilding RAGAS contexts from the chunk IDs saved in a run."""

    def test_context_ids_keep_generator_order_and_rank_order(self):
        """Validated IDs keep their order; retrieved IDs are sorted by rank."""
        self.assertEqual(
            ragas_evaluation.context_ids(run_row()), {"validated": ["b"], "retrieved": ["a", "b"]}
        )

    def test_contexts_are_built_from_database_texts(self):
        """Texts are looked up once per ID and placed in context order."""
        collection = MagicMock()
        collection.get.return_value = {"ids": ["a", "b"], "documents": ["text a", "text b"]}
        texts = ragas_evaluation.texts_by_id(collection, ["b", "a", "b"])
        collection.get.assert_called_once_with(ids=["b", "a"], include=["documents"])
        contexts = ragas_evaluation.build_contexts([run_row()], texts)
        self.assertEqual(contexts["Q01"], {"validated": ["text b"], "retrieved": ["text a", "text b"]})

    def test_unknown_chunk_id_stops(self):
        """A chunk ID that is not in the database stops the script."""
        collection = MagicMock()
        collection.get.return_value = {"ids": ["a"], "documents": ["text a"]}
        with self.assertRaises(SystemExit):
            ragas_evaluation.texts_by_id(collection, ["a", "missing"])

    def test_run_without_chunk_ids_stops_and_names_the_field(self):
        """A run row without validated_chunk_ids stops with the missing field named."""
        row = run_row()
        del row["validated_chunk_ids"]
        with self.assertRaises(SystemExit) as context:
            ragas_evaluation.check_run_fields([row], Path("eval_x.jsonl"))
        self.assertIn("validated_chunk_ids", str(context.exception))

    def test_saved_30_question_run_has_the_needed_fields(self):
        """The committed task2.5 run stores every field needed to rebuild contexts."""
        rows = [json.loads(line) for line in RUN_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
        ragas_evaluation.check_run_fields(rows, RUN_FILE)
        for row in rows:
            ids = ragas_evaluation.context_ids(row)
            with self.subTest(id=row["id"]):
                self.assertEqual(len(ids["retrieved"]), len(row["passages"]))
                self.assertTrue(set(ids["validated"]) <= set(ids["retrieved"]))


class CommandLineTests(unittest.TestCase):
    """Tests for the command-line options."""

    def test_run_name_is_required(self):
        """Without --run-name the parser exits."""
        with self.assertRaises(SystemExit):
            ragas_evaluation.build_parser().parse_args([])

    def test_judge_providers_are_selectable_and_documented(self):
        """openai, groq and ollama are accepted and described in the help."""
        parser = ragas_evaluation.build_parser()
        for provider in ("openai", "groq", "ollama"):
            with self.subTest(provider=provider):
                args = parser.parse_args(["--run-name", "r", "--judge-provider", provider])
                self.assertEqual(args.judge_provider, provider)
        help_text = parser.format_help()
        for word in ("OPENAI_API_KEY", "GROQ_API_KEY", "ollama"):
            self.assertIn(word, help_text)

    def test_output_suffix_defaults_to_empty(self):
        """--output-suffix exists and defaults to an empty string."""
        self.assertEqual(ragas_evaluation.build_parser().parse_args(["--run-name", "r"]).output_suffix, "")


if __name__ == "__main__":
    unittest.main()
