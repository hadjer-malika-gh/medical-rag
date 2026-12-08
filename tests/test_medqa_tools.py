"""Tests for the MedQA review tooling and the reviewed-set loader (no model, no network).

They use tests/data/fake_medqa_sample.jsonl: five invented questions, each
marked "[FAKE TEST QUESTION - not from MedQA]".
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL_DIR))

import prepare_medqa_set  # noqa: E402
from question_set import load_questions, load_reviewed_questions  # noqa: E402

FAKE_SAMPLE = Path(__file__).resolve().parent / "data" / "fake_medqa_sample.jsonl"
FAKE_MARKER = "[FAKE TEST QUESTION - not from MedQA]"


class TempDirTestCase(unittest.TestCase):
    """Gives each test a temporary directory that is removed afterwards."""

    def setUp(self):
        """Create the temporary directory."""
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.dir = Path(temp_dir.name)

    def write(self, name, text):
        """Write a UTF-8 text file in the temporary directory and return its path."""
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path


class ReadMedQATests(TempDirTestCase):
    """Tests for reading MedQA JSONL files."""

    def test_fake_sample_is_read_and_clearly_fake(self):
        """All five fake questions are read and each carries the fake marker."""
        records, skipped = prepare_medqa_set.read_medqa(FAKE_SAMPLE)
        self.assertEqual(len(records), 5)
        self.assertEqual(skipped, 0)
        for record in records:
            self.assertTrue(record["question"].startswith(FAKE_MARKER))

    def test_missing_id_gets_a_numbered_id(self):
        """A record without id or qid gets medqa_<line number>."""
        records, _ = prepare_medqa_set.read_medqa(FAKE_SAMPLE)
        self.assertEqual([r["id"] for r in records][3], "medqa_00004")

    def test_other_field_names_and_missing_question(self):
        """"Question" and "qid" are accepted; a record without a question is skipped."""
        path = self.write(
            "other.jsonl",
            '{"qid": 7, "Question": "Fake: how is asthma treated?"}\n\n{"options": {"A": "x"}}\n',
        )
        records, skipped = prepare_medqa_set.read_medqa(path)
        self.assertEqual(records, [{"id": "7", "question": "Fake: how is asthma treated?"}])
        self.assertEqual(skipped, 1)

    def test_invalid_json_reports_the_line(self):
        """A broken line raises ValueError naming its line number."""
        path = self.write("broken.jsonl", '{"question": "ok?"}\n{not json\n')
        with self.assertRaises(ValueError) as context:
            prepare_medqa_set.read_medqa(path)
        self.assertIn("line 2", str(context.exception))


class ReviewCsvTests(TempDirTestCase):
    """Tests for labelling questions and writing the review CSV."""

    def test_scope_labels_follow_corpus_topics(self):
        """Questions naming a corpus disease are IN_SCOPE, the others OUT_OF_SCOPE."""
        records, _ = prepare_medqa_set.read_medqa(FAKE_SAMPLE)
        rows = prepare_medqa_set.build_review_rows(records)
        self.assertEqual(
            [(r["detected_topic"], r["proposed_answerable"]) for r in rows],
            [("asthma", "true"), ("hepatitis C", "true"), ("", "false"),
             ("type 2 diabetes", "true"), ("", "false")],
        )
        self.assertEqual(prepare_medqa_set.label_question("Fake: what is malaria?")[0], "OUT_OF_SCOPE")

    def test_main_writes_the_review_columns_and_leaves_reviewer_fields_empty(self):
        """The CSV has exactly the review columns; source, page and reviewer_ok are empty."""
        output = self.dir / "review.csv"
        self.assertEqual(prepare_medqa_set.main(["--input", str(FAKE_SAMPLE), "--output", str(output)]), 0)
        with output.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        self.assertEqual(tuple(reader.fieldnames), prepare_medqa_set.REVIEW_COLUMNS)
        self.assertEqual(len(rows), 5)
        for row in rows:
            self.assertEqual((row["expected_source"], row["expected_page"], row["reviewer_ok"]), ("", "", ""))

    def test_main_never_overwrites(self):
        """An existing output file stops the script."""
        output = self.write("review.csv", "keep me")
        with self.assertRaises(SystemExit):
            prepare_medqa_set.main(["--input", str(FAKE_SAMPLE), "--output", str(output)])
        self.assertEqual(output.read_text(encoding="utf-8"), "keep me")

    def test_limit(self):
        """--limit keeps only the first N questions."""
        output = self.dir / "review.csv"
        prepare_medqa_set.main(["--input", str(FAKE_SAMPLE), "--output", str(output), "--limit", "2"])
        with output.open(encoding="utf-8-sig", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2)


class ReviewedLoaderTests(TempDirTestCase):
    """Tests for loading a reviewed question set with an answerable field."""

    def reviewed_csv(self, answerable_values):
        """Write a review CSV from the fake sample with an added answerable column."""
        folder = Path(tempfile.mkdtemp(dir=self.dir))
        review = folder / "review.csv"
        prepare_medqa_set.main(["--input", str(FAKE_SAMPLE), "--output", str(review)])
        with review.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        reviewed = folder / "reviewed.csv"
        with reviewed.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) + ["answerable"])
            writer.writeheader()
            for row, value in zip(rows, answerable_values):
                writer.writerow({**row, "answerable": value})
        return reviewed

    def test_reviewed_csv_keeps_true_and_false(self):
        """The answerable column decides each question; out-of-scope ones are False."""
        questions = load_reviewed_questions(self.reviewed_csv(["true", "yes", "false", "TRUE", "no"]))
        self.assertEqual([q["answerable"] for q in questions], [True, True, False, True, False])
        self.assertEqual(questions[0]["expected_disease"], [])
        self.assertEqual(
            set(questions[0]),
            {"id", "question", "expected_disease", "answerable", "category",
             "expected_information", "expected_source", "expected_page"},
        )

    def test_missing_or_invalid_answerable_raises(self):
        """An empty or unreadable answerable value raises ValueError instead of a guess."""
        for values in (["true", "", "false", "true", "false"], ["true", "maybe", "false", "true", "false"]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    load_reviewed_questions(self.reviewed_csv(values))

    def test_json_list_with_expected_disease_aliases(self):
        """A JSON list is accepted and short disease names map to index names."""
        path = self.write(
            "reviewed.json",
            json.dumps([
                {"id": "f1", "question": "Fake?", "answerable": True, "expected_disease": "COPD"},
                {"id": "f2", "question": "Fake 2?", "answerable": False},
            ]),
        )
        questions = load_reviewed_questions(path)
        self.assertEqual(questions[0]["expected_disease"], ["Chronic obstructive pulmonary disease (COPD)"])
        self.assertFalse(questions[1]["answerable"])

    def test_original_30_question_loader_still_works(self):
        """The repository's 30 questions still load, all answerable, in the same format."""
        questions = load_questions()
        self.assertEqual(len(questions), 30)
        self.assertTrue(all(q["answerable"] is True for q in questions))
        self.assertEqual(
            set(questions[0]),
            {"id", "question", "expected_disease", "answerable", "category", "expected_information"},
        )


if __name__ == "__main__":
    unittest.main()
