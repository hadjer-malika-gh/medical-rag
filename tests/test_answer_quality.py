"""Task 2.6 answer-quality regression tests (no model, no database).

The checks in eval/answer_checks.py encode the errors found in the Task 2.5
review. These tests prove that each check catches the exact Task 2.5 answer
(an excerpt of the recorded output) and accepts a faithful answer built from
the same passages. The prompt and evidence-label tests cover the generation
changes that address them.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from answer_checks import check_answer, ungrounded_numbers  # noqa: E402
from run_evaluation import gap_statements, uncited_statements  # noqa: E402
from src.generation.generator import _document_labels  # noqa: E402
from src.generation.prompt import SYSTEM_PROMPT, build_user_prompt  # noqa: E402
from src.validation.aspects import aspect_query, detect_aspects  # noqa: E402

PROMPT = " ".join(SYSTEM_PROMPT.split())


class Q05DiabetesThresholdTests(unittest.TestCase):
    """Q05: diabetes values must keep the category (diagnosis or increased risk) given by the passage."""
    TASK_25_ANSWER = (
        "* Fasting plasma glucose (FPG) is used to diagnose type 2 diabetes, with a cut-off "
        "value of < 126 mg/dL or < 7.0 mmol/L [S1, S3].\n"
        "* Hemoglobin A1c (HbA1c) is also used, with a cut-off value of 5.7 to < 6.5 % or "
        "39 to < 48 mmol/mol [S3]."
    )

    def test_task_25_answer_is_caught(self):
        """The Task 2.5 answer that mixed up the thresholds is reported twice."""
        problems = check_answer("Q05", "generated", self.TASK_25_ANSWER)
        self.assertEqual(len(problems), 2)

    def test_risk_ranges_with_their_label_pass(self):
        """Increased-risk ranges stated with their label pass the check."""
        answer = (
            "- Diagnosis requires at least two values from fasting plasma glucose, HbA1c or "
            "casual plasma glucose [S2].\n"
            "- Fasting plasma glucose of 100–125 mg/dL and HbA1c of 5.7 to < 6.5 % are in the "
            "range of increased risk of diabetes, not diabetes [S3]."
        )
        self.assertEqual(check_answer("Q05", "generated", answer), [])

    def test_diagnostic_thresholds_pass(self):
        """Correct diagnostic thresholds pass the check."""
        answer = "- Diabetes: fasting plasma glucose ≥ 126 mg/dL, HbA1c ≥ 6.5 % [S1]."
        self.assertEqual(check_answer("Q05", "generated", answer), [])

    def test_prompt_ties_values_to_their_category(self):
        """The system prompt asks to state values with the category the passage gives them."""
        self.assertIn("state a value only together with the category the passage explicitly assigns", PROMPT)
        self.assertIn("row and column labels are separated from their values", PROMPT)


class NumberGroundingTests(unittest.TestCase):
    """Task 2.6 Q05 answer: correct thresholds, but not in the cited passages."""

    PASSAGES = {
        "S1": "FPG: < 126 mg/dL or < 7.0 mmol/L 2-hour plasma glucose: 140–199 mg/dL eTABLE 3 Laboratory parameters",
        "S3": "Laboratory values in the range of increased risk ... 100–125 mg/dL 5.7 to < 6.5 % or 39 to < 48 mmol/mol",
    }

    def test_number_missing_from_cited_passage_is_reported(self):
        """A number whose comparator does not match the cited passage is reported."""
        # "126" and "6.5" do occur in these passages, but only as "< 126" and
        # "< 6.5" (the increased-risk range): the comparator must match too.
        answer = "+ Diabetes: ≥ 126 mg/dL or ≥ 7.0 mmol/L [S1].\n+ Diabetes: ≥ 6.5 % or ≥ 48 mmol/mol [S3]."
        problems = ungrounded_numbers(answer, self.PASSAGES)
        self.assertEqual(len(problems), 2)
        self.assertIn("≥ 126", problems[0])
        self.assertIn("≥ 6.5", problems[1])

    def test_numbers_present_in_cited_passage_pass(self):
        """Numbers that appear in the cited passage pass."""
        answer = "- Increased risk: 100–125 mg/dL and HbA1c 5.7 to < 6.5 % [S3]."
        self.assertEqual(ungrounded_numbers(answer, self.PASSAGES), [])

    def test_wrong_passage_cited_is_reported(self):
        """A number cited to a passage that does not contain it is reported."""
        answer = "- HbA1c 5.7 to < 6.5 % [S1]."
        self.assertTrue(ungrounded_numbers(answer, self.PASSAGES))


class Q16MultipleSclerosisTests(unittest.TestCase):
    """Q16: the clinical forms of multiple sclerosis must be answered, not refused."""
    def test_refusal_is_caught(self):
        """A refusal for Q16 is reported as not answered."""
        self.assertEqual(check_answer("Q16", "refused", "I cannot answer"), ["not answered (status refused)"])

    def test_forms_answer_passes(self):
        """An answer listing the MS forms passes."""
        answer = "- Relapsing remitting MS (RRMS) [S1].\n- Secondary and primary progressive MS [S1]."
        self.assertEqual(check_answer("Q16", "generated", answer), [])


class ClassificationQueryTests(unittest.TestCase):
    """Tests for the retrieval query used for the classification aspect."""
    def test_forms_question_uses_forms_wording(self):
        """A question about clinical forms gets a "clinical forms and types" query."""
        question = (
            "What are the main clinical forms of multiple sclerosis, and how do relapses "
            "differ from disease progression?"
        )
        self.assertIn("classification", detect_aspects(question))
        self.assertEqual(aspect_query(question, "classification"), "Clinical forms and types of multiple sclerosis")

    def test_other_classification_phrasings_keep_the_general_template(self):
        """Other classification questions keep the general "classification and types" query."""
        for question, expected in [
            ("How are epileptic seizures classified, and how can epilepsy affect a person's daily activities?",
             "Classification and types of epileptic seizures and epilepsy"),
            ("What distinguishes manic or hypomanic episodes from depressive episodes in bipolar disorder?",
             "Classification and types of bipolar disorder"),
            ("What is the difference between specific and non-specific low back pain?",
             "Classification and types of low back pain"),
        ]:
            with self.subTest(question=question):
                self.assertEqual(aspect_query(question, "classification"), expected)


class Q20CompletenessTests(unittest.TestCase):
    """Q20: both manic and depressive episodes must be covered or the gap stated."""
    def test_mania_only_answer_is_caught(self):
        """An answer that only describes mania is reported."""
        answer = "- Mania lasts at least 7 days, hypomania at least 4 [S1]."
        self.assertTrue(check_answer("Q20", "generated", answer))

    def test_gap_sentence_or_description_passes(self):
        """An answer that states the gap or describes depressive episodes passes."""
        gap = "- Mania lasts 7 days [S1].\nThe available documents do not describe depressive episodes."
        described = "- A depressive episode lasts at least two weeks [S2]."
        self.assertEqual(check_answer("Q20", "generated", gap), [])
        self.assertEqual(check_answer("Q20", "generated", described), [])

    def test_prompt_requires_every_part(self):
        """The system prompt asks to answer every part or state what is missing."""
        self.assertIn("Answer every part of the question", PROMPT)
        self.assertIn('starting "The available documents do not describe"', PROMPT)


class Q21OffTopicPassageTests(unittest.TestCase):
    """Q21: bipolar-disorder treatment must not be given as depression treatment."""
    def test_bipolar_treatment_is_caught(self):
        """An answer giving bipolar depression treatment is reported."""
        answer = "* For acute bipolar depression, treatment with lithium, quetiapine, or lurasidone is recommended [S1]."
        self.assertTrue(check_answer("Q21", "generated", answer))

    def test_depression_answer_passes(self):
        """An answer about depression treatment passes."""
        answer = "- For severe depression, antidepressants and psychotherapy are combined [S2]."
        self.assertEqual(check_answer("Q21", "generated", answer), [])

    def test_passages_are_labelled_with_their_document(self):
        """Each passage is labelled with its disease and source type when known."""
        sources = [
            {"evidence_id": "S1", "metadata": {"disease": "Bipolar disorder", "source_type": "PubMed"}},
            {"evidence_id": "S2", "metadata": {"disease": "Depressive disorder (depression)"}},
            {"evidence_id": "S3", "metadata": {"source": "x.pdf"}},
        ]
        labels = _document_labels(sources)
        self.assertEqual(labels, {"S1": "Bipolar disorder (PubMed)", "S2": "Depressive disorder (depression)"})
        prompt = build_user_prompt("Q?", [("S1", "a"), ("S2", "b"), ("S3", "c")], "SUFFICIENT", document_labels=labels)
        self.assertIn('[S1] (document: Bipolar disorder (PubMed)) "a"', prompt)
        self.assertIn('[S3] "c"', prompt)
        self.assertIn("do not apply evidence about a different condition", PROMPT)


class Q22DirectionTests(unittest.TestCase):
    """Q22: a protective factor must be stated as protective."""
    def test_missing_direction_is_caught(self):
        """Social support listed without its protective direction is reported."""
        answer = "• Receiving social support following potentially traumatic events [S3]"
        self.assertTrue(check_answer("Q22", "generated", answer))

    def test_protective_direction_passes(self):
        """Social support stated as reducing the risk passes."""
        answer = "- Social support after the event reduces the risk of PTSD [S1]."
        self.assertEqual(check_answer("Q22", "generated", answer), [])

    def test_prompt_keeps_direction(self):
        """The system prompt forbids listing a protective factor as a risk factor."""
        self.assertIn("Never list a protective factor as a risk factor", PROMPT)


class Q27UncertaintyTests(unittest.TestCase):
    """Q27: uncertain treatment effects must keep their uncertainty."""
    def test_unhedged_benefit_is_caught(self):
        """Listing glucosamine and chondroitin as a plain treatment is reported."""
        answer = "• Symptomatic slow-acting drugs for OA, such as glucosamine, chondroitin, and ASU [S2]"
        self.assertTrue(check_answer("Q27", "generated", answer))

    def test_hedged_statement_passes(self):
        """A statement that keeps the uncertainty passes."""
        answer = (
            "- Glucosamine and chondroitin are described as safer, but their effects remain "
            "controversial [S2], and most guidelines suggest glucosamine is not effective [S1]."
        )
        self.assertEqual(check_answer("Q27", "generated", answer), [])

    def test_prompt_keeps_uncertainty(self):
        """The system prompt asks to keep uncertainty and give both views."""
        self.assertIn("never present it as an established benefit", PROMPT)
        self.assertIn("If passages disagree, give both views", PROMPT)


class GapSentenceLoggingTests(unittest.TestCase):
    """Tests for logging the sentences that state a gap in the documents."""
    def test_gap_sentence_is_logged_not_counted_as_uncited(self):
        """A gap sentence is logged as a gap, not as an uncited statement."""
        answer = (
            "- Mania lasts 7 days [S1].\n"
            "The available documents do not describe depressive episodes.\n\n"
            "Sources:\n[S1] a.pdf"
        )
        self.assertEqual(uncited_statements(answer), [])
        self.assertEqual(gap_statements(answer), ["The available documents do not describe depressive episodes."])


if __name__ == "__main__":
    unittest.main()
