"""Tests for disease-topic extraction used by aspect-focused queries."""

import unittest

from src.validation.topics import find_topics, topic_phrase


class TopicTests(unittest.TestCase):
    """Tests for finding the disease topics named in a question."""
    def test_disease_phrase_is_taken_from_the_question(self):
        """The disease phrase is found as written in each question."""
        cases = {
            "What are the main routes of hepatitis C transmission?": ("hepatitis C",),
            "How is COPD treated?": ("COPD",),
            "Why is HbA1c useful for people with type 1 diabetes?": ("type 1 diabetes",),
            "How are epileptic seizures classified?": ("epileptic seizures",),
            "What is non-specific low back pain?": ("low back pain",),
            "How is high blood pressure diagnosed?": ("high blood pressure",),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(find_topics(question), expected)

    def test_several_diseases_keep_order_and_drop_repeats(self):
        """Several diseases are returned in question order without repeats."""
        question = "How is hepatitis D related to hepatitis B, and why is hepatitis B relevant?"
        self.assertEqual(find_topics(question), ("hepatitis D", "hepatitis B"))
        self.assertEqual(topic_phrase(question), "hepatitis D and hepatitis B")

    def test_out_of_corpus_disease_has_no_topic(self):
        """Questions about diseases outside the corpus have no topic."""
        for question in ("How is malaria treated?", "What is the capital of France?"):
            with self.subTest(question=question):
                self.assertEqual(find_topics(question), ())
                self.assertIsNone(topic_phrase(question))

    def test_partial_words_do_not_match(self):
        """A disease name inside a longer word is not matched."""
        # "influential" must not match "flu", "asthmatic" is not "asthma".
        self.assertEqual(find_topics("Which influential studies exist?"), ())

    def test_invalid_input(self):
        """A non-string question raises ValueError."""
        with self.assertRaises(ValueError):
            find_topics(None)


if __name__ == "__main__":
    unittest.main()
