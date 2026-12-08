"""Tests for disease-topic extraction used by aspect-focused queries."""

import unittest

from src.validation.topics import find_topics, topic_phrase


class TopicTests(unittest.TestCase):
    def test_disease_phrase_is_taken_from_the_question(self):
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
        question = "How is hepatitis D related to hepatitis B, and why is hepatitis B relevant?"
        self.assertEqual(find_topics(question), ("hepatitis D", "hepatitis B"))
        self.assertEqual(topic_phrase(question), "hepatitis D and hepatitis B")

    def test_out_of_corpus_disease_has_no_topic(self):
        for question in ("How is malaria treated?", "What is the capital of France?"):
            with self.subTest(question=question):
                self.assertEqual(find_topics(question), ())
                self.assertIsNone(topic_phrase(question))

    def test_partial_words_do_not_match(self):
        # "influential" must not match "flu", "asthmatic" is not "asthma".
        self.assertEqual(find_topics("Which influential studies exist?"), ())

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            find_topics(None)


if __name__ == "__main__":
    unittest.main()
