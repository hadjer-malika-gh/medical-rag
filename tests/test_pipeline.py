"""Tests for the end-to-end pipeline orchestration (all stages stubbed)."""

import unittest

from src.generation.generator import GenerationResult
from src.pipeline import SYSTEM_ERROR_MESSAGE, answer_question
from src.retrieval.errors import VectorStoreUnavailableError
from src.validation.validator import RelevanceModelLoadError, ValidationResult

PASSAGE = {
    "chunk_id": "c1",
    "text": "Asthma symptoms include wheezing.",
    "metadata": {"source": "Asthma.pdf", "page": 2},
    "distance": 0.2,
}


def embedder(question):
    return [0.0] * 1024


def retriever(embedding, top_k=5):
    return [PASSAGE]


def sufficient_validator(question, retrieved, **kwargs):
    return ValidationResult(
        validated_evidence=list(retrieved), evidence_status="SUFFICIENT", outcome="ok"
    )


def insufficient_validator(question, retrieved, **kwargs):
    return ValidationResult(
        validated_evidence=[], evidence_status="INSUFFICIENT", outcome="none"
    )


def generator(question, evidence, status):
    if status == "INSUFFICIENT":
        return GenerationResult("refusal", status, [], {}, "refused")
    return GenerationResult("Wheezing [S1].", status, [{"source": "Asthma.pdf"}], {}, "generated")


def run(on_token=None, **overrides):
    stages = dict(
        embedder=embedder,
        retriever=retriever,
        validator=sufficient_validator,
        generator=generator,
    )
    stages.update(overrides)
    return answer_question("What are the symptoms of asthma?", on_token=on_token, **stages)


class PipelineTests(unittest.TestCase):
    def test_generated_answer(self):
        result = run()
        self.assertEqual(result.status, "generated")
        self.assertEqual(result.evidence_status, "SUFFICIENT")
        self.assertEqual(result.answer, "Wheezing [S1].")
        self.assertEqual(result.retrieved, [PASSAGE])
        self.assertIn("generation", result.timings)

    def test_insufficient_evidence_is_refusal_not_error(self):
        result = run(validator=insufficient_validator)
        self.assertEqual(result.status, "refused")
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertIsNone(result.error)

    def test_empty_question_raises(self):
        with self.assertRaises(ValueError):
            answer_question("   ")

    def test_embedding_failure_is_system_error(self):
        def broken(question):
            raise RuntimeError("model missing")

        result = run(embedder=broken)
        self.assertEqual((result.status, result.stage), ("error", "embedding"))
        self.assertEqual(result.answer, SYSTEM_ERROR_MESSAGE)
        self.assertIn("model missing", result.error)

    def test_retrieval_failure_is_not_refusal(self):
        def broken(embedding, top_k=5):
            raise VectorStoreUnavailableError("db missing")

        result = run(retriever=broken)
        self.assertEqual((result.status, result.stage), ("error", "retrieval"))
        self.assertIsNone(result.evidence_status)

    def test_validation_failure_is_system_error(self):
        def broken(question, retrieved, **kwargs):
            raise RelevanceModelLoadError("medcpt missing")

        result = run(validator=broken)
        self.assertEqual((result.status, result.stage), ("error", "validation"))
        self.assertEqual(result.retrieved, [PASSAGE])

    def test_generation_error_is_reported(self):
        def broken(question, evidence, status):
            return GenerationResult("", status, [], {}, "error", "ollama down")

        result = run(generator=broken)
        self.assertEqual((result.status, result.stage), ("error", "generation"))
        self.assertEqual(result.evidence_status, "SUFFICIENT")
        self.assertIn("ollama down", result.error)

    def test_on_token_is_forwarded_to_generator(self):
        seen = []

        def streaming_generator(question, evidence, status, on_token=None):
            on_token("draft")
            return generator(question, evidence, status)

        run(generator=streaming_generator, on_token=seen.append)
        self.assertEqual(seen, ["draft"])

    def test_top_k_and_validation_kwargs_are_forwarded(self):
        seen = {}

        def recording_retriever(embedding, top_k=5):
            seen["top_k"] = top_k
            return [PASSAGE]

        def recording_validator(question, retrieved, **kwargs):
            seen.update(kwargs)
            return sufficient_validator(question, retrieved)

        answer_question(
            "q?",
            top_k=3,
            embedder=embedder,
            retriever=recording_retriever,
            validator=recording_validator,
            generator=generator,
            validation_kwargs={"relevance_threshold": 1.5},
        )
        self.assertEqual(seen, {"top_k": 3, "relevance_threshold": 1.5})

    def test_partial_passes_aspect_labels_to_generator(self):
        def partial_validator(question, retrieved, **kwargs):
            return ValidationResult(
                validated_evidence=list(retrieved),
                evidence_status="PARTIAL",
                outcome="some_requested_aspects_supported",
                requested_aspects=("classification", "daily_life"),
                covered_aspects=("daily_life",),
                missing_aspects=("classification",),
            )

        seen = {}

        def recording_generator(question, evidence, status, **kwargs):
            seen.update(kwargs)
            return GenerationResult("Answer [S1].", status, [], {}, "generated", attempts=1)

        result = run(validator=partial_validator, generator=recording_generator)
        self.assertEqual(seen["covered_aspects"], ["Impact on daily life"])
        self.assertEqual(seen["missing_aspects"], ["Classification"])
        self.assertEqual(result.generation.attempts, 1)

    def test_sufficient_does_not_pass_aspect_labels(self):
        seen = {}

        def recording_generator(question, evidence, status, **kwargs):
            seen.update(kwargs)
            return generator(question, evidence, status)

        run(generator=recording_generator)
        self.assertEqual(seen, {})


if __name__ == "__main__":
    unittest.main()
