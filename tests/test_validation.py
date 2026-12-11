"""Unit tests for evidence validation.

The MedCPT Cross-Encoder is always mocked (a fake scorer, or fake torch /
transformers modules), so no model is downloaded or loaded. No database is
used: passages are synthetic dictionaries shaped like retrieval output.
"""

import copy
import math
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from src.generation.generator import _prepare_evidence
from src.validation import validator
from src.validation.aspects import (
    ASPECT_LABELS,
    aspect_query,
    detect_aspects,
    passage_mentions_aspect,
)
from src.validation.validator import (
    EvidenceValidationError,
    InvalidRetrievedEvidenceError,
    RelevanceModelInferenceError,
    RelevanceModelLoadError,
    ValidationConfigurationError,
    score_relevance,
    validate_evidence,
)


THRESHOLD = 0.0
MULTI_QUESTION = "What are the symptoms, causes, and treatments of diabetes?"
GENERAL_QUESTION = "What is diabetes?"

SYMPTOMS_TEXT = "Diabetes symptoms include increased thirst and frequent urination."
TREATMENT_TEXT = "Diabetes treatment includes insulin therapy and lifestyle changes."
GENERAL_TEXT = "Diabetes is a chronic metabolic condition affecting blood glucose."


def passage(chunk_id, text, distance=0.3, metadata="default"):
    """Build a retrieved passage with default metadata unless metadata is given."""
    if metadata == "default":
        metadata = {"source": f"{chunk_id}.pdf", "page": 4, "category": "synthetic"}
    return {"chunk_id": chunk_id, "text": text, "metadata": metadata, "distance": distance}


def make_scorer(question, question_scores, aspect_scores=None, default=-5.0):
    """Fake MedCPT: score by passage text for the question, by pair otherwise."""
    aspect_scores = aspect_scores or {}
    calls = []

    def scorer(pairs):
        """Record the scored pairs and return the configured score for each one."""
        calls.append(list(pairs))
        return [
            question_scores.get(text, default)
            if query == question
            else aspect_scores.get((query, text), default)
            for query, text in pairs
        ]

    scorer.calls = calls
    return scorer


def validate(question, passages, scorer, **kwargs):
    """Call validate_evidence with the fake scorer and the test relevance threshold."""
    kwargs.setdefault("relevance_threshold", THRESHOLD)
    return validate_evidence(question, passages, scorer=scorer, **kwargs)


class AspectDetectionTests(unittest.TestCase):
    """Tests for detecting the requested aspects of a question and building aspect queries."""
    def test_single_aspect_questions(self):
        """Questions about one aspect are mapped to that aspect."""
        cases = {
            "How is malaria treated?": ("treatment",),
            "What are the symptoms of cholera?": ("symptoms",),
            "How is tuberculosis diagnosed?": ("diagnosis",),
            "How can measles be prevented?": ("prevention",),
            "How is HIV transmitted?": ("transmission",),
            "What is the recommended dose of paracetamol for an adult?": ("dosage",),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(detect_aspects(question), expected)

    def test_multi_aspect_question_in_order(self):
        """Several aspects are detected in the order they appear in the question."""
        self.assertEqual(
            detect_aspects(MULTI_QUESTION), ("symptoms", "causes", "treatment")
        )
        self.assertEqual(
            detect_aspects("How is malaria spread and how can it be prevented?"),
            ("transmission", "prevention"),
        )

    def test_general_question_detects_nothing(self):
        """General questions have no detected aspect."""
        for question in (GENERAL_QUESTION, "Tell me about hepatitis B.", "What is asthma?"):
            with self.subTest(question=question):
                self.assertEqual(detect_aspects(question), ())

    def test_aspect_query_uses_template_and_question_disease(self):
        """Aspect queries use the template and the disease named in the question."""
        self.assertEqual(aspect_query(MULTI_QUESTION, "symptoms"), "Symptoms and signs of diabetes")
        self.assertEqual(aspect_query(MULTI_QUESTION, "treatment"), "Treatment of diabetes")
        # Diseases outside the corpus lexicon keep the full question (no deletion).
        self.assertEqual(
            aspect_query("How is malaria treated?", "treatment"),
            "Treatment: How is malaria treated?",
        )
        self.assertEqual(aspect_query("What are the causes?", "causes"), "Causes: What are the causes?")

    def test_multi_part_question_queries_contain_no_fragments(self):
        """Aspect queries for a multi-part question contain no broken word fragments."""
        # Phase 2 regression (Q09): word deletion produced
        # "Causes of major COPD interventions improve quality life".
        question = (
            "What are the major causes or risk factors for COPD, and which "
            "interventions can improve symptoms and quality of life?"
        )
        self.assertEqual(detect_aspects(question), ("causes", "risk_factors", "treatment"))
        self.assertEqual(aspect_query(question, "causes"), "Causes of COPD")
        self.assertEqual(aspect_query(question, "treatment"), "Treatment of COPD")

    def test_phrase_rule_masks_symptom_words_used_as_treatment_goal(self):
        """"Relieve the symptoms" is read as treatment, not as a symptoms question."""
        self.assertEqual(detect_aspects("Which medicines relieve the symptoms of asthma?"), ("treatment",))
        # A real symptoms question is still detected.
        self.assertEqual(detect_aspects("What are the symptoms of asthma?"), ("symptoms",))

    def test_new_aspects_are_detected(self):
        """The classification, monitoring, rehabilitation and daily-life aspects are detected."""
        cases = {
            "How are epileptic seizures classified?": ("classification",),
            "Why is HbA1c useful for monitoring diabetes?": ("monitoring",),
            "What role does rehabilitation play in low back pain?": ("rehabilitation",),
            "How does epilepsy affect daily activities?": ("daily_life",),
            "How does physical activity help musculoskeletal health?": ("lifestyle",),
            "What is the difference between specific and non-specific low back pain?": ("classification",),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(detect_aspects(question), expected)

    def test_every_aspect_has_a_label_and_query_template(self):
        """Every aspect rule has a query template that contains {topic}."""
        from src.validation.aspects import _ASPECT_RULES, _QUERY_TEMPLATES

        self.assertEqual(set(_QUERY_TEMPLATES), set(_ASPECT_RULES))
        for aspect in _ASPECT_RULES:
            with self.subTest(aspect=aspect):
                self.assertIn("{topic}", _QUERY_TEMPLATES[aspect])

    def test_passage_cues(self):
        """Passage cue words are recognised for each aspect."""
        self.assertTrue(passage_mentions_aspect(SYMPTOMS_TEXT, "symptoms"))
        self.assertTrue(passage_mentions_aspect(TREATMENT_TEXT, "treatment"))
        self.assertFalse(passage_mentions_aspect(GENERAL_TEXT, "treatment"))
        self.assertTrue(passage_mentions_aspect("Give 500 mg every 4-6 hours.", "dosage"))

    def test_every_aspect_has_a_label(self):
        """The original five aspects have display labels."""
        for aspect in ("symptoms", "causes", "treatment", "dosage", "prevention"):
            self.assertIn(aspect, ASPECT_LABELS)


class MeasureWordTests(unittest.TestCase):
    """"Measure" alone must not trigger the diagnosis aspect (B3, Q04 false refusal)."""

    def test_measure_does_not_trigger_diagnosis(self):
        """Questions using "measure" or "measures" are not diagnosis questions."""
        cases = {
            "What does HbA1c measure, and why is it useful for monitoring people with type 1 diabetes?": ("monitoring",),
            "Which preventive measures, including vaccination, can reduce the risk of pneumonia in children?": ("prevention",),
            "How is blood pressure measured?": (),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertNotIn("diagnosis", detect_aspects(question))
                self.assertEqual(detect_aspects(question), expected)

    def test_real_diagnosis_wording_still_triggers_diagnosis(self):
        """Diagnose, diagnosed, diagnostic criteria and tests are still diagnosis questions."""
        for question in (
            "How is tuberculosis diagnosed?",
            "How do doctors diagnose COPD?",
            "What are the diagnostic criteria for type 2 diabetes?",
            "Which tests are used to detect chronic kidney disease?",
        ):
            with self.subTest(question=question):
                self.assertIn("diagnosis", detect_aspects(question))


class DistanceFilterTests(unittest.TestCase):
    """Tests for the ChromaDB distance filter (Stage A)."""
    def test_empty_retrieval_is_insufficient_without_scoring(self):
        """No retrieved passages gives INSUFFICIENT evidence."""
        scorer = make_scorer(GENERAL_QUESTION, {})
        result = validate(GENERAL_QUESTION, [], scorer)
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertEqual(result.outcome, validator.NO_RETRIEVED_PASSAGES)
        self.assertEqual(result.validated_evidence, [])
        self.assertEqual(scorer.calls, [])

    def test_distance_above_threshold_is_rejected_before_scoring(self):
        """A passage above the distance threshold is rejected."""
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: 5.0})
        result = validate(GENERAL_QUESTION, [passage("far", GENERAL_TEXT, distance=0.41)], scorer)
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertEqual(result.outcome, validator.NO_PASSAGE_WITHIN_DISTANCE)
        self.assertEqual(result.rejected_passages[0]["reason"], validator.DISTANCE_ABOVE_THRESHOLD)
        self.assertEqual(scorer.calls, [])

    def test_distance_at_or_below_threshold_is_kept(self):
        """Passages at or below the distance threshold are kept."""
        passages = [
            passage("at", GENERAL_TEXT, distance=0.4),
            passage("below", GENERAL_TEXT + " More.", distance=0.12),
        ]
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: 2.0, GENERAL_TEXT + " More.": 1.0})
        result = validate(GENERAL_QUESTION, passages, scorer)
        self.assertEqual([p["chunk_id"] for p in result.validated_evidence], ["at", "below"])
        self.assertEqual(result.rejected_passages, [])

    def test_threshold_is_configurable(self):
        """The distance threshold can be changed with max_distance."""
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: 2.0})
        result = validate(
            GENERAL_QUESTION, [passage("p", GENERAL_TEXT, distance=0.3)], scorer, max_distance=0.2
        )
        self.assertEqual(result.outcome, validator.NO_PASSAGE_WITHIN_DISTANCE)

    def test_invalid_or_missing_distance_is_rejected(self):
        """Missing, non-numeric or out-of-range distances are rejected."""
        for distance in (None, "0.3", True, math.nan, math.inf, -0.1, 2.5):
            with self.subTest(distance=distance):
                scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: 2.0})
                result = validate(GENERAL_QUESTION, [passage("p", GENERAL_TEXT, distance)], scorer)
                self.assertEqual(result.evidence_status, "INSUFFICIENT")
                self.assertEqual(result.rejected_passages[0]["reason"], validator.INVALID_DISTANCE)
        missing = passage("p", GENERAL_TEXT)
        del missing["distance"]
        result = validate(GENERAL_QUESTION, [missing], make_scorer(GENERAL_QUESTION, {}))
        self.assertEqual(result.rejected_passages[0]["reason"], validator.INVALID_DISTANCE)

    def test_valid_passages_survive_next_to_invalid_distance(self):
        """A valid passage is kept when another has an invalid distance."""
        passages = [passage("bad", GENERAL_TEXT + " x", None), passage("good", GENERAL_TEXT)]
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: 1.0})
        result = validate(GENERAL_QUESTION, passages, scorer)
        self.assertEqual([p["chunk_id"] for p in result.validated_evidence], ["good"])
        self.assertEqual(result.rejected_passages[0]["chunk_id"], "bad")


class RelevanceTests(unittest.TestCase):
    """Tests for the MedCPT relevance check (Stage B)."""
    def test_relevant_and_irrelevant_passages(self):
        """Relevant passages are kept and irrelevant ones are rejected."""
        passages = [passage("rel", GENERAL_TEXT), passage("irr", "Unrelated synthetic text.")]
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: 3.5, "Unrelated synthetic text.": -2.0})
        result = validate(GENERAL_QUESTION, passages, scorer)
        self.assertEqual(result.evidence_status, "SUFFICIENT")
        self.assertEqual(result.outcome, validator.GENERAL_QUESTION_SUPPORTED)
        self.assertEqual(result.aspect_scores, {})
        self.assertEqual([p["chunk_id"] for p in result.validated_evidence], ["rel"])
        self.assertEqual(result.relevance_scores, {"rel": 3.5, "irr": -2.0})
        rejection = result.rejected_passages[0]
        self.assertEqual((rejection["chunk_id"], rejection["reason"]), ("irr", validator.NOT_RELEVANT))
        self.assertEqual(rejection["relevance_score"], -2.0)
        self.assertEqual(rejection["distance"], 0.3)

    def test_no_relevant_passage_is_insufficient(self):
        """No relevant passage gives INSUFFICIENT evidence."""
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: -0.5})
        result = validate(GENERAL_QUESTION, [passage("p", GENERAL_TEXT)], scorer)
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertEqual(result.outcome, validator.NO_RELEVANT_PASSAGE)

    def test_score_at_threshold_counts_as_relevant(self):
        """A score equal to the threshold counts as relevant."""
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: THRESHOLD})
        result = validate(GENERAL_QUESTION, [passage("p", GENERAL_TEXT)], scorer)
        self.assertEqual(result.evidence_status, "SUFFICIENT")

    def test_distance_and_relevance_are_independent(self):
        """A close passage is still rejected if MedCPT judges it irrelevant."""
        # Close in ChromaDB distance but judged irrelevant by MedCPT.
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: -3.0})
        result = validate(GENERAL_QUESTION, [passage("p", GENERAL_TEXT, distance=0.01)], scorer)
        self.assertEqual(result.outcome, validator.NO_RELEVANT_PASSAGE)

    def test_missing_relevance_threshold_is_a_configuration_error(self):
        """A missing relevance threshold raises ValidationConfigurationError."""
        with self.assertRaises(ValidationConfigurationError) as context:
            validate_evidence(
                GENERAL_QUESTION,
                [],
                relevance_threshold=None,
                scorer=make_scorer(GENERAL_QUESTION, {}),
            )
        self.assertIn("not configured", str(context.exception))
        self.assertIsInstance(context.exception, EvidenceValidationError)
        self.assertIsInstance(context.exception, ValueError)
        for bad in (True, math.nan, "1"):
            with self.subTest(threshold=bad):
                with self.assertRaises(ValidationConfigurationError):
                    validate(GENERAL_QUESTION, [], make_scorer(GENERAL_QUESTION, {}), relevance_threshold=bad)

    def test_invalid_max_distance_is_a_configuration_error(self):
        """An invalid max_distance raises ValidationConfigurationError."""
        for bad in (None, True, math.inf, "0.6"):
            with self.subTest(max_distance=bad):
                with self.assertRaises(ValidationConfigurationError):
                    validate(GENERAL_QUESTION, [], make_scorer(GENERAL_QUESTION, {}), max_distance=bad)

    def test_empty_question_is_not_a_configuration_error(self):
        """A blank question raises a plain ValueError, not a validation error."""
        with self.assertRaises(ValueError) as context:
            validate("  ", [passage("p", GENERAL_TEXT)], make_scorer("", {}))
        self.assertNotIsInstance(context.exception, EvidenceValidationError)


class CoverageTests(unittest.TestCase):
    """Tests for aspect coverage on a multi-part question (Stage C)."""
    def setUp(self):
        """Build the aspect queries and the symptoms and treatment passages."""
        self.symptoms_query = aspect_query(MULTI_QUESTION, "symptoms")
        self.causes_query = aspect_query(MULTI_QUESTION, "causes")
        self.treatment_query = aspect_query(MULTI_QUESTION, "treatment")
        self.passages = [passage("S1", SYMPTOMS_TEXT), passage("S2", TREATMENT_TEXT)]

    def scorer(self, aspect_scores, question_scores=None):
        """Return a fake scorer for the multi-part question with the given aspect scores."""
        question_scores = question_scores or {SYMPTOMS_TEXT: 2.0, TREATMENT_TEXT: 2.0}
        return make_scorer(MULTI_QUESTION, question_scores, aspect_scores)

    def test_some_aspects_supported_is_partial(self):
        """Support for only some aspects gives PARTIAL evidence."""
        scorer = self.scorer({
            (self.symptoms_query, SYMPTOMS_TEXT): 4.0,
            (self.treatment_query, TREATMENT_TEXT): 3.0,
        })
        result = validate(MULTI_QUESTION, self.passages, scorer)
        self.assertEqual(result.evidence_status, "PARTIAL")
        self.assertEqual(result.outcome, validator.SOME_ASPECTS_SUPPORTED)
        self.assertEqual(result.requested_aspects, ("symptoms", "causes", "treatment"))
        self.assertEqual(result.covered_aspects, ("symptoms", "treatment"))
        self.assertEqual(result.missing_aspects, ("causes",))
        self.assertEqual(result.aspect_support, {"symptoms": ("S1",), "treatment": ("S2",)})
        self.assertEqual([p["chunk_id"] for p in result.validated_evidence], ["S1", "S2"])

    def test_all_aspects_supported_is_sufficient(self):
        """Support for every aspect gives SUFFICIENT evidence."""
        causes_text = "Type 2 diabetes is caused by insulin resistance."
        passages = self.passages + [passage("S3", causes_text)]
        scorer = self.scorer(
            {
                (self.symptoms_query, SYMPTOMS_TEXT): 4.0,
                (self.causes_query, causes_text): 1.5,
                (self.treatment_query, TREATMENT_TEXT): 3.0,
            },
            {SYMPTOMS_TEXT: 2.0, TREATMENT_TEXT: 2.0, causes_text: 1.0},
        )
        result = validate(MULTI_QUESTION, passages, scorer)
        self.assertEqual(result.evidence_status, "SUFFICIENT")
        self.assertEqual(result.outcome, validator.ALL_ASPECTS_SUPPORTED)
        self.assertEqual(result.missing_aspects, ())
        self.assertEqual(len(result.validated_evidence), 3)

    def test_no_aspect_supported_is_insufficient(self):
        """Support for no aspect gives INSUFFICIENT evidence."""
        result = validate(MULTI_QUESTION, self.passages, self.scorer({}))
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertEqual(result.outcome, validator.NO_ASPECT_SUPPORTED)
        self.assertEqual(result.validated_evidence, [])
        self.assertEqual(result.missing_aspects, ("symptoms", "causes", "treatment"))
        self.assertEqual(
            {r["reason"] for r in result.rejected_passages},
            {validator.SUPPORTS_NO_REQUESTED_ASPECT},
        )

    def test_keyword_alone_is_not_support(self):
        """An aspect keyword without a good MedCPT score is not support."""
        # The passage mentions "treatment" but MedCPT rejects the aspect query.
        scorer = self.scorer({(self.treatment_query, TREATMENT_TEXT): -1.0})
        result = validate(MULTI_QUESTION, [passage("S2", TREATMENT_TEXT)], scorer)
        self.assertEqual(result.evidence_status, "INSUFFICIENT")

    def test_model_score_alone_is_not_support(self):
        """A passage without an aspect cue is not scored for that aspect."""
        # A high aspect score cannot count without an aspect cue in the text:
        # the pair is never even scored.
        scorer = self.scorer({(self.causes_query, SYMPTOMS_TEXT): 9.0})
        validate(MULTI_QUESTION, [passage("S1", SYMPTOMS_TEXT)], scorer)
        scored_queries = {query for query, _ in scorer.calls[0]}
        self.assertNotIn(self.causes_query, scored_queries)

    def test_strong_aspect_score_counts_despite_weak_question_score(self):
        """A strong aspect score keeps a passage that scores low on the full question."""
        # A passage that answers only one part of a multi-part question scores
        # low against the full question but high against its aspect query.
        scorer = self.scorer(
            {(self.treatment_query, TREATMENT_TEXT): 3.0},
            {SYMPTOMS_TEXT: -1.0, TREATMENT_TEXT: -0.5},
        )
        result = validate(MULTI_QUESTION, self.passages, scorer)
        self.assertEqual(result.evidence_status, "PARTIAL")
        self.assertEqual(result.covered_aspects, ("treatment",))
        self.assertEqual(result.missing_aspects, ("symptoms", "causes"))
        self.assertEqual([p["chunk_id"] for p in result.validated_evidence], ["S2"])
        self.assertEqual(result.relevance_scores["S2"], -0.5)
        # The aspect score that actually decided acceptance is recorded.
        self.assertEqual(result.aspect_scores["S2"], {"treatment": 3.0})
        self.assertEqual(result.aspect_scores["S1"], {"symptoms": -5.0})
        rejection = result.rejected_passages[0]
        self.assertEqual((rejection["chunk_id"], rejection["reason"]), ("S1", validator.NOT_RELEVANT))

    def test_low_question_and_low_aspect_scores_are_not_relevant(self):
        """A passage with low question and aspect scores is rejected."""
        scorer = self.scorer(
            {(self.symptoms_query, SYMPTOMS_TEXT): -2.0, (self.treatment_query, TREATMENT_TEXT): -0.1},
            {SYMPTOMS_TEXT: -1.0, TREATMENT_TEXT: -0.5},
        )
        result = validate(MULTI_QUESTION, self.passages, scorer)
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertEqual(result.outcome, validator.NO_RELEVANT_PASSAGE)
        self.assertEqual(result.validated_evidence, [])
        self.assertEqual(
            {r["reason"] for r in result.rejected_passages}, {validator.NOT_RELEVANT}
        )
        # Failed aspect scores are still reported for calibration.
        self.assertEqual(
            result.aspect_scores,
            {"S1": {"symptoms": -2.0}, "S2": {"treatment": -0.1}},
        )

    def test_aspect_scores_list_only_scored_pairs(self):
        """Only passage-aspect pairs that were scored appear in aspect_scores."""
        # Only aspects whose cue appears in the passage are scored and listed;
        # passages with no cue for any requested aspect are absent.
        scorer = self.scorer({(self.symptoms_query, SYMPTOMS_TEXT): 4.0})
        passages = self.passages + [passage("G", GENERAL_TEXT)]
        result = validate(MULTI_QUESTION, passages, scorer)
        self.assertEqual(set(result.aspect_scores), {"S1", "S2"})
        self.assertEqual(set(result.aspect_scores["S1"]), {"symptoms"})
        self.assertNotIn("G", result.aspect_scores)

    def test_aspect_score_is_ignored_for_general_questions(self):
        """For a general question only the full-question score is used."""
        # No aspects detected: only the full-question score decides.
        scorer = make_scorer(GENERAL_QUESTION, {TREATMENT_TEXT: -1.0})
        result = validate(GENERAL_QUESTION, [passage("S2", TREATMENT_TEXT)], scorer)
        self.assertEqual(result.outcome, validator.NO_RELEVANT_PASSAGE)
        self.assertEqual(len(scorer.calls[0]), 1)

    def test_single_aspect_question(self):
        """A single-aspect question is validated with its aspect query."""
        question = "How is diabetes treated?"
        query = aspect_query(question, "treatment")
        scorer = make_scorer(question, {TREATMENT_TEXT: 2.0}, {(query, TREATMENT_TEXT): 2.0})
        result = validate(question, [passage("S2", TREATMENT_TEXT)], scorer)
        self.assertEqual(result.requested_aspects, ("treatment",))
        self.assertEqual(result.evidence_status, "SUFFICIENT")

    def test_scoring_happens_in_one_call(self):
        """All pairs are scored in a single scorer call."""
        scorer = self.scorer({})
        validate(MULTI_QUESTION, self.passages, scorer)
        self.assertEqual(len(scorer.calls), 1)


class OutputCompatibilityTests(unittest.TestCase):
    """Tests that validation output keeps the retrieval format used by generation."""
    def test_text_metadata_and_chunk_ids_are_preserved(self):
        """Validated passages keep their text, metadata and chunk ids, and the input is not changed."""
        original = [
            passage("who_doc_page3_chunk0", GENERAL_TEXT, distance=0.21),
            passage("pubmed_doc_page9_chunk2", GENERAL_TEXT + " Also.", 0.33, metadata=None),
        ]
        snapshot = copy.deepcopy(original)
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: 1.0, GENERAL_TEXT + " Also.": 1.0})
        result = validate(GENERAL_QUESTION, original, scorer)

        self.assertEqual(result.validated_evidence, snapshot)
        self.assertEqual(original, snapshot)  # input not mutated
        self.assertIsNot(result.validated_evidence[0], original[0])

    def test_output_is_accepted_by_generation(self):
        """Validated evidence can be passed directly to the generator."""
        scorer = make_scorer(GENERAL_QUESTION, {GENERAL_TEXT: 1.0})
        result = validate(GENERAL_QUESTION, [passage("chunk-7", GENERAL_TEXT)], scorer)
        passages, sources, mapping = _prepare_evidence(result.validated_evidence)
        self.assertEqual(passages, [("S1", GENERAL_TEXT)])
        self.assertEqual(sources[0]["chunk_id"], "chunk-7")
        self.assertEqual(sources[0]["metadata"]["source"], "chunk-7.pdf")
        self.assertIn(result.evidence_status, {"SUFFICIENT", "PARTIAL", "INSUFFICIENT"})

    def test_invalid_retrieval_data_raises(self):
        """Malformed retrieval data raises InvalidRetrievedEvidenceError."""
        bad_inputs = [
            "not a list",
            None,
            [["not", "a", "mapping"]],
            [{"chunk_id": "x", "text": "", "metadata": {}, "distance": 0.1}],
            [{"chunk_id": "", "text": "t", "metadata": {}, "distance": 0.1}],
            [{"chunk_id": "x", "text": "t", "metadata": "src.pdf", "distance": 0.1}],
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidRetrievedEvidenceError):
                    validate(GENERAL_QUESTION, bad, make_scorer(GENERAL_QUESTION, {}))

    def test_duplicate_chunk_ids_raise_before_scoring(self):
        """Duplicate chunk ids raise InvalidRetrievedEvidenceError before scoring."""
        # Scores are keyed by chunk_id; a duplicate would overwrite another
        # passage's scores, so it is malformed input, not INSUFFICIENT.
        scorer = make_scorer(MULTI_QUESTION, {})
        duplicates = [passage("D", SYMPTOMS_TEXT), passage("D", TREATMENT_TEXT)]
        with self.assertRaises(InvalidRetrievedEvidenceError) as context:
            validate(MULTI_QUESTION, duplicates, scorer)
        self.assertIn("'D'", str(context.exception))
        self.assertEqual(scorer.calls, [])


def fake_model_modules(tokenizer=None, model=None, load_error=None):
    """Build fake torch / transformers modules so nothing real is loaded."""
    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = MagicMock()
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = MagicMock()
    fake_transformers.AutoModelForSequenceClassification = MagicMock()
    if load_error is not None:
        fake_transformers.AutoTokenizer.from_pretrained.side_effect = load_error
    else:
        fake_transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        fake_transformers.AutoModelForSequenceClassification.from_pretrained.return_value = model
    return {"torch": fake_torch, "transformers": fake_transformers}


class MedCPTModelTests(unittest.TestCase):
    """Tests for loading and running the MedCPT model, using fake modules."""
    def setUp(self):
        """Clear the cached MedCPT model before and after each test."""
        validator._get_relevance_model.cache_clear()
        self.addCleanup(validator._get_relevance_model.cache_clear)

    def test_model_loading_failure_raises_load_error(self):
        """A model loading failure raises RelevanceModelLoadError."""
        modules = fake_model_modules(load_error=OSError("model not found"))
        with patch.dict(sys.modules, modules):
            with self.assertRaises(RelevanceModelLoadError) as context:
                validate_evidence(
                    GENERAL_QUESTION, [passage("p", GENERAL_TEXT)], relevance_threshold=THRESHOLD
                )
        self.assertIsInstance(context.exception.__cause__, OSError)
        self.assertIsInstance(context.exception, EvidenceValidationError)

    def test_inference_failure_raises_inference_error(self):
        """A failure while scoring raises RelevanceModelInferenceError."""
        model = MagicMock(side_effect=RuntimeError("out of memory"))
        modules = fake_model_modules(tokenizer=MagicMock(return_value={}), model=model)
        with patch.dict(sys.modules, modules):
            with self.assertRaises(RelevanceModelInferenceError) as context:
                validate_evidence(
                    GENERAL_QUESTION, [passage("p", GENERAL_TEXT)], relevance_threshold=THRESHOLD
                )
        self.assertIsInstance(context.exception.__cause__, RuntimeError)

    def test_scorer_failures_raise_inference_error(self):
        """A scorer that fails or returns bad scores raises RelevanceModelInferenceError."""
        def raising(pairs):
            """Fake scorer that always fails."""
            raise RuntimeError("boom")

        bad_scorers = [
            raising,
            lambda pairs: [],                      # wrong number of scores
            lambda pairs: [math.nan] * len(pairs),  # non-finite
            lambda pairs: ["high"] * len(pairs),    # non-numeric
        ]
        for scorer in bad_scorers:
            with self.subTest(scorer=scorer):
                with self.assertRaises(RelevanceModelInferenceError):
                    validate(GENERAL_QUESTION, [passage("p", GENERAL_TEXT)], scorer)

    def test_model_is_loaded_once_and_batched(self):
        """The model is loaded once and pairs are scored in batches."""
        logits = MagicMock()
        logits.reshape.return_value.tolist.side_effect = [[1.0] * 8, [2.0] * 2]
        model = MagicMock(return_value=MagicMock(logits=logits))
        tokenizer = MagicMock(return_value={})
        modules = fake_model_modules(tokenizer=tokenizer, model=model)
        with patch.dict(sys.modules, modules):
            scores = score_relevance([("q", f"p{i}") for i in range(10)])
            validator._get_relevance_model()
            loader = modules["transformers"].AutoModelForSequenceClassification.from_pretrained
        self.assertEqual(scores, [1.0] * 8 + [2.0] * 2)
        self.assertEqual(model.call_count, 2)  # batches of MEDCPT_BATCH_SIZE (8)
        loader.assert_called_once_with(validator.MEDCPT_MODEL_NAME)
        model.eval.assert_called_once()
        first_call = tokenizer.call_args_list[0]
        self.assertEqual(first_call.kwargs["max_length"], validator.MEDCPT_MAX_LENGTH)
        self.assertTrue(first_call.kwargs["truncation"])

    def test_technical_failure_is_never_insufficient(self):
        """A technical scoring failure raises an error instead of giving INSUFFICIENT."""
        with self.assertRaises(EvidenceValidationError):
            validate(GENERAL_QUESTION, [passage("p", GENERAL_TEXT)], lambda pairs: [])


if __name__ == "__main__":
    unittest.main()
