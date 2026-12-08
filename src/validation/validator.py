"""Evidence validation between retrieval and answer generation.

``validate_evidence`` decides which retrieved passages may be given to
``generate_answer`` and with which evidence status:

A. ChromaDB distance filter: passages with a cosine distance above
   ``MAX_CHROMA_DISTANCE`` (or an invalid distance) are rejected.
B. MedCPT relevance: the MedCPT Cross-Encoder scores each remaining passage
   against the question. Scores are raw model outputs (logits), kept
   separate from ChromaDB distances, and are not probabilities.
C. Aspect detection: rule-based detection of what the question asks for
   (symptoms, causes, treatment, ...); see ``src.validation.aspects``.
D. Coverage: a passage supports an aspect only if it contains an aspect cue
   *and* MedCPT scores it at or above the threshold for an aspect-focused
   query (for example "Treatment of malaria").

A passage is relevant when its score for the full question, or for any
requested aspect it supports, reaches ``relevance_threshold``. Aspects are
therefore judged independently: a passage answering only one part of a
multi-part question is not discarded because it scores lower against the
whole question. Passages that are relevant by neither measure are rejected.

Status: every requested aspect supported -> SUFFICIENT; some -> PARTIAL;
none -> INSUFFICIENT. A general question (no aspect detected) is SUFFICIENT
when at least one passage is relevant.

Technical failures (invalid retrieval data, model loading or inference
errors, a missing or invalid threshold) raise ``EvidenceValidationError``
subclasses. An empty question raises ``ValueError``. Neither is reported as
INSUFFICIENT, which always means validation completed and found too little
evidence.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from numbers import Real
from typing import Any

from src.validation.aspects import (
    aspect_query,
    detect_aspects,
    passage_mentions_aspect,
)
from src.validation.config import (
    MAX_CHROMA_DISTANCE,
    MEDCPT_BATCH_SIZE,
    MEDCPT_MAX_LENGTH,
    MEDCPT_MODEL_NAME,
    MEDCPT_RELEVANCE_THRESHOLD,
)


RelevanceScorer = Callable[[list[tuple[str, str]]], list[float]]

# Outcome codes explain why a status was reached.
NO_RETRIEVED_PASSAGES = "no_retrieved_passages"
NO_PASSAGE_WITHIN_DISTANCE = "no_passage_within_distance_threshold"
NO_RELEVANT_PASSAGE = "no_relevant_passage"
NO_ASPECT_SUPPORTED = "no_requested_aspect_supported"
SOME_ASPECTS_SUPPORTED = "some_requested_aspects_supported"
ALL_ASPECTS_SUPPORTED = "all_requested_aspects_supported"
GENERAL_QUESTION_SUPPORTED = "general_question_supported"

# Rejection reasons recorded per passage.
INVALID_DISTANCE = "invalid_distance"
DISTANCE_ABOVE_THRESHOLD = "distance_above_threshold"
NOT_RELEVANT = "not_relevant"
SUPPORTS_NO_REQUESTED_ASPECT = "supports_no_requested_aspect"


class EvidenceValidationError(Exception):
    """Base class for technical failures that stop evidence validation."""


class ValidationConfigurationError(EvidenceValidationError, ValueError):
    """A validation threshold is missing or invalid.

    Also a ``ValueError`` for compatibility, but catch it (or
    ``EvidenceValidationError``) before any ``ValueError`` handler meant for
    bad user input, so a configuration fault is never shown as a user mistake.
    """


class InvalidRetrievedEvidenceError(EvidenceValidationError):
    """The retrieved passages do not have the structure retrieval returns."""


class RelevanceModelLoadError(EvidenceValidationError):
    """The MedCPT Cross-Encoder could not be loaded."""


class RelevanceModelInferenceError(EvidenceValidationError):
    """The MedCPT Cross-Encoder failed or returned unusable scores."""


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of evidence validation.

    ``validated_evidence`` and ``evidence_status`` are passed unchanged to
    ``generate_answer``. The other fields explain the decision.
    """

    validated_evidence: list[dict[str, Any]]
    evidence_status: str
    outcome: str
    requested_aspects: tuple[str, ...] = ()
    covered_aspects: tuple[str, ...] = ()
    missing_aspects: tuple[str, ...] = ()
    aspect_support: dict[str, tuple[str, ...]] = field(default_factory=dict)
    relevance_scores: dict[str, float] = field(default_factory=dict)
    # chunk_id -> {aspect: MedCPT score for the aspect-focused query}. Only
    # pairs that were scored (passage contains the aspect cue) appear here.
    aspect_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    rejected_passages: list[dict[str, Any]] = field(default_factory=list)


@lru_cache(maxsize=1)
def _get_relevance_model():
    """Load the MedCPT Cross-Encoder once (CPU) and cache it."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MEDCPT_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MEDCPT_MODEL_NAME)
        model.eval()
    except Exception as error:
        raise RelevanceModelLoadError(
            f"Could not load the MedCPT Cross-Encoder '{MEDCPT_MODEL_NAME}': {error}"
        ) from error
    return torch, tokenizer, model


def score_relevance(pairs: list[tuple[str, str]]) -> list[float]:
    """Return one MedCPT relevance score (logit) per (query, passage) pair.

    Higher means more relevant. Scores are not probabilities and are only
    comparable with thresholds calibrated for this model.
    """
    torch, tokenizer, model = _get_relevance_model()
    scores: list[float] = []
    try:
        with torch.no_grad():
            for start in range(0, len(pairs), MEDCPT_BATCH_SIZE):
                batch = pairs[start : start + MEDCPT_BATCH_SIZE]
                encoded = tokenizer(
                    [query for query, _ in batch],
                    [passage for _, passage in batch],
                    truncation=True,
                    padding=True,
                    max_length=MEDCPT_MAX_LENGTH,
                    return_tensors="pt",
                )
                logits = model(**encoded).logits
                scores.extend(float(value) for value in logits.reshape(-1).tolist())
    except Exception as error:
        raise RelevanceModelInferenceError(
            f"MedCPT Cross-Encoder inference failed: {error}"
        ) from error
    return scores


def _check_threshold(name: str, value: Any) -> float:
    """Return a threshold as a float, raising ValidationConfigurationError if it is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValidationConfigurationError(f"{name} must be a finite number.")
    return float(value)


def _check_retrieved(retrieved_documents: Any) -> list[Mapping[str, Any]]:
    """Reject input that does not look like ``retrieve_documents`` output."""
    if isinstance(retrieved_documents, (str, bytes)) or not isinstance(
        retrieved_documents, Sequence
    ):
        raise InvalidRetrievedEvidenceError("Retrieved evidence must be a list of passages.")
    passages = list(retrieved_documents)
    seen_ids: set[str] = set()
    for index, passage in enumerate(passages):
        if not isinstance(passage, Mapping):
            raise InvalidRetrievedEvidenceError(f"Passage {index} is not a mapping.")
        chunk_id = passage.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise InvalidRetrievedEvidenceError(f"Passage {index} has no chunk_id.")
        # Scores and aspect support are keyed by chunk_id, so a duplicate
        # would silently overwrite another passage's scores.
        if chunk_id in seen_ids:
            raise InvalidRetrievedEvidenceError(
                f"Passage {index} repeats chunk_id '{chunk_id}'; chunk_ids must be unique."
            )
        seen_ids.add(chunk_id)
        text = passage.get("text")
        if not isinstance(text, str) or not text.strip():
            raise InvalidRetrievedEvidenceError(f"Passage {index} ('{chunk_id}') has no text.")
        metadata = passage.get("metadata")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise InvalidRetrievedEvidenceError(
                f"Passage {index} ('{chunk_id}') metadata is not a mapping."
            )
    return passages


def _valid_distance(distance: Any) -> bool:
    """Cosine distances lie in [0, 2]; anything else is invalid."""
    return (
        not isinstance(distance, bool)
        and isinstance(distance, Real)
        and math.isfinite(distance)
        and 0.0 <= distance <= 2.0
    )


def _score_pairs(scorer: RelevanceScorer, pairs: list[tuple[str, str]]) -> list[float]:
    """Run the scorer and reject missing or non-finite scores."""
    try:
        scores = scorer(pairs)
    except EvidenceValidationError:
        raise
    except Exception as error:
        raise RelevanceModelInferenceError(
            f"Relevance scoring failed: {error}"
        ) from error
    try:
        scores = [float(score) for score in scores]
    except (TypeError, ValueError) as error:
        raise RelevanceModelInferenceError("Relevance scorer returned non-numeric scores.") from error
    if len(scores) != len(pairs) or not all(math.isfinite(score) for score in scores):
        raise RelevanceModelInferenceError(
            f"Relevance scorer returned {len(scores)} usable score(s) for {len(pairs)} pair(s)."
        )
    return scores


def validate_evidence(
    question: str,
    retrieved_documents: Sequence[Mapping[str, Any]],
    *,
    max_distance: float = MAX_CHROMA_DISTANCE,
    relevance_threshold: float | None = MEDCPT_RELEVANCE_THRESHOLD,
    scorer: RelevanceScorer | None = None,
) -> ValidationResult:
    """Validate retrieved passages and choose the evidence status.

    Args:
        question: The user's question.
        retrieved_documents: Output of ``retrieve_documents``: dicts with
            ``chunk_id``, ``text``, ``metadata`` and ``distance``.
        max_distance: Reject passages whose ChromaDB distance is above this.
        relevance_threshold: Minimum MedCPT score for relevance and for aspect
            support. Must be set; there is no calibrated default.
        scorer: Relevance scorer; defaults to the MedCPT Cross-Encoder.

    Raises:
        ValueError: empty question (user input).
        ValidationConfigurationError: unset or invalid threshold.
        InvalidRetrievedEvidenceError: malformed retrieved passages.
        RelevanceModelLoadError / RelevanceModelInferenceError: MedCPT failed.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    max_distance = _check_threshold("max_distance", max_distance)
    if relevance_threshold is None:
        raise ValidationConfigurationError(
            "MedCPT relevance_threshold is not configured. It must be calibrated "
            "on the evaluation set and set in src/validation/config.py "
            "(MEDCPT_RELEVANCE_THRESHOLD) or passed explicitly."
        )
    relevance_threshold = _check_threshold("relevance_threshold", relevance_threshold)
    question = question.strip()
    passages = _check_retrieved(retrieved_documents)
    requested = detect_aspects(question)

    def insufficient(outcome, rejected, scores=None, per_aspect=None):
        """Build an INSUFFICIENT ValidationResult with no validated evidence and all aspects missing."""
        return ValidationResult(
            validated_evidence=[],
            evidence_status="INSUFFICIENT",
            outcome=outcome,
            requested_aspects=requested,
            missing_aspects=requested,
            relevance_scores=scores or {},
            aspect_scores=per_aspect or {},
            rejected_passages=rejected,
        )

    if not passages:
        return insufficient(NO_RETRIEVED_PASSAGES, [])

    # Stage A: ChromaDB distance filter.
    rejected: list[dict[str, Any]] = []
    within_distance = []
    for passage in passages:
        distance = passage.get("distance")
        if not _valid_distance(distance):
            rejected.append(
                {"chunk_id": passage["chunk_id"], "reason": INVALID_DISTANCE, "distance": distance}
            )
        elif distance > max_distance:
            rejected.append(
                {
                    "chunk_id": passage["chunk_id"],
                    "reason": DISTANCE_ABOVE_THRESHOLD,
                    "distance": float(distance),
                }
            )
        else:
            within_distance.append(passage)
    if not within_distance:
        return insufficient(NO_PASSAGE_WITHIN_DISTANCE, rejected)

    # Stages B and D share one scoring call: question pairs first, then
    # aspect-focused pairs for passages containing an aspect cue.
    pairs = [(question, passage["text"]) for passage in within_distance]
    aspect_pairs: list[tuple[int, str]] = []
    for index, passage in enumerate(within_distance):
        for aspect in requested:
            if passage_mentions_aspect(passage["text"], aspect):
                aspect_pairs.append((index, aspect))
                pairs.append((aspect_query(question, aspect), passage["text"]))

    scores = _score_pairs(scorer or score_relevance, pairs)
    question_scores = scores[: len(within_distance)]
    aspect_scores = scores[len(within_distance) :]

    # Stage D (computed first): aspect support = cue present and the
    # aspect-focused score reaches the threshold.
    support: dict[str, list[str]] = {aspect: [] for aspect in requested}
    supporting_indexes = set()
    per_aspect_scores: dict[str, dict[str, float]] = {}
    for (index, aspect), score in zip(aspect_pairs, aspect_scores):
        chunk_id = within_distance[index]["chunk_id"]
        per_aspect_scores.setdefault(chunk_id, {})[aspect] = score
        if score >= relevance_threshold:
            support[aspect].append(within_distance[index]["chunk_id"])
            supporting_indexes.add(index)

    # Stage B: a passage is relevant if its full-question score OR a
    # supported aspect score reaches the threshold, so a passage that
    # strongly answers one part of a multi-part question is not discarded.
    relevance_scores = {}
    relevant_indexes = set()
    for index, (passage, score) in enumerate(zip(within_distance, question_scores)):
        relevance_scores[passage["chunk_id"]] = score
        if score >= relevance_threshold or index in supporting_indexes:
            relevant_indexes.add(index)
        else:
            rejected.append(
                {
                    "chunk_id": passage["chunk_id"],
                    "reason": NOT_RELEVANT,
                    "distance": float(passage["distance"]),
                    "relevance_score": score,
                }
            )
    if not relevant_indexes:
        return insufficient(NO_RELEVANT_PASSAGE, rejected, relevance_scores, per_aspect_scores)

    # General question: no aspect to cover, relevance is the only test.
    if not requested:
        return ValidationResult(
            validated_evidence=[
                dict(passage)
                for index, passage in enumerate(within_distance)
                if index in relevant_indexes
            ],
            evidence_status="SUFFICIENT",
            outcome=GENERAL_QUESTION_SUPPORTED,
            relevance_scores=relevance_scores,
            rejected_passages=rejected,
        )

    # Stage D: relevant passages that support no requested aspect.
    for index in sorted(relevant_indexes - supporting_indexes):
        passage = within_distance[index]
        rejected.append(
            {
                "chunk_id": passage["chunk_id"],
                "reason": SUPPORTS_NO_REQUESTED_ASPECT,
                "distance": float(passage["distance"]),
                "relevance_score": relevance_scores[passage["chunk_id"]],
            }
        )

    covered = tuple(aspect for aspect in requested if support[aspect])
    missing = tuple(aspect for aspect in requested if not support[aspect])
    aspect_support = {aspect: tuple(ids) for aspect, ids in support.items() if ids}

    if not covered:
        return insufficient(NO_ASPECT_SUPPORTED, rejected, relevance_scores, per_aspect_scores)

    return ValidationResult(
        validated_evidence=[
            dict(passage)
            for index, passage in enumerate(within_distance)
            if index in supporting_indexes
        ],
        evidence_status="SUFFICIENT" if not missing else "PARTIAL",
        outcome=ALL_ASPECTS_SUPPORTED if not missing else SOME_ASPECTS_SUPPORTED,
        requested_aspects=requested,
        covered_aspects=covered,
        missing_aspects=missing,
        aspect_support=aspect_support,
        relevance_scores=relevance_scores,
        aspect_scores=per_aspect_scores,
        rejected_passages=rejected,
    )
