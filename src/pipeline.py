"""End-to-end online pipeline for STETHOSCOPE.

question -> BGE-M3 embedding -> ChromaDB top-k retrieval -> evidence
validation (distance, MedCPT relevance, aspect coverage) -> grounded answer
generation with Ollama.

System failures (embedding model, vector store, relevance model) are reported
as ``status="error"`` and are never turned into an insufficient-evidence
refusal: "the system broke" and "the documents do not contain the answer" are
different outcomes and must stay distinguishable for users and evaluation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

from src.generation.generator import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    GenerationResult,
    generate_answer,
)
from src.retrieval.errors import RetrievalError
from src.retrieval.retrieval import retrieve_documents
from src.safety.precheck import check_personal_request
from src.validation.aspects import ASPECT_LABELS
from src.validation.validator import (
    EvidenceValidationError,
    ValidationResult,
    validate_evidence,
)

DEFAULT_TOP_K = 5

PipelineStatus = Literal["generated", "refused", "error"]


@dataclass(frozen=True)
class PipelineResult:
    """Everything the UI and the evaluation need about one answered question.

    Attributes:
        question: The question as received.
        answer: Final answer text (with app-built Sources section), the
            refusal message, or a user-facing error message.
        status: ``generated``, ``refused`` (insufficient evidence) or
            ``error`` (system failure at any stage).
        evidence_status: ``SUFFICIENT``, ``PARTIAL``, ``INSUFFICIENT`` or
            ``None`` when the pipeline failed before validation finished.
        stage: Stage that produced the outcome: ``safety_precheck``,
            ``embedding``, ``retrieval``, ``validation`` or ``generation``.
        error: Technical error detail when ``status == "error"``.
        sources: Sources cited by the answer (document, page, category...).
        retrieved: Raw top-k passages from ChromaDB.
        validation: Full validation result, when validation ran.
        timings: Seconds spent per stage.
        generation: The generator's result (attempts, first-attempt error),
            when generation ran.
        precheck: Reason the safety pre-check refused the question
            (``personal_diagnosis`` or ``personal_dosing``), else ``None``.
    """

    question: str
    answer: str
    status: PipelineStatus
    evidence_status: str | None
    stage: str
    error: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    validation: ValidationResult | None = None
    timings: dict[str, float] = field(default_factory=dict)
    generation: GenerationResult | None = None
    precheck: str | None = None


SYSTEM_ERROR_MESSAGE = (
    "A system error prevented STETHOSCOPE from answering this question. "
    "This is not a statement about the medical documents. Please try again later."
)


def _error(question: str, stage: str, error: BaseException | str, **extra: Any) -> PipelineResult:
    """Build a PipelineResult for a failure at the given stage, with the system error message."""
    return PipelineResult(
        question=question,
        answer=SYSTEM_ERROR_MESSAGE,
        status="error",
        evidence_status=extra.pop("evidence_status", None),
        stage=stage,
        error=f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else error,
        **extra,
    )


def answer_question(
    question: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    embedder: Callable[[str], list[float]] | None = None,
    retriever: Callable[..., list[dict[str, Any]]] | None = None,
    validator: Callable[..., ValidationResult] | None = None,
    generator: Callable[[str, Sequence[dict[str, Any]], str], GenerationResult] | None = None,
    validation_kwargs: dict[str, Any] | None = None,
    on_token: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Answer one medical question from the indexed documents.

    Args:
        question: User question.
        top_k: Number of passages to retrieve from ChromaDB.
        embedder, retriever, validator, generator: Injectable stage
            implementations (default: the real BGE-M3 / Chroma / MedCPT /
            Ollama stages). Used by tests and by the evaluation script.
        validation_kwargs: Extra keyword arguments for ``validate_evidence``
            (for example ``relevance_threshold`` during calibration).
        on_token: Optional streaming callback, forwarded to the generator. It
            receives the draft answer so far; the returned result is the
            only validated answer.

    Returns:
        A ``PipelineResult``. This function does not raise for system
        failures; they are returned with ``status="error"``.

    Raises:
        ValueError: ``question`` is empty or not a string (caller error).
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    question = question.strip()

    # 0. Safety pre-check. Personal diagnosis or dosing requests are refused
    # before any model is loaded, any document is retrieved or the LLM is called.
    precheck_reason = check_personal_request(question)
    if precheck_reason is not None:
        return PipelineResult(
            question=question,
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            status="refused",
            evidence_status="INSUFFICIENT",
            stage="safety_precheck",
            precheck=precheck_reason,
        )

    embedder = embedder or _default_embedder
    retriever = retriever or retrieve_documents
    validator = validator or validate_evidence
    generator = generator or generate_answer
    timings: dict[str, float] = {}

    # 1. Embedding. Any failure here is a model/system problem.
    start = time.perf_counter()
    try:
        query_embedding = embedder(question)
    except Exception as error:  # noqa: BLE001 - reported as system error
        return _error(question, "embedding", error, timings=timings)
    timings["embedding"] = time.perf_counter() - start

    # 2. Retrieval.
    start = time.perf_counter()
    try:
        retrieved = retriever(query_embedding, top_k=top_k)
    except (RetrievalError, ValueError) as error:
        return _error(question, "retrieval", error, timings=timings)
    timings["retrieval"] = time.perf_counter() - start

    # 3. Evidence validation.
    start = time.perf_counter()
    try:
        validation = validator(question, retrieved, **(validation_kwargs or {}))
    except EvidenceValidationError as error:
        return _error(question, "validation", error, retrieved=retrieved, timings=timings)
    timings["validation"] = time.perf_counter() - start

    # 4. Generation (or canned refusal when evidence is INSUFFICIENT).
    start = time.perf_counter()
    try:
        generator_kwargs: dict[str, Any] = {"on_token": on_token} if on_token is not None else {}
        if validation.missing_aspects:
            # Lets the generator limit a PARTIAL answer to the covered aspects
            # and state the missing ones.
            generator_kwargs["covered_aspects"] = [
                ASPECT_LABELS.get(a, a) for a in validation.covered_aspects
            ]
            generator_kwargs["missing_aspects"] = [
                ASPECT_LABELS.get(a, a) for a in validation.missing_aspects
            ]
        generation = generator(
            question,
            validation.validated_evidence,
            validation.evidence_status,
            **generator_kwargs,
        )
    except ValueError as error:
        return _error(
            question,
            "generation",
            error,
            evidence_status=validation.evidence_status,
            retrieved=retrieved,
            validation=validation,
            timings=timings,
        )
    timings["generation"] = time.perf_counter() - start

    if generation.status == "error":
        return _error(
            question,
            "generation",
            generation.error or "generation failed",
            evidence_status=validation.evidence_status,
            sources=generation.sources,
            retrieved=retrieved,
            validation=validation,
            timings=timings,
            generation=generation,
        )

    return PipelineResult(
        question=question,
        answer=generation.answer,
        status=generation.status,
        evidence_status=validation.evidence_status,
        stage="validation" if generation.status == "refused" else "generation",
        sources=generation.sources,
        retrieved=retrieved,
        validation=validation,
        timings=timings,
        generation=generation,
    )


def _default_embedder(question: str) -> list[float]:
    """Embed the question with the default BGE-M3 query embedder."""
    # Imported lazily so that importing the pipeline (tests, UI) does not load
    # FlagEmbedding/torch until the first real question.
    from src.retrieval.embedding.query_embedder import embed_question

    return embed_question(question)
