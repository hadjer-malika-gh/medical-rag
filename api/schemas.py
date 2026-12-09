"""Request and response models of the STETHOSCOPE HTTP API.

Every field is filled from the real ``PipelineResult``; fields the pipeline
cannot provide (authors, years, match percentages ...) do not exist here.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_QUESTION_LENGTH = 2000


class ChatRequest(BaseModel):
    """A medical question sent by the frontend."""

    question: str = Field(
        ...,
        description="The question to answer from the WHO and PubMed documents.",
        examples=["What are the common symptoms of asthma?"],
        max_length=MAX_QUESTION_LENGTH,
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        """Strip whitespace and reject an empty question."""
        value = value.strip()
        if not value:
            raise ValueError("The question must not be empty.")
        return value


class Source(BaseModel):
    """One evidence passage cited in the answer, with its real index metadata."""

    evidence_id: str = Field(..., description='Citation ID used in the answer, e.g. "S1".')
    document: str | None = Field(None, description="Source PDF file name.")
    source_type: str | None = Field(None, description='"WHO" or "PubMed".')
    page: int | str | None = Field(None, description="Page number in the source PDF.")
    disease: str | None = None
    category: str | None = None
    chunk_id: str | None = Field(None, description="ChromaDB chunk identifier.")
    text: str | None = Field(None, description="The validated passage text given to the model.")


class AspectValidation(BaseModel):
    """How the requested aspects of the question were covered by the evidence."""

    outcome: str = Field(..., description="Validation outcome code.")
    requested: list[str] = Field(default_factory=list, description="Aspects detected in the question.")
    covered: list[str] = Field(default_factory=list, description="Aspects supported by kept passages.")
    missing: list[str] = Field(default_factory=list, description="Aspects without supporting evidence.")


class ChatResponse(BaseModel):
    """The pipeline outcome for one question, ready for display."""

    question: str
    answer: str = Field(
        ...,
        description="Answer text with inline [S#] citations (no plain-text Sources block), "
        "the refusal sentence, or a user-facing error message.",
    )
    status: Literal["generated", "refused", "error"] = Field(
        ..., description="generated, refused (no answer from the documents) or error (system failure)."
    )
    evidence_status: Literal["SUFFICIENT", "PARTIAL", "INSUFFICIENT"] | None = Field(
        None, description="Evidence validation result; null if the pipeline failed before it."
    )
    stage: str = Field(..., description="Pipeline stage that produced the outcome.")
    refusal_reason: Literal["personal_diagnosis", "personal_dosing", "insufficient_evidence"] | None = Field(
        None, description="Why the question was refused; null unless status is refused."
    )
    citations: list[str] = Field(default_factory=list, description="Cited evidence IDs in order of first use.")
    sources: list[Source] = Field(default_factory=list, description="Only the sources cited in the answer.")
    aspect_validation: AspectValidation | None = None
    timings: dict[str, float] = Field(default_factory=dict, description="Seconds per pipeline stage.")
    total_seconds: float = 0.0
    generation_attempts: int | None = Field(
        None, description="Model calls used (1, or 2 after a citation retry); null if no generation ran."
    )


class DatabaseHealth(BaseModel):
    """Database configuration check (paths only; the database is not opened)."""

    ok: bool
    path: str | None = None
    detail: str | None = None


class LLMHealth(BaseModel):
    """Generation provider check (no model is loaded)."""

    provider: str
    model: str
    reachable: bool | None = Field(None, description="Ollama server answered; null for hosted providers.")
    detail: str | None = None


class HealthResponse(BaseModel):
    """Lightweight health report."""

    status: Literal["ok", "degraded"]
    database: DatabaseHealth
    llm: LLMHealth


class ErrorResponse(BaseModel):
    """Error body for HTTP errors (never contains stack traces)."""

    detail: str
