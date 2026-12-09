"""Convert a ``PipelineResult`` into the API response.

Follows the Gradio app (``app.py``): the plain-text Sources block that the
generator appends is removed from the answer, and only sources whose IDs are
cited in the remaining answer text are returned. Nothing is added that the
pipeline did not produce; the technical ``error`` detail is not exposed.
"""

from __future__ import annotations

import re
from typing import Any

from api.schemas import AspectValidation, ChatResponse, Source
from src.validation.aspects import ASPECT_LABELS

_SOURCES_SEPARATOR = "\n\nSources:"
# Same pattern as src.generation.generator._CITATION_GROUP: "[S1]" or "[S1, S3]".
_CITATION_GROUP = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")


def strip_sources_section(answer: str) -> str:
    """Remove the generator's plain-text Sources block (the UI shows sources itself)."""
    head, separator, _ = answer.partition(_SOURCES_SEPARATOR)
    return head if separator else answer


def citation_ids_in_order(answer: str) -> list[str]:
    """Return cited evidence IDs in order of first appearance, grouped citations included."""
    seen: list[str] = []
    for group in _CITATION_GROUP.findall(answer):
        for part in re.split(r"[,;]", group):
            evidence_id = part.strip()
            if evidence_id not in seen:
                seen.append(evidence_id)
    return seen


def _cited_sources(result: Any, cited: list[str]) -> list[Source]:
    """Build Source entries for the cited IDs that exist in the pipeline's sources."""
    mapping = result.generation.evidence_id_mapping if result.generation is not None else {}
    by_id = {source.get("evidence_id"): source for source in result.sources}
    sources = []
    for evidence_id in cited:
        source = by_id.get(evidence_id)
        if source is None:
            # The generator's citation check rejects unknown IDs, so this
            # should not happen; never invent a source for it.
            continue
        meta = source.get("metadata") or {}
        sources.append(
            Source(
                evidence_id=evidence_id,
                document=meta.get("source"),
                source_type=meta.get("source_type"),
                page=meta.get("page"),
                disease=meta.get("disease"),
                category=meta.get("category"),
                chunk_id=source.get("chunk_id"),
                text=(mapping.get(evidence_id) or {}).get("text"),
            )
        )
    return sources


def _aspect_validation(result: Any) -> AspectValidation | None:
    """Return requested, covered and missing aspects as readable labels."""
    validation = result.validation
    if validation is None:
        return None

    def labels(names: Any) -> list[str]:
        """Map aspect names to their display labels."""
        return [ASPECT_LABELS.get(name, name) for name in names]

    return AspectValidation(
        outcome=validation.outcome,
        requested=labels(validation.requested_aspects),
        covered=labels(validation.covered_aspects),
        missing=labels(validation.missing_aspects),
    )


def to_response(result: Any) -> ChatResponse:
    """Serialize one ``PipelineResult`` for the frontend."""
    answer = strip_sources_section(result.answer)
    refusal_reason = None
    if result.status == "refused":
        refusal_reason = result.precheck or "insufficient_evidence"

    # Citations and sources only for generated answers; a refusal or an error
    # message cites nothing.
    cited = citation_ids_in_order(answer) if result.status == "generated" else []
    sources = _cited_sources(result, cited) if cited else []

    generation = result.generation
    return ChatResponse(
        question=result.question,
        answer=answer,
        status=result.status,
        evidence_status=result.evidence_status,
        stage=result.stage,
        refusal_reason=refusal_reason,
        citations=[source.evidence_id for source in sources],
        sources=sources,
        aspect_validation=_aspect_validation(result),
        timings={stage: round(seconds, 3) for stage, seconds in result.timings.items()},
        total_seconds=round(sum(result.timings.values()), 3),
        generation_attempts=generation.attempts if generation is not None and generation.attempts else None,
    )
