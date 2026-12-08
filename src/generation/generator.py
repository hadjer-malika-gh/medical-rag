"""Generate final answers from validated retrieval evidence.

Ollama (llama3.1:8b) is the default generator. For the model comparison the
same prompt can be sent to OpenAI or Groq instead; see ``src/generation/config.py``.
"""

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Literal

import httpx
import ollama
import openai

from src.generation.config import (
    GENERATION_STREAM,
    DEFAULT_HOSTED_MODELS,
    GENERATION_TEMPERATURE,
    HOSTED_LLM_TIMEOUT,
    LLM_MODEL_NAME,
    LLM_PROVIDER,
    MAX_ANSWER_TOKENS,
    OLLAMA_HOST,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL_NAME,
    OPENAI_COMPATIBLE_PROVIDERS,
    SUPPORTED_LLM_PROVIDERS,
)
from src.generation.prompt import RETRY_INSTRUCTION, SYSTEM_PROMPT, build_user_prompt

SUPPORTED_EVIDENCE_STATUSES = frozenset({"SUFFICIENT", "PARTIAL", "INSUFFICIENT"})
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I cannot answer this question from the provided documents."
)
# Added by the application (not the model) after a PARTIAL answer, so the
# statement of what is missing always matches evidence validation.
MISSING_ASPECTS_NOTICE = (
    "Not answered from the available documents: {aspects}. The validated "
    "evidence does not cover this part of the question."
)
# One controlled retry when the answer fails the citation check.
MAX_CITATION_RETRIES = 1


class LLMProviderError(RuntimeError):
    """The configured LLM provider cannot be used (unknown name or missing API key)."""


def active_llm() -> tuple[str, str]:
    """Return the (provider, model name) that ``generate_answer`` will use."""
    if LLM_PROVIDER not in SUPPORTED_LLM_PROVIDERS:
        allowed = ", ".join(SUPPORTED_LLM_PROVIDERS)
        raise LLMProviderError(
            f"STETHOSCOPE_LLM_PROVIDER must be one of: {allowed} (got {LLM_PROVIDER!r})."
        )
    if LLM_MODEL_NAME:
        return LLM_PROVIDER, LLM_MODEL_NAME
    if LLM_PROVIDER == "ollama":
        return LLM_PROVIDER, OLLAMA_MODEL_NAME
    return LLM_PROVIDER, DEFAULT_HOSTED_MODELS[LLM_PROVIDER]


@dataclass(frozen=True)
class GenerationResult:
    """Structured answer, citations, and generation outcome."""

    answer: str
    evidence_status: str
    sources: list[dict[str, Any]]
    evidence_id_mapping: dict[str, dict[str, Any]]
    status: Literal["generated", "refused", "error"]
    error: str | None = None
    attempts: int = 0
    first_attempt_error: str | None = None
    first_attempt_output: str | None = None


def _normalize_status(evidence_status: str | Enum) -> str:
    """Return the evidence status as a string, raising ValueError if it is not supported."""
    status = (
        evidence_status.value
        if isinstance(evidence_status, Enum)
        else evidence_status
    )
    if not isinstance(status, str) or status not in SUPPORTED_EVIDENCE_STATUSES:
        allowed = ", ".join(sorted(SUPPORTED_EVIDENCE_STATUSES))
        raise ValueError(f"evidence_status must be one of: {allowed}.")
    return status


def _prepare_evidence(
    validated_evidence: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str, str]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Check the validated passages and build the prompt passages, source list and evidence-id mapping."""
    if isinstance(validated_evidence, (str, bytes)) or not isinstance(
        validated_evidence, Sequence
    ):
        raise TypeError("validated_evidence must be a sequence of passage mappings.")

    passages = []
    sources = []
    evidence_id_mapping = {}

    for index, item in enumerate(validated_evidence, start=1):
        if not isinstance(item, Mapping):
            raise TypeError(f"Evidence passage {index} must be a mapping.")

        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Evidence passage {index} must have non-empty text.")

        metadata = item.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise TypeError(f"Evidence passage {index} metadata must be a mapping.")

        evidence_id = f"S{index}"
        original_metadata = dict(metadata)
        passage_source = {
            "evidence_id": evidence_id,
            "metadata": original_metadata,
        }
        chunk_id = item.get("chunk_id")
        if chunk_id is not None:
            passage_source["chunk_id"] = chunk_id

        passages.append((evidence_id, text))
        sources.append(passage_source)
        evidence_id_mapping[evidence_id] = {
            "chunk_id": chunk_id,
            "text": text,
            "metadata": original_metadata,
        }

    return passages, sources, evidence_id_mapping


def _document_labels(sources: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Map each evidence ID to "<disease> (<source type>)" from its metadata.

    Shown to the model next to each passage so it can see when a passage
    comes from a document about a different condition. IDs without a disease
    in their metadata get no label.
    """
    labels = {}
    for source in sources:
        metadata = source["metadata"]
        disease = metadata.get("disease")
        if not disease:
            continue
        source_type = metadata.get("source_type")
        labels[source["evidence_id"]] = f"{disease} ({source_type})" if source_type else str(disease)
    return labels


# A citation is a bracket holding one or more evidence IDs: "[S1]" or a group
# such as "[S1, S3]" / "[S1; S2]". Groups must be parsed too, otherwise an
# invented ID inside a group would escape the unknown-ID check.
_CITATION_GROUP = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")


def extract_citation_ids(answer: str) -> set[str]:
    """Return every evidence ID cited inline, including grouped citations."""
    ids: set[str] = set()
    for group in _CITATION_GROUP.findall(answer):
        ids.update(part.strip() for part in re.split(r"[,;]", group))
    return ids


def _format_sources_section(sources: Sequence[Mapping[str, Any]]) -> str:
    """Format the "Sources:" section listing each evidence id with its metadata."""
    if not sources:
        return ""

    lines = ["Sources:"]
    for source in sources:
        details = []
        metadata = source["metadata"]
        for key, value in sorted(metadata.items()):
            if value is not None and value != "":
                details.append(f"{key}: {value}")
        chunk_id = source.get("chunk_id")
        if chunk_id is not None and chunk_id != "":
            details.append(f"chunk_id: {chunk_id}")

        line = f"[{source['evidence_id']}]"
        if details:
            line += " " + " | ".join(details)
        else:
            line += " Metadata unavailable."
        lines.append(line)
    return "\n".join(lines)


def _response_content(response: Any) -> str | None:
    """Return the message text from an Ollama response, or None if there is none."""
    if isinstance(response, Mapping):
        message = response.get("message")
    else:
        message = getattr(response, "message", None)
    if isinstance(message, Mapping):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)
    return content if isinstance(content, str) else None


def _chat(
    messages: list[dict[str, str]],
    on_token: Callable[[str], None] | None = None,
) -> str | None:
    """Send the messages to the configured provider and return the answer text.

    Ollama is the default; ``STETHOSCOPE_LLM_PROVIDER`` selects OpenAI or Groq.
    Every provider gets the same messages, temperature and output limit.
    """
    provider, model = active_llm()
    if provider == "ollama":
        return _ollama_chat(model, messages, on_token)
    return _openai_compatible_chat(provider, model, messages, on_token)


def _ollama_chat(
    model: str,
    messages: list[dict[str, str]],
    on_token: Callable[[str], None] | None = None,
) -> str | None:
    """Call Ollama and return the answer text (streamed when on_token is set)."""
    chat = ollama.chat if OLLAMA_HOST is None else ollama.Client(host=OLLAMA_HOST).chat
    kwargs = {
        "model": model,
        "messages": messages,
        "options": {
            "temperature": GENERATION_TEMPERATURE,
            "num_predict": MAX_ANSWER_TOKENS,
        },
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }
    if on_token is None:
        return _response_content(chat(stream=GENERATION_STREAM, **kwargs))

    parts: list[str] = []
    for chunk in chat(stream=True, **kwargs):
        piece = _response_content(chunk)
        if piece:
            parts.append(piece)
            on_token("".join(parts))
    return "".join(parts)


def _openai_compatible_chat(
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    on_token: Callable[[str], None] | None = None,
) -> str | None:
    """Call OpenAI or Groq through the OpenAI client and return the answer text.

    The API key is read from the provider's environment variable only.
    """
    base_url, key_env = OPENAI_COMPATIBLE_PROVIDERS[provider]
    api_key = os.environ.get(key_env)
    if not api_key:
        raise LLMProviderError(f"Set the {key_env} environment variable to use the {provider} provider.")
    client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=HOSTED_LLM_TIMEOUT)
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": GENERATION_TEMPERATURE,
        "max_tokens": MAX_ANSWER_TOKENS,
    }
    if on_token is None:
        response = client.chat.completions.create(**kwargs)
        choices = getattr(response, "choices", None) or []
        content = getattr(getattr(choices[0], "message", None), "content", None) if choices else None
        return content if isinstance(content, str) else None

    parts: list[str] = []
    for chunk in client.chat.completions.create(stream=True, **kwargs):
        choices = getattr(chunk, "choices", None) or []
        piece = getattr(getattr(choices[0], "delta", None), "content", None) if choices else None
        if piece:
            parts.append(piece)
            on_token("".join(parts))
    return "".join(parts)


def _remove_model_sources_section(answer: str) -> str:
    """Cut off any sources section the model wrote, so only the application's list is shown."""
    source_heading = re.search(
        r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?"
        r"(?:\*\*sources:\*\*|\*\*sources\*\*|sources:|sources)[ \t]*$",
        answer,
    )
    if source_heading is not None:
        return answer[: source_heading.start()].rstrip()
    return answer.strip()


def _error_result(
    evidence_status: str,
    sources: list[dict[str, Any]],
    evidence_id_mapping: dict[str, dict[str, Any]],
    error: str,
    **attempt_info: Any,
) -> GenerationResult:
    """Build a GenerationResult with status "error" and an empty answer."""
    return GenerationResult(
        answer="",
        evidence_status=evidence_status,
        sources=sources,
        evidence_id_mapping=evidence_id_mapping,
        status="error",
        error=error,
        **attempt_info,
    )


def _citation_error(answer: str, allowed_ids: set[str]) -> str | None:
    """Return why the answer fails the citation check, or None if it passes.

    This verifies citation ID syntax and membership, not semantic support.
    """
    citation_ids = extract_citation_ids(answer)
    if not citation_ids:
        return "Ollama response did not include an inline evidence citation."
    unknown_ids = sorted(citation_ids - allowed_ids)
    if unknown_ids:
        return "Ollama response cited unknown evidence ID(s): " + ", ".join(unknown_ids) + "."
    return None


def generate_answer(
    question: str,
    validated_evidence: Sequence[Mapping[str, Any]],
    evidence_status: str | Enum,
    on_token: Callable[[str], None] | None = None,
    covered_aspects: Sequence[str] = (),
    missing_aspects: Sequence[str] = (),
) -> GenerationResult:
    """Generate an answer from validated evidence without performing retrieval.

    The caller is responsible for passing only passages approved by its
    evidence-validation step. Each passage should use the retrieval result
    shape: ``text``, optional ``metadata``, and optional ``chunk_id``.

    If ``on_token`` is given, the answer is streamed and ``on_token`` receives
    the text generated so far after each chunk. Streamed text is a draft: the
    citation checks run only on the complete answer, and the returned
    ``GenerationResult`` is the only validated outcome.

    ``covered_aspects`` / ``missing_aspects`` are aspect labels from evidence
    validation. For a PARTIAL answer with missing aspects the prompt limits
    the model to the covered parts and the application appends a fixed
    statement naming the missing parts.

    If the answer fails the citation check (no citation or an unknown ID),
    the model gets one retry with the rejection reason; the retry passes
    through the same check. ``attempts`` and the first attempt's error and
    output are recorded in the result.
    """
    status = _normalize_status(evidence_status)
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    passages, sources, evidence_id_mapping = _prepare_evidence(validated_evidence)
    if status != "INSUFFICIENT" and not passages:
        raise ValueError(
            f"{status} evidence status requires at least one validated passage."
        )

    source_section = _format_sources_section(sources)
    if status == "INSUFFICIENT":
        answer = INSUFFICIENT_EVIDENCE_MESSAGE
        if source_section:
            answer = f"{answer}\n\n{source_section}"
        return GenerationResult(
            answer=answer,
            evidence_status=status,
            sources=sources,
            evidence_id_mapping=evidence_id_mapping,
            status="refused",
        )

    user_prompt = build_user_prompt(
        question.strip(),
        passages,
        status,
        covered_aspects,
        missing_aspects,
        document_labels=_document_labels(sources),
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    allowed_ids = set(evidence_id_mapping)
    first_error: str | None = None
    first_output: str | None = None

    for attempt in range(1, MAX_CITATION_RETRIES + 2):
        attempt_info = {
            "attempts": attempt,
            "first_attempt_error": first_error,
            "first_attempt_output": first_output,
        }
        try:
            generated_answer = _chat(messages, on_token)
        except (httpx.HTTPError, ollama.ResponseError, ConnectionError) as error:
            return _error_result(
                status,
                sources,
                evidence_id_mapping,
                f"Ollama generation request failed: {error}",
                **attempt_info,
            )
        except (openai.OpenAIError, LLMProviderError) as error:
            # A provider failure is a system error, never a refusal.
            return _error_result(
                status,
                sources,
                evidence_id_mapping,
                f"{LLM_PROVIDER} generation request failed: {type(error).__name__}: {error}",
                **attempt_info,
            )

        if generated_answer is None or not generated_answer.strip():
            return _error_result(
                status,
                sources,
                evidence_id_mapping,
                "Ollama returned an empty or invalid response.",
                **attempt_info,
            )

        answer = _remove_model_sources_section(generated_answer)
        if not answer:
            return _error_result(
                status,
                sources,
                evidence_id_mapping,
                "Ollama returned no answer before its Sources section.",
                **attempt_info,
            )

        citation_error = _citation_error(answer, allowed_ids)
        if citation_error is None:
            break
        if attempt > MAX_CITATION_RETRIES:
            return _error_result(
                status, sources, evidence_id_mapping, citation_error, **attempt_info
            )
        # Controlled retry: show the rejected answer and the exact reason.
        first_error, first_output = citation_error, generated_answer
        messages = messages[:2] + [
            {"role": "assistant", "content": generated_answer},
            {
                "role": "user",
                "content": RETRY_INSTRUCTION.format(
                    reason=citation_error,
                    allowed_ids=", ".join(f"[{eid}]" for eid in evidence_id_mapping),
                ),
            },
        ]

    if status == "PARTIAL" and missing_aspects:
        notice = MISSING_ASPECTS_NOTICE.format(aspects="; ".join(missing_aspects))
        answer = f"{answer}\n\n{notice}"
    if source_section:
        answer = f"{answer}\n\n{source_section}"
    return GenerationResult(
        answer=answer,
        evidence_status=status,
        sources=sources,
        evidence_id_mapping=evidence_id_mapping,
        status="generated",
        **attempt_info,
    )
