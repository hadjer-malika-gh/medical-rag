"""STETHOSCOPE - Gradio interface for the medical-document RAG pipeline.

Run:
    venv/Scripts/python.exe app.py

Requires the ChromaDB index (built by notebooks 01-04) and a running Ollama
server with the generation model pulled (``ollama pull llama3.1:8b``).
Set ``STETHOSCOPE_CHROMA_PATH`` to a working copy of ``data/chroma_db`` so
the original database is never written to (see README).
"""

from __future__ import annotations

import queue
import threading

import gradio as gr

from src.generation.generator import extract_citation_ids
from src.pipeline import PipelineResult, answer_question
from src.validation.aspects import ASPECT_LABELS

DISCLAIMER = (
    "**Educational use only - not medical advice.** STETHOSCOPE answers only from "
    "a fixed set of WHO and PubMed documents and can be incomplete or wrong. "
    "Always consult a qualified healthcare professional about your health."
)

EXAMPLES = [
    "What are the symptoms of asthma?",
    "How is hepatitis B transmitted?",
    "What are the risk factors for type 2 diabetes?",
    "How are migraine headaches treated?",
    "What is the recommended treatment for malaria?",
]

STATUS_BADGES = {
    "generated": "Answered from validated evidence",
    "refused": "Refused - not enough evidence in the documents",
    "error": "System error",
}

SOURCE_COLUMNS = ["ID", "Document", "Source", "Page", "Disease", "Category"]


def _strip_sources_section(answer: str) -> str:
    """Remove the generator's plain-text Sources block; the UI shows a table."""
    head, separator, _ = answer.partition("\n\nSources:")
    return head if separator else answer


def _sources_table(result: PipelineResult) -> list[list]:
    """One row per evidence passage the answer actually cites."""
    # Only citations in the answer text: the appended Sources list names every
    # evidence passage and would otherwise mark all of them as cited.
    cited = extract_citation_ids(_strip_sources_section(result.answer))
    rows = []
    for source in result.sources:
        if source.get("evidence_id") not in cited:
            continue
        meta = source.get("metadata", {})
        rows.append(
            [
                source.get("evidence_id", ""),
                meta.get("source", ""),
                meta.get("source_type", ""),
                meta.get("page", ""),
                meta.get("disease", ""),
                meta.get("category", ""),
            ]
        )
    return rows


def _status_markdown(result: PipelineResult) -> str:
    """Build the Markdown status panel: status, evidence level, aspects, time and failed stage."""
    lines = [f"**Status:** {STATUS_BADGES[result.status]}"]
    if result.evidence_status:
        lines.append(f"**Evidence:** {result.evidence_status}")
    validation = result.validation
    if validation and validation.requested_aspects:
        def labels(names):
            """Join aspect names as readable labels, or return "none" when empty."""
            return ", ".join(ASPECT_LABELS.get(n, n) for n in names) or "none"

        lines.append(f"**Covered aspects:** {labels(validation.covered_aspects)}")
        if validation.missing_aspects:
            lines.append(f"**Missing aspects:** {labels(validation.missing_aspects)}")
    if result.timings:
        total = sum(result.timings.values())
        lines.append(f"**Time:** {total:.1f}s")
    if result.status == "error":
        lines.append(f"**Failed stage:** {result.stage}")
    return "  \n".join(lines)


def _evidence_markdown(result: PipelineResult) -> str:
    """Describe each retrieved passage in Markdown, marked as kept or rejected with its scores."""
    if not result.retrieved:
        return "_No passages retrieved._"
    validation = result.validation
    kept = {p["chunk_id"] for p in validation.validated_evidence} if validation else set()
    scores = validation.relevance_scores if validation else {}
    blocks = []
    for rank, passage in enumerate(result.retrieved, start=1):
        meta = passage["metadata"]
        mark = "kept" if passage["chunk_id"] in kept else "rejected"
        score = scores.get(passage["chunk_id"])
        score_text = f", MedCPT {score:.2f}" if score is not None else ""
        text = passage["text"].strip().replace("\n", " ")
        if len(text) > 600:
            text = text[:600] + "..."
        blocks.append(
            f"**#{rank} - {meta.get('source', '?')} p.{meta.get('page', '?')} "
            f"({meta.get('source_type', '')}, {meta.get('disease', '')})** - {mark}, "
            f"distance {passage['distance']:.3f}{score_text}\n\n> {text}"
        )
    return "\n\n".join(blocks)


def _final_outputs(result: PipelineResult):
    """Return the answer, status, sources table and evidence text shown in the UI."""
    answer = _strip_sources_section(result.answer)
    if result.status == "error" and result.error:
        answer += f"\n\n_Technical detail: {result.error}_"
    return answer, _status_markdown(result), _sources_table(result), _evidence_markdown(result)


def ask(question: str):
    """Gradio callback: stream the draft answer, then show the checked result.

    The pipeline runs in a worker thread; drafts arrive through a queue. The
    draft is labelled as unchecked until the citation checks have run on the
    complete answer, after which it is replaced by the final result.
    """
    if not question or not question.strip():
        yield "Please enter a question.", "", [], ""
        return

    updates: queue.Queue = queue.Queue()
    outcome: dict = {}

    def run() -> None:
        """Run the pipeline in a background thread and signal the end with None."""
        try:
            outcome["result"] = answer_question(question, on_token=updates.put)
        except Exception as error:  # noqa: BLE001 - shown to the user below
            outcome["error"] = error
        finally:
            updates.put(None)

    threading.Thread(target=run, daemon=True).start()
    yield "", "_Searching the documents and checking the evidence..._", [], ""

    while (draft := updates.get()) is not None:
        yield (
            draft,
            "_Writing the answer (draft - citations are checked when it is complete)..._",
            [],
            "",
        )

    if "error" in outcome:
        yield f"Unexpected error: {outcome['error']}", "**Status:** System error", [], ""
        return
    yield _final_outputs(outcome["result"])


def build_app() -> gr.Blocks:
    """Build the Gradio Blocks interface."""
    with gr.Blocks(title="STETHOSCOPE - Medical RAG") as demo:
        gr.Markdown("# STETHOSCOPE\nAsk a question about the indexed medical documents.")
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            question = gr.Textbox(
                label="Question",
                placeholder="e.g. What are the symptoms of asthma?",
                lines=2,
                scale=4,
            )
            submit = gr.Button("Ask", variant="primary", scale=1)
        gr.Examples(EXAMPLES, inputs=question)
        answer = gr.Markdown(label="Answer")
        status = gr.Markdown()
        sources = gr.Dataframe(headers=SOURCE_COLUMNS, label="Sources cited", interactive=False)
        with gr.Accordion("Retrieved passages (top-5) and validation", open=False):
            evidence = gr.Markdown()
        gr.Markdown(DISCLAIMER)

        outputs = [answer, status, sources, evidence]
        submit.click(ask, inputs=question, outputs=outputs)
        question.submit(ask, inputs=question, outputs=outputs)
    return demo


def warm_up() -> None:
    """Load BGE-M3 and MedCPT once, on the main thread, before serving.

    Loading torch models lazily inside a Gradio worker thread is slower for
    the first user and, on Windows under memory pressure, has crashed the
    process. Failures here are only printed; the pipeline reports them per
    question as system errors.
    """
    try:
        from src.retrieval.embedding.query_embedder import embed_question
        from src.validation.validator import score_relevance

        embed_question("warm-up")
        score_relevance([("warm-up", "warm-up")])
        print("Models loaded.")
    except Exception as error:  # noqa: BLE001
        print(f"Model warm-up failed: {type(error).__name__}: {error}")


if __name__ == "__main__":
    warm_up()
    build_app().queue(default_concurrency_limit=1).launch()
