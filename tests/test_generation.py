"""Automated tests for evidence-grounded answer generation."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import ollama
import openai

import src.generation.generator as generator
from src.generation.generator import generate_answer
from src.generation.prompt import SYSTEM_PROMPT, build_user_prompt


class GenerationTests(unittest.TestCase):
    """Tests for answer generation with a mocked Ollama client."""
    def setUp(self) -> None:
        """Create two evidence passages with source metadata."""
        self.evidence = [
            {
                "chunk_id": "chunk-1",
                "text": "The passage reports symptom A.",
                "metadata": {
                    "source": "clinical-guidance.pdf",
                    "page": 7,
                    "category": "cardiology",
                },
                "distance": 0.12,
            },
            {
                "chunk_id": "chunk-2",
                "text": "The passage reports symptom B.",
                "metadata": {"source": "review.pdf", "page": 11},
                "distance": 0.2,
            },
        ]

    def test_prompt_construction_requires_grounded_inline_citations(self) -> None:
        """The prompt carries the evidence status and ids, and the system prompt requires grounded inline citations."""
        prompt = build_user_prompt(
            "Which symptoms are reported?",
            [("S1", self.evidence[0]["text"])],
            "PARTIAL",
        )

        self.assertIn("Evidence status: PARTIAL", prompt)
        self.assertIn("[S1]", prompt)
        self.assertIn("immediately after every factual medical", SYSTEM_PROMPT)
        self.assertIn("directly supports that specific claim", SYSTEM_PROMPT)
        self.assertIn("Never invent, alter, or guess an evidence ID", SYSTEM_PROMPT)

    def test_partial_evidence_prompt_states_gaps_without_general_knowledge(self) -> None:
        """The system prompt asks to answer only the supported part and name what is missing."""
        normalized_prompt = " ".join(SYSTEM_PROMPT.split())
        self.assertIn("answer only that part", normalized_prompt)
        self.assertIn(
            "explicitly identify what requested information is not present",
            normalized_prompt,
        )
        self.assertIn(
            "Do not fill missing information using general knowledge",
            normalized_prompt,
        )

    def test_invalid_evidence_status_is_rejected(self) -> None:
        """An unknown or lower-case evidence status raises ValueError."""
        for status in ("partial", "UNKNOWN", None):
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    generate_answer("Question?", self.evidence, status)

    @patch("src.generation.generator.ollama.chat")
    def test_evidence_ids_are_assigned_in_input_order(self, chat) -> None:
        """Evidence ids S1, S2 follow the order of the input passages."""
        chat.return_value = {"message": {"content": "Symptom A is reported [S1]."}}

        result = generate_answer("Which symptom?", self.evidence, "SUFFICIENT")

        self.assertEqual(list(result.evidence_id_mapping), ["S1", "S2"])
        self.assertEqual(result.evidence_id_mapping["S1"]["chunk_id"], "chunk-1")
        self.assertEqual(result.evidence_id_mapping["S2"]["chunk_id"], "chunk-2")
        prompt = chat.call_args.kwargs["messages"][1]["content"]
        self.assertIn("[S1]", prompt)
        self.assertIn("[S2]", prompt)

    @patch("src.generation.generator.ollama.chat")
    def test_metadata_is_not_sent_to_the_llm(self, chat) -> None:
        """Only passage text is sent to the model, not its metadata."""
        chat.return_value = {"message": {"content": "Symptom A is reported [S1]."}}

        generate_answer("Which symptom?", self.evidence[:1], "SUFFICIENT")

        prompt = chat.call_args.kwargs["messages"][1]["content"]
        self.assertIn(self.evidence[0]["text"], prompt)
        self.assertNotIn("clinical-guidance.pdf", prompt)
        self.assertNotIn("cardiology", prompt)
        self.assertNotIn("chunk-1", prompt)

    @patch("src.generation.generator.ollama.chat")
    def test_insufficient_evidence_refuses_without_calling_ollama(self, chat) -> None:
        """INSUFFICIENT evidence returns the refusal sentence without calling Ollama."""
        result = generate_answer("Question?", [], "INSUFFICIENT")

        chat.assert_not_called()
        self.assertEqual(result.status, "refused")
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertEqual(
            result.answer,
            "I cannot answer this question from the provided documents.",
        )

    @patch("src.generation.generator.ollama.chat")
    def test_partial_evidence_is_passed_to_ollama(self, chat) -> None:
        """PARTIAL evidence is still sent to Ollama and the cited answer is returned."""
        chat.return_value = {
            "message": {
                "content": (
                    "The evidence reports symptom A [S1]. "
                    "It does not specify when it occurs."
                )
            }
        }

        result = generate_answer("When does it occur?", self.evidence[:1], "PARTIAL")

        self.assertEqual(result.status, "generated")
        self.assertEqual(result.evidence_status, "PARTIAL")
        self.assertIn("[S1]", result.answer)
        self.assertIn(
            "Evidence status: PARTIAL",
            chat.call_args.kwargs["messages"][1]["content"],
        )

    @patch("src.generation.generator.ollama.chat")
    def test_sources_are_constructed_from_original_metadata(self, chat) -> None:
        """The Sources list comes from the passage metadata, not from the model's text."""
        chat.return_value = {
            "message": {
                "content": (
                    "Symptom A is reported [S1].\n\n"
                    "Sources:\n[S1] invented-source.pdf | page: 900"
                )
            }
        }

        result = generate_answer("Which symptom?", self.evidence[:1], "SUFFICIENT")

        self.assertEqual(result.sources[0]["metadata"], self.evidence[0]["metadata"])
        self.assertIn("clinical-guidance.pdf", result.answer)
        self.assertIn("page: 7", result.answer)
        self.assertNotIn("invented-source.pdf", result.answer)
        self.assertNotIn("page: 900", result.answer)

    def test_common_model_sources_heading_formats_are_removed(self) -> None:
        """Common Sources heading styles written by the model are removed."""
        headings = ("Sources:", "## Sources", "**Sources:**", "**Sources**")
        for heading in headings:
            with self.subTest(heading=heading):
                with patch("src.generation.generator.ollama.chat") as chat:
                    chat.return_value = {
                        "message": {
                            "content": (
                                f"Supported claim [S1].\n\n{heading}\n"
                                "[S1] invented-source.pdf"
                            )
                        }
                    }

                    result = generate_answer(
                        "Question?", self.evidence[:1], "SUFFICIENT"
                    )

                self.assertEqual(result.status, "generated")
                self.assertIn("Supported claim [S1].", result.answer)
                self.assertIn("clinical-guidance.pdf", result.answer)
                self.assertNotIn("invented-source.pdf", result.answer)

    @patch("src.generation.generator.ollama.chat")
    def test_sources_word_in_ordinary_sentence_is_preserved(self, chat) -> None:
        """The word "sources" inside a normal sentence is kept."""
        chat.return_value = {
            "message": {
                "content": (
                    "The sources described in this passage are limited [S1]."
                )
            }
        }

        result = generate_answer("Question?", self.evidence[:1], "SUFFICIENT")

        self.assertEqual(result.status, "generated")
        self.assertIn(
            "The sources described in this passage are limited [S1].",
            result.answer,
        )

    @patch("src.generation.generator.ollama.chat")
    def test_unknown_citation_is_rejected(self, chat) -> None:
        """Citing an unknown evidence id makes the result an error."""
        chat.return_value = {"message": {"content": "Unsupported claim [S9]."}}

        result = generate_answer("Question?", self.evidence[:1], "SUFFICIENT")

        self.assertEqual(result.status, "error")
        self.assertIn("unknown evidence ID", result.error)

    @patch("src.generation.generator.ollama.chat")
    def test_streaming_reports_drafts_and_validates_full_answer(self, chat) -> None:
        """Streamed tokens are reported as drafts and the full answer is still checked."""
        chat.return_value = iter(
            [{"message": {"content": "Symptom A "}}, {"message": {"content": "[S1]."}}]
        )
        drafts = []

        result = generate_answer(
            "Question?", self.evidence[:1], "SUFFICIENT", on_token=drafts.append
        )

        self.assertEqual(drafts, ["Symptom A ", "Symptom A [S1]."])
        self.assertEqual(result.status, "generated")
        self.assertTrue(chat.call_args.kwargs["stream"])

    @patch("src.generation.generator.ollama.chat")
    def test_streamed_answer_without_citation_is_still_rejected(self, chat) -> None:
        """A streamed answer without a citation is still rejected."""
        chat.return_value = iter([{"message": {"content": "Uncited claim."}}])

        result = generate_answer(
            "Question?", self.evidence[:1], "SUFFICIENT", on_token=lambda _: None
        )

        self.assertEqual(result.status, "error")

    @patch("src.generation.generator.ollama.chat")
    def test_request_caps_length_and_keeps_model_loaded(self, chat) -> None:
        """The Ollama request sets num_predict and keep_alive and does not stream."""
        chat.return_value = {"message": {"content": "Claim [S1]."}}

        generate_answer("Question?", self.evidence[:1], "SUFFICIENT")

        kwargs = chat.call_args.kwargs
        self.assertIn("num_predict", kwargs["options"])
        self.assertIn("keep_alive", kwargs)
        self.assertFalse(kwargs["stream"])

    @patch("src.generation.generator.ollama.chat")
    def test_grouped_citation_is_accepted(self, chat) -> None:
        """A grouped citation such as [S1, S2] is accepted."""
        chat.return_value = {"message": {"content": "Symptoms A and B [S1, S2]."}}

        result = generate_answer("Question?", self.evidence, "SUFFICIENT")

        self.assertEqual(result.status, "generated")

    @patch("src.generation.generator.ollama.chat")
    def test_unknown_id_inside_grouped_citation_is_rejected(self, chat) -> None:
        """An unknown id inside a grouped citation is rejected."""
        chat.return_value = {"message": {"content": "Claim [S1; S7]."}}

        result = generate_answer("Question?", self.evidence, "SUFFICIENT")

        self.assertEqual(result.status, "error")
        self.assertIn("S7", result.error)

    @patch("src.generation.generator.ollama.chat")
    def test_missing_citation_is_rejected(self, chat) -> None:
        """An answer without any inline citation is rejected."""
        chat.return_value = {"message": {"content": "Unsupported uncited claim."}}

        result = generate_answer("Question?", self.evidence[:1], "SUFFICIENT")

        self.assertEqual(result.status, "error")
        self.assertIn("inline evidence citation", result.error)

    @patch("src.generation.generator.ollama.chat")
    def test_empty_llm_response_is_an_error(self, chat) -> None:
        """A blank model response is an error."""
        chat.return_value = {"message": {"content": "  "}}

        result = generate_answer("Question?", self.evidence[:1], "SUFFICIENT")

        self.assertEqual(result.status, "error")
        self.assertIn("empty or invalid response", result.error)

    @patch("src.generation.generator.ollama.chat")
    def test_unexpected_response_structure_is_an_error(self, chat) -> None:
        """A response without a message is an error."""
        chat.return_value = {"unexpected": "structure"}

        result = generate_answer("Question?", self.evidence[:1], "SUFFICIENT")

        self.assertEqual(result.status, "error")
        self.assertIn("empty or invalid response", result.error)

    @patch("src.generation.generator.ollama.chat")
    def test_ollama_connection_timeout_and_response_errors(self, chat) -> None:
        """Connection, timeout and Ollama response errors become error results."""
        errors = (
            ConnectionError("connection refused"),
            httpx.ReadTimeout("request timed out"),
            ollama.ResponseError("model unavailable", status_code=500),
        )
        for error in errors:
            with self.subTest(error=type(error).__name__):
                chat.side_effect = error
                result = generate_answer(
                    "Question?", self.evidence[:1], "SUFFICIENT"
                )
                self.assertEqual(result.status, "error")
                self.assertIn(str(error), result.error)


def openai_response(content):
    """Build a fake OpenAI chat-completion response with one message."""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class LLMProviderTests(unittest.TestCase):
    """Tests for the provider switch (Ollama default, OpenAI and Groq via the OpenAI client)."""

    evidence = [{"chunk_id": "c1", "text": "The passage reports symptom A.", "metadata": {}}]

    def use(self, provider, model=None):
        """Patch the configured provider and model for one test."""
        for name, value in (("LLM_PROVIDER", provider), ("LLM_MODEL_NAME", model)):
            patcher = patch.object(generator, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_default_is_ollama_llama31(self):
        """Without settings the provider is Ollama with llama3.1:8b."""
        self.use("ollama")
        self.assertEqual(generator.active_llm(), ("ollama", "llama3.1:8b"))

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-groq-key"}, clear=False)
    @patch("src.generation.generator.openai.OpenAI")
    def test_groq_uses_openai_client_with_groq_url_and_same_settings(self, client_class):
        """Groq gets the Groq base URL, its environment key, temperature 0.1 and the output cap."""
        self.use("groq", "llama-3.3-70b-versatile")
        create = client_class.return_value.chat.completions.create
        create.return_value = openai_response("Symptom A is reported [S1].")

        result = generate_answer("Which symptom?", self.evidence, "SUFFICIENT")

        self.assertEqual(result.status, "generated")
        client_class.assert_called_once()
        self.assertEqual(client_class.call_args.kwargs["base_url"], "https://api.groq.com/openai/v1")
        self.assertEqual(client_class.call_args.kwargs["api_key"], "test-groq-key")
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["model"], "llama-3.3-70b-versatile")
        self.assertEqual(kwargs["temperature"], 0.1)
        self.assertEqual(kwargs["max_tokens"], generator.MAX_ANSWER_TOKENS)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai-key"}, clear=False)
    @patch("src.generation.generator.openai.OpenAI")
    def test_openai_uses_default_url_and_openai_key(self, client_class):
        """OpenAI uses the client's default URL, OPENAI_API_KEY and the default hosted model."""
        self.use("openai")
        create = client_class.return_value.chat.completions.create
        create.return_value = openai_response("Claim [S1].")

        generate_answer("Question?", self.evidence, "SUFFICIENT")

        self.assertIsNone(client_class.call_args.kwargs["base_url"])
        self.assertEqual(client_class.call_args.kwargs["api_key"], "test-openai-key")
        self.assertEqual(create.call_args.kwargs["model"], "gpt-4o-mini")

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-groq-key"}, clear=False)
    @patch("src.generation.generator.openai.OpenAI")
    @patch("src.generation.generator.ollama.chat")
    def test_every_provider_gets_the_same_messages(self, ollama_chat, client_class):
        """Ollama and Groq receive identical system and user messages."""
        ollama_chat.return_value = {"message": {"content": "Claim [S1]."}}
        client_class.return_value.chat.completions.create.return_value = openai_response("Claim [S1].")

        self.use("ollama")
        generate_answer("Question?", self.evidence, "SUFFICIENT")
        self.use("groq")
        generate_answer("Question?", self.evidence, "SUFFICIENT")

        self.assertEqual(
            ollama_chat.call_args.kwargs["messages"],
            client_class.return_value.chat.completions.create.call_args.kwargs["messages"],
        )
        self.assertEqual(ollama_chat.call_args.kwargs["options"]["temperature"], 0.1)

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-groq-key"}, clear=False)
    @patch("src.generation.generator.openai.OpenAI")
    def test_streaming_reports_drafts(self, client_class):
        """With on_token the hosted answer is streamed and still checked."""
        self.use("groq")
        chunk = lambda text: SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])  # noqa: E731
        client_class.return_value.chat.completions.create.return_value = iter([chunk("Claim "), chunk("[S1].")])
        drafts = []

        result = generate_answer("Question?", self.evidence, "SUFFICIENT", on_token=drafts.append)

        self.assertEqual(drafts, ["Claim ", "Claim [S1]."])
        self.assertEqual(result.status, "generated")

    @patch.dict(os.environ, {}, clear=False)
    @patch("src.generation.generator.openai.OpenAI")
    def test_missing_api_key_is_an_error_not_a_refusal(self, client_class):
        """Without GROQ_API_KEY the result is an error and no client is created."""
        os.environ.pop("GROQ_API_KEY", None)
        self.use("groq")

        result = generate_answer("Question?", self.evidence, "SUFFICIENT")

        self.assertEqual(result.status, "error")
        self.assertIn("GROQ_API_KEY", result.error)
        client_class.assert_not_called()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai-key"}, clear=False)
    @patch("src.generation.generator.openai.OpenAI")
    def test_provider_failures_are_errors_not_refusals(self, client_class):
        """Connection, timeout and API errors from the client give status error."""
        self.use("openai")
        request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
        for error in (
            openai.APIConnectionError(request=request),
            openai.APITimeoutError(request=request),
            openai.APIError("server error", request=request, body=None),
        ):
            with self.subTest(error=type(error).__name__):
                client_class.return_value.chat.completions.create.side_effect = error
                result = generate_answer("Question?", self.evidence, "SUFFICIENT")
                self.assertEqual(result.status, "error")
                self.assertIn(type(error).__name__, result.error)

    def test_unknown_provider_is_an_error(self):
        """An unknown provider name gives an error result, not a refusal."""
        self.use("anthropic")
        result = generate_answer("Question?", self.evidence, "SUFFICIENT")
        self.assertEqual(result.status, "error")
        self.assertIn("STETHOSCOPE_LLM_PROVIDER", result.error)


class CitationRetryTests(unittest.TestCase):
    """Tests for the single retry after a failed citation check."""
    evidence = [{"chunk_id": "c1", "text": "The passage reports symptom A.", "metadata": {}}]

    @patch("src.generation.generator.ollama.chat")
    def test_one_retry_after_missing_citation(self, chat) -> None:
        """An uncited first answer is retried once and the cited retry is accepted."""
        chat.side_effect = [
            {"message": {"content": "Symptom A is reported."}},
            {"message": {"content": "Symptom A is reported [S1]."}},
        ]

        result = generate_answer("Which symptom?", self.evidence, "SUFFICIENT")

        self.assertEqual(result.status, "generated")
        self.assertEqual(result.attempts, 2)
        self.assertIn("inline evidence citation", result.first_attempt_error)
        self.assertEqual(result.first_attempt_output, "Symptom A is reported.")
        retry_messages = chat.call_args_list[1].kwargs["messages"]
        self.assertEqual(retry_messages[2], {"role": "assistant", "content": "Symptom A is reported."})
        self.assertIn(
            "Delete any claim that no passage directly supports",
            " ".join(retry_messages[3]["content"].split()),
        )
        self.assertIn("[S1]", retry_messages[3]["content"])

    @patch("src.generation.generator.ollama.chat")
    def test_retry_is_limited_to_one_and_uses_the_same_check(self, chat) -> None:
        """Only one retry is made and it must pass the same citation check."""
        chat.side_effect = [
            {"message": {"content": "Uncited claim."}},
            {"message": {"content": "Invented citation [S4]."}},
        ]

        result = generate_answer("Question?", self.evidence, "SUFFICIENT")

        self.assertEqual(chat.call_count, 2)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.attempts, 2)
        self.assertIn("unknown evidence ID(s): S4", result.error)
        self.assertEqual(result.answer, "")

    @patch("src.generation.generator.ollama.chat")
    def test_valid_first_answer_is_not_retried(self, chat) -> None:
        """A valid first answer is not retried."""
        chat.return_value = {"message": {"content": "Claim [S1]."}}

        result = generate_answer("Question?", self.evidence, "SUFFICIENT")

        self.assertEqual(chat.call_count, 1)
        self.assertEqual(result.attempts, 1)
        self.assertIsNone(result.first_attempt_error)


class PartialAnswerTests(unittest.TestCase):
    """Tests for PARTIAL answers and the missing-aspects notice."""
    evidence = [{"chunk_id": "c1", "text": "Seizures affect daily life.", "metadata": {"source": "a.pdf"}}]

    def test_partial_prompt_lists_supported_and_missing_aspects(self) -> None:
        """The PARTIAL prompt lists the covered and missing aspects."""
        prompt = build_user_prompt(
            "How are seizures classified, and how do they affect daily life?",
            [("S1", "text")],
            "PARTIAL",
            covered_aspects=["Impact on daily life"],
            missing_aspects=["Classification"],
        )
        self.assertIn("Supported by the passages: Impact on daily life.", prompt)
        self.assertIn("NOT supported by the passages: Classification.", prompt)
        self.assertIn("Do not answer the unsupported parts", prompt)

    def test_sufficient_prompt_has_no_partial_section(self) -> None:
        """A SUFFICIENT prompt has no partial-evidence section."""
        prompt = build_user_prompt("Q?", [("S1", "text")], "SUFFICIENT", ["Treatment"], [])
        self.assertNotIn("Partial evidence", prompt)

    @patch("src.generation.generator.ollama.chat")
    def test_partial_answer_states_missing_aspects_before_sources(self, chat) -> None:
        """A PARTIAL answer states the missing aspects before the Sources list."""
        chat.return_value = {"message": {"content": "Seizures affect daily life [S1]."}}

        result = generate_answer(
            "Question?",
            self.evidence,
            "PARTIAL",
            covered_aspects=["Impact on daily life"],
            missing_aspects=["Classification"],
        )

        self.assertEqual(result.status, "generated")
        body, _, sources = result.answer.partition("\n\nSources:")
        self.assertIn("[S1]", body)
        self.assertIn("Not answered from the available documents: Classification.", body)
        self.assertIn("[S1] source: a.pdf", sources)

    @patch("src.generation.generator.ollama.chat")
    def test_sufficient_answer_has_no_missing_notice(self, chat) -> None:
        """A SUFFICIENT answer has no missing-aspects notice."""
        chat.return_value = {"message": {"content": "Claim [S1]."}}

        result = generate_answer("Question?", self.evidence, "SUFFICIENT")

        self.assertNotIn("Not answered from the available documents", result.answer)

    @patch("src.generation.generator.ollama.chat")
    def test_insufficient_is_never_turned_into_partial(self, chat) -> None:
        """INSUFFICIENT evidence is refused even when missing aspects are given."""
        result = generate_answer(
            "Question?", [], "INSUFFICIENT", covered_aspects=[], missing_aspects=["Treatment"]
        )

        chat.assert_not_called()
        self.assertEqual(result.status, "refused")
        self.assertEqual(result.evidence_status, "INSUFFICIENT")
        self.assertNotIn("Not answered from the available documents", result.answer)

    def test_system_prompt_has_per_claim_rule_and_format_example(self) -> None:
        """The system prompt has the per-claim citation rule and a format example."""
        normalized = " ".join(SYSTEM_PROMPT.split())
        self.assertIn("Every sentence or bullet point that states a medical fact must end with a citation", normalized)
        self.assertIn("leave the claim out", normalized)
        self.assertIn("Format example", normalized)


if __name__ == "__main__":
    unittest.main()
