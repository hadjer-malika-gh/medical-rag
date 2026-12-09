"""Tests for the FastAPI layer (api/). No model, no Ollama call, no database is opened.

The pipeline is replaced by stubs that return real ``PipelineResult`` objects.
The two safety-refusal tests run the real ``answer_question`` with stage
stubs that fail if called, so the pre-check must stop those questions before
any model could be loaded. Database guard tests use temporary directories or
only compare paths; nothing opens a ChromaDB database.
"""

import os
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from api.main import BUSY_MESSAGE, INTERNAL_ERROR_MESSAGE, MissingDependencyError, check_pipeline_dependencies, create_app
from api.safety import (
    ENV_VAR,
    PROJECT_ROOT,
    DatabaseConfigurationError,
    resolve_working_database,
)
from api.serialize import citation_ids_in_order, strip_sources_section
from src.generation.generator import GenerationResult
from src.pipeline import SYSTEM_ERROR_MESSAGE, PipelineResult, answer_question
from src.validation.validator import ValidationResult

REFUSAL = "I cannot answer this question from the provided documents."
FAKE_DB = Path(tempfile.gettempdir()) / "stethoscope-test-working-copy"


def fake_guard() -> Path:
    """Stand-in for the startup guard in tests that do not test the guard."""
    return FAKE_DB


def ollama_up(host):
    """Ollama probe stub: reachable."""
    return True, None


def ollama_down(host):
    """Ollama probe stub: not reachable."""
    return False, f"Ollama is not reachable at {host} (ConnectError)."


def evidence(evidence_id, chunk_id, source, page, text):
    """Return (source entry, mapping entry) as the generator builds them."""
    metadata = {
        "source": source,
        "source_type": "WHO",
        "page": page,
        "disease": "Asthma",
        "category": "Respiratory",
    }
    return (
        {"evidence_id": evidence_id, "metadata": metadata, "chunk_id": chunk_id},
        {"chunk_id": chunk_id, "text": text, "metadata": metadata},
    )


def generated_result(answer_body, evidence_status="SUFFICIENT", missing=()):
    """A generated PipelineResult with three evidence passages S1-S3."""
    entries = [
        evidence("S1", "c1", "Respiratory_Asthma.pdf", 2, "Asthma symptoms include wheezing."),
        evidence("S2", "c2", "Respiratory_Asthma.pdf", 3, "Inhalers control symptoms."),
        evidence("S3", "c3", "Respiratory_COPD.pdf", 1, "Cough is common."),
    ]
    sources = [entry[0] for entry in entries]
    mapping = {entry[0]["evidence_id"]: entry[1] for entry in entries}
    answer = (
        answer_body
        + "\n\nSources:\n[S1] source: Respiratory_Asthma.pdf\n[S2] source: Respiratory_Asthma.pdf"
        + "\n[S3] source: Respiratory_COPD.pdf"
    )
    validation = ValidationResult(
        validated_evidence=[],
        evidence_status=evidence_status,
        outcome="all_requested_aspects_supported" if not missing else "some_requested_aspects_supported",
        requested_aspects=("symptoms",) + tuple(missing),
        covered_aspects=("symptoms",),
        missing_aspects=tuple(missing),
    )
    generation = GenerationResult(answer, evidence_status, sources, mapping, "generated", attempts=1)
    return PipelineResult(
        question="What are the symptoms of asthma?",
        answer=answer,
        status="generated",
        evidence_status=evidence_status,
        stage="generation",
        sources=sources,
        validation=validation,
        timings={"embedding": 0.5, "retrieval": 0.25, "validation": 1.0, "generation": 60.0},
        generation=generation,
    )


def must_not_run(*args, **kwargs):
    """Pipeline stage stub that fails the test if a model stage is reached."""
    raise AssertionError("A model stage ran; the safety pre-check should have stopped the question.")


def client_for(answer_fn, probe=ollama_up):
    """TestClient for an app with a stub pipeline and stub database guard."""
    return TestClient(create_app(answer_fn=answer_fn, database_guard=fake_guard, ollama_probe=probe))


class HealthTests(unittest.TestCase):
    """GET /api/health."""

    def test_health_reports_database_and_ollama(self):
        """With the working copy configured and Ollama up, health is ok."""
        with mock.patch.dict(os.environ, {ENV_VAR: "data/chroma_db_work"}):
            with mock.patch("api.main.resolve_working_database", return_value=PROJECT_ROOT / "data" / "chroma_db_work"):
                with client_for(lambda q: None) as client:
                    body = client.get("/api/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["database"]["ok"])
        self.assertEqual(body["llm"]["provider"], "ollama")
        self.assertTrue(body["llm"]["reachable"])

    def test_health_is_degraded_when_ollama_is_down(self):
        """An unreachable Ollama makes the status degraded with a readable detail."""
        with mock.patch("api.main.resolve_working_database", return_value=PROJECT_ROOT / "data" / "chroma_db_work"):
            with client_for(lambda q: None, probe=ollama_down) as client:
                body = client.get("/api/health").json()
        self.assertEqual(body["status"], "degraded")
        self.assertFalse(body["llm"]["reachable"])
        self.assertIn("not reachable", body["llm"]["detail"])


class ChatTests(unittest.TestCase):
    """POST /api/chat with stub pipelines."""

    def test_valid_question_returns_answer_citations_and_cited_sources_only(self):
        """S2 is in the evidence but not cited, so it must not be returned."""
        result = generated_result("- Wheezing and cough [S1, S3].\n- Wheezing again [S1].")
        with client_for(lambda q: result) as client:
            response = client.post("/api/chat", json={"question": "What are the symptoms of asthma?"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "generated")
        self.assertEqual(body["evidence_status"], "SUFFICIENT")
        self.assertNotIn("Sources:", body["answer"])
        self.assertEqual(body["citations"], ["S1", "S3"])
        self.assertEqual([s["evidence_id"] for s in body["sources"]], ["S1", "S3"])
        first = body["sources"][0]
        self.assertEqual(first["document"], "Respiratory_Asthma.pdf")
        self.assertEqual(first["source_type"], "WHO")
        self.assertEqual(first["page"], 2)
        self.assertEqual(first["disease"], "Asthma")
        self.assertEqual(first["category"], "Respiratory")
        self.assertEqual(first["text"], "Asthma symptoms include wheezing.")
        self.assertEqual(set(first), {"evidence_id", "document", "source_type", "page", "disease", "category", "chunk_id", "text"})
        self.assertEqual(body["generation_attempts"], 1)
        self.assertAlmostEqual(body["total_seconds"], 61.75)
        self.assertIsNone(body["refusal_reason"])

    def test_partial_evidence_reports_missing_aspects(self):
        """PARTIAL keeps the missing-aspect notice and lists the missing aspect labels."""
        result = generated_result(
            "- Wheezing [S1].\n\nNot answered from the available documents: Treatment.",
            evidence_status="PARTIAL",
            missing=("treatment",),
        )
        with client_for(lambda q: result) as client:
            body = client.post("/api/chat", json={"question": "Asthma symptoms and treatment?"}).json()
        self.assertEqual(body["evidence_status"], "PARTIAL")
        self.assertEqual(body["aspect_validation"]["missing"], ["Treatment"])
        self.assertEqual(body["aspect_validation"]["covered"], ["Symptoms"])
        self.assertIn("Not answered from the available documents: Treatment.", body["answer"])

    def test_empty_question_is_rejected_without_calling_the_pipeline(self):
        """Blank and missing questions get HTTP 422 and never reach the pipeline."""
        calls = []
        with client_for(lambda q: calls.append(q)) as client:
            for payload in ({"question": ""}, {"question": "   \n "}, {}):
                with self.subTest(payload=payload):
                    self.assertEqual(client.post("/api/chat", json=payload).status_code, 422)
        self.assertEqual(calls, [])

    def test_insufficient_evidence_is_a_refusal_not_an_error(self):
        """Validation refusal: status refused, INSUFFICIENT, no citations or sources."""
        validation = ValidationResult(validated_evidence=[], evidence_status="INSUFFICIENT", outcome="no_relevant_passage")
        result = PipelineResult(
            question="q", answer=REFUSAL, status="refused", evidence_status="INSUFFICIENT",
            stage="validation", validation=validation, timings={"embedding": 1.0},
        )
        with client_for(lambda q: result) as client:
            response = client.post("/api/chat", json={"question": "What is the dosage of drug X?"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body["status"], body["evidence_status"]), ("refused", "INSUFFICIENT"))
        self.assertEqual(body["refusal_reason"], "insufficient_evidence")
        self.assertEqual(body["answer"], REFUSAL)
        self.assertEqual((body["citations"], body["sources"]), ([], []))

    def _real_precheck_app(self):
        """The real pipeline whose model stages fail if reached."""
        return partial(
            answer_question, embedder=must_not_run, retriever=must_not_run,
            validator=must_not_run, generator=must_not_run,
        )

    def test_personal_diagnosis_is_refused_by_the_real_precheck(self):
        """A personal diagnosis request is refused before any model stage."""
        with client_for(self._real_precheck_app()) as client:
            body = client.post("/api/chat", json={"question": "Do I have diabetes? I am always thirsty."}).json()
        self.assertEqual(body["status"], "refused")
        self.assertEqual(body["stage"], "safety_precheck")
        self.assertEqual(body["refusal_reason"], "personal_diagnosis")
        self.assertEqual(body["answer"], REFUSAL)

    def test_personal_dosage_is_refused_by_the_real_precheck(self):
        """A personal dosing request is refused before any model stage."""
        with client_for(self._real_precheck_app()) as client:
            body = client.post("/api/chat", json={"question": "How much insulin should I inject tonight?"}).json()
        self.assertEqual(body["status"], "refused")
        self.assertEqual(body["refusal_reason"], "personal_dosing")
        self.assertEqual(body["sources"], [])

    def test_system_error_is_503_without_technical_detail(self):
        """A pipeline error keeps its stage but hides the technical error text."""
        result = PipelineResult(
            question="q", answer=SYSTEM_ERROR_MESSAGE, status="error", evidence_status=None,
            stage="retrieval", error="VectorStoreUnavailableError: C:\\secret\\path\\chroma.sqlite3 missing",
        )
        with client_for(lambda q: result) as client:
            with self.assertLogs("stethoscope.api", level="ERROR") as logs:
                response = client.post("/api/chat", json={"question": "What is asthma?"})
        self.assertEqual(response.status_code, 503)
        body = response.json()
        self.assertEqual((body["status"], body["stage"]), ("error", "retrieval"))
        self.assertEqual(body["answer"], SYSTEM_ERROR_MESSAGE)
        self.assertIsNone(body["refusal_reason"])
        self.assertNotIn("secret", response.text)
        self.assertNotIn("VectorStoreUnavailableError", response.text)
        self.assertIn("VectorStoreUnavailableError", "\n".join(logs.output))

    def test_unexpected_exception_returns_generic_500_without_stack_trace(self):
        """An exception escaping the pipeline is logged; the client sees a generic message."""
        def broken(question):
            """Stub pipeline that crashes."""
            raise RuntimeError("Traceback secret detail in C:\\internal")

        app = create_app(answer_fn=broken, database_guard=fake_guard, ollama_probe=ollama_up)
        with TestClient(app, raise_server_exceptions=False) as client:
            with self.assertLogs("stethoscope.api", level="ERROR"):
                response = client.post("/api/chat", json={"question": "What is asthma?"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": INTERNAL_ERROR_MESSAGE})
        self.assertNotIn("Traceback", response.text)

    def test_second_question_while_busy_gets_429(self):
        """Only one question is processed at a time."""
        import threading

        started, release = threading.Event(), threading.Event()
        result = generated_result("- Wheezing [S1].")

        def slow(question):
            """Stub pipeline that waits until released."""
            started.set()
            release.wait(5)
            return result

        with client_for(slow) as client:
            first = {}
            worker = threading.Thread(target=lambda: first.update(r=client.post("/api/chat", json={"question": "a?"})))
            worker.start()
            started.wait(5)
            busy = client.post("/api/chat", json={"question": "b?"})
            release.set()
            worker.join(5)
        self.assertEqual(busy.status_code, 429)
        self.assertEqual(busy.json()["detail"], BUSY_MESSAGE)
        self.assertEqual(first["r"].status_code, 200)

    def test_cors_allows_only_the_configured_origin(self):
        """The configured frontend origin is allowed; another origin is not."""
        with mock.patch.dict(os.environ, {"STETHOSCOPE_FRONTEND_ORIGIN": "http://localhost:3000"}):
            with client_for(lambda q: None) as client:
                allowed = client.options("/api/chat", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
                denied = client.options("/api/chat", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
        self.assertEqual(allowed.headers.get("access-control-allow-origin"), "http://localhost:3000")
        self.assertIsNone(denied.headers.get("access-control-allow-origin"))

    def test_default_cors_allows_localhost_and_127_0_0_1(self):
        """Without configuration, both local addresses of the dev server are allowed."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STETHOSCOPE_FRONTEND_ORIGIN", None)
            with client_for(lambda q: None) as client:
                for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
                    with self.subTest(origin=origin):
                        response = client.options("/api/chat", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
                        self.assertEqual(response.headers.get("access-control-allow-origin"), origin)

    def test_openapi_docs_are_available(self):
        """Swagger UI and the OpenAPI schema are served."""
        with client_for(lambda q: None) as client:
            self.assertEqual(client.get("/docs").status_code, 200)
            self.assertIn("/api/chat", client.get("/openapi.json").json()["paths"])


class SerializationTests(unittest.TestCase):
    """Citation and Sources-block helpers."""

    def test_citations_in_order_including_groups(self):
        """Grouped and repeated citations are returned once, in order of first use."""
        self.assertEqual(citation_ids_in_order("A [S2]. B [S1, S3]. C [S2; S4]."), ["S2", "S1", "S3", "S4"])
        self.assertEqual(citation_ids_in_order("No citation here."), [])

    def test_sources_block_is_removed(self):
        """Only the generator's appended Sources block is cut."""
        self.assertEqual(strip_sources_section("Answer [S1].\n\nSources:\n[S1] a.pdf"), "Answer [S1].")
        self.assertEqual(strip_sources_section("Answer [S1]."), "Answer [S1].")

    def test_unknown_cited_id_is_not_invented(self):
        """A cited ID without evidence produces no source entry."""
        result = generated_result("- Wheezing [S1] and [S9].")
        with client_for(lambda q: result) as client:
            body = client.post("/api/chat", json={"question": "q?"}).json()
        self.assertEqual(body["citations"], ["S1"])
        self.assertEqual([s["evidence_id"] for s in body["sources"]], ["S1"])


class DatabaseGuardTests(unittest.TestCase):
    """api.safety: only paths are compared; no database is opened."""

    def setUp(self):
        """Temporary project root with an original and a working-copy directory."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in ("chroma_db", "chroma_db_work"):
            (self.root / "data" / name).mkdir(parents=True)
            (self.root / "data" / name / "chroma.sqlite3").write_bytes(b"")

    def tearDown(self):
        """Remove the temporary directory."""
        self.tmp.cleanup()

    def test_original_database_is_rejected(self):
        """Relative and absolute paths to data/chroma_db are refused."""
        for value in ("data/chroma_db", str(self.root / "data" / "chroma_db"), "data/chroma_db_work/../chroma_db"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(DatabaseConfigurationError, "protected original"):
                    resolve_working_database(value, self.root)

    def test_missing_configuration_is_rejected(self):
        """Unset or blank configuration is refused (no fallback to the original)."""
        for value in (None, "", "   "):
            with self.subTest(value=value):
                with self.assertRaisesRegex(DatabaseConfigurationError, "not set"):
                    resolve_working_database(value, self.root)

    def test_other_path_and_missing_working_copy_are_rejected(self):
        """Any other directory, or a working copy without chroma.sqlite3, is refused."""
        with self.assertRaisesRegex(DatabaseConfigurationError, "not the working copy"):
            resolve_working_database("data/other_db", self.root)
        (self.root / "data" / "chroma_db_work" / "chroma.sqlite3").unlink()
        with self.assertRaisesRegex(DatabaseConfigurationError, "missing"):
            resolve_working_database("data/chroma_db_work", self.root)

    def test_working_copy_is_accepted(self):
        """Relative and absolute paths to data/chroma_db_work resolve to it."""
        expected = (self.root / "data" / "chroma_db_work").resolve()
        self.assertEqual(resolve_working_database("data/chroma_db_work", self.root), expected)
        self.assertEqual(resolve_working_database(str(expected) + os.sep, self.root), expected)

    def test_app_refuses_to_start_without_configuration(self):
        """The real startup guard stops the app when the variable is missing."""
        app = create_app(answer_fn=lambda q: None, ollama_probe=ollama_up)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_VAR, None)
            with self.assertLogs("stethoscope.api", level="ERROR"):
                with self.assertRaises(DatabaseConfigurationError):
                    with TestClient(app):
                        pass

    def test_app_refuses_to_start_without_pipeline_packages(self):
        """A missing model package (e.g. wrong Python interpreter) stops startup with its name."""
        with mock.patch("api.main.importlib.util.find_spec", side_effect=lambda name: None if name == "FlagEmbedding" else object()):
            with self.assertRaisesRegex(MissingDependencyError, "FlagEmbedding"):
                check_pipeline_dependencies()

        def missing():
            """Dependency check stub that fails."""
            raise MissingDependencyError("Missing Python package(s) FlagEmbedding")

        app = create_app(database_guard=fake_guard, ollama_probe=ollama_up, dependency_check=missing)
        with self.assertLogs("stethoscope.api", level="ERROR"):
            with self.assertRaises(MissingDependencyError):
                with TestClient(app):
                    pass

    def test_app_refuses_to_start_on_the_original_database(self):
        """The real startup guard stops the app when the variable names the original."""
        app = create_app(answer_fn=lambda q: None, ollama_probe=ollama_up)
        with mock.patch.dict(os.environ, {ENV_VAR: "data/chroma_db"}):
            with self.assertLogs("stethoscope.api", level="ERROR"):
                with self.assertRaises(DatabaseConfigurationError):
                    with TestClient(app):
                        pass


if __name__ == "__main__":
    unittest.main()
