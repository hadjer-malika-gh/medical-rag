"""STETHOSCOPE HTTP API: the bridge between the Next.js frontend and the RAG pipeline.

Run from the project root (see README):

    $env:STETHOSCOPE_CHROMA_PATH = "data\\chroma_db_work"
    venv\\Scripts\\python.exe -m uvicorn api.main:app --port 8000

Endpoints: ``POST /api/chat`` (answer a question with ``answer_question``),
``GET /api/health`` (configuration and Ollama check, no model loaded) and the
OpenAPI documentation at ``/docs``.

The server refuses to start unless ``STETHOSCOPE_CHROMA_PATH`` resolves to
the working copy ``data/chroma_db_work`` (``api.safety``). The pipeline is
imported only after that check, so the original database cannot be opened.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import importlib.util
import sys

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.safety import (
    ENV_VAR,
    PROJECT_ROOT,
    DatabaseConfigurationError,
    require_working_database,
    resolve_working_database,
)
from api.schemas import (
    ChatRequest,
    ChatResponse,
    DatabaseHealth,
    ErrorResponse,
    HealthResponse,
    LLMHealth,
)
from api.serialize import to_response

logger = logging.getLogger("stethoscope.api")
if not logging.getLogger().handlers:
    # uvicorn configures only its own loggers; without this, INFO lines from
    # the API and the pipeline would not appear in the server console.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

FRONTEND_ORIGIN_ENV = "STETHOSCOPE_FRONTEND_ORIGIN"
DEFAULT_FRONTEND_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
# 127.0.0.1 like the Ollama client; "localhost" can first try IPv6 on Windows
# and make the health check slow.
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
# Packages the real pipeline imports lazily (model stages); checked at startup
# without importing them, so a wrong interpreter fails early and clearly.
PIPELINE_PACKAGES = ("FlagEmbedding", "torch", "transformers", "chromadb", "ollama")
BUSY_MESSAGE = (
    "STETHOSCOPE is already answering another question. "
    "Please wait until it finishes and try again."
)
INTERNAL_ERROR_MESSAGE = "An unexpected server error occurred. Please try again later."


def frontend_origins() -> list[str]:
    """Allowed CORS origins from STETHOSCOPE_FRONTEND_ORIGIN (comma-separated); never "*"."""
    raw = os.environ.get(FRONTEND_ORIGIN_ENV, DEFAULT_FRONTEND_ORIGINS)
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    return [origin for origin in origins if origin != "*"] or DEFAULT_FRONTEND_ORIGINS.split(",")


def ollama_host() -> str:
    """Ollama base URL from OLLAMA_HOST (the variable the Ollama client also reads)."""
    host = os.environ.get("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_HOST
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host.rstrip("/")


def probe_ollama(host: str) -> tuple[bool, str | None]:
    """Return whether the Ollama server answers ``/api/tags`` (lists models, loads none)."""
    try:
        response = httpx.get(f"{host}/api/tags", timeout=3.0)
    except httpx.HTTPError as error:
        return False, f"Ollama is not reachable at {host} ({type(error).__name__})."
    if response.status_code != 200:
        return False, f"Ollama at {host} answered HTTP {response.status_code}."
    return True, None


class MissingDependencyError(RuntimeError):
    """The Python interpreter running the API lacks a package the pipeline needs."""


def check_pipeline_dependencies() -> None:
    """Raise if a pipeline package is not installed (looked up only, never imported)."""
    missing = [name for name in PIPELINE_PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        raise MissingDependencyError(
            f"Missing Python package(s) {', '.join(missing)} in {sys.executable}. "
            "Start the API with the project's virtual environment: "
            r"venv\Scripts\python.exe -m uvicorn api.main:app --port 8000"
        )


def _default_answer_fn() -> Callable[[str], Any]:
    """Import the real pipeline (only after the database guard has run)."""
    from src.pipeline import answer_question

    return answer_question


def create_app(
    answer_fn: Callable[[str], Any] | None = None,
    database_guard: Callable[[], Path] = require_working_database,
    ollama_probe: Callable[[str], tuple[bool, str | None]] = probe_ollama,
    dependency_check: Callable[[], None] = check_pipeline_dependencies,
) -> FastAPI:
    """Build the API. Tests inject a stub ``answer_fn``, guard and Ollama probe.

    The database guard runs at startup; if it raises, the server does not start.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Check the database configuration, then load the pipeline function."""
        try:
            app.state.database_path = database_guard()
        except DatabaseConfigurationError as error:
            logger.error("Refusing to start: %s", error)
            raise
        logger.info("Using ChromaDB working copy %s", app.state.database_path)
        if answer_fn is None:
            try:
                dependency_check()
            except MissingDependencyError as error:
                logger.error("Refusing to start: %s", error)
                raise
        app.state.answer_fn = answer_fn or _default_answer_fn()
        yield

    app = FastAPI(
        title="STETHOSCOPE API",
        description=(
            "Evidence-grounded answers to medical questions from a fixed set of WHO and "
            "PubMed documents. Educational use only - not medical advice."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=frontend_origins(),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    # One question at a time: the models need several GB of RAM and a CPU
    # answer takes minutes, so parallel requests would only exhaust memory.
    pipeline_lock = threading.Lock()

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
        """Log unexpected errors and answer with a generic message (no stack trace)."""
        logger.exception("Unexpected error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": INTERNAL_ERROR_MESSAGE})

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Report the database configuration and LLM reachability without loading any model."""
        try:
            path = resolve_working_database(os.environ.get(ENV_VAR))
            database = DatabaseHealth(ok=True, path=str(path.relative_to(PROJECT_ROOT)))
        except DatabaseConfigurationError as error:
            database = DatabaseHealth(ok=False, detail=str(error))

        from src.generation.config import LLM_MODEL_NAME, LLM_PROVIDER, OLLAMA_MODEL_NAME

        if LLM_PROVIDER == "ollama":
            reachable, detail = ollama_probe(ollama_host())
            llm = LLMHealth(
                provider="ollama",
                model=LLM_MODEL_NAME or OLLAMA_MODEL_NAME,
                reachable=reachable,
                detail=detail,
            )
        else:
            llm = LLMHealth(
                provider=LLM_PROVIDER,
                model=LLM_MODEL_NAME or "provider default",
                detail="Hosted provider; not checked.",
            )
        healthy = database.ok and llm.reachable is not False
        return HealthResponse(status="ok" if healthy else "degraded", database=database, llm=llm)

    @app.post(
        "/api/chat",
        response_model=ChatResponse,
        tags=["chat"],
        responses={
            422: {"description": "Empty or invalid question."},
            429: {"model": ErrorResponse, "description": "Another question is being answered."},
            500: {"model": ErrorResponse, "description": "Unexpected server error."},
            503: {
                "model": ChatResponse,
                "description": "A pipeline stage failed (system error, not a statement "
                "about the documents). The body has status 'error' and the failed stage.",
            },
        },
    )
    def chat(request: ChatRequest) -> Any:
        """Answer one question with the STETHOSCOPE pipeline (may take several minutes on CPU)."""
        if not pipeline_lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail=BUSY_MESSAGE)
        try:
            try:
                result = app.state.answer_fn(request.question)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
        finally:
            pipeline_lock.release()

        response = to_response(result)
        if result.status == "error":
            # Technical detail stays in the server log only.
            logger.error("Pipeline error at stage %s: %s", result.stage, result.error)
            return JSONResponse(status_code=503, content=response.model_dump())
        return response

    return app


app = create_app()
