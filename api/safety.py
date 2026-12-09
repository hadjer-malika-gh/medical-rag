"""Startup guard: the API may only use the ChromaDB working copy.

ChromaDB writes to ``chroma.sqlite3`` whenever a database is opened, so the
team's original ``data/chroma_db`` must never be opened by the API.
``src/retrieval/database/vector_store.py`` falls back to that original when
``STETHOSCOPE_CHROMA_PATH`` is unset, so the API checks the configuration
itself before importing anything that could open the database, and refuses
to start otherwise. The checks only look at paths and file existence; they
never open the database.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_VAR = "STETHOSCOPE_CHROMA_PATH"


class DatabaseConfigurationError(RuntimeError):
    """The configured ChromaDB path is missing, wrong or the protected original."""


def resolve_working_database(
    configured: str | None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Return the absolute working-copy path, or raise if the configuration is unsafe.

    ``configured`` is the value of ``STETHOSCOPE_CHROMA_PATH``; a relative
    path is taken relative to ``project_root`` (not the current directory).
    It must resolve exactly to ``<project_root>/data/chroma_db_work`` and
    that directory must contain ``chroma.sqlite3``.
    """
    working_copy = (project_root / "data" / "chroma_db_work").resolve()
    original = (project_root / "data" / "chroma_db").resolve()

    if configured is None or not configured.strip():
        raise DatabaseConfigurationError(
            f"{ENV_VAR} is not set. Set it to data/chroma_db_work (a copy of "
            "data/chroma_db, see README); the API never falls back to the original database."
        )
    path = Path(configured.strip())
    if not path.is_absolute():
        path = project_root / path
    resolved = path.resolve()

    if resolved == original:
        raise DatabaseConfigurationError(
            f"{ENV_VAR} points to the protected original database {original}. "
            "Use the working copy data/chroma_db_work instead."
        )
    if resolved != working_copy:
        raise DatabaseConfigurationError(
            f"{ENV_VAR} resolves to {resolved}, not the working copy {working_copy}."
        )
    if not (working_copy / "chroma.sqlite3").is_file():
        raise DatabaseConfigurationError(
            f"No working copy found at {working_copy} (chroma.sqlite3 is missing). "
            "Create it as described in the README; the API does not build it."
        )
    return working_copy


def require_working_database() -> Path:
    """Check the environment and pin it to the absolute working-copy path.

    Must run before ``src.retrieval.database.vector_store`` is imported,
    because that module reads the variable once at import. If it was already
    imported (for example by tests), its path is checked as well.
    """
    working_copy = resolve_working_database(os.environ.get(ENV_VAR))
    # Absolute, so the database location does not depend on the directory
    # the server was started from.
    os.environ[ENV_VAR] = str(working_copy)

    import sys

    module = sys.modules.get("src.retrieval.database.vector_store")
    if module is not None and Path(module.DATABASE_PATH).resolve() != working_copy:
        raise DatabaseConfigurationError(
            f"The retrieval module is already configured for {module.DATABASE_PATH}, "
            f"not {working_copy}. Set {ENV_VAR} before starting the API."
        )
    return working_copy
