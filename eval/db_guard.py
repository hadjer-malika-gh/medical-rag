"""Database guard for evaluation scripts: only the ChromaDB working copy may be used.

ChromaDB writes to ``chroma.sqlite3`` whenever a database is opened, so the
team's original ``data/chroma_db`` must never be opened by the evaluation.
``require_working_copy()`` stops the script unless ``STETHOSCOPE_CHROMA_PATH``
resolves to ``data/chroma_db_work`` and the retrieval module agrees. Call it
before importing anything that opens the database.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKING_COPY = (PROJECT_ROOT / "data" / "chroma_db_work").resolve()
ORIGINAL = (PROJECT_ROOT / "data" / "chroma_db").resolve()


def require_working_copy() -> Path:
    """Stop the program unless the pipeline is configured for the working copy."""
    configured = os.environ.get("STETHOSCOPE_CHROMA_PATH")
    if not configured:
        raise SystemExit("STOP: set STETHOSCOPE_CHROMA_PATH to data/chroma_db_work first.")
    resolved = Path(configured)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    resolved = resolved.resolve()
    if resolved == ORIGINAL or resolved != WORKING_COPY:
        raise SystemExit(f"STOP: STETHOSCOPE_CHROMA_PATH resolves to {resolved}, not {WORKING_COPY}.")
    if not (WORKING_COPY / "chroma.sqlite3").is_file():
        raise SystemExit(f"STOP: no working copy found at {WORKING_COPY} (see README setup).")
    # Absolute path so the result does not depend on the current directory.
    os.environ["STETHOSCOPE_CHROMA_PATH"] = str(WORKING_COPY)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.retrieval.database import vector_store

    if "src.retrieval.database.vector_store" in sys.modules and (
        vector_store.DATABASE_PATH.resolve() != WORKING_COPY
    ):
        raise SystemExit(f"STOP: vector_store.DATABASE_PATH is {vector_store.DATABASE_PATH}.")
    print(f"Database: {vector_store.DATABASE_PATH.resolve()} (working copy)")
    return WORKING_COPY
