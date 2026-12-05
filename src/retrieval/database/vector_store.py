"""Connection helpers for the persistent STETHOSCOPE ChromaDB collection."""

import logging
import os
from pathlib import Path

import chromadb
from chromadb.errors import ChromaError, NotFoundError

from src.retrieval.errors import VectorStoreUnavailableError


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# The team's database, built offline by notebooks 01-04. Treat it as
# read-only: opening it with chromadb.PersistentClient writes to
# chroma.sqlite3 even when only querying.
ORIGINAL_DATABASE_PATH = PROJECT_ROOT / "data" / "chroma_db"
# Set STETHOSCOPE_CHROMA_PATH to a working copy (for example
# data/chroma_db_work, see README) so that the original is never touched.
DATABASE_PATH = Path(os.environ.get("STETHOSCOPE_CHROMA_PATH", ORIGINAL_DATABASE_PATH))
COLLECTION_NAME = "medical_documents"

_warned_original = False


def get_collection() -> chromadb.Collection:
    """Return the existing medical documents collection.

    Raises:
        VectorStoreUnavailableError: the database directory or file is
            missing, the ChromaDB client cannot be created, or the collection
            cannot be opened. The original exception is kept as ``__cause__``.
    """
    if not DATABASE_PATH.is_dir():
        raise VectorStoreUnavailableError(
            f"ChromaDB database directory does not exist: {DATABASE_PATH}"
        )

    database_file = DATABASE_PATH / "chroma.sqlite3"
    if not database_file.is_file():
        raise VectorStoreUnavailableError(
            f"ChromaDB database file does not exist: {database_file}"
        )

    global _warned_original
    if not _warned_original and DATABASE_PATH.resolve() == ORIGINAL_DATABASE_PATH.resolve():
        _warned_original = True
        logger.warning(
            "Opening the original ChromaDB at %s; ChromaDB writes to chroma.sqlite3 "
            "when opened. Set STETHOSCOPE_CHROMA_PATH to a working copy to keep "
            "the original unchanged.",
            DATABASE_PATH,
        )

    try:
        client = chromadb.PersistentClient(path=str(DATABASE_PATH))
    except (ChromaError, ValueError) as error:
        # ChromaDB reports configuration faults (for example a tenant that
        # cannot be reached, or conflicting settings for the same path) as
        # ValueError; keep them apart from caller-input ValueErrors.
        raise VectorStoreUnavailableError(
            f"Could not open the ChromaDB client at {DATABASE_PATH}: {error}"
        ) from error

    try:
        return client.get_collection(name=COLLECTION_NAME)
    except NotFoundError as error:
        raise VectorStoreUnavailableError(
            f"ChromaDB collection '{COLLECTION_NAME}' was not found "
            f"in {DATABASE_PATH}."
        ) from error
    except (ChromaError, ValueError) as error:
        raise VectorStoreUnavailableError(
            f"Could not open ChromaDB collection '{COLLECTION_NAME}': {error}"
        ) from error


def verify_collection() -> dict[str, int | str | None]:
    """Return the collection name, record count, and stored vector dimension."""
    collection = get_collection()
    record_count = collection.count()
    embedding_dimension = None

    if record_count:
        sample = collection.get(limit=1, include=["embeddings"])
        embeddings = sample["embeddings"]
        if embeddings is not None and len(embeddings):
            embedding_dimension = len(embeddings[0])

    return {
        "collection_name": collection.name,
        "record_count": record_count,
        "embedding_dimension": embedding_dimension,
    }
