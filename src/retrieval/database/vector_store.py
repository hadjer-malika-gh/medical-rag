"""Connection helpers for the persistent STETHOSCOPE ChromaDB collection."""

from pathlib import Path

import chromadb
from chromadb.errors import ChromaError, NotFoundError

from src.retrieval.errors import VectorStoreUnavailableError


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_PATH = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "medical_documents"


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
