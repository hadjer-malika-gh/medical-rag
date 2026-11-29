"""Connection helpers for the persistent STETHOSCOPE ChromaDB collection."""

from pathlib import Path

import chromadb


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_PATH = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "medical_documents"


def get_collection() -> chromadb.Collection:
    """Return the existing medical documents collection."""
    if not DATABASE_PATH.is_dir():
        raise FileNotFoundError(
            f"ChromaDB database directory does not exist: {DATABASE_PATH}"
        )

    database_file = DATABASE_PATH / "chroma.sqlite3"
    if not database_file.is_file():
        raise FileNotFoundError(
            f"ChromaDB database file does not exist: {database_file}"
        )

    client = chromadb.PersistentClient(path=str(DATABASE_PATH))
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except chromadb.errors.NotFoundError as error:
        raise LookupError(
            f"ChromaDB collection '{COLLECTION_NAME}' was not found "
            f"in {DATABASE_PATH}."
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
