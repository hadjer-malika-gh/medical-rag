"""Integration tests for retrieval against a real, disposable ChromaDB.

Every test builds its own throwaway ChromaDB in a fresh temporary directory
(outside the repository) and points ``vector_store.DATABASE_PATH`` at it.
The project's medical database in ``data/chroma_db`` is never opened, and no
project data or embedding model is loaded. Vectors are synthetic and
deterministic.

Nothing touches a database at import time: all work happens inside tests.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.errors import InvalidArgumentError, NotFoundError

from src.retrieval.database import vector_store
from src.retrieval.errors import (
    RetrievalError,
    RetrievalQueryError,
    VectorStoreUnavailableError,
)
from src.retrieval.retrieval import retrieve_documents


DIMENSION = 1024
PROJECT_DATABASE_PATH = vector_store.DATABASE_PATH.resolve()


def unit_vector(index, dimension=DIMENSION):
    """Return a deterministic one-hot vector."""
    vector = [0.0] * dimension
    vector[index] = 1.0
    return vector


def blended_vector(primary, secondary, weight):
    """Return a deterministic vector close to ``unit_vector(primary)``."""
    vector = [0.0] * DIMENSION
    vector[primary] = 1.0
    vector[secondary] = weight
    return vector


# Five synthetic records. "near-0" is deliberately close to "chunk-0" so the
# expected ranking for a query equal to chunk-0 is: chunk-0, near-0, others.
RECORDS = [
    {
        "id": "chunk-0",
        "embedding": unit_vector(0),
        "document": "Synthetic passage zero.",
        "metadata": {
            "source": "synthetic_who.pdf",
            "source_type": "who",
            "page": 1,
            "category": "guideline",
            "disease": "malaria",
        },
    },
    {
        "id": "near-0",
        "embedding": blended_vector(0, 1, 0.2),
        "document": "Synthetic passage close to zero.",
        "metadata": {"source": "synthetic_pubmed.pdf", "page": 7},
    },
    {
        "id": "chunk-2",
        "embedding": unit_vector(2),
        "document": "Synthetic passage two.",
        "metadata": None,  # verified: ChromaDB 1.5.9 accepts and returns None
    },
    {
        "id": "chunk-3",
        "embedding": unit_vector(3),
        "document": "Synthetic passage three.",
        "metadata": {"source": "synthetic_three.pdf", "page": 3},
    },
    {
        "id": "chunk-4",
        "embedding": unit_vector(4),
        "document": "Synthetic passage four.",
        "metadata": {"source": "synthetic_four.pdf", "page": 4},
    },
]


class TemporaryChromaTestCase(unittest.TestCase):
    """Give each test its own ChromaDB directory and clean it up safely."""

    def setUp(self) -> None:
        """Create a temporary ChromaDB directory and point vector_store at it."""
        # ignore_cleanup_errors guards against a lingering SQLite handle on
        # Windows; tearDown stops ChromaDB first so this should not trigger.
        temp_dir = tempfile.TemporaryDirectory(
            prefix="stethoscope_chroma_test_", ignore_cleanup_errors=True
        )
        # Cleanups run last-in first-out: stop ChromaDB, then delete files.
        self.addCleanup(temp_dir.cleanup)
        self.addCleanup(self._release_chroma)

        self.database_path = Path(temp_dir.name).resolve() / "chroma_db"
        self.assertNotEqual(self.database_path, PROJECT_DATABASE_PATH)

        path_patcher = patch.object(vector_store, "DATABASE_PATH", self.database_path)
        path_patcher.start()
        self.addCleanup(path_patcher.stop)

        self.client = chromadb.PersistentClient(path=str(self.database_path))

    def _release_chroma(self) -> None:
        """Stop cached ChromaDB systems so their SQLite files are closed."""
        for system in list(SharedSystemClient._identifier_to_system.values()):
            system.stop()
        SharedSystemClient.clear_system_cache()

    def create_collection(self, name=vector_store.COLLECTION_NAME):
        """Create an empty cosine-distance collection in the temporary database."""
        return self.client.create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def create_populated_collection(self):
        """Create the collection and add the synthetic test records."""
        collection = self.create_collection()
        collection.add(
            ids=[record["id"] for record in RECORDS],
            embeddings=[record["embedding"] for record in RECORDS],
            documents=[record["document"] for record in RECORDS],
            metadatas=[record["metadata"] for record in RECORDS],
        )
        return collection


class RetrievalIntegrationTests(TemporaryChromaTestCase):
    """Retrieval tests against a real, temporary ChromaDB database."""
    def test_application_connects_only_to_temporary_database(self):
        """The application opens the temporary database, not the project database."""
        collection = self.create_populated_collection()
        self.assertEqual(vector_store.DATABASE_PATH, self.database_path)
        self.assertEqual(vector_store.get_collection().id, collection.id)

    def test_stored_vector_retrieves_itself_first(self):
        """A stored vector retrieves its own chunk first, then the nearest one."""
        self.create_populated_collection()
        results = retrieve_documents(unit_vector(0), top_k=3)

        self.assertEqual(results[0]["chunk_id"], "chunk-0")
        self.assertEqual(results[0]["text"], "Synthetic passage zero.")
        self.assertEqual(results[1]["chunk_id"], "near-0")

    def test_self_match_cosine_distance_is_approximately_zero(self):
        """The cosine distance of a self-match is close to zero."""
        self.create_populated_collection()
        results = retrieve_documents(unit_vector(0), top_k=1)

        self.assertAlmostEqual(results[0]["distance"], 0.0, delta=1e-4)

    def test_distances_are_ascending(self):
        """Results are sorted by ascending distance."""
        self.create_populated_collection()
        results = retrieve_documents(unit_vector(0), top_k=5)
        distances = [result["distance"] for result in results]

        self.assertEqual(len(distances), 5)
        self.assertEqual(distances, sorted(distances))
        self.assertLess(distances[0], distances[1])
        # Orthogonal one-hot vectors have cosine distance 1.
        self.assertAlmostEqual(distances[-1], 1.0, delta=1e-4)

    def test_top_k_is_limited_by_record_count(self):
        """Asking for more results than records returns every record once."""
        self.create_populated_collection()
        results = retrieve_documents(unit_vector(0), top_k=50)

        self.assertEqual(len(results), len(RECORDS))
        self.assertEqual(
            {result["chunk_id"] for result in results},
            {record["id"] for record in RECORDS},
        )

    def test_metadata_is_returned_including_missing_metadata(self):
        """Each result keeps its stored metadata, including records without metadata."""
        self.create_populated_collection()
        results = retrieve_documents(unit_vector(0), top_k=5)
        by_id = {result["chunk_id"]: result for result in results}

        for record in RECORDS:
            with self.subTest(chunk_id=record["id"]):
                self.assertEqual(by_id[record["id"]]["metadata"], record["metadata"])
        self.assertIsNone(by_id["chunk-2"]["metadata"])


class RetrievalIntegrationFailureTests(TemporaryChromaTestCase):
    """Failure tests against a real, temporary ChromaDB database."""
    def test_empty_collection_raises_vector_store_unavailable(self):
        """An empty collection raises VectorStoreUnavailableError."""
        self.create_collection()
        with self.assertRaises(VectorStoreUnavailableError):
            retrieve_documents(unit_vector(0))

    def test_missing_collection_raises_vector_store_unavailable(self):
        """A missing collection raises VectorStoreUnavailableError caused by NotFoundError."""
        other = self.create_collection(name="some_other_collection")
        other.add(ids=["x"], embeddings=[unit_vector(0)], documents=["Other."])

        with self.assertRaises(VectorStoreUnavailableError) as context:
            retrieve_documents(unit_vector(0))
        self.assertIsInstance(context.exception.__cause__, NotFoundError)

    def test_dimension_mismatch_raises_retrieval_query_error(self):
        """A query with the wrong vector dimension raises RetrievalQueryError."""
        # A collection holding 8-dimensional vectors cannot answer a valid
        # 1024-dimensional query. ChromaDB 1.5.9 raises InvalidArgumentError
        # ("Collection expecting embedding with dimension of 8, got 1024").
        collection = self.create_collection()
        collection.add(
            ids=["small"],
            embeddings=[unit_vector(0, dimension=8)],
            documents=["Eight-dimensional passage."],
        )

        with self.assertRaises(RetrievalQueryError) as context:
            retrieve_documents(unit_vector(0))
        self.assertIsInstance(context.exception, RetrievalError)
        self.assertNotIsInstance(context.exception, ValueError)
        self.assertIsInstance(context.exception.__cause__, InvalidArgumentError)
        self.assertIn("dimension", str(context.exception.__cause__))


if __name__ == "__main__":
    unittest.main()
