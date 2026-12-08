"""Mocked tests for retrieval error handling (Stage 1, M2).

These tests never open the real ChromaDB database: the collection and the
ChromaDB client are replaced with mocks, and the database path is pointed at
a temporary directory.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from chromadb.errors import ChromaError, InternalError, NotFoundError

from src.retrieval import retrieval
from src.retrieval.database import vector_store
from src.retrieval.errors import (
    MalformedRetrievalResponseError,
    RetrievalError,
    RetrievalQueryError,
    VectorStoreUnavailableError,
)
from src.retrieval.retrieval import retrieve_documents


EMBEDDING = [0.01] * 1024


def make_response(count=2):
    """Build a well-formed ChromaDB query response with count results."""
    ids = [f"pubmed_doc_page1_chunk{i}" for i in range(count)]
    return {
        "ids": [ids],
        "documents": [[f"Passage {i} text." for i in range(count)]],
        "metadatas": [[{"source": f"doc{i}.pdf", "page": i} for i in range(count)]],
        "distances": [[0.1 * (i + 1) for i in range(count)]],
        "embeddings": None,
        "uris": None,
    }


class RetrieveDocumentsTests(unittest.TestCase):
    """Tests for retrieve_documents with a mocked collection."""
    def setUp(self) -> None:
        """Patch get_collection to return a mock collection with a valid response."""
        self.collection = MagicMock()
        self.collection.count.return_value = 10
        self.collection.query.return_value = make_response()
        patcher = patch.object(
            retrieval, "get_collection", return_value=self.collection
        )
        self.get_collection = patcher.start()
        self.addCleanup(patcher.stop)

    def assert_malformed(self, response):
        """Check that the given query response raises MalformedRetrievalResponseError."""
        self.collection.query.return_value = response
        with self.assertRaises(MalformedRetrievalResponseError):
            retrieve_documents(EMBEDDING)

    # --- successful paths ---------------------------------------------------

    def test_happy_path_preserves_order_and_values(self):
        """A valid response is returned in order with its chunk ids, metadata and distances."""
        results = retrieve_documents(EMBEDDING, top_k=2)

        self.assertEqual([r["chunk_id"] for r in results], [
            "pubmed_doc_page1_chunk0",
            "pubmed_doc_page1_chunk1",
        ])
        self.assertEqual(
            set(results[0]), {"chunk_id", "text", "metadata", "distance"}
        )
        self.assertEqual(results[1]["distance"], 0.2)
        self.assertEqual(results[0]["metadata"], {"source": "doc0.pdf", "page": 0})
        self.collection.query.assert_called_once()
        self.assertEqual(self.collection.query.call_args.kwargs["n_results"], 2)

    def test_n_results_is_capped_by_record_count(self):
        """n_results is limited to the number of records in the collection."""
        self.collection.count.return_value = 2
        retrieve_documents(EMBEDDING, top_k=5)
        self.assertEqual(self.collection.query.call_args.kwargs["n_results"], 2)

    def test_none_metadata_is_allowed(self):
        """A result with None metadata is accepted."""
        response = make_response(1)
        response["metadatas"] = [[None]]
        self.collection.query.return_value = response
        self.assertIsNone(retrieve_documents(EMBEDDING)[0]["metadata"])

    def test_well_formed_empty_result_returns_empty_list_with_warning(self):
        """A well-formed empty response returns an empty list and logs a warning."""
        self.collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        with self.assertLogs(retrieval.logger, level="WARNING"):
            self.assertEqual(retrieve_documents(EMBEDDING), [])

    # --- vector store state -------------------------------------------------

    def test_empty_collection_raises_and_does_not_query(self):
        """An empty collection raises VectorStoreUnavailableError without querying."""
        self.collection.count.return_value = 0
        with self.assertRaises(VectorStoreUnavailableError):
            retrieve_documents(EMBEDDING)
        self.collection.query.assert_not_called()

    def test_count_error_is_wrapped(self):
        """A ChromaDB error from count() becomes RetrievalQueryError with the original cause."""
        original = ChromaError("count failed")
        self.collection.count.side_effect = original
        with self.assertRaises(RetrievalQueryError) as context:
            retrieve_documents(EMBEDDING)
        self.assertIs(context.exception.__cause__, original)

    def test_query_internal_error_is_wrapped_with_cause(self):
        """A ChromaDB error from query() becomes RetrievalQueryError with the original cause."""
        original = InternalError("query failed")
        self.collection.query.side_effect = original
        with self.assertRaises(RetrievalQueryError) as context:
            retrieve_documents(EMBEDDING)
        self.assertIs(context.exception.__cause__, original)

    def test_library_value_error_from_query_is_not_a_plain_value_error(self):
        """A ValueError raised by query() becomes RetrievalQueryError."""
        self.collection.query.side_effect = ValueError("bad include")
        with self.assertRaises(RetrievalQueryError):
            retrieve_documents(EMBEDDING)

    def test_unexpected_non_chroma_exception_propagates(self):
        """Other exceptions from query() are not wrapped."""
        self.collection.query.side_effect = KeyError("bug")
        with self.assertRaises(KeyError):
            retrieve_documents(EMBEDDING)

    def test_get_collection_failure_propagates_as_retrieval_error(self):
        """A get_collection failure reaches the caller as a RetrievalError."""
        self.get_collection.side_effect = VectorStoreUnavailableError("down")
        with self.assertRaises(RetrievalError):
            retrieve_documents(EMBEDDING)

    # --- malformed responses ------------------------------------------------

    def test_response_not_a_mapping(self):
        """A response that is not a mapping is malformed."""
        self.assert_malformed(["not", "a", "dict"])

    def test_missing_ids(self):
        """A response without ids is malformed."""
        response = make_response()
        del response["ids"]
        self.assert_malformed(response)

    def test_ids_without_query_row(self):
        """A response with an empty ids list is malformed."""
        response = make_response()
        response["ids"] = []
        self.assert_malformed(response)

    def test_ids_row_is_none(self):
        """A response whose ids row is None is malformed."""
        response = make_response()
        response["ids"] = [None]
        self.assert_malformed(response)

    def test_missing_documents(self):
        """A response with documents set to None is malformed."""
        response = make_response()
        response["documents"] = None
        self.assert_malformed(response)

    def test_missing_metadatas(self):
        """A response without metadatas is malformed."""
        response = make_response()
        del response["metadatas"]
        self.assert_malformed(response)

    def test_missing_distances(self):
        """A response without distances is malformed."""
        response = make_response()
        del response["distances"]
        self.assert_malformed(response)

    def test_inconsistent_lengths(self):
        """A response whose lists have different lengths is malformed."""
        response = make_response(2)
        response["distances"] = [[0.1]]
        self.assert_malformed(response)

    def test_none_document_text(self):
        """A response with a None document text is malformed."""
        response = make_response(2)
        response["documents"] = [["Passage 0 text.", None]]
        self.assert_malformed(response)

    def test_blank_document_text(self):
        """A response with a blank document text is malformed."""
        response = make_response(1)
        response["documents"] = [["   "]]
        self.assert_malformed(response)

    def test_none_distance(self):
        """A response with a None distance is malformed."""
        response = make_response(1)
        response["distances"] = [[None]]
        self.assert_malformed(response)

    def test_non_mapping_metadata(self):
        """A response with metadata that is not a mapping is malformed."""
        response = make_response(1)
        response["metadatas"] = [["source=doc.pdf"]]
        self.assert_malformed(response)

    # --- caller input -------------------------------------------------------

    def test_invalid_input_raises_value_error_before_store_access(self):
        """Invalid top_k or embeddings raise a plain ValueError before get_collection is called."""
        bad_calls = [
            lambda: retrieve_documents(EMBEDDING, top_k=0),
            lambda: retrieve_documents(EMBEDDING, top_k=True),
            lambda: retrieve_documents([0.1] * 10),
            lambda: retrieve_documents([float("nan")] * 1024),
            lambda: retrieve_documents("not an embedding"),
        ]
        for call in bad_calls:
            with self.subTest(call=call):
                with self.assertRaises(ValueError) as context:
                    call()
                self.assertNotIsInstance(context.exception, RetrievalError)
        self.get_collection.assert_not_called()


class GetCollectionTests(unittest.TestCase):
    """Tests for opening the ChromaDB collection with a mocked client."""
    def setUp(self) -> None:
        """Point DATABASE_PATH at a temporary directory and mock PersistentClient."""
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.database_path = Path(temp_dir.name) / "chroma_db"
        path_patcher = patch.object(vector_store, "DATABASE_PATH", self.database_path)
        path_patcher.start()
        self.addCleanup(path_patcher.stop)

        client_patcher = patch.object(vector_store.chromadb, "PersistentClient")
        self.persistent_client = client_patcher.start()
        self.addCleanup(client_patcher.stop)

    def create_database_file(self):
        """Create the database directory with an empty chroma.sqlite3 file."""
        self.database_path.mkdir()
        (self.database_path / "chroma.sqlite3").write_bytes(b"")

    def test_missing_directory(self):
        """A missing database directory raises VectorStoreUnavailableError without opening a client."""
        with self.assertRaises(VectorStoreUnavailableError):
            vector_store.get_collection()
        self.persistent_client.assert_not_called()

    def test_missing_database_file(self):
        """A directory without chroma.sqlite3 raises VectorStoreUnavailableError without opening a client."""
        self.database_path.mkdir()
        with self.assertRaises(VectorStoreUnavailableError):
            vector_store.get_collection()
        self.persistent_client.assert_not_called()

    def test_client_value_error_is_wrapped(self):
        """A ValueError from the client becomes VectorStoreUnavailableError with the original cause."""
        self.create_database_file()
        original = ValueError("Could not connect to tenant default_tenant.")
        self.persistent_client.side_effect = original
        with self.assertRaises(VectorStoreUnavailableError) as context:
            vector_store.get_collection()
        self.assertIs(context.exception.__cause__, original)

    def test_client_chroma_error_is_wrapped(self):
        """A ChromaDB error from the client becomes VectorStoreUnavailableError."""
        self.create_database_file()
        self.persistent_client.side_effect = InternalError("rust init failed")
        with self.assertRaises(VectorStoreUnavailableError):
            vector_store.get_collection()

    def test_collection_not_found_is_wrapped(self):
        """A missing collection becomes VectorStoreUnavailableError with the original cause."""
        self.create_database_file()
        original = NotFoundError("Collection medical_documents does not exist.")
        self.persistent_client.return_value.get_collection.side_effect = original
        with self.assertRaises(VectorStoreUnavailableError) as context:
            vector_store.get_collection()
        self.assertIs(context.exception.__cause__, original)

    def test_returns_collection_and_uses_configured_path(self):
        """The collection is opened from the configured path with the expected name."""
        self.create_database_file()
        collection = vector_store.get_collection()
        self.persistent_client.assert_called_once_with(path=str(self.database_path))
        self.persistent_client.return_value.get_collection.assert_called_once_with(
            name=vector_store.COLLECTION_NAME
        )
        self.assertIs(
            collection, self.persistent_client.return_value.get_collection.return_value
        )


if __name__ == "__main__":
    unittest.main()
