"""Similarity retrieval from the existing STETHOSCOPE ChromaDB collection."""

import logging
import math
from collections.abc import Mapping, Sequence
from numbers import Real

from chromadb.errors import ChromaError

from src.retrieval.database.vector_store import get_collection
from src.retrieval.errors import (
    MalformedRetrievalResponseError,
    RetrievalQueryError,
    VectorStoreUnavailableError,
)


logger = logging.getLogger(__name__)


def _first_query_row(results, key, expected_length=None):
    """Return the row for the single submitted query under ``key``.

    Raises MalformedRetrievalResponseError when the field is missing, is not a
    list of rows, or its row length differs from ``expected_length``.
    """
    rows_by_query = results.get(key)
    if rows_by_query is None:
        raise MalformedRetrievalResponseError(
            f"Vector store response is missing '{key}'."
        )
    if isinstance(rows_by_query, (str, bytes)) or len(rows_by_query) != 1:
        raise MalformedRetrievalResponseError(
            f"Vector store response '{key}' must hold exactly one query row."
        )

    row = rows_by_query[0]
    if row is None or isinstance(row, (str, bytes)) or not isinstance(
        row, Sequence
    ):
        raise MalformedRetrievalResponseError(
            f"Vector store response '{key}' row is missing or not a list."
        )
    if expected_length is not None and len(row) != expected_length:
        raise MalformedRetrievalResponseError(
            f"Vector store response '{key}' has {len(row)} entries; "
            f"expected {expected_length}."
        )
    return row


def _validate_row(index, chunk_id, text, metadata, distance):
    """Reject a result row that later pipeline stages could not use."""
    if not isinstance(chunk_id, str) or not chunk_id:
        raise MalformedRetrievalResponseError(
            f"Result {index} has an invalid chunk id."
        )
    if not isinstance(text, str) or not text.strip():
        raise MalformedRetrievalResponseError(
            f"Result {index} ('{chunk_id}') has no document text."
        )
    if metadata is not None and not isinstance(metadata, Mapping):
        raise MalformedRetrievalResponseError(
            f"Result {index} ('{chunk_id}') metadata is not a mapping."
        )
    if (
        isinstance(distance, bool)
        or not isinstance(distance, Real)
        or not math.isfinite(float(distance))
    ):
        raise MalformedRetrievalResponseError(
            f"Result {index} ('{chunk_id}') has an invalid distance."
        )


def retrieve_documents(query_embedding, top_k=5):
    """Return the closest medical document chunks for a 1024-D query vector.

    ChromaDB distances are returned unchanged; lower distances indicate closer
    matches according to the collection's configured distance metric.

    Raises:
        ValueError: ``top_k`` or ``query_embedding`` is invalid (caller error).
            Checked before the vector store is touched.
        VectorStoreUnavailableError: the store cannot be opened or is empty.
        RetrievalQueryError: ChromaDB failed while counting or querying.
        MalformedRetrievalResponseError: ChromaDB returned an unusable response.

    A ``RetrievalError`` is a system failure, never "no evidence". An empty
    list is returned only for a well-formed response with no matches.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if isinstance(query_embedding, (str, bytes)):
        raise ValueError("query_embedding must contain 1024 finite numeric values.")
    try:
        values = list(query_embedding)
    except TypeError as error:
        raise ValueError(
            "query_embedding must contain 1024 finite numeric values."
        ) from error

    if not values:
        raise ValueError("query_embedding must not be empty.")
    if len(values) != 1024:
        raise ValueError(
            f"query_embedding must have exactly 1024 dimensions; received {len(values)}."
        )

    embedding = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("query_embedding values must be finite numbers.")
        try:
            numeric_value = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError(
                "query_embedding values must be finite numbers."
            ) from error
        if not math.isfinite(numeric_value):
            raise ValueError("query_embedding values must be finite numbers.")
        embedding.append(numeric_value)

    collection = get_collection()

    try:
        record_count = collection.count()
    except ChromaError as error:
        raise RetrievalQueryError(
            f"Could not count records in the vector store: {error}"
        ) from error
    if record_count == 0:
        # The STETHOSCOPE collection is built offline and must never be empty;
        # an empty one means the wrong or a damaged database is being used.
        raise VectorStoreUnavailableError(
            "The vector store collection contains no records."
        )

    try:
        results = collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, record_count),
            include=["documents", "metadatas", "distances"],
        )
    except (ChromaError, ValueError, TypeError) as error:
        # Caller input was validated above, so ValueError/TypeError here come
        # from the library's own request checks, not from the caller.
        raise RetrievalQueryError(
            f"The vector store query failed: {error}"
        ) from error

    if not isinstance(results, Mapping):
        raise MalformedRetrievalResponseError(
            f"Expected a mapping from the vector store query; "
            f"received {type(results).__name__}."
        )

    ids = _first_query_row(results, "ids")
    if len(ids) == 0:
        # Well-formed but empty. Without metadata filters ChromaDB should
        # always return min(top_k, count) rows, so log it as unexpected.
        logger.warning(
            "Vector store query returned no results although the collection "
            "holds %d records.",
            record_count,
        )
        return []

    documents = _first_query_row(results, "documents", expected_length=len(ids))
    metadatas = _first_query_row(results, "metadatas", expected_length=len(ids))
    distances = _first_query_row(results, "distances", expected_length=len(ids))

    retrieved_documents = []
    for index, (chunk_id, text, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances)
    ):
        _validate_row(index, chunk_id, text, metadata, distance)
        retrieved_documents.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata,
                "distance": distance,
            }
        )

    return retrieved_documents
