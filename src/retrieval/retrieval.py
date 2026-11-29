"""Similarity retrieval from the existing STETHOSCOPE ChromaDB collection."""

import math
from numbers import Real

from src.retrieval.database.vector_store import get_collection


def retrieve_documents(query_embedding, top_k=5):
    """Return the closest medical document chunks for a 1024-D query vector.

    ChromaDB distances are returned unchanged; lower distances indicate closer
    matches according to the collection's configured distance metric.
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
    record_count = collection.count()
    if record_count == 0:
        return []

    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(top_k, record_count),
        include=["documents", "metadatas", "distances"],
    )

    if not isinstance(results, dict):
        return []
    ids_by_query = results.get("ids")
    if ids_by_query is None or len(ids_by_query) == 0:
        return []

    ids = ids_by_query[0]
    if ids is None or len(ids) == 0:
        return []

    result_rows = [ids]
    for key in ("documents", "metadatas", "distances"):
        query_results = results.get(key)
        if query_results is None or len(query_results) == 0:
            return []
        rows = query_results[0]
        if rows is None or len(rows) != len(ids):
            return []
        result_rows.append(rows)

    documents, metadatas, distances = result_rows[1:]
    retrieved_documents = []
    for chunk_id, text, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
    ):
        retrieved_documents.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata,
                "distance": distance,
            }
        )

    return retrieved_documents
