"""Dense BGE-M3 query embedding utilities for STETHOSCOPE."""

import math
from functools import lru_cache

from src.retrieval.config import EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def _get_model():
    """Load and cache the BGE-M3 model for CPU inference."""
    try:
        from FlagEmbedding import BGEM3FlagModel
    except ImportError as error:
        raise ImportError(
            "FlagEmbedding is required to generate query embeddings."
        ) from error

    return BGEM3FlagModel(EMBEDDING_MODEL_NAME, use_fp16=False)


def embed_question(question: str) -> list[float]:
    """Return a dense BGE-M3 embedding for one non-empty question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    output = _get_model().encode(
        [question],
        batch_size=1,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    dense_vectors = output.get("dense_vecs")
    if dense_vectors is None or len(dense_vectors) != 1:
        raise RuntimeError("BGE-M3 did not return exactly one dense embedding.")

    try:
        vector = [float(value) for value in dense_vectors[0]]
    except (TypeError, ValueError) as error:
        raise RuntimeError("BGE-M3 returned an invalid dense embedding.") from error

    if len(vector) != 1024:
        raise RuntimeError(
            f"Expected a 1024-dimensional embedding; received {len(vector)}."
        )
    if not all(math.isfinite(value) for value in vector):
        raise RuntimeError("BGE-M3 returned an embedding with non-finite values.")

    return vector
