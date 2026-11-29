"""Query embedding utilities for STETHOSCOPE."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Load and cache the query embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_question(question: str) -> list[float]:
    """Return a normalized dense embedding for a medical question."""
    if not question.strip():
        raise ValueError("question must not be empty.")

    embedding = _get_model().encode(question, normalize_embeddings=True)
    return embedding.tolist()
