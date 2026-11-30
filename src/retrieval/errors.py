"""Exceptions raised when STETHOSCOPE retrieval cannot complete.

A ``RetrievalError`` means the system failed to search the evidence store. It
must never be interpreted as "no relevant medical evidence": callers should
stop the pipeline and report a system error instead of running evidence
validation or producing an insufficient-evidence refusal.

Invalid caller input (for example a malformed query embedding) is still
reported with ``ValueError`` because it is a programming error, not a
retrieval failure.
"""


class RetrievalError(Exception):
    """Base class for failures that prevent retrieval from completing."""


class VectorStoreUnavailableError(RetrievalError):
    """The vector store is missing, cannot be opened, or holds no records."""


class RetrievalQueryError(RetrievalError):
    """The vector store raised an error while counting or querying records."""


class MalformedRetrievalResponseError(RetrievalError):
    """The vector store returned a response with an unexpected structure."""
