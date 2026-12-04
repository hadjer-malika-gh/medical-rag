"""Configuration for STETHOSCOPE evidence validation."""

# Stage A: ChromaDB distance filter.
# The collection uses cosine distance (distance = 1 - cosine similarity; lower
# means closer). A passage is rejected when its distance is greater than this
# value. 0.6 corresponds to cosine similarity 0.4. Note: the project brief
# states the safety rule as "refuse if similarity < 0.6", which would be a
# distance threshold of 0.4; 0.6 is the value chosen by the project owner.
MAX_CHROMA_DISTANCE = 0.6

# Stage B: MedCPT Cross-Encoder relevance scoring.
MEDCPT_MODEL_NAME = "ncbi/MedCPT-Cross-Encoder"
MEDCPT_MAX_LENGTH = 512
MEDCPT_BATCH_SIZE = 8

# UNCALIBRATED: MedCPT returns raw relevance scores (logits), not
# probabilities, and no threshold has been calibrated for this corpus yet.
# Validation refuses to run while this is None. Set it only after measuring
# scores of relevant and non-relevant passages on the evaluation set.
MEDCPT_RELEVANCE_THRESHOLD: float | None = None
