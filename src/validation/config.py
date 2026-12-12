"""Configuration for STETHOSCOPE evidence validation."""

# Stage A: ChromaDB distance filter.
# The collection uses cosine distance (distance = 1 - cosine similarity; lower
# means closer). A passage is rejected when its distance is greater than this
# value. 0.4 corresponds to cosine similarity 0.6, the project brief's safety
# rule "refuse if similarity < 0.6". (Runs up to kaggle_run_1 used 0.6, i.e.
# similarity 0.4.)
MAX_CHROMA_DISTANCE = 0.4

# Stage B: MedCPT Cross-Encoder relevance scoring.
MEDCPT_MODEL_NAME = "ncbi/MedCPT-Cross-Encoder"
MEDCPT_MAX_LENGTH = 512
MEDCPT_BATCH_SIZE = 8

# Calibrated on data/processed/30_questions.json (top-5 retrieval, pairs within
# MAX_CHROMA_DISTANCE 0.4: 246 question/aspect-passage pairs, 236 relevant and
# 10 non-relevant); see eval/results/calibration_30q_distance0.4.json.
# MedCPT returns raw logits. Youden's J (TPR - FPR) is best at 3.826:
# TPR 0.496, FPR 0.00, precision 1.000. (The previous value 2.0 gave TPR 0.555,
# FPR 0.10, precision 0.992.) Runs up to kaggle_run_2 used 2.0. Re-run the
# calibration whenever the corpus or the question set changes.
MEDCPT_RELEVANCE_THRESHOLD: float | None = 3.826
