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

# Calibrated on eval/questions.jsonl (32 in-corpus + 8 out-of-scope questions,
# 360 question/aspect-passage pairs, top-5 retrieval) with
# eval/calibrate_threshold.py; see eval/results/calibration.json.
# MedCPT returns raw logits. Relevant pairs averaged 6.8 and non-relevant
# pairs -11.6. Youden's J is best at about -3.1 (TPR 0.95, FPR 0.11), but that
# lets an out-of-scope dosage question (score 1.4) through. 2.0 is the
# safety-first choice: precision 0.986, TPR 0.80, FPR 0.03, and it rejects every
# out-of-scope pair. Re-run the calibration script whenever the corpus or the
# eval set changes.
MEDCPT_RELEVANCE_THRESHOLD: float | None = 2.0
