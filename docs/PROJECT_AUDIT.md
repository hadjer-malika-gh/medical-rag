# STETHOSCOPE: Project audit (Phase 0)

- **Date:** 5 December 2026, evening
- **Branch:** local `main` at `48b8b28`, plus uncommitted changes
- **Method:** every item was checked directly against the repository,
  the database, the installed packages and the test runs. No code was
  changed during the audit.

Status labels used below:

| Label | Meaning |
|---|---|
| ✅ Done | Exists and was checked |
| 🟡 Incomplete | Exists but is unfinished |
| 🔴 Bug or risk | Something is wrong or could go wrong |
| ❔ Unverified | Not checked in this audit |

---

## 1. Actual project structure

```
medical-rag/
├── app.py                          Gradio interface (answer, status, sources, passages)
├── src/
│   ├── pipeline.py                 Chains all stages; turns failures into status="error"
│   ├── retrieval/
│   │   ├── config.py               EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
│   │   ├── embedding/query_embedder.py   BGE-M3 dense query vector (1024-d, CPU, cached)
│   │   ├── database/vector_store.py      Opens ChromaDB "medical_documents"; verify_collection()
│   │   ├── retrieval.py            Top-k query with input and response validation
│   │   └── errors.py               Typed retrieval errors (system failure, not "no evidence")
│   ├── validation/
│   │   ├── config.py               Distance 0.6, MedCPT model and threshold 2.0
│   │   ├── validator.py            Stages A (distance), B (MedCPT), C/D (aspects) -> status
│   │   └── aspects.py              Rule-based aspect detection (symptoms, treatment, ...)
│   └── generation/
│       ├── config.py               llama3.1:8b, temperature 0.1, 400-token cap, keep-alive 30m
│       ├── prompt.py               Evidence-only system prompt with [S#] citation rules
│       └── generator.py            Ollama call, streaming, citation checks, sources list
├── eval/
│   ├── question_set.py             Loads the team's 30 questions and maps disease names
│   ├── calibrate_threshold.py      MedCPT threshold sweep -> results/calibration.json
│   ├── run_evaluation.py           Pipeline metrics on the 30 questions (resumable)
│   ├── ragas_evaluation.py         RAGAS faithfulness and context precision (resumable)
│   └── results/                    Outputs (some stale, see section 4)
├── tests/                          6 modules, 109 tests
├── scripts/inspect_retrieval.py    Manual retrieval inspection
├── notebooks/01-04                 Offline pipeline (extraction, chunking, embeddings, ChromaDB)
├── data/
│   ├── processed/                  Chunks, embeddings, cleaned pages, 30_questions.json
│   └── chroma_db/                  The vector database (tracked in git, see risk R3)
├── docs/                           Empty before this audit
├── README.md                       Main documentation (has 2 result placeholders)
├── WORK_SUMMARY.md                 Chronological explanation of the work so far
├── requirements.txt                Pinned versions
└── environment.yml                 Empty file (0 bytes)
```

**Each module has one clear job.** Retrieval, validation, generation and
orchestration are separate, and each stage can be replaced by a test stub.
No duplicated pipeline logic was found.

---

## 2. Verified facts

| Item | Result | How it was checked |
|---|---|---|
| ChromaDB collection | ✅ `medical_documents`, **1,424 records, 1,024 dimensions, cosine** | `verify_collection()` and the collection metadata |
| Embedding model | ✅ `BAAI/bge-m3` is in the Hugging Face cache | Cache folder listing |
| Relevance model | ✅ `ncbi/MedCPT-Cross-Encoder` is in the cache | Cache folder listing |
| Generation models | ✅ `llama3.1:8b` (4.9 GB) and `llama3.2:3b` (2.0 GB) are installed in Ollama | `ollama list` |
| Dependencies | ✅ No broken requirements; every third-party import is listed in `requirements.txt` | `pip check`, import scan |
| Test suite | ✅ **109 tests, all pass** (5.9 s) | Command in section 6 |
| Configuration values | ✅ Distance 0.6, MedCPT 2.0, top-5, `llama3.1:8b`, temperature 0.1 | Read from the `config.py` files |
| Refusal without LLM | ✅ INSUFFICIENT evidence returns a canned message and Ollama is not called | Test `test_insufficient_evidence_refuses_without_calling_ollama` |
| Failure vs refusal | ✅ Every stage failure gives `status="error"` with the stage name | `tests/test_pipeline.py` (embedding, retrieval, validation and generation failures) |

---

## 3. Checklist against the course requirements

### Required ("Good" level)

| Requirement | Status | Notes |
|---|---|---|
| Complete RAG pipeline | ✅ Done | `src/pipeline.py` |
| Gradio application | ✅ Done ❔ | Worked earlier today. Not restarted since the last code changes, because the evaluation is using the RAM |
| 30-question evaluation | 🟡 In progress | Running now: 19 of 30 questions done |
| RAGAS faithfulness | 🟡 Script ready, no results | Smoke test passed (2 answers). Full run waits for the pipeline evaluation |
| RAGAS context precision | 🟡 Script ready, no results | Same as above |
| Safety threshold | ✅ / 🔴 | MedCPT 2.0 exists, but causes false refusals on the team's questions (bug B1) |
| Llama 3 vs GPT-4o-mini | 🔴 Blocked | No `OPENAI_API_KEY` on this machine |
| Error analysis | 🟡 Incomplete | Earlier analysis used the old question set; needs redoing |
| Comparison table (Faithfulness / Context precision / Refusal rate / Human 1-5) | 🟡 Incomplete | No faithfulness yet; human scores not filled; refusal of out-of-scope questions cannot be measured with this set (risk R5) |
| Medical disclaimer | ✅ Done | App (top and bottom) and README |
| README and requirements | 🟡 Mostly done | README has 2 result placeholders; `environment.yml` is empty |
| Clean code, docstrings, tests | ✅ Mostly done | 109 tests; most public functions have docstrings |

### Optional ("Excellent" level)

| Item | Status | Notes |
|---|---|---|
| Cross-encoder reranking | ✅ Partly covered | MedCPT already scores every passage. It filters passages but does not reorder them |
| BM25 hybrid search | ❌ Not started | `rank-bm25` is in requirements but unused |
| Multi-query retrieval | ❌ Not started locally | GitHub's `main` has `tests/test_multiple_queries.py` (team work, not yet merged) |
| HF Spaces deployment | ❌ Not started | Needs a hosted LLM: Ollama on CPU is not practical on Spaces |

### Documentation requested in the master prompt

| File | Status |
|---|---|
| `docs/PROJECT_AUDIT.md` | ✅ This file |
| `docs/SAFETY_AND_THRESHOLD_ANALYSIS.md`, `RAGAS_EVALUATION.md`, `MODEL_COMPARISON.md`, `ARCHITECTURE.md`, `DEVELOPMENT_LOG.md`, `PROJECT_STATUS.md`, `DECISIONS.md` | ❌ Not created yet |

---

## 4. Bugs and risks

Ordered by priority.

### Bugs

**B1 - False refusals on answerable questions (high).**
- In the running evaluation, **4 of the first 19 questions were refused**:
  Q04 (HbA1c, type 1 diabetes), Q09 (COPD), Q13 (hepatitis C) and Q15
  (epilepsy).
- For all four, the right disease *was* in the top 5 (hit@5 = true) and
  the closest passage was well within the distance limit (0.30-0.34, limit
  0.6).
- So the rejection happened at the **MedCPT stage (B)** or the **aspect
  coverage stage (C/D)**, not at retrieval. The evaluation output does not
  record which stage, which is the next point.

**B2 - The evaluation doesn't record why a question was refused
(medium).** `run_evaluation.py` saves the evidence status but not the
validation outcome (for example `no_relevant_passage` vs
`no_requested_aspect_supported`) or the MedCPT scores. This makes B1
harder to analyse. The information exists in `ValidationResult` but is not
saved.

### Risks

**R1 - Local and GitHub `main` have diverged (high, must be handled before
pushing).**
- Local has 5 commits that aren't on GitHub (retrieval errors, validation,
  pipeline, app, evaluation).
- GitHub has 3 commits that aren't local (the team's 30-question set,
  notebook 05, the move of the extraction report to `csv/`, and two retrieval
  test files).
- A trial merge (`git merge-tree`) found **no conflicts**.
- One practical issue: `data/processed/30_questions.json` was copied into
  the working folder without being committed, and a real merge will refuse
  to overwrite it. Delete it just before merging (the content is
  identical).

**R2 - Uncommitted work (high).** About 17 modified and 13 new files,
including the RAGAS script, the question loader, the speed improvements
and the README. None of it is backed up in git yet.

**R3 - The ChromaDB database is tracked in git although `.gitignore`
excludes it (medium).**
- `data/chroma_db/chroma.sqlite3` shows as modified just because the
  database was opened, even though no data changed.
- Committing it by accident would add a large binary diff.
- Decision needed: keep it tracked (so teammates don't have to rebuild it)
  but never commit changes made by opening it, or remove it from tracking.

**R4 - Old results are overwritten (medium).**
- `run_evaluation.py` and `calibrate_threshold.py` overwrite their output
  files. `eval_llama3.1_8b.*` and `calibration.json` from the old question
  set are still in git (commit `48b8b28`), but the files will be replaced.
- The master prompt asks to keep earlier experiments. This needs a
  run-naming scheme (for example a dated folder per run).

**R5 - The question set cannot test refusals (medium).** All 30 team
questions are answerable. Without out-of-scope questions, we cannot measure
correct refusals or false positives of the safety threshold, which is one
of the four columns of the required table. Decision needed: add a small,
clearly labelled out-of-scope set (team approval required, since you asked
to use only the team's questions).

**R6 - Stale results and documents (low).**
- `eval/results/*llama3.2_3b*` come from the deleted question set.
- README result sections are placeholders.
- The model comparison must be re-run on the 30 questions.

**R7 - Environment clutter (low).**
- Two virtual environments, `venv/` (used) and `.venv/`.
- An empty `environment.yml`.
- A root `__pycache__/`.
- `.vscode/` is untracked.
- A leftover git worktree from another tool:
  `.claude/worktrees/stethoscope-review-99d812`, on branch
  `claude/stethoscope-review-99d812`.
- None of this is harmful, but it is confusing for a new developer.

**R8 - Limited hardware (constraint).**
- CPU only, 15.7 GB of RAM.
- llama3.1:8b takes about 150-550 s per answer.
- The app, the evaluation and RAGAS cannot run at the same time without
  swapping or crashing.
- A local RAGAS judge takes hours (llama3.2:3b: about 8 minutes per
  answer).

**R9 - Small code issues (low).**
- The value `1024` is hard-coded in two places
  (`query_embedder.py`, `retrieval.py`).
- `rank-bm25` is listed but unused.
- Not harmful, but these are undocumented magic numbers and
  dependencies.

---

## 5. Prioritised plan

| # | Task | Why this order | Depends on |
|---|---|---|---|
| 1 | **Back up the current work**: commit the uncommitted changes locally (no push, no merge) | R2: protects hours of work before anything else changes | Your approval |
| 2 | Let the 30-question evaluation finish (about 30 minutes left) and keep its outputs | Needed for every later analysis | - |
| 3 | **Task 2.1/2.2: safety and threshold analysis**: record the validation outcome and MedCPT scores per question (fixes B2), then analyse Q04/Q09/Q13/Q15 | B1 is the biggest quality problem, and RAGAS should run on the final pipeline settings | 2 |
| 4 | Decide on out-of-scope questions for safety testing (R5) | Needed to justify any threshold change | Team decision |
| 5 | Re-tune the threshold only if the analysis justifies it, then re-run the evaluation | Avoid re-running RAGAS twice | 3, 4 |
| 6 | RAGAS run (judge: GPT-4o-mini if a key is provided, otherwise local llama3.2:3b overnight) | Gives the faithfulness and context precision columns | 5 |
| 7 | Model comparison on the same 30 questions (8b, 3b, GPT-4o-mini if a key is available) | Required "Good" item | 5, 6 |
| 8 | Merge GitHub `main` into local `main` (no conflicts expected), then push | R1; best done once results are stable | 1 |
| 9 | Documentation set (ARCHITECTURE, DECISIONS, DEVELOPMENT_LOG, PROJECT_STATUS, ...) and cleanup (R6, R7, R9) | Final polish | All above |
| 10 | Optional "Excellent" items (BM25 hybrid, multi-query) with baseline comparison | Only after the "Good" level is stable | 9 |

---

## 6. How to reproduce the checks in this audit

```powershell
venv\Scripts\python.exe -m unittest tests.test_pipeline tests.test_validation tests.test_generation tests.test_retrieval_errors tests.test_retrieval_chroma_integration tests.test_ragas_evaluation
```

```powershell
venv\Scripts\python.exe -c "from src.retrieval.database.vector_store import verify_collection; print(verify_collection())"
```

```powershell
git log --oneline origin/main..main; git log --oneline main..origin/main
```

```powershell
venv\Scripts\python.exe -m pip check
```

Results when this audit was run:
- 109 tests passed.
- `{'collection_name': 'medical_documents', 'record_count': 1424, 'embedding_dimension': 1024}`
- 5 local-only commits and 3 remote-only commits, no merge conflicts.
- No broken requirements.
