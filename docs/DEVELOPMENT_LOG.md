# STETHOSCOPE: Development log

One entry per completed task, newest last. The full history before Task 0
is summarised in `WORK_SUMMARY.md`.

---

## Task 0: Repository audit

- **Date:** 2026-12-05
- **Objective:** check the real state of the repository before changing
  anything.
- **Files changed:** `docs/PROJECT_AUDIT.md` (new). No code was changed.

**Checks run:**
- the test suite (109 tests);
- `verify_collection()`, a read-only check of the ChromaDB collection;
- `pip check`;
- a comparison of local and GitHub branches, with a trial merge using
  `git merge-tree`.

**Results:**
- All 109 tests pass.
- Collection `medical_documents`: 1,424 records, 1,024 dimensions, cosine
  distance.
- No dependency problems.
- 5 local-only commits and 3 GitHub-only commits; the trial merge found no
  conflicts.

**Remaining issues:** see `docs/PROJECT_AUDIT.md`, section 4. The main
ones are B1 (false refusals) and R1 (the branches have diverged).

---

## Task 1: Back up the current work (local commit)

- **Date:** 2026-12-05
- **Objective:** commit the uncommitted work locally, without pushing or
  merging, so nothing can be lost.
- **Restriction applied:** `data/chroma_db/` is read-only. No database file
  is staged or committed, and nothing that writes to the database was run.
- **Commit:** `d93d408`, "Add RAGAS evaluation, switch evaluation to team
  question set, speed up generation" (19 files).

**What was included:**
- generation speed-ups and streaming;
- the grouped-citation fix;
- the team question loader (`eval/question_set.py`) and the team's
  `data/processed/30_questions.json` (byte-for-byte identical to GitHub's
  copy, so the later merge stays clean);
- the resumable `run_evaluation.py`;
- `eval/ragas_evaluation.py` and its tests;
- the calibration result on the 30 questions;
- the README, the audit and `WORK_SUMMARY.md`;
- the removal of the self-written `eval/questions.jsonl`.

**Intentionally not included:**
- `data/chroma_db/chroma.sqlite3`;
- `eval/results/eval_llama3.1_8b.*`, which are currently overwritten by a
  1-question check run (the final 30-question results will replace them);
- the partial evaluation file;
- the stale `*llama3.2_3b*` results from the deleted question set;
- the run logs and `.vscode/`.

**Tests run:** `tests.test_pipeline`, `tests.test_validation`,
`tests.test_generation`, `tests.test_retrieval_errors` and
`tests.test_ragas_evaluation`. Result: 100 tests, all pass.
`tests.test_retrieval_chroma_integration` (9 tests) was not run, out of
caution. *Correction (Task 1b):* these tests build their own temporary
database and never open `data/chroma_db/`, so they are safe to run.

**Finding:**
- Opening the database with `chromadb.PersistentClient` writes to
  `chroma.sqlite3`. This happens even when only reading: the file shows as
  modified in git although no data was changed.
- The app and the evaluation scripts open it this way.
- The running 30-question evaluation was therefore **paused** at 21/30
  questions. Its results are saved and it resumes from there.

**Remaining issue:** decide how to run the pipeline without writing to
`data/chroma_db/`. Proposed: a configurable database path pointing to a
working copy. Waiting for approval.

---

## Task 1b: Run the pipeline against a copy of the database

- **Date:** 2026-12-05
- **Objective:** be able to run the app and the evaluations without ever
  writing to the original `data/chroma_db/`.
- **Approved by:** the user ("Yes, use a copy").

**Files changed:**
- `src/retrieval/database/vector_store.py`
- `.gitignore`
- `README.md`
- `app.py` (docstring only)
- `tests/test_database_path.py` (new)

**Changes:**
- New environment variable `STETHOSCOPE_CHROMA_PATH` selects the database
  folder. The default is still `data/chroma_db/` (the constant
  `ORIGINAL_DATABASE_PATH`).
- Opening the original logs a warning that explains how to use a working
  copy.
- The working copy lives in `data/chroma_db_work/`, which is ignored by
  git. It was made with a plain file copy, which only reads the original.
- The README "Setup" section explains how to create and use the copy.

**Safety checks:**
- SHA-256 checksums of all 6 original database files were recorded before
  the copy. The copy's checksums are identical to them.
- After the tests and a real query against the copy, the original files
  still match their checksums.
- No database file was staged.

**Tests run:** all 7 test modules (`test_database_path`, `test_pipeline`,
`test_validation`, `test_generation`, `test_retrieval_errors`,
`test_retrieval_chroma_integration`, `test_ragas_evaluation`).
Result: 112 tests, all pass. `verify_collection()` on the copy returned
1,424 records with 1,024 dimensions.

**Follow-up:** the 30-question evaluation was resumed at question 22 with
`STETHOSCOPE_CHROMA_PATH=data/chroma_db_work`.
