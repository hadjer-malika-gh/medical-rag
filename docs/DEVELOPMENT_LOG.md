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

---

## Task 3.2: 30-question pipeline evaluation (llama3.1:8b)

- **Date:** 2026-12-05
- **Outputs:**
  - `eval/results/eval_llama3.1_8b.jsonl` and `.csv`: 30 rows, IDs
    Q01-Q30, no duplicates.
  - `eval/results/summary_llama3.1_8b.md`.
  - The partial file was removed automatically when the run completed.

**Database used:**
- Q22-Q30 ran with `STETHOSCOPE_CHROMA_PATH=data/chroma_db_work`. The log
  contains no "Opening the original ChromaDB" warning.
- **Q01-Q21 ran earlier, before the working copy existed, against the
  original `data/chroma_db/`.**
- The copy is byte-identical to the original, so retrieval results are
  the same.
- The original's checksums, recorded after those runs, still match.

**Results:**

| Metric | Value |
|---|---|
| hit@5 | 1.00 |
| Context precision (metadata) | 1.00 |
| Answer rate | 0.73 (22/30) |
| False refusal rate | 0.20 (6/30: Q04, Q09, Q13, Q15, Q26, Q29) |
| Error rate | 0.07 (2/30: Q20 and Q28, answer had no inline citation) |
| Cited sources per answer | 2.86 |
| Mean time per question | 230 s |

**Next:** Phase 2 investigation of the refusals; waiting for approval.

---

## Task 2.1/2.2: Phase 2 investigation of false refusals and citation errors

- **Date:** 2026-12-05
- **Objective:** find out exactly why Q04, Q09, Q13, Q15, Q26 and Q29 were
  refused and why Q20 and Q28 failed the citation check. Investigation
  only, no fixes.

**Files:**
- `eval/investigate_refusals.py` (new, read-only diagnostic)
- `eval/results/refusal_investigation.json` (new)
- `docs/SAFETY_AND_THRESHOLD_ANALYSIS.md` (new)

**Safety measures:**
- The script stops unless `STETHOSCOPE_CHROMA_PATH` resolves to
  `data/chroma_db_work`. Tested: it stops when the variable is missing or
  points to `data/chroma_db`.
- The original database checksums still match afterwards.
- No threshold, validation logic or generation logic was changed.
- Nothing was committed.

**Runs:**
- Validation diagnosis for 11 questions: the 6 refusals, 3 controls
  (Q03, Q08, Q14) and the 2 citation errors. No LLM calls.
- Generation reproduction for Q20 and Q28: 2 runs each, 4 LLM calls in
  total.

**Results:**
- The diagnosis reproduced the evaluation exactly.
- Two separate failure modes for the refusals:
  - full-question MedCPT score below 2.0 with no aspect detected (Q04,
    Q15, Q29);
  - malformed aspect queries that discard relevant passages at Stage D
    (Q09, Q13, Q26).
- Citation errors: the model wrote no citation in any form in 4 out of 4
  runs, despite sufficient evidence. The validator is not at fault. One
  answer contained a claim that is not in the evidence.

**Tests:** all 7 test modules, 112 tests, all pass.

**Next:** waiting for approval of the recommended next task (Stage D
aspect-coverage fix plus evaluation logging).

---

## Task 2.3: Aspect-coverage fix and evaluation logging

- **Date:** 2026-12-06
- **Objective:** stop the false refusals caused by aspect handling (Phase 2
  modes 1 and 2) without changing thresholds, and make every evaluation
  record explain its decision.

**Files:**
- `src/validation/topics.py` (new): a disease lexicon. Aspect queries take
  the disease name from the question.
- `src/validation/aspects.py`:
  - template aspect queries (no more word deletion);
  - new aspects: rehabilitation, monitoring, classification, daily life,
    lifestyle;
  - a phrase rule ("improve symptoms and quality of life" counts as
    treatment);
  - aspects reported in question order.
- `eval/db_guard.py` (new): a shared working-copy guard, also used by
  `investigate_refusals.py` (which gains `--output`).
- `eval/run_evaluation.py`:
  - per-run folders under `eval/results/runs/`;
  - `--ids` and `--run-name`, plus `run_config.json`;
  - per-passage scores and rejection reasons;
  - aspects and aspect queries;
  - citation-check outcome and error details;
  - citations counted in the answer text only.
- Tests: `tests/test_topics.py` (new), `tests/test_evaluation_logging.py`
  (new), `tests/test_validation.py` (updated).
- Docs: `docs/SAFETY_AND_THRESHOLD_ANALYSIS.md` (Task 2.3 results) and the
  README.

**Not changed:** `validator.py`, the generation code, the prompt, the
citation validator, both thresholds, and the database. Nothing was
committed.

**Safety:**
- All runs used `data/chroma_db_work`.
- The original database checksums match before and after.
- The existing baseline files in `eval/results/` were not overwritten.

**Results (9 questions, llama3.1:8b):**
- 5 of the 6 former false refusals are now answered: Q09, Q13 and Q26 as
  SUFFICIENT; Q15 and Q29 as PARTIAL.
- Q04 stays INSUFFICIENT, which is correct for this evidence: the passages
  do not explain HbA1c.
- The controls are unchanged in outcome and keep more passages.
- 0 citation failures and 0 errors.

**Found:**
- A reference-list chunk is accepted for Q26 (and for Q28 in the
  validation-only check). A decision on a bibliography filter is pending.
- The cited-sources metric counted the appended Sources list. The real
  baseline value is 2.23, not 2.86; fixed in the script.
- PARTIAL answers do not name their missing aspect.

**Tests:** 9 test modules, 125 tests, all pass.

**Next:** waiting for approval. Options: citation and PARTIAL-wording
improvements, the bibliography filter decision, or the full 30-question
re-evaluation.

---

## Task 2.4: Citation and PARTIAL wording

- **Date:** 2026-12-06
- **Objective:**
  - make the model cite every medical claim, and avoid citation-check
    failures without loosening the validator;
  - make PARTIAL answers answer only the supported aspects and state the
    missing ones.

**Files:**
- `src/generation/prompt.py`:
  - numbered citation rules (a citation after every factual sentence or
    bullet, leave out uncited claims, exact `[S#]` form) and a placeholder
    format example;
  - a PARTIAL section listing supported and unsupported aspects;
  - `RETRY_INSTRUCTION`.
- `src/generation/generator.py`:
  - one controlled retry when the citation check fails, with the rejected
    answer and the reason;
  - the same `_citation_error` check for both attempts;
  - a fixed "Not answered from the available documents: …" line for
    PARTIAL answers;
  - new `attempts`, `first_attempt_error` and `first_attempt_output`
    fields.
- `src/pipeline.py`: passes the covered and missing aspect labels to the
  generator when aspects are missing, and keeps the `GenerationResult`.
- `app.py`: the sources table lists only IDs cited in the answer text
  (previously every passage, because of the appended Sources list).
- `eval/run_evaluation.py`: records attempts, the first-attempt error and
  output, whether the missing-aspect line is present, and a
  measurement-only list of uncited statements.
- Tests: `tests/test_generation.py` (retry and PARTIAL tests),
  `tests/test_pipeline.py` and `tests/test_evaluation_logging.py`.
- Docs: `docs/SAFETY_AND_THRESHOLD_ANALYSIS.md` (Task 2.4 design and
  results) and the README.

**Not changed:**
- the citation validator rules;
- INSUFFICIENT handling (fixed refusal, no model call);
- thresholds, retrieval, validation and the database;
- no bibliography filter.

Nothing was committed.

**Results (11 questions):**
- Q20 and Q28 now pass the citation check on the first attempt; they
  failed all 5 earlier attempts.
- 10 of 11 answered, with 0 errors, 0 retries and 0 uncited statements.
- Q15 no longer answers the unsupported classification part.
- Both PARTIAL answers end with the fixed missing-aspect line.
- Q04 is still correctly refused.
- Spot-checked claims in Q20, Q28 and Q29 all appear in their cited
  passages.

**Remaining issues:** Q29 and Q20 are supported but only partly on-topic.
The retry path is tested only with mocks.

**Tests:** 9 modules, 137 tests, all pass. The original database
checksums match.

**Next:** waiting for approval. Options: the bibliography filter decision,
the full 30-question re-evaluation, then RAGAS scoring.

## Task 2.5: Full 30-question evaluation

**Goal:** Re-run all 30 team questions with the Task 2.3 and Task 2.4
changes. Compare the results with the original baseline and review answer
quality, not only answer rate.

**Pre-checks:**
- 30 questions, 30 unique IDs and texts. `eval/question_set.py` and
  `data/processed/` are unchanged.
- Thresholds 0.6 / 2.0, llama3.1:8b, temperature 0.1, 400 tokens.
- The generator has the retry and the missing-aspect notice, and the
  pipeline passes aspect labels.
- `STETHOSCOPE_CHROMA_PATH=data/chroma_db_work`, verified by
  `eval/db_guard.py` and recorded in `run_config.json`.
- Original database checksums 6/6 OK.

**Run:**
```
STETHOSCOPE_CHROMA_PATH=data/chroma_db_work venv/Scripts/python.exe eval/run_evaluation.py --model llama3.1:8b --run-name task2.5_full30_20261206
```
Output in `eval/results/runs/task2.5_full30_20261206/` (new folder;
baseline files untouched). Exit 0, 2.13 h.

**Results (baseline -> now):**
- answered 22 -> 28 (2 PARTIAL);
- false refusals 6 -> 2 (Q04 correct refusal, Q16 new);
- system errors 2 -> 0;
- citation failures 2 -> 0; retries 0;
- answers with an uncited sentence: 4;
- hit@5 1.00 -> 1.00; context precision 1.00 -> 0.975 (Q21, Q30);
- body citations 2.23 -> 2.39; mean time 230 s -> 255 s.

**Regressions and quality failures found:**
- Q16 is a new false refusal, caused by the classification aspect query.
- Q05 gives prediabetes ranges as diagnostic thresholds. The baseline had
  the same FPG error, and the HbA1c threshold is now wrong too.
- Q21 is half about bipolar depression.
- Q22 lost "social support reduces risk".
- Q27 overstates glucosamine.
- Q20 and Q29 are supported but answer only part of the question.

Details are in `docs/SAFETY_AND_THRESHOLD_ANALYSIS.md`, "Task 2.5
results".

**Tests:** 9 modules, 137 tests, all pass. The original database
checksums match after the run and after the analysis.

**Not changed:** code, thresholds, pipeline logic, database, questions.
No bibliography filter. Nothing committed.

**Next:** waiting for approval. Recommended next step: an answer-quality
task.
- Fix the Q16 classification aspect query (accept "forms"/"types"
  phrasing).
- Measure faithfulness with RAGAS on this run so the problems found here
  are measured, not only spotted by hand.

## Task 2.6: Medical answer quality and evidence interpretation

**Goal:** fix the incorrect, incomplete and off-topic answers from Task 2.5
(Q05, Q16, Q20, Q21, Q22, Q27), with correctness before answer rate.

**Root causes (details in `docs/SAFETY_AND_THRESHOLD_ANALYSIS.md`, Task 2.6):**
- Q05: flattened PDF tables plus a chunk boundary put increased-risk
  values next to the diagnosis-table caption. The chunks that state the
  diagnostic thresholds rank 9th and below 10th in retrieval.
- Q16: the classification query wording scored -7.06 against the WHO
  passage listing the MS forms.
- Q20: the passage that describes depressive episodes scores below 2.0 for
  every query wording tried.
- Q21: a bipolar-depression passage passes both checks.
- Q22, Q27: the model dropped the direction and the uncertainty that the
  passages state.

**Changes:**
- `src/generation/prompt.py`: interpretation rules 6-10 (direction,
  uncertainty, numbers with their category, condition match, every part of
  the question); `build_user_prompt(..., document_labels=...)`.
- `src/generation/generator.py`: `_document_labels()` passes
  "<disease> (<source type>)" for each passage.
- `src/validation/aspects.py`: `_PHRASED_TEMPLATES`. Classification
  questions phrased with forms or types use "Clinical forms and types of
  {topic}"; this affects only Q16.
- `eval/answer_checks.py` (new): six regression checks and
  `ungrounded_numbers()`.
- `eval/run_evaluation.py`: `gap_statements` field; gap sentences are not
  counted as uncited.
- `tests/test_answer_quality.py` (new, 24 tests).

**Focused run:** `eval/results/runs/task2.6_quality_12q/` (6 targets and 6
controls, 1.14 h, exit 0).
- Q16 fixed.
- Q05: the medical error is removed, but the diabetes thresholds are now
  not in the cited passages (taken from model knowledge).
- Q22 partly fixed.
- Q20, Q21 and Q27 not fixed.
- Controls: no regression; Q18 more complete.
- Generation 48 % slower and answers 35 % longer.

**Tests:** 10 modules, 161 tests, all pass. Original database checksums
match before and after.

**Not changed:** thresholds, retrieval, database, questions; no
bibliography filter; nothing committed.

**Next (needs approval):** deterministic measures, because prompting alone
is insufficient with llama3.1:8b:
- reject or retry answers with ungrounded numbers;
- filter passages whose document disease differs from the disease named in
  the question;
- fix table extraction and chunking for Q05 in the offline pipeline, which
  needs the team;
- RAGAS faithfulness scoring.

## Task 3: Next.js interface connected through FastAPI

**Goal:** replace the mock data in the Next.js chat interface (v0 export,
`project.zip`) with real answers from `answer_question()`, without changing
the pipeline.

**Backend (`api/`):**
- `POST /api/chat` returns the answer without the plain-text Sources block,
  the status, evidence status, refusal reason, cited IDs, only the cited
  sources with their real metadata and passage text, aspects and timings.
- `GET /api/health` checks the database path and Ollama `/api/tags`; it
  loads no model.
- Startup guard (`api/safety.py`): the server stops unless
  `STETHOSCOPE_CHROMA_PATH` resolves to `data/chroma_db_work`. It does not
  fall back to `data/chroma_db/` and compares paths only.
- Other behaviour:
  - one question at a time (HTTP 429 when busy);
  - pipeline errors return HTTP 503 with no technical detail;
  - unexpected exceptions return a generic HTTP 500;
  - CORS is limited to `STETHOSCOPE_FRONTEND_ORIGIN`.

**Frontend (`frontend/`):** the archive is committed unchanged first, then
adapted:
- **Removed:** mock answers, the 1.2 s fake delay, sample conversations,
  invented reference metadata (authors, years, match %, sections,
  highlights), demo badges and Vercel Analytics.
- **Citations:** `[S#]` and grouped `[S1, S3]` citations open the cited
  passage.
- **States shown:** PARTIAL (with the missing aspects), insufficient
  evidence, safety refusal, system error, request error, and an unreachable
  or not-ready backend.
- **Loading:** an elapsed timer with a long-answer notice.
- **Input:** duplicate submissions are blocked.
- **Language:** the selector is disabled and labelled "English only".
- **Build:** `ignoreBuildErrors` is removed, so type errors now fail the
  build.
- **Suggested questions:** taken from the 30-question set.

**Verification:**
- **Tests:** 221 tests pass (199 existing + 22 in `tests/test_api.py`); all
  are stubbed.
- **Frontend:** `tsc --noEmit` passes and `next build` passes.
- **UI check:** the UI was checked in the browser against the real API with
  a stub pipeline, covering success, PARTIAL, safety refusal, insufficient
  evidence, system error, the long-running indicator, backend unreachable,
  and light and dark mode.
- **Database:** the checksums of `data/chroma_db/` match before and after.

**Not done:** no real question was answered through the new interface,
because models are not run on this laptop. This end-to-end check is still
needed on a machine that can run the models.
