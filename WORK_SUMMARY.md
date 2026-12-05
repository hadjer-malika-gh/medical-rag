# STETHOSCOPE: what we built, step by step

This document explains the work on the **online part** of Project 2,
"RAG on Medical Documents", from the start until 5 December 2026. It covers
what was built, why each choice was made, the problems we hit and where
things stand.

> Educational project. The system is not medical advice.

---

## 1. Starting point

**What the course asks for (Project 2 brief):**

- A question goes through BGE-M3 embedding, then ChromaDB top-5 retrieval,
  then an LLM that answers **only from the retrieved context**, cites its
  sources (document, page, section) and **refuses** when the information
  is missing.
- A Gradio app.
- For the "Good" level: 30 test questions, the RAGAS metrics *faithfulness*
  and *context precision*, a safety threshold, a Llama 3 vs GPT-4o-mini
  comparison, error analysis, and a comparison table (Faithfulness /
  Context precision / Refusal rate / Human score 1-5).
- For the "Excellent" level: BM25 hybrid search, cross-encoder reranking,
  multi-query, and deployment on HF Spaces.
- Always: a "not medical advice" disclaimer, README, requirements.txt,
  docstrings, and only .py / .ipynb files.
- Dates: checkpoint 4 Dec, delivery 12 Dec, defense 13 Dec.

**What already existed (the offline part, done by the team in the GitHub
repo):**

| Notebook | Step |
|---|---|
| `01_pdf_text_extraction.ipynb` | Extract text from the WHO and PubMed PDFs |
| `02_document_chunking.ipynb` | Split the text into chunks of up to 512 tokens |
| `03_embeddings_and_vector_database.ipynb` | Compute BGE-M3 embeddings (1024 dimensions) |
| `04_create_chromadb.ipynb` | Store everything in the ChromaDB collection `medical_documents` |

The index covers **33 diseases and 1,424 chunks**. Each chunk keeps
metadata: `source`, `source_type` (WHO/PubMed), `page`, `category` and
`disease`.

A first retrieval module (`src/retrieval/`) and a generation module
(`src/generation/`) were also already in the repo.

---

## 2. Making retrieval safe

Commits `5ae05a9`, `4bbb087` and `32ad5c9`.

- Added FlagEmbedding (for BGE-M3) and its dependencies to `requirements.txt`.
- **Typed errors instead of empty results.** Originally, if the database
  was missing or broken, retrieval silently returned an empty list. The
  rest of the system would then think "there is no evidence" and refuse,
  which is misleading. Now retrieval raises clear errors
  (`src/retrieval/errors.py`, for example `VectorStoreUnavailableError`).
- **Key design rule:** *"the system broke"* and *"the documents don't
  contain the answer"* are two different outcomes and must never be
  confused.
- Added integration tests against the real ChromaDB, plus a manual
  inspection script, `scripts/inspect_retrieval.py`.

---

## 3. Evidence validation: deciding whether we can answer

Commit `7ebbc1e`, in `src/validation/`.

The 5 retrieved passages are always the *closest* ones, but closest does
not mean *relevant*. A question about malaria, which is not in the corpus,
still gets 5 passages back. So before calling the LLM, every passage goes
through a series of checks:

| Stage | Check | Why |
|---|---|---|
| A | ChromaDB cosine distance ≤ 0.6 | Drop passages that are clearly far away |
| B | **MedCPT cross-encoder** relevance score ≥ 2.0 | A medical model reads the question and passage *together* and scores relevance much more precisely than embeddings |
| C/D | Detect which **aspects** the question asks about (symptoms, treatment, causes, prevention...) and check that the kept passages cover them | Decide whether we can give a full answer, a partial one, or none |

The result is one of three evidence statuses:

- **SUFFICIENT**: all requested aspects are covered, so we answer.
- **PARTIAL**: only some aspects are covered, so we answer that part and
  say clearly what is missing.
- **INSUFFICIENT**: nothing relevant was found, so we **refuse without
  calling the LLM** (no risk of invented content).

### Calibrating the safety threshold

`eval/calibrate_threshold.py` scores many (question, passage) pairs with
MedCPT. It labels each pair relevant if the passage's disease matches the
question's disease, then tries every threshold and computes recall,
false-positive rate, precision and Youden's J.

- The threshold with the best statistical balance (Youden's J) was around
  -3.1, but at that level an out-of-scope **drug dosage** question scored
  1.4 against a pneumonia passage and would have been answered.
- We chose **2.0**: it rejected every out-of-scope pair. We favoured
  safety, because only one passage per question needs to pass, so losing
  some recall costs few answers.

---

## 4. The online pipeline

Commit `48b8b28`, file `src/pipeline.py`.

`answer_question(question)` chains everything:

```
question
  -> 1. BGE-M3 embedding
  -> 2. ChromaDB top-5
  -> 3. evidence validation (A, B, C/D)
  -> 4. generation with Ollama llama3.1:8b (temperature 0.1)
         or a fixed refusal message if the evidence is INSUFFICIENT
  -> PipelineResult: answer, status, sources, passages, timings
```

- Each stage has its own error handling. A failure gives
  `status="error"` with the name of the stage that failed, never a fake
  refusal.
- Every stage can be swapped for a stub, so the tests run without the
  real models.

### Generation and citations (`src/generation/`)

- The prompt gives the LLM only the passage **texts**, labelled
  `[S1]`...`[S5]`. Metadata (file names, pages) is not sent, so the model
  cannot invent sources.
- The model must put a citation such as `[S2]` right after every medical
  claim, and it must not use general knowledge.
- After generation, the code **checks the citations**:
  - an answer with no citation is rejected;
  - an answer citing an ID that doesn't exist (for example `[S9]`) is
    rejected.
- The "Sources" list (document, page, disease, category) is built **by the
  application** from the real metadata, not by the LLM.

---

## 5. The Gradio app (`app.py`)

- A disclaimer at the top and bottom: *"Educational use only - not medical
  advice."*
- A question box with clickable examples.
- The answer, then the status (answered / refused / system error), the
  covered and missing aspects, and the time taken.
- A **"Sources cited"** table showing only the passages the answer
  actually cites.
- A collapsible panel with the top-5 retrieved passages, whether each was
  kept or rejected, its distance and its MedCPT score. This is useful for
  the defense to show *why* the system answered or refused.
- The models are loaded once at startup, and the app handles one question
  at a time (this prevents memory crashes on the laptop).

---

## 6. Problems we hit and how we fixed them

| Problem | Cause | Fix |
|---|---|---|
| App crashed (segfault) while answering | Not enough RAM: app + Ollama + evaluation running together | Load models at startup, one request at a time, don't run the evaluation and the app together |
| Correct answers rejected (q16, q27) | The model wrote grouped citations like `[S1, S3]`, which the checker didn't recognise | New parser `extract_citation_ids` accepts groups and still rejects unknown IDs inside them |
| "Sources cited" listed passages that weren't cited | Table showed every validated passage | Filter to the cited IDs only |
| **Very slow answers (up to 310 s)** | On this laptop's CPU (no GPU), llama3.1:8b produces about 2.3 words per second, and memory pressure makes Windows swap to disk | Shorter answers (about 120 words), a 400-token cap, the model kept in memory for 30 minutes, and **streaming** so the text appears while it is written |

### Trying a smaller model (llama3.2:3b)

- It was **twice as fast** (about 117 s vs 236 s per answer).
- But it often **forgot to cite** its sources: 15 failed citation checks
  out of 32 answers, and it once invented the IDs `S15` and `S16`.
- **Decision:** keep llama3.1:8b as the default. You can switch with the
  `STETHOSCOPE_OLLAMA_MODEL` environment variable.

---

## 7. Evaluation

### Pipeline metrics (`eval/run_evaluation.py`)

For each question the script runs the full pipeline and records:

| Metric | Meaning |
|---|---|
| Hit@5 | At least one of the top-5 passages is from the right disease |
| Context precision (metadata) | Share of kept passages that are from the right disease |
| Answer rate | Share of answerable questions that got an answer |
| False refusal rate | Share of answerable questions that were wrongly refused |
| Error rate | Share of questions that ended in a system error |
| Citations per answer | Average number of distinct `[S#]` cited |
| Time | Seconds per question |

The output includes a CSV with an empty `human_score_1_5` column, to rate
each answer by hand (the "Human 1-5" column of the brief).

### RAGAS (`eval/ragas_evaluation.py`)

Added so that **faithfulness** is a real measurement:

- **Faithfulness:** a judge LLM splits each answer into simple statements
  and checks each one against the passages the model was given.
  Score = supported statements / all statements.
- **Context precision (RAGAS):** for each of the top-5 passages, in rank
  order, the judge decides whether it was useful. This gives a precision
  score that rewards useful passages being ranked first.
- Refusals and errors are skipped (there is no answer to judge).
- Scores are saved after each answer, so an interrupted run resumes.
- Problems found:
  - llama3.1:8b as a **local judge** took about 10 minutes per call, which
    would mean more than 30 hours for the full set. It would also be
    grading its own answers.
  - llama3.2:3b as a judge first returned the JSON format description
    instead of an answer. Fixed by asking Ollama to **force the output
    format** (JSON-schema mode).
- The judge can be GPT-4o-mini (recommended: minutes, a few cents, needs an
  `OPENAI_API_KEY`), Groq, or local Ollama.

### Switching to the team's question set

At first I evaluated on a 40-question set I had written myself. You asked
to use **the team's set from the GitHub repository** instead, so:

- Copied `data/processed/30_questions.json` from GitHub (added by
  chaima-dl with notebook 05). It has 30 questions, one per disease area,
  each with `expected_disease`, `category` and `expected_information`.
- Deleted my own question file and the results based on it.
- New `eval/question_set.py` loads the file. Seven disease names are
  written in short form, so the loader maps them to the index names (for
  example "COPD" -> "Chronic obstructive pulmonary disease (COPD)",
  "Depression" -> "Depressive disorder (depression)").
- Re-ran the threshold calibration on these questions. At 2.0: precision
  0.99, 54% of relevant passages kept. The set has almost no wrong-disease
  passages, so it is too small to justify moving the threshold.
- **Limitation:** all 30 questions are answerable, so this set cannot
  measure correct refusals of out-of-scope questions.

---

## 8. Where things stand (5 December, evening)

**Running now:** the pipeline evaluation on the 30 repository questions
(about 2 hours on CPU). After 15 questions:

- 11 answered (all SUFFICIENT evidence).
- **4 refused** (Q04 HbA1c in type 1 diabetes, Q09 COPD, Q13 hepatitis C,
  Q15 epilepsy).

These 4 are answerable questions, so they are **false refusals**. The
likely cause is the 2.0 MedCPT threshold, which was tuned for safety on my
earlier questions. Long, two-part questions like the team's score lower.
This needs error analysis once the run ends. Lowering the threshold
slightly might fix it, at some cost to safety.

**Next:**

1. Finish the pipeline evaluation, then run RAGAS on its answers.
2. Error analysis of the false refusals, and possibly re-tune the threshold.
3. Fill the results tables in the README.
4. Re-run the llama3.2:3b comparison on the 30 questions, and add
   GPT-4o-mini if an API key is available.
5. Human 1-5 ratings in the CSV (to be filled by the team).
6. Commit everything. The work is on local `main`, which has diverged
   from GitHub's `main` (each has commits the other doesn't), so a
   pull/merge is needed before pushing.
7. Optional, for "Excellent": BM25 hybrid search, multi-query, HF Spaces.
   MedCPT already plays the role of the cross-encoder reranker.

---

## 9. File map (online part)

```
app.py                         Gradio interface
src/pipeline.py                end-to-end orchestration
src/retrieval/                 BGE-M3 embedding, ChromaDB access, typed errors
src/validation/                distance filter, MedCPT relevance, aspect coverage
src/generation/                prompt, Ollama call, citation checks
eval/question_set.py           loads the team's 30 questions
eval/calibrate_threshold.py    picks the MedCPT safety threshold
eval/run_evaluation.py         pipeline metrics on the 30 questions
eval/ragas_evaluation.py       RAGAS faithfulness and context precision
eval/results/                  calibration, evaluation and RAGAS outputs
tests/                         unit and integration tests
```

**Tests:** about 110 automated tests, all passing. The models and the
database are replaced by stubs, except in the ChromaDB integration tests.
