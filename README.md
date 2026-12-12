# STETHOSCOPE - RAG on Medical Documents

Question answering over a fixed corpus of WHO fact sheets and PubMed articles
(33 diseases, 1,424 chunks). Every answer is grounded in retrieved passages
and cites them; when the documents do not contain the answer, the system
refuses instead of guessing.

> **Educational use only - not medical advice.** Always consult a qualified
> healthcare professional.

## Architecture

```
Offline (notebooks/)                       Online (src/, app.py)
PDFs -> text extraction (01)               question
     -> chunking, 512 tokens (02)            -> BGE-M3 embedding            src/retrieval/embedding
     -> BGE-M3 embeddings (03)               -> ChromaDB top-5 (cosine)     src/retrieval
     -> ChromaDB "medical_documents" (04)    -> evidence validation         src/validation
                                                 A. distance <= 0.4 (cosine similarity >= 0.6)
                                                 B. MedCPT cross-encoder relevance >= 3.826
                                                 C/D. requested aspects (symptoms, treatment...)
                                                      covered -> SUFFICIENT / PARTIAL / INSUFFICIENT
                                             -> Ollama llama3.1:8b, temp 0.1  src/generation
                                                 inline [S#] citations, checked against evidence
                                                 INSUFFICIENT -> canned refusal, no LLM call
                                             -> answer + sources table      app.py (Gradio)
                                                                            or api/ (FastAPI) -> frontend/ (Next.js)
```

The web interface has two parts. `api/` is a FastAPI server that calls
`answer_question()` from `src/pipeline.py`. `frontend/` is a Next.js chat
interface that talks to it over HTTP:

```
Browser (Next.js, port 3000) --POST /api/chat--> FastAPI (port 8000) --> answer_question()
```

`src/pipeline.py` chains the stages. A failing model or database is
reported as a **system error**, never as "no evidence", so refusals always
mean the documents do not support an answer.

## Setup

Requirements: Python 3.12+, [Ollama](https://ollama.com), about 12 GB of RAM.

```powershell
python -m venv venv
```

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
ollama pull llama3.1:8b
```

Build the index once by running notebooks `01` to `04` in order (PDFs go in
`data/PDF_data_WHO/` and `data/PDF_data_PubMed/`). This creates
`data/processed/chunks.jsonl` and `data/chroma_db/`.

`data/chroma_db/` is not in Git. To skip rebuilding it, download the
prepared database and unzip it to `data/chroma_db/`: TODO (download link).

### Keep the original database read-only

ChromaDB writes to `chroma.sqlite3` whenever a database is opened, even just
to query it. To keep the team's `data/chroma_db/` exactly as built, run
everything against a working copy (it is ignored by git):

```powershell
Copy-Item -Recurse data\chroma_db data\chroma_db_work
```

```powershell
$env:STETHOSCOPE_CHROMA_PATH = "data\chroma_db_work"
```

Set the variable in every terminal before starting the app or an
evaluation script. Without it, the Gradio app and the scripts use
`data/chroma_db/` and log a warning when they open it. The FastAPI server
refuses to start instead (see below).

## Run the app

```powershell
venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:7860. The app shows the answer, the evidence status
(covered/missing aspects), a table of cited sources (document, source type,
page, disease, category) and the top-5 retrieved passages with their
distance and MedCPT scores.

## Run the web interface (FastAPI + Next.js)

### Backend (FastAPI)

The Python dependencies (`fastapi`, `uvicorn`) are already in
`requirements.txt`. From the project root, in PowerShell:

```powershell
$env:STETHOSCOPE_CHROMA_PATH = "data\chroma_db_work"
```

```powershell
venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation (Swagger UI) is at http://127.0.0.1:8000/docs.

**Database safety.** The server refuses to start unless
`STETHOSCOPE_CHROMA_PATH` is set and resolves to `data/chroma_db_work`,
which must contain `chroma.sqlite3`. It never falls back to the original
`data/chroma_db/`: if the variable is missing, points to the original or
points anywhere else, startup stops with an error message. The check
compares paths only and does not open a database (`api/safety.py`). The
pipeline module is imported only after the check has passed.

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | Body `{"question": "..."}` (1-2000 characters). Runs `answer_question()` and returns the answer without the plain-text Sources block, `status` (`generated` / `refused` / `error`), `evidence_status`, `refusal_reason`, the cited IDs in order, **only the cited sources** (document, source type, page, disease, category, chunk ID, passage text), covered/missing aspects and timings. An empty question gets HTTP 422. A second question while one is running gets HTTP 429. A pipeline failure gets HTTP 503 with `status: "error"` and the failed stage; the technical detail is written to the server log only. |
| `GET /api/health` | Checks the database configuration (paths only) and, when the provider is Ollama, whether Ollama answers at `OLLAMA_HOST`. It loads no model. |

The models load on the first question, so the first answer is slower. On a
CPU an answer takes several minutes.

### Backend without Ollama (hosted model)

On a laptop without Ollama, answer generation can use a hosted model
instead. Only the generation step changes. Retrieval (BGE-M3) and evidence
validation (MedCPT) still run locally on the CPU, so the laptop still needs:

- the project's `venv` with the packages from `requirements.txt`;
- the working database `data\chroma_db_work`;
- the BGE-M3 and MedCPT models (a few GB, downloaded automatically on the
  first question);
- an internet connection for the hosted model.

Choose a provider and set its API key **in the same PowerShell window**,
before starting uvicorn. Example with OpenAI:

```powershell
$env:STETHOSCOPE_CHROMA_PATH = "data\chroma_db_work"
```

```powershell
$env:STETHOSCOPE_LLM_PROVIDER = "openai"
```

```powershell
$env:OPENAI_API_KEY = "paste-your-key-here"
```

```powershell
venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

| `STETHOSCOPE_LLM_PROVIDER` | API key variable | Default model |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| `openrouter` | `OPENROUTER_API_KEY` | `nvidia/nemotron-3-ultra-550b-a55b:free` |

To use another model of the same provider, also set
`$env:STETHOSCOPE_LLM_MODEL = "<model name>"`. The frontend steps below do
not change.

What changes:

- `GET /api/health` does not check Ollama; it reports the hosted provider as
  "not checked", so the interface shows no Ollama warning.
- Answers are faster, because generation no longer runs on the CPU. The
  first question still loads BGE-M3 and MedCPT.
- The answers come from the hosted model, not Llama 3.1 8B. The prompt,
  temperature (0.1), output limit (400 tokens), citation checks and refusals
  are the same.
- The provider's limits apply (for example, the OpenRouter free tier allows
  50 requests per day; Groq has daily token limits).

Type the key only in the terminal as shown. Never write it in a project
file or in the frontend's `.env.local`: the backend reads it from the
environment, and it never reaches the browser.

### Frontend (Next.js)

Requirements: Node.js 20+ and pnpm (`npm install -g pnpm`).

```powershell
cd frontend
```

```powershell
pnpm install
```

```powershell
Copy-Item .env.example .env.local
```

```powershell
pnpm dev
```

Open http://localhost:3000. For a production build, run `pnpm build` and
then `pnpm start`. The interface:

- shows notices for PARTIAL evidence, safety refusals, system errors and
  an unreachable backend (an insufficient-evidence refusal shows only the
  refusal text);
- shows a timer while an answer is computed;
- links clickable `[S#]` citations to the cited passage in the References
  panel.

Conversations are kept in browser memory only and are lost on reload.
Answers are in English only.

### Environment variables

| Variable | Where | Default | Meaning |
|---|---|---|---|
| `STETHOSCOPE_CHROMA_PATH` | backend | none (required by the API) | Must be `data/chroma_db_work` |
| `STETHOSCOPE_FRONTEND_ORIGIN` | backend | `http://localhost:3000,http://127.0.0.1:3000` | Allowed CORS origin(s), comma-separated; `*` is ignored |
| `OLLAMA_HOST` | backend | `http://localhost:11434` | Ollama server |
| `STETHOSCOPE_LLM_PROVIDER`, `STETHOSCOPE_OLLAMA_MODEL`, `STETHOSCOPE_LLM_MODEL` | backend | `ollama`, `llama3.1:8b` | Generation provider and model (see `src/generation/config.py`) |
| `NEXT_PUBLIC_API_BASE_URL` | frontend `.env.local` | `http://localhost:8000` | Backend URL. Every `NEXT_PUBLIC_` value is visible in the browser, so never put a secret in it. |

API keys for the optional hosted providers (`OPENAI_API_KEY`, `GROQ_API_KEY`,
`OPENROUTER_API_KEY`) are read by the backend only and never reach the frontend. `.env` files are
ignored by Git.

### Troubleshooting

- **The server stops with `STETHOSCOPE_CHROMA_PATH is not set` or `points to
  the protected original database`.** Set the variable as shown above in
  the same terminal, and create the working copy first.
- **The server stops with `Missing Python package(s) FlagEmbedding …`, or
  every answer is a system error at the embedding stage.** uvicorn was started
  with another Python (for example `python -m uvicorn`), not the project's
  `venv`. Start it with `venv\Scripts\python.exe -m uvicorn …` as shown
  above.
- **"Backend not reachable" in the interface.** Check that uvicorn is
  running on port 8000 and that `NEXT_PUBLIC_API_BASE_URL` matches it. Restart
  `pnpm dev` after changing `.env.local`.
- **CORS error in the browser console.** Open the interface from an origin
  allowed by `STETHOSCOPE_FRONTEND_ORIGIN` (default `http://localhost:3000`
  and `http://127.0.0.1:3000`), or add that origin to the variable.
- **`WebSocket connection to 'ws://…/_next/hmr' failed` in the console.**
  Next.js blocks hot reload from hosts it does not know. `localhost` and
  `127.0.0.1` are allowed (`allowedDevOrigins` in `frontend/next.config.mjs`).
  Restart `pnpm dev` after changing it. This only affects hot reload, not
  answers.
- **"Backend not ready: Ollama is not reachable".** Start Ollama, or check
  `OLLAMA_HOST`. This check runs only when the provider is `ollama`; with a
  hosted provider Ollama is not needed.
- **Every answer is a system error at the generation stage (Ollama).** Usually
  the model is not downloaded. Run `ollama pull llama3.1:8b` (or the model set
  in `STETHOSCOPE_OLLAMA_MODEL`), then ask again.
- **Every answer is a system error at the generation stage (hosted
  provider).** The provider's API key is probably not set; the error in the
  API response says `Set the GROQ_API_KEY environment variable …` (or
  `OPENAI_API_KEY`, `OPENROUTER_API_KEY`). Set the key in the same terminal
  before starting uvicorn.
- **"STETHOSCOPE is already answering another question".** One question is
  processed at a time; wait for the current answer.
- **No answer after 15 minutes.** The browser stops waiting. The server log
  shows whether the question is still running.

## Evaluation

The evaluation uses the repository's question set,
`data/processed/30_questions.json` (from notebook 05): 30 questions, one per
disease area, each with an `expected_disease`, a `category` and the
`expected_information` an answer should contain. All 30 are answerable from
the corpus. `eval/question_set.py` loads it and maps the short disease names
to the index metadata (for example `COPD` -> `Chronic obstructive pulmonary
disease (COPD)`).

Calibrate the MedCPT relevance threshold (writes `eval/results/calibration.json`):

```powershell
venv\Scripts\python.exe eval\calibrate_threshold.py
```

Run the full pipeline on every question. The script stops unless
`STETHOSCOPE_CHROMA_PATH` points to the working copy (see above). Each run
writes to its own folder, `eval/results/runs/<run-name>/` (default name:
timestamp and model), so earlier results are never overwritten; restart with
the same `--run-name` to resume an interrupted run:

```powershell
$env:STETHOSCOPE_CHROMA_PATH = "data\chroma_db_work"
venv\Scripts\python.exe eval\run_evaluation.py --model llama3.1:8b
```

Run a subset with `--ids`, for example
`--ids Q04 Q09 Q13 --run-name aspect_check`. Each record in
`eval_<model>.jsonl` explains the decision: validation outcome, detected,
covered and missing aspects with their aspect queries, every retrieved
passage (distance, MedCPT question and aspect scores, kept or the exact
rejection reason), generated or refused, the citation-check result and
error details. `ragas_evaluation.py --run-name <run-name>` scores the
answers of one run folder.

Reported metrics: retrieval hit@5, context precision (share of validated
passages from the expected disease), answer rate, false refusal rate, error
rate and citations per answer. The CSV has a `human_score_1_5` column for
manual rating. Faithfulness and LLM-judged context precision come from RAGAS
(below).

The set has no out-of-scope questions, so it cannot measure whether the
system correctly refuses questions the documents do not cover.

For a test set that also contains such questions, `eval/prepare_medqa_set.py
--input <medqa.jsonl> --output <review.csv>` labels MedQA questions as
IN_SCOPE or OUT_OF_SCOPE (corpus disease named or not) and writes a CSV for
human review. After review, add an `answerable` column (true/false) and load
the file with `eval/question_set.py`'s `load_reviewed_questions`. TODO: the
MedQA file is not in the repository and the reviewed set does not exist yet.



### Results (llama3.1:8b, top-5, MedCPT threshold 3.826)

Run `kaggle_run_3` (started 2026-12-12 on a Kaggle T4 GPU, temperature 0.1,
max distance 0.4, i.e. cosine similarity >= 0.6, the project brief's safety
rule; MedCPT threshold 3.826), all 30 questions. Copied from
`eval/results/runs/kaggle_run_3/summary_llama3.1_8b.md`:

| Metric | Value |
|---|---|
| Questions (all answerable) | 30 |
| Retrieval hit@5 | 1.00 |
| Context precision | 0.96 |
| Answer rate | 0.93 |
| Partial rate | 0.10 (Q13, Q15, Q29) |
| False refusal rate | 0.07 (Q04, Q16) |
| Correct refusal rate | n/a (no out-of-scope questions) |
| Error rate | 0.00 |
| Mean cited sources per answer | 2.50 |
| Mean seconds per question | 18.60 (GPU; 12.02 without Q01, which includes model loading) |
| Retried answers | 0 |
| Answers with uncited statements | 5 |
| Citation failures | 0 |

Per-question results are in the same folder.

**MedCPT threshold.** The threshold was recalibrated on the 30-question set
(`eval/results/calibration_30q_distance0.4.json`): 246 question/aspect-passage
pairs within distance 0.4 (236 relevant, 10 non-relevant). Youden's J is best
at 3.826 (TPR 0.496, FPR 0.00, precision 1.000); the previous value 2.0 gave
TPR 0.555, FPR 0.10, precision 0.992. With 3.826, Q16 (multiple sclerosis)
is refused because its classification passages score 3.73 and 3.77, and
Q13 became PARTIAL (prognosis not covered).

### RAGAS faithfulness and context precision

`eval/ragas_evaluation.py` scores every generated answer from
`eval/results/runs/<run-name>/eval_<model>.jsonl` with two RAGAS 0.4 metrics
computed by a judge LLM:

- **Faithfulness:** the judge splits the answer into atomic statements and
  checks each one against the validated passages the generator was given.
  Score = supported statements / all statements.
- **Context precision** (`ContextPrecisionWithoutReference`): for each of
  the top-5 retrieved passages, in rank order, the judge decides whether it
  was useful for the answer. Score = average precision of that ranking.

Refusals and errors have no answer to judge and are skipped. The script
looks up the passages of that run by their saved chunk IDs in the ChromaDB
working copy (no embedding or relevance model; `STETHOSCOPE_CHROMA_PATH`
must point to `data\chroma_db_work`), writes its scores into the run folder,
saves after every answer and resumes if interrupted.

```powershell
# Recommended: hosted judge, a few minutes for the whole set
$env:OPENAI_API_KEY = "<your key>"
venv\Scripts\python.exe eval\ragas_evaluation.py --run-name <run-name> --judge-provider openai --judge-model gpt-4o-mini

# Fully local (slow: about 8 minutes per answer on this laptop's CPU)
venv\Scripts\python.exe eval\ragas_evaluation.py --run-name <run-name> --judge-provider ollama --judge-model llama3.2:3b
```

`--judge-provider groq` (free tier, `GROQ_API_KEY`) also works. Local judges
use Ollama's JSON-schema structured output; without it llama3.2:3b echoed
the schema instead of answering. llama3.1:8b as a local judge took about 10
minutes per call (around 7 calls per answer), and it would also be grading
its own answers.

The completed RAGAS evaluation of the 30 repository questions is the model
comparison below (notebook 09, run on Kaggle).

### Model comparison: Llama 3.1 8B vs Qwen 3.8 27B

`notebooks/09_model_comparison_run3.ipynb` compares the generation model on
the 30 repository questions. **Only the generation model changes**: both
models answer from the same validated passages, with the same prompt,
temperature (0.1), 400-token limit, citation checks and refusal rules.

| Setting | Value |
|---|---|
| Baseline | `llama3.1:8b` (Ollama), run `kaggle_run_3` (2026-12-12, max distance 0.4, MedCPT 3.826), loaded, not re-run |
| Alternative | `qwen/qwen3.8-27b` (Groq API), given the baseline's validated passages for each question |
| Judge | `gemma3:12b` (Ollama on a Kaggle T4 GPU, temperature 0), a third model family, one judge for every score |
| Faithfulness | RAGAS `Faithfulness`: question, answer without citation markers, validated passages |
| Context precision | RAGAS `ContextPrecisionWithReference`: question, top-5 retrieved passages, `expected_information` as reference. It does not use the answer, so it is computed **once** and shared by both models |

**Results**

| | Llama 3.1 8B | Qwen 3.8 27B |
|---|---|---|
| Faithfulness (26 questions answered by both) | **0.975** | **0.982** |
| Context precision (shared retrieval) | 0.960 | 0.960 |
| Generated / refused / failed | 28 / 2 / 0 | 26 / 2 / 2 |

Per question, Qwen scores higher on 5 (Q10, Q11, Q23, Q25, Q29), lower on 3
(Q05, Q18, Q20) and the same on 18 (all at 1.0). The difference (+0.007) is
below 0.05, so **the two models are similarly faithful to the evidence;
neither is clearly better**. Both refused the same questions (Q04, Q16,
insufficient evidence). Qwen's answers to Q08 and Q21 failed the citation
check twice (no inline `[S#]` citation), so they are not scored. Retrieval
is strong (26 of 30 questions at context precision 1.0); the weakest
questions are Q08 (0.42), Q16 (0.70), Q01 (0.80) and Q14 (0.89).

How to read these numbers:

- **Ceiling effect.** The judge rated most answers fully faithful (18 of 26
  pairs equal, all at 1.0), so faithfulness separates the models little.
- **Answer style.** Without the Sources block, Qwen's answers were shorter
  (90 vs 140 words on average) and none started with an introductory
  sentence ("Here is the answer...", 24 of Llama's 28 answers).
- **Faithfulness is not correctness.** On Q05 (diabetes diagnostic
  thresholds), Llama listed "< 126 mg/dL" as the fasting glucose threshold
  (the diagnostic criterion is >= 126 mg/dL) and still scored 0.91.
- 30 questions is a small set.

**Decision.** `llama3.1:8b` stays the default generation model: the
difference is below the 0.05 threshold, Llama answered every question that
had enough evidence while Qwen failed two, and Llama runs locally, so
medical questions never leave the machine. Qwen remains available as an
optional provider (`STETHOSCOPE_LLM_PROVIDER=groq`).

Files: `eval/results/runs/kaggle_run_3/` (baseline) and
`eval/results/runs/model_comparison_run3/` (Qwen answers, score files,
`comparison_table.csv`, `faithfulness_per_question.csv`,
`faithfulness_comparison.png`, `conclusion.txt`, `comparison_config.json`).
To run it again: run `notebooks/07_kaggle_baseline_run.ipynb` on Kaggle
(GPU) for the baseline, then open notebook 09 with a GPU, attach
`results_kaggle_run_3.zip` as a Dataset and add the Kaggle secrets
`GITHUB_SECRET` and `GROQ_API_KEY`. Results of an earlier session attached
as a Dataset are reused, so a run resumes where it stopped. Groq's free tier
allows 200,000 tokens per day; the run may stop on that limit and continue
once it frees up.

**Evaluating another local generator:**

```powershell
venv\Scripts\python.exe eval\run_evaluation.py --model llama3.2:3b
venv\Scripts\python.exe eval\ragas_evaluation.py --run-name <run-name> --model llama3.2:3b --judge-provider openai
```

Per-question details are in the run folder's `summary_<model>.md` and
`eval_<model>.csv` (`eval/results/runs/<run-name>/`); rate each answer in the CSV's
`human_score_1_5` column.

## Tests

```powershell
venv\Scripts\python.exe -m unittest tests.test_pipeline tests.test_validation tests.test_generation tests.test_retrieval_errors tests.test_retrieval_chroma_integration tests.test_ragas_evaluation tests.test_database_path tests.test_topics tests.test_evaluation_logging tests.test_answer_quality tests.test_precheck tests.test_medqa_tools tests.test_api
```

`tests/test_api.py` uses a stub pipeline and temporary directories. It loads
no model, calls no Ollama server and opens no database.

Frontend checks (run in `frontend/`):

```powershell
pnpm exec tsc --noEmit
```

```powershell
pnpm build
```

## Project layout

```
app.py                      Gradio interface
api/                        FastAPI server for the web interface (database guard, schemas, serialization)
frontend/                   Next.js chat interface (calls api/)
src/pipeline.py             end-to-end orchestration
src/retrieval/              BGE-M3 query embedding, ChromaDB access, typed errors
src/validation/             distance filter, MedCPT relevance, aspect coverage
src/generation/             prompt, Ollama call, citation checks
eval/                       question set, calibration and evaluation scripts
notebooks/                  offline indexing pipeline (01-04), retrieval evaluation (05), Kaggle baseline run (07), model comparison (09)
scripts/inspect_retrieval.py  manual retrieval inspection
tests/                      unit and integration tests
```

## Limitations

- Generation on CPU takes 2-6 minutes per answer with llama3.1:8b.
- Citation checks verify that cited IDs exist, not that each claim is
  semantically supported; that is measured offline by the RAGAS
  faithfulness score, whose quality depends on the judge model. An answer
  with no valid citation gets one retry (the model is told why it was
  rejected and to delete uncited claims); the retry passes the same check,
  and a second failure is reported as an error. The evaluation records the
  number of attempts and lists answer sentences without a citation, but
  these are not rejected automatically.
- For PARTIAL evidence the model is told which aspects are supported and
  which are not, and the application adds a fixed line naming the missing
  aspects ("Not answered from the available documents: ..."). Whether the
  model really kept to the supported aspects is not checked automatically.
- Aspect detection is rule-based (keywords), so unusual phrasings can be
  misclassified. Aspects detected: symptoms, causes, risk factors,
  transmission, diagnosis, treatment, medication dosage, prevention,
  complications, prognosis, classification, impact on daily life,
  lifestyle, rehabilitation and monitoring. Aspect queries take the disease
  name from the question through a fixed lexicon of corpus diseases
  (`src/validation/topics.py`).

## Team members

- Gherbi Malika Hadjer - online part
- Dali Chaima - offline part
