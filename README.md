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
                                                 A. distance <= 0.6
                                                 B. MedCPT cross-encoder relevance >= 2.0
                                                 C/D. requested aspects (symptoms, treatment...)
                                                      covered -> SUFFICIENT / PARTIAL / INSUFFICIENT
                                             -> Ollama llama3.1:8b, temp 0.1  src/generation
                                                 inline [S#] citations, checked against evidence
                                                 INSUFFICIENT -> canned refusal, no LLM call
                                             -> answer + sources table      app.py (Gradio)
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

## Run the app

```powershell
venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:7860. The app shows the answer, the evidence status
(covered/missing aspects), a table of cited sources (document, source type,
page, disease, category) and the top-5 retrieved passages with their
distance and MedCPT scores.

## Evaluation

`eval/questions.jsonl` holds 40 questions: 32 answerable from the corpus
(labelled with the expected disease) and 8 out-of-scope ones (malaria,
appendicitis, Ebola, a drug dose, a non-medical question...).

Calibrate the MedCPT relevance threshold (writes `eval/results/calibration.json`):

```powershell
venv\Scripts\python.exe eval\calibrate_threshold.py
```

Run the full pipeline on every question (writes `eval/results/eval_<model>.*`):

```powershell
venv\Scripts\python.exe eval\run_evaluation.py --model llama3.1:8b
```

Reported metrics: retrieval hit@5, context precision (share of validated
passages from the expected disease), answer rate, false refusal rate,
correct refusal rate on out-of-scope questions, error rate and citations per
answer. The CSV has a `human_score_1_5` column for manual rating.

### Threshold calibration

| Threshold | Recall (relevant kept) | False-positive rate | Precision |
|---|---|---|---|
| -3.1 (best Youden J) | 0.95 | 0.11 | 0.96 |
| **2.0 (chosen)** | **0.80** | **0.03** | **0.99** |

At -3.1 an out-of-scope dosage question scored 1.4 against a pneumonia
passage and would pass. 2.0 rejects every out-of-scope pair, which favours
safety. Only one passage per question has to pass, so the lower recall
costs few answers.

### Results (llama3.1:8b, top-5, threshold 2.0)

| Metric | Value |
|---|---|
| Retrieval hit@5 (answerable) | 1.00 (32/32) |
| Context precision (validated passages) | 0.98 |
| Answer rate (answerable) | 0.94 (30/32) |
| False refusal rate (answerable) | 0.00 |
| Correct refusal rate (out-of-scope) | 1.00 (8/8) |
| System error rate | 0.05 (2/40) |
| Cited sources per answer | 3.2 |
| Mean time per question (CPU) | 190 s |

Error analysis:

- **q16, q27 (errors):** the model wrote grouped citations such as
  `[S1, S3]`, which the citation check did not recognise, so it rejected
  the answer. The parser now accepts groups and still rejects unknown IDs
  inside them (`tests/test_generation.py`). On a re-run, q16's raw
  output used `[S1, S3]` (accepted by the new parser) and q27 used single
  `[S1]` citations and passed.
- **q05 (context precision 0.50):** "How can hepatitis A be prevented?"
  also kept hepatitis B/C prevention passages. These discuss hepatitis in
  general, so they are arguably related, but the answer can mix in facts
  about other hepatitis types.
- **Out-of-scope:** every out-of-scope question was refused at the
  validation stage, so the LLM was never called.

Per-question details are in `eval/results/summary_llama3.1_8b.md` and
`eval/results/eval_llama3.1_8b.csv`; rate each answer in the CSV's
`human_score_1_5` column.

## Tests

```powershell
venv\Scripts\python.exe -m unittest tests.test_pipeline tests.test_validation tests.test_generation tests.test_retrieval_errors tests.test_retrieval_chroma_integration
```

## Project layout

```
app.py                      Gradio interface
src/pipeline.py             end-to-end orchestration
src/retrieval/              BGE-M3 query embedding, ChromaDB access, typed errors
src/validation/             distance filter, MedCPT relevance, aspect coverage
src/generation/             prompt, Ollama call, citation checks
eval/                       question set, calibration and evaluation scripts
notebooks/                  offline indexing pipeline (01-04)
scripts/inspect_retrieval.py  manual retrieval inspection
tests/                      unit and integration tests
```

## Limitations

- Generation on CPU takes 2-6 minutes per answer with llama3.1:8b.
- Citation checks verify that cited IDs exist, not that each claim is
  semantically supported (faithfulness still needs RAGAS or human review).
- Aspect detection is rule-based (keywords), so unusual phrasings can be
  misclassified.
