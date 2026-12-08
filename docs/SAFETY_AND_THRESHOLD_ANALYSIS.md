# Safety and threshold analysis (Phase 2 investigation)

- **Date:** 2026-12-05
- **Status:** investigation only. No threshold, validation logic or
  generation logic was changed.
- **Data:** produced by `eval/investigate_refusals.py`; raw numbers are in
  `eval/results/refusal_investigation.json`.
- **Configuration:** ChromaDB distance ≤ 0.6, MedCPT threshold 2.0, top-5,
  `llama3.1:8b`, temperature 0.1.
- **Database:** working copy `data/chroma_db_work/`, enforced by the
  script, which refuses to run otherwise. The original `data/chroma_db/`
  was not opened, and its SHA-256 checksums still match after the
  investigation.

The investigation reproduced the 30-question evaluation exactly: the same
evidence status and the same number of kept passages for every
investigated question.

---

## How validation decides (verified in `src/validation/validator.py`)

Every retrieved passage goes through these steps, in this order:

1. **Stage A, distance.** A passage is rejected if its ChromaDB cosine
   distance is above 0.6 (`distance_above_threshold`).
2. **Aspect detection** (`aspects.detect_aspects`). Regular expressions
   find which aspects the question asks about, such as symptoms,
   treatment or transmission. If none match, the question is treated as a
   "general" question.
3. **Scoring.** MedCPT scores two kinds of pair:
   - (full question, passage), for every passage;
   - (aspect-focused query, passage), for each passage that contains a cue
     word for an aspect. The aspect query is built by `aspect_query()`:
     aspect words and stop words are removed from the question, and the
     result is prefixed with "<Aspect> of", for example
     "Causes of major COPD interventions improve quality life".
4. **Stage B, relevance.** A passage is relevant if its full-question
   score is ≥ 2.0 **or** it supports an aspect. Otherwise it is rejected
   (`not_relevant`).
   - If no passage is relevant, the result is **INSUFFICIENT**
     (`no_relevant_passage`).
5. **General question** (no aspect detected): all relevant passages are
   kept, and the result is SUFFICIENT.
6. **Stage D, aspect support.** An aspect counts as supported only if some
   passage has the cue word **and** its aspect-query score is ≥ 2.0.
   - A relevant passage that supports no aspect is rejected
     (`supports_no_requested_aspect`), **even if its full-question score
     is very high**.
   - If no aspect is supported, the result is **INSUFFICIENT**
     (`no_requested_aspect_supported`).

---

## A. Six false refusals: retrieval, validation and evidence coverage

### Retrieval is not the cause

| Question | Right disease in top 5 | All 5 within distance 0.6 | Key terms present in the retrieved passages |
|---|---|---|---|
| Q04 | yes (3 of 5; 2 are type 2 diabetes) | yes (0.341-0.378) | HbA1c in 5 of 5 |
| Q09 | yes (5 of 5) | yes (0.297-0.314) | smoking/tobacco in 4 of 5 |
| Q13 | yes (5 of 5) | yes (0.313-0.359) | blood/injection/antiviral in 4 of 5 |
| Q15 | yes (5 of 5) | yes (0.302-0.373) | seizure classification terms in 2 of 5 |
| Q26 | yes (5 of 5) | yes (0.331-0.373) | non-specific/rehabilitation in 5 of 5 |
| Q29 | yes (3 of 5) | yes (0.334-0.382) | physical activity/rehabilitation in 4 of 5 |

Searching `data/processed/chunks.jsonl` for the expected disease confirms
that the corpus contains information for every question:
- HbA1c: 13 type 1 diabetes chunks;
- focal/generalised seizure categories: 6 epilepsy chunks;
- rehabilitation: musculoskeletal health and low back pain chunks;
- tobacco and pulmonary rehabilitation: COPD chunks;
- bloodborne transmission and direct-acting antivirals: hepatitis C chunks;
- non-specific low back pain: low back pain chunks.

**All six refusals are therefore false refusals caused by evidence
validation.** They do not fail for the same reason: there are two distinct
failure modes.

### Failure mode 1: the full-question MedCPT score is below 2.0 (Q04, Q15, Q29)

No aspect was detected for any of these three questions, so they were
treated as general questions. Relevance is then the only test, and no
passage reached 2.0. Result: `no_relevant_passage`. Every passage was
rejected as `not_relevant`.

| Question | MedCPT full-question scores (ranks 1-5) | Best score | Gap to 2.0 |
|---|---|---|---|
| Q04 HbA1c in type 1 diabetes | -0.81, -4.07, -2.57, -5.87, -13.94 | -0.81 | 2.81 |
| Q15 epilepsy classification and daily life | 1.54, 1.00, -1.34, -1.69, -0.37 | 1.54 | 0.46 |
| Q29 physical activity and musculoskeletal health | -10.73, -6.66, 1.54, -2.68, -14.08 | 1.54 (a low back pain passage) | 0.46 |

**Observations:**
- **The aspect detector misses these questions.** Words such as
  "measure", "monitoring", "classified", "daily activities", "physical
  activity" and "rehabilitation" do not match any aspect pattern. In
  particular, "rehabilitation" is not a cue for treatment.
- **The passages often contain the topic without directly answering the
  question.**
  - Q04: the type 1 diabetes passages mention HbA1c as a study target
    (for example "HbA1c <53 mmol/mol"), but they do not explain what HbA1c
    measures. A low MedCPT score is partly justified here: the evidence is
    weak.
  - Q29: the WHO musculoskeletal passages with the most relevant content
    scored strongly negative (-10.7, -6.7).
- **The threshold alone would not explain or fix this group.**
  - At 1.5, Q15 and Q29 would pass, but only through passages that score
    1.54, which is barely above it. For Q29 that passage is about low back
    pain, not general musculoskeletal health.
  - Q04 would need a threshold of about -0.8.
  - For comparison, the calibration showed an out-of-scope drug-dosage
    question scoring 1.4 against a pneumonia passage. A threshold of 1.5
    would leave a safety margin of only 0.1.

### Failure mode 2: relevant passages are rejected by aspect coverage (Q09, Q13, Q26)

Aspects were detected and some passages scored **high** against the full
question. But every aspect-query score was below 2.0, so no aspect was
supported. Result: `no_requested_aspect_supported`. The high-scoring
passages were rejected as `supports_no_requested_aspect`.

| Question | Detected aspects | Highest full-question score | Highest aspect-query score | Passages ≥ 2.0 on the full question |
|---|---|---|---|---|
| Q09 COPD causes and interventions | causes, risk_factors, symptoms | 5.90 | -8.62 | 1 of 5 |
| Q13 hepatitis C transmission and treatment outcomes | transmission, treatment, prognosis | 7.87 | 1.09 | 1 of 5 |
| Q26 low back pain types and rehabilitation | treatment | 13.03 | 0.68 | **5 of 5** (4.0-13.0) |

**Root causes, verified from the code and the generated queries:**

1. **The aspect queries are malformed.** `aspect_query()` deletes the
   aspect words, keeps everything else from *both* parts of the question,
   and prefixes the aspect label. The queries actually used were:
   - Q09: "Causes of major COPD interventions improve quality life"
   - Q13: "Transmission of routes hepatitis C antiviral affect long-term"
   - Q26: "Treatment of difference between specific non-specific low back
     pain role rehabilitation play"

   MedCPT scores these ungrammatical mixtures far lower than the original
   question. For example, Q09 passage #1 scores +5.90 on the full question
   but -12.8, -12.3 and -12.6 on its three aspect queries.

2. **Aspect detection mislabels question parts.**
   - Q09 detects *symptoms* from "improve symptoms", which actually belongs
     to the interventions part. It does not detect the real second aspect
     (interventions = treatment), because "interventions" is not a
     treatment pattern.
   - Q26 detects *treatment* only from the word "management". Its
     rehabilitation part has no cue.

3. **A passage with no cue word cannot support an aspect.** Q26 passage #1
   has the highest score of all (13.03), but it contains no treatment cue
   word, so it was never even scored as aspect support.

4. **A strongly relevant passage is discarded when no aspect is
   supported.** Stage B accepts these passages as relevant, then Stage D
   removes them all. The result is a refusal even when every passage is
   highly relevant (Q26).

**The threshold is not the main lever for this group.** Most aspect-query
scores are far below any sensible threshold (-4 to -16). A lower threshold
would not fix malformed queries.

### Comparison with answered questions (controls)

| Question | Aspects | Outcome | Kept | Why it passed |
|---|---|---|---|---|
| Q03 hypertension diagnosis and treatment | diagnosis, treatment | SUFFICIENT | 2 | Aspect queries happened to stay meaningful ("Diagnosis of hypertension lifestyle changes medical help control"). Aspect scores 8.09, 6.04 and 10.79 |
| Q08 asthma management | treatment | SUFFICIENT | 1 | One passage: treatment score 5.76. The other 4 passages scored below 2.0 (borderline case: only one passage kept) |
| Q14 hepatitis D and B relationship | prevention | SUFFICIENT | 3 | Prevention scores 9.21, 9.00 and 4.27 |

The controls use the same mechanism and succeed only when the aspect query
happens to remain a meaningful phrase. Q08 shows how fragile this is: it
was answered from a single passage.

### Part A summary

| Question | Failure stage | Outcome code | Main cause |
|---|---|---|---|
| Q04 | B, relevance | `no_relevant_passage` | No aspect detected; best score -0.81. Passages mention HbA1c but don't explain it (weak evidence) |
| Q15 | B, relevance | `no_relevant_passage` | No aspect detected; best score 1.54 (0.46 below the threshold) |
| Q29 | B, relevance | `no_relevant_passage` | No aspect detected ("rehabilitation", "physical activity" not recognised); best score 1.54, from a low back pain passage |
| Q09 | D, aspect coverage | `no_requested_aspect_supported` | Malformed aspect queries; "symptoms" wrongly detected; a relevant passage (5.90) discarded |
| Q13 | D, aspect coverage | `no_requested_aspect_supported` | Malformed aspect queries; a relevant passage (7.87) discarded |
| Q26 | D, aspect coverage | `no_requested_aspect_supported` | Malformed aspect query; all 5 passages relevant (4.0-13.0) but discarded |

---

## B. Two citation errors: generation and citation validation

### What was checked

The generation step was reproduced for Q20 and Q28, **twice each**:
- same validated evidence;
- same prompt, built with the production `build_user_prompt` and
  `SYSTEM_PROMPT`;
- same model, temperature and token cap.

The raw model output was kept. `generate_answer` discards it when the
citation check fails, so the original evaluation never saved it.

| Question | Evidence given to the model | Runs | Runs with an accepted `[S#]` citation | Other citation-like forms found |
|---|---|---|---|---|
| Q20 bipolar episodes | SUFFICIENT, 5 passages, 1,640 words (general question, all 5 kept with scores 4.0-15.1) | 2 | **0** | none |
| Q28 rheumatoid arthritis | SUFFICIENT, 3 passages, 842 words (treatment aspect supported, scores 6.0-13.4) | 2 | **0** | none |

The script searched each output for `(S1)`, bare `S1`, `[1]`,
`[Source 1]` and `[S1-S3]` forms. None appeared.

### Findings

1. **The problem is reproducible.** 4 out of 4 runs produced no citation,
   the same result as the evaluation.

2. **The citation validator is not responsible.** The model wrote no
   citation in any form, so a more lenient parser would not have accepted
   these answers. The validator worked as designed: it rejects an answer
   with no citation.

3. **The model received enough evidence.** Both questions had strongly
   relevant evidence:
   - Q20: the answer's key facts are in the evidence ("DIG FAST",
     "7 consecutive days", "3 or 4" symptoms, hospitalisation).
   - Q28: smoking, silica, NSAIDs, glucocorticoids, DMARDs, orthoses,
     remission and surgery are all in the evidence.

4. **The answers are mostly grounded, but not entirely.**
   - Q20 run 1 states that hypomanic episodes last "at least 4 days".
     This duration does not appear in the evidence: it comes from the
     model's general knowledge.
   - Q28 lists "unhealthy nutrition, lack of physical activity, being
     overweight" as risk factors. The evidence lists healthy nutrition,
     physical activity and normal body weight as *prevention* strategies.
     This is a plausible inference, but it is not stated.

   So blocking these answers also blocked at least one unsupported claim.

5. **The generation step is responsible: the model only partly follows
   the instructions.** This is visible across all 22 answers that were
   accepted in the evaluation, not only in Q20 and Q28:
   - All 22 start with "Here is/are ...", although the prompt says "No
     introduction".
   - All 22 are bulleted lists.
   - Several accepted answers leave many bullets uncited: Q01 (0 of 4
     bullets cited; the citations are only at the end), Q06 (1 of 4),
     Q30 (2 of 7) and Q08 (4 of 7).
   - The rule "an inline citation immediately after every factual medical
     claim" is therefore followed inconsistently. Q20 and Q28 are the
     extreme case, with zero citations.

6. **The citation check is a presence check.** It accepts an answer as soon
   as at least one valid ID appears anywhere. Uncited claims inside an
   accepted answer are not detected. This is a known design limit (the
   code comment says it "verifies citation ID syntax and membership, not
   semantic support"), and the RAGAS faithfulness score is meant to
   measure it.

7. **No single trigger was identified.**
   - Evidence size does not explain it: Q07 and Q12 also had 5 passages
     and cited correctly.
   - The question type does not explain it: Q20 was a general question,
     Q28 had an aspect.
   - Context length is not the cause either. The prompt is estimated at
     about 2,600 tokens for Q20, plus at most 400 output tokens, which is
     within Ollama's 4,096-token context window. (This is an estimate; the
     exact token count was not recorded.)

### Part B summary

| Question | Responsible component | Evidence sufficient? | Reproducible? | Notes |
|---|---|---|---|---|
| Q20 | Generation (model ignored the citation rule) | Yes | Yes (2/2 runs) | Contains one claim not in the evidence ("at least 4 days") |
| Q28 | Generation (model ignored the citation rule) | Yes | Yes (2/2 runs) | Risk factors partly inferred from prevention text |

---

## Limitations of this investigation

- **Small sample:** 6 refusals, 3 controls and 2 citation errors. The
  patterns are clear, but they are not statistically established.
- **Content checks use keywords:** "term present" means a keyword search
  matched. It does not mean a human confirmed that the passage fully
  answers the question.
- **Generation varies:** generation was reproduced only twice per
  question. Temperature 0.1 is low but not deterministic.
- **No out-of-scope questions:** the team's 30-question set has none, so
  the safety cost of any change (wrongly accepting questions the corpus
  doesn't cover) cannot be measured with this data.
- **Database history:** Q01-Q21 of the original evaluation ran against the
  original database before the working copy existed. The investigation
  itself used only the working copy, which is byte-identical.

## Recommendations

Ordered by measured impact. None of these has been implemented. Each needs
approval and must be evaluated against the baseline.

1. **Fix aspect coverage (Stage D). This addresses 3 of the 6 false
   refusals: Q09, Q13 and Q26.**
   - Build aspect queries from a clean topic instead of the leftover
     words of the whole question. One option is to use the passage's
     `disease` metadata, for example "Treatment of Low back pain" instead
     of "Treatment of difference between specific non-specific low back
     pain role rehabilitation play".
   - Do not turn strongly relevant passages into an INSUFFICIENT refusal.
     When passages pass the full-question relevance test but no aspect is
     confirmed, return PARTIAL with those passages. The prompt already
     tells the model to state what is missing.
   - Optionally, extend the aspect patterns (for example interventions,
     rehabilitation, classification, monitoring) and stop using "improve
     symptoms" as a symptoms trigger.
   - Acceptance criteria: Q09, Q13 and Q26 are answered; Q03, Q08 and Q14
     are unchanged; no out-of-scope question is accepted (see 3).

2. **Do not lower the MedCPT threshold yet. This affects the other 3:
   Q04, Q15 and Q29.**
   - Q15 and Q29 would need about 1.5, which leaves only a 0.1 margin
     above the known out-of-scope dosage pair (1.4).
   - Q04 would need about -0.8. Its evidence is genuinely weak: HbA1c is
     mentioned but not explained.
   - Better options to evaluate:
     - split two-part questions and score each part separately (this is
       close to the "multi-query" Excellent item);
     - use the aspect fixes from point 1, so that "rehabilitation" and
       "classification" questions are no longer treated as general.

3. **Build a validation set with out-of-scope questions before changing
   any threshold (team decision).** The team's 30 questions are all
   answerable, so they cannot show whether a change makes the system
   accept questions it should refuse. A small, clearly labelled set of
   about 10 questions on diseases outside the corpus is needed to report
   false positives and the correct refusal rate.

4. **Citation errors: improve generation, keep the validator strict.**
   - Repeat the citation rule and an example answer in the user message,
     next to the evidence.
   - Optionally allow **one** automatic retry when the answer has no
     citation, and record that a retry happened.
   - Do **not** relax the validator: Q20 shows that an uncited answer can
     contain unsupported claims.
   - Acceptance criteria: Q20 and Q28 produce cited answers in repeated
     runs; the other 22 answers do not lose citations.

5. **Improve evaluation logging (audit bug B2).** Save the validation
   `outcome`, the per-passage scores and, on a citation failure, the raw
   model output in the evaluation results. Without this, the analysis
   above needed a separate script.

**Proposed next implementation task:** recommendation 1 (the Stage D
aspect-coverage fix), together with recommendation 5 (logging). These can
be evaluated on the 9 questions investigated here before running the full
30 again. Recommendation 3 should be decided by the team in parallel.

---

# Task 2.3: Aspect-coverage fix and evaluation logging

- **Date:** 2026-12-06
- **Status:** approved by the user and implemented incrementally. Both
  thresholds are unchanged: distance 0.6 and MedCPT 2.0.

## Design, written before coding

### Responsible functions (all in `src/validation/aspects.py`)

| Function | Role | Problem found in Phase 2 |
|---|---|---|
| `detect_aspects(question)` | Regex patterns decide which aspects a question asks about | Missing vocabulary: rehabilitation, monitoring, classification, daily life, physical activity and "interventions" are not recognised. "improve symptoms" is wrongly read as a symptoms question |
| `aspect_query(question, aspect)` | Builds the query MedCPT scores for one aspect | Builds it by **deleting** aspect words and stop words from the whole question, so leftovers of the other question parts end up in the query |
| `passage_mentions_aspect(text, aspect)` | Cue-word check: a necessary condition for aspect support | No cues exist for the missing aspects |

`validate_evidence` in `validator.py` calls these three functions. Its
decision rules are correct and **are not changed**:
- a passage supports an aspect only if it has a cue word *and* its
  aspect-query MedCPT score is ≥ 2.0;
- some aspects supported -> PARTIAL;
- none supported -> INSUFFICIENT.

### Why Q09, Q13 and Q26 produced broken queries

`aspect_query` removes every aspect word and stop word and keeps the rest
of the question, then adds "<Aspect> of" at the front. In a two-part
question, the rest includes words from the *other* part. Example: "What
are the major causes or risk factors for COPD, and which interventions can
improve symptoms and quality of life?" became "Causes of major COPD
interventions improve quality life". MedCPT scored these broken phrases
between -16 and +1.

### Why Q04, Q15 and Q29 were treated as general questions

None of their aspect words is in the patterns: "measure", "monitoring",
"classified", "daily activities", "physical activity", "rehabilitation".
With no aspect detected, the only test is the full-question score, which
was below 2.0 for every passage.

### Proposed solution

1. **Topic from a disease lexicon, not from leftover words.**
   - A new module, `src/validation/topics.py`, lists the corpus's disease
     names and their common aliases (for example "COPD", "hepatitis C",
     "type 1 diabetes", "epileptic seizures", "low back pain").
   - `find_topics(question)` returns the disease phrases exactly as they
     are written *in the question*, which keeps the disease context.
   - The topic is never taken from the passage being judged, because that
     would let a passage confirm itself.
   - The lexicon only shapes the query text. It never accepts evidence by
     itself.

2. **A fixed, readable query template per aspect.** For example:
   - "Treatment of {topic}"
   - "Classification and types of {topic}"
   - "Rehabilitation for {topic}"

   If the question names no known disease (for example an out-of-scope
   disease), the query is "<Aspect>: <full original question>". Nothing
   is deleted, so MedCPT still sees the real question.

3. **Better aspect detection, still rule-based, explainable and run on
   CPU.**
   - New aspects: `rehabilitation`, `monitoring`, `classification`,
     `daily_life` and `lifestyle`, each with question patterns and passage
     cue words.
   - "interventions" is added to treatment, and "measure" to diagnosis.
   - **Phrase rules** run first and mask their text. A phrase such as
     "improve symptoms and quality of life" counts as *treatment*, so the
     words "symptoms" and "quality of life" inside it no longer trigger
     other aspects.
   - Multiple aspects are still detected in order of appearance.

4. **Unchanged safety rules.**
   - Distance 0.6 and MedCPT 2.0 stay as they are.
   - The cue-word requirement stays.
   - A high full-question score alone still never confirms an aspect.
   - Zero confirmed aspects still means INSUFFICIENT; some confirmed
     aspects means PARTIAL.

### Evaluation logging

- `run_evaluation.py` gains:
  - `--ids`, to run a subset of questions;
  - `--run-name`.
- Every run writes to its own folder, `eval/results/runs/<run-name>/`, so
  earlier results are never overwritten. The existing
  `eval/results/eval_llama3.1_8b.*` baseline is left untouched.
- Each record adds:
  - the validation outcome code;
  - detected, covered and missing aspects, and the aspect queries;
  - for every retrieved passage: disease, distance, MedCPT scores, kept or
    rejected, and the rejection reason;
  - the citation-check result (passed / no citation / unknown IDs / not
    applicable);
  - error details.
- Recording the raw model output on a citation failure would require
  changing `generate_answer`, which this task excludes, so it is not
  added.

### Files to change

- `src/validation/aspects.py`
- `src/validation/topics.py` (new)
- `eval/run_evaluation.py`
- `eval/investigate_refusals.py` (adds an `--output` option, so the
  "before" file is kept)
- `tests/test_validation.py`, updated for the new query format and new
  aspects
- `tests/test_topics.py` (new)
- documentation

`validator.py`, the generation code, both thresholds and the database are
not changed.

---

## Task 2.3 results: aspect-coverage fix and evaluation logging

- **Date:** 2026-12-06
- **Run:** `eval/results/runs/task2.3_aspect_fix_9q/` (full pipeline with
  llama3.1:8b, top-5, working copy `data/chroma_db_work`). Run log:
  `eval/results/run_log_task2.3.txt`.
- **Validation-only check:** `eval/results/refusal_investigation_after_aspect_fix.json`
  (the Phase 2 "before" file `refusal_investigation.json` is kept).
- **Thresholds:** distance 0.6 and MedCPT 2.0, unchanged.
- **Original database:** SHA-256 checksums of all 6 files match before and
  after the run.

### Before / after (9 questions)

"Before" is the 30-question baseline `eval/results/eval_llama3.1_8b.jsonl`.
Body citations are the `[S#]` IDs in the answer text, not the appended
Sources list (see the metric correction below).

| Question | Before | After | Covered | Missing | Kept | Body citations |
|---|---|---|---|---|---|---|
| Q04 | refused, INSUFFICIENT | refused, INSUFFICIENT | - | diagnosis, monitoring | 0/5 | - |
| Q09 | refused, INSUFFICIENT | generated, SUFFICIENT | causes, risk factors, treatment | - | 3/5 | S1-S3 |
| Q13 | refused, INSUFFICIENT | generated, SUFFICIENT | transmission, treatment, prognosis | - | 5/5 | S1-S4 |
| Q15 | refused, INSUFFICIENT | generated, PARTIAL | daily life | classification | 1/5 | S1 |
| Q26 | refused, INSUFFICIENT | generated, SUFFICIENT | classification, rehabilitation, treatment | - | 5/5 | S1-S3 |
| Q29 | refused, INSUFFICIENT | generated, PARTIAL | rehabilitation | lifestyle | 2/5 | S1, S2 |
| Q03 (control) | generated, SUFFICIENT | generated, SUFFICIENT | diagnosis, lifestyle, treatment | - | 4/5 (was 2) | S1, S3, S4 |
| Q08 (control) | generated, SUFFICIENT | generated, SUFFICIENT | treatment | - | 4/5 (was 1) | S2-S4 |
| Q14 (control) | generated, SUFFICIENT | generated, SUFFICIENT | prevention | - | 4/5 (was 3) | S1, S2, S4 |

All 8 generated answers passed the citation check, there were no errors,
and context precision (metadata) is 1.00.

### Success criteria

- **Q09, Q13 and Q26 are no longer rejected because of malformed queries.**
  Met. The queries are now, for example, "Causes of COPD" and "Treatment of
  COPD" instead of word fragments.
- **Q04, Q15 and Q29 are evaluated without lowering thresholds.** Met.
  - Q15 and Q29 are PARTIAL. One aspect is supported; the other is honestly
    reported as missing.
  - Q04 stays INSUFFICIENT. Both aspects are now detected, but every aspect
    score is negative (best −1.59). The retrieved passages mention HbA1c
    but do not explain why it is useful, so refusing is the safe outcome.
    This is an evidence gap, not a system failure.
- **Controls do not regress.** Met. All three are still answered and keep
  more passages than before.
- **No unsupported evidence accepted.** Not fully met. Q26 keeps a PubMed
  reference-list chunk (rank 5, `PubMed_..._Low back pain.pdf_page19_chunk2`,
  treatment score 4.75) because journal titles in the list match the
  aspect query. The model was given it but did not cite it. The
  validation-only check shows the same for Q28. A bibliography filter is a
  separate decision (about 280 of 1,424 chunks look like reference lists,
  with some false positives) and was not added in this task.

### Answer-level observations (not fixed in this task)

- **Q15:** the answer states how seizures are classified, citing S1. S1
  does contain that text (classification score 1.94, just under 2.0), but
  the answer does not say that this aspect was only weakly supported.
- **Q29:** the answer does not say that the lifestyle/physical-activity
  aspect was unsupported. It also adds an unprompted note about children,
  who the question does not mention.
- A PARTIAL answer should name its missing aspects. That is a
  prompt/generation change for the citation-improvement task.

### Metric correction: cited sources per answer

`run_evaluation.py` used to count citations over the whole answer,
including the "Sources:" list that the generator appends with every
evidence passage. `cited_ids` therefore always equalled the number of
validated passages.

- The baseline's "2.86 cited sources per answer" is really **2.23**
  citations in the answer text (49 citations over 22 answers).
- In this run, the summary file's `mean_cited_sources` of 3.50 is really
  **2.75** in the answer text.
- The script now counts only the answer text (`body_citation_ids`). The
  generator's citation check was always correct: it runs on the answer
  before the Sources list is appended.
- Saved results were not rewritten. The corrected figures above were
  computed from the saved answers.

### Limitations

- Aspect detection and the disease lexicon are rule-based. Phrasings or
  diseases outside them fall back to "<Aspect>: <full question>".
- Q20 is now detected as a classification question. Three strongly
  relevant passages are rejected as `supports_no_requested_aspect`
  (validation-only check). It is still SUFFICIENT, but keeps fewer
  passages.
- Only 9 questions were run with generation. The other 21 have not been
  re-evaluated.
- `ragas_evaluation.py` still reads `eval/results/eval_<model>.jsonl`, not
  the run folders.

---

## Task 2.4 design: citation and PARTIAL wording

### What the inspection found

- **`prompt.py`**
  - The system prompt already asks for a citation after every claim.
  - It gives only "[S1]" as an example, with no full example answer.
  - The user prompt passes the evidence status only. For a PARTIAL answer,
    the model is never told *which* aspects are supported or missing, so it
    cannot reliably say what is missing. This is what Q15 and Q29 showed.
- **`generator.py` (citation validator)**
  - It rejects an answer with no `[S#]` citation, or with an unknown ID.
  - There is no retry: one uncited answer means a system error. This is
    what happened to Q20 and Q28 in 4 out of 4 runs.
  - It checks that at least one citation exists, not that every claim has
    one.
- **Formatting:** the generator appends a "Sources:" list. The app shows
  the evidence status, the covered and missing aspects, and a fixed
  medical disclaimer (`app.py`). The disclaimer is shown in the UI, not in
  the answer text.

### Changes

1. **Prompt (citations).**
   - The system prompt gets numbered rules and a short format example. The
     example uses placeholder content, so the model cannot copy medical
     facts from it.
   - Every sentence or bullet that states a medical fact must end with a
     citation.
   - A claim that no passage supports must be left out, not cited anyway.
2. **Prompt (PARTIAL).**
   - The generator receives the covered and missing aspect labels from
     validation.
   - For PARTIAL, the user prompt lists them and tells the model to answer
     only the supported parts. It must not answer the missing parts, even
     if a passage seems to touch on them, because validation found no
     passage that supports them.
3. **Deterministic missing-aspect notice.**
   - For PARTIAL answers with missing aspects, the application, not the
     model, adds a fixed line before the Sources list: "Not answered from
     the available documents: <aspects>."
   - The statement therefore always appears and always matches validation.
     The model is asked not to write its own version, to avoid
     duplication.
4. **One controlled retry.**
   - It runs only if the answer fails the citation check (no citation, or
     an unknown ID).
   - The model sees its rejected answer and the exact reason. It is asked
     to rewrite using only the passages, with a citation after every
     claim, and to *delete* any claim no passage supports.
   - The retry passes through the same unchanged validator. If it fails
     too, the result is an error, as before.
   - `GenerationResult` records the number of attempts and the first
     attempt's error and output, so retried answers can be reviewed.
5. **No change to:**
   - the validator rules;
   - INSUFFICIENT handling (still a fixed refusal, with no model call);
   - thresholds, retrieval and the database.
6. **Evaluation.**
   - `run_evaluation.py` records the generation attempts and the first
     error.
   - It also records a measurement-only count of answer sentences or
     bullets with no citation. Rejecting on that count would be a new
     validator rule, so it is reported, not enforced.

## Task 2.4 results: citation and PARTIAL wording

- **Date:** 2026-12-06
- **Run:** `eval/results/runs/task2.4_citation_partial_11q/` (llama3.1:8b,
  top-5, working copy). Log: `eval/results/run_log_task2.4.txt`.
- **Thresholds and validation:** unchanged. The validation results are
  identical to Task 2.3 (same statuses, same passages kept).
- **Original database:** checksums of all 6 files match before and after.

### Before / after (11 questions)

"Before" for Q20 and Q28 is the 30-question baseline, plus the Phase 2
reproduction (no citation in 4 out of 4 runs). For the other 9 questions,
"before" is the Task 2.3 run. Citations are counted in the answer text
only.

| Question | Before | After | Attempts | Body citations | Missing-aspect line |
|---|---|---|---|---|---|
| Q20 | error, no citation | generated, SUFFICIENT | 1 | S1 | - |
| Q28 | error, no citation | generated, SUFFICIENT | 1 | S1, S2, S4 | - |
| Q04 | refused, INSUFFICIENT | refused, INSUFFICIENT | 0 | - | - |
| Q09 | generated | generated | 1 | S1, S2 | - |
| Q13 | generated | generated | 1 | S1, S2, S4 | - |
| Q15 | generated, PARTIAL; answered classification anyway | generated, PARTIAL; classification not answered | 1 | S1 | Classification |
| Q26 | generated | generated | 1 | S1-S3 | - |
| Q29 | generated, PARTIAL; no statement of the missing part | generated, PARTIAL | 1 | S1, S2 | Lifestyle and physical activity |
| Q03, Q08, Q14 | generated | generated | 1 | 3, 3, 4 IDs | - |

- 10 of 11 questions answered, 0 citation failures and 0 errors. Q04 is
  still correctly refused.
- **Retry:** never needed in this run. Every answer passed the citation
  check on the first attempt, including Q20 and Q28, which failed in all 5
  earlier attempts. The improvement comes from the new prompt rules and the
  format example. The retry path is covered by unit tests only.
- **Uncited statements:** 0 in all 10 answers, by the new measurement-only
  check. Every sentence or bullet carries a citation, including Q28's 15
  sub-bullets.
- **Spot check of support** (passage text read from the working copy):
  - Q20: "DIG FAST", 7 days for mania versus 4 for hypomania, and
    "hypomania does not cause marked disruption" are all in S1.
  - Q28: smoking, obesity, genetics, female sex, air pollution, surgery and
    nutrition each appear in the passage cited for them.
  - Q29: "not a political priority … under-resourced" and "two-thirds" are
    in the cited passages.
  - No claim checked was unsupported. This is a spot check, not a full
    faithfulness measurement (RAGAS is still pending).
- **Bibliography chunk:** Q26 S5 and Q28 S5 were again given to the model,
  and neither was cited.

### Remaining quality issues

- **Q29:** the answer avoids the unsupported physical-activity part, as
  required. But its rehabilitation bullets describe unmet needs and
  under-resourcing rather than *how* rehabilitation helps. The claims are
  supported but only partly answer the question. The Task 2.3 answer was
  more on-topic but included physical-activity content without support.
- **Q20:** the answer contrasts mania with hypomania. It says little about
  how they differ from *depressive* episodes, which the question asks.
- Both are answer-relevance limits of the evidence and the 8B model, not
  citation failures. The planned RAGAS and human scoring should measure
  them.
- The generator does not verify that the model kept to the supported
  aspects. The prompt asks it to, and the fixed line states the gap
  either way.
- The medical disclaimer is still shown by the app (`app.py`), not in the
  answer text.

## Task 2.5 results: full 30-question evaluation

Run `eval/results/runs/task2.5_full30_20261206/` (llama3.1:8b, top-5,
distance 0.6, MedCPT 2.0, temperature 0.1, 400 tokens). The run used the
working copy `data/chroma_db_work` (recorded in `run_config.json`); the
SHA-256 checksums of the six original `data/chroma_db/` files matched
before the run, after the run and after the analysis. Log:
`eval/results/run_log_task2.5.txt`. The baseline is
`eval/results/eval_llama3.1_8b.*` (Task 3.2, before Tasks 2.3 and 2.4).
All 30 team questions (Q01-Q30) ran exactly once.

### Headline metrics

| Metric | Baseline | Task 2.5 |
|---|---|---|
| Answered (generated) | 22 / 30 | 28 / 30 |
| - of which PARTIAL | 0 | 2 (Q15, Q29) |
| Refused (INSUFFICIENT) | 6 | 2 (Q04, Q16) |
| False refusal rate (all 30 answerable) | 0.20 | 0.07 |
| System errors | 2 (Q20, Q28, no citation) | 0 |
| Citation failures | 2 | 0 |
| Answers needing the citation retry | n/a | 0 |
| Answers with at least one uncited sentence | not measured | 4 (Q07, Q18, Q19, Q30) |
| Retrieval hit@5 | 1.00 | 1.00 |
| Context precision (validated passages from the expected disease) | 1.00 (24 questions) | 0.975 (28 questions) |
| Validated passages per question | 2.37 | 3.23 |
| Body citations per answer | 2.23 (the reported 2.86 counted the Sources list) | 2.39 |
| Mean time per question | 230 s | 255 s (median 239 s, max 522 s Q07) |
| Total run time | 1.92 h | 2.13 h |

The time increase comes from answering 6 more questions (generation is
about 270 s per answer, a refusal under 30 s), not from slower generation.

Validation decisions over all 150 retrieved passages: 97 kept, 34
rejected as not relevant (MedCPT question score below 2.0), 19 rejected as
supporting no requested aspect. Outcomes: 23 all aspects supported, 3
general questions (no aspect detected: Q07, Q22, Q23), 2 partial, 1 no
relevant passage (Q04), 1 no requested aspect supported (Q16).

### Improvements

- **False refusals: 6 to 2.** Q09, Q13 and Q26 are now SUFFICIENT and
  Q15 and Q29 are PARTIAL. The answers to Q09, Q13 and Q26 were checked
  against their cited passages and are supported.
- **System errors: 2 to 0.** Q20 and Q28 pass the citation check on the
  first attempt; no answer needed the retry.
- **PARTIAL handling works as designed.** Q15 answers only the
  daily-life part, and Q29 only the rehabilitation part. Both end with
  the fixed "Not answered from the available documents" line. Neither
  answers the missing aspect.
- **Q04 is still refused, which is correct.** The retrieved passages
  mention HbA1c but do not explain what it measures.

### Regressions and failures

These are not offset by the higher answer rate.

1. **Q16 (multiple sclerosis forms): new false refusal.**
   - The baseline gave a correct, cited answer: RRMS, SPMS, PPMS, from the
     WHO passage.
   - Task 2.3 added the `classification` aspect. Its query, "Classification
     and types of multiple sclerosis", scores -7.06 against the very WHO
     passage that lists the clinical forms, and 1.84 (below 2.0) against
     the PubMed passage. Both passages pass the question-level check
     (6.33 and 3.73), but they are rejected as supporting no requested
     aspect, so the outcome is INSUFFICIENT.
   - The answerable count goes from 22 to 28, not 22 to 29.
   - This is the same aspect-query wording problem as Q04/Q15. "Clinical
     forms" is not matched by "classification and types".
2. **Q05 (type 2 diabetes thresholds): medically wrong, and slightly
   worse than the baseline.**
   - The answer gives "FPG < 126 mg/dL" and "HbA1c 5.7 to < 6.5 %" as the
     diagnostic cut-offs. In the cited passage (a flattened table) these
     are the increased-risk (prediabetes) ranges. The diagnostic
     thresholds are FPG >= 126 mg/dL and HbA1c >= 6.5 %.
   - The baseline already made the FPG error but had HbA1c >= 6.5 %
     right.
   - The citation check passed because the numbers do appear in the
     passage. This is the clearest example that a passed citation check
     does not mean the claim is correct.
3. **Q21 (depression treatment): partly off-topic, worse than the
   baseline.**
   - A bipolar-disorder passage (bipolar depression: lithium, quetiapine,
     lurasidone) was kept, with a treatment aspect score of 5.19, and is
     cited first. Half of the answer is about bipolar depression.
   - The baseline answer was depression-specific and structured by
     severity.
   - Context precision for Q21 is 0.5.
4. **Q22 (PTSD factors): lost the direction of an effect.**
   - The new answer lists "Receiving social support" among factors without
     saying that it reduces risk; the passage says it does.
   - The baseline stated it correctly. It also omits "women are more
     likely", which is in the passage.
5. **Q27 (osteoarthritis): overstated claim.**
   - It lists glucosamine, chondroitin and ASU as interventions that "help
     preserve mobility".
   - The cited passage says their effects "remain controversial", and the
     other cited passage (WHO) says most guidelines find glucosamine not
     effective. The answer drops the hedge and ignores the conflict.

### Answer-quality review (all 28 answers read)

| Check | Result |
|---|---|
| Answer addresses the question | 23 fully; 5 partly: Q20, Q21, Q29, plus Q08 and Q10 with padding |
| Every medical claim cited | 26 of 28. Q18 has one uncited claim (distinguishes migraine from tension-type and cluster headache, not in the passages). Q30's three uncited bullets are supported by S1 but the citation was placed on other bullets. Q07 and Q19 uncited sentences are hedging notes, not claims. |
| Cited passages support the claims | Spot-checked claims in Q01, Q03, Q09, Q10, Q12, Q13, Q14, Q20, Q23, Q26, Q28, Q29, Q30 appear in their cited passages. Wrong or misleading: Q05 (thresholds), Q27 (glucosamine), Q22 (direction). |
| PARTIAL answers name the missing information | Yes, both (Q15: Classification; Q29: Lifestyle and physical activity) |
| Model answers unsupported aspects despite PARTIAL | No, in either PARTIAL answer |

**Q20 (bipolar: mania/hypomania vs depressive episodes).**
- Every claim is supported by S1: DIG FAST, 7 vs 4 days, severe
  impairment or psychosis or hospitalisation in mania.
- But the answer compares mania with hypomania. It never describes
  depressive episodes, which is the second half of the question.
- The passage mentions a major depressive episode only in the definition
  of bipolar 2, so the evidence itself is thin on that half.
- The validator marked the question SUFFICIENT because its only detected
  aspect is `classification`. It does not detect "depressive episodes" as
  a separate requirement.
- Result: a grounded but incomplete answer, with no warning to the user.

**Q29 (physical activity and rehabilitation for musculoskeletal health).**
- Every claim is supported by S1/S2, and physical activity is correctly
  reported as not answered.
- The "rehabilitation" part does not answer how rehabilitation helps. It
  says that rehabilitation is under-resourced and that musculoskeletal
  conditions drive rehabilitation need.
- S2's rehabilitation aspect score is high (14.2) because the passage is
  about rehabilitation. It is not about rehabilitation's benefit.
  Aspect coverage measures topic match, not whether the passage answers
  the question.

### Interpretation

- **What is fixed.** The fixes from Tasks 2.3 and 2.4 removed the
  failures they targeted: 4 of 6 false refusals answered fully or
  partially, plus Q09, and both citation errors. No unsupported aspect
  was answered in the PARTIAL cases.
- **New false refusal.** The classification aspect introduced one new
  false refusal (Q16).
- **Gaps that remain.** The remaining problems are not refusals. They are
  answer correctness and relevance:
  - misreading a flattened table (Q05);
  - an off-disease passage (Q21);
  - lost qualifiers (Q22, Q27);
  - incomplete coverage that the aspect rules do not detect (Q20, Q29).
- **What the automatic metrics miss.** None of these are caught by the
  citation check or by context precision. They need a semantic check:
  RAGAS faithfulness for supported claims, plus answer relevance or human
  scoring.

### Limitations of this evaluation

- One run, one model, temperature 0.1: small run-to-run differences are
  possible.
- The quality review is one reviewer's reading. Claims were spot-checked
  against the cited passages, not all claims in all answers.
- The question set has no out-of-scope questions, so correct refusals
  cannot be measured.
- Baseline context precision is over 24 questions with validated
  passages, the new value over 28, so they are not strictly comparable.

## Task 2.6: medical answer quality and evidence interpretation

**Goal:** fix the medically incorrect, incomplete and off-topic answers
found in Task 2.5. The priority is correctness, not answer rate.

- **Constraints kept:** thresholds 0.6 and 2.0 unchanged, working copy
  only, no bibliography filter, no new questions, no full evaluation, no
  commit.
- **Focused run:** `eval/results/runs/task2.6_quality_12q/` (log
  `eval/results/run_log_task2.6.txt`). It covers the six target questions
  plus six controls: Q04 (correct refusal), Q09, Q15 (PARTIAL), Q18
  (classification), Q26 and Q29 (PARTIAL).
- **Database:** original checksums 6/6 OK before and after the run and
  after the analysis.

### Root causes

**Q05 (type 2 diabetes thresholds).**
- **Extraction and chunking (offline pipeline).** The tables of the
  guideline PDF are flattened into running text. Row labels are separated
  from their values.
  - In `page11_chunk1` the chunk starts with "2 FPG: < 126 mg/dL ... 2-hour
    plasma glucose: 140–199 mg/dL", which is the end of the
    impaired-glucose-tolerance row of eTable 2 (increased risk). It is
    followed immediately by the caption "eTABLE 3 Laboratory parameters for
    the diagnosis of type 2 diabetes". The numbers therefore look like they
    belong to the diagnosis table.
  - The clean sources of the diagnostic thresholds are:
    - the abstract, `page1_chunk0`: "fasting plasma glucose ≥ 126 mg/dL,
      HbA1c ≥ 6.5 % ... casual plasma glucose ≥ 200 mg/dL";
    - Table 1, `page3_chunk3`: "No diabetes / Increased risk / Diabetes"
      rows.
- **Retrieval.** `page1_chunk0` ranks 9th and `page3_chunk3` is not in the
  top 10 (BGE-M3, cosine), so neither reaches validation at top-5.
  `page1_chunk1` (rank 4) starts mid-sentence after "≥ 126 mg/" and holds
  only the HbA1c ≥ 6.5 % part. Validation rejected it as supporting no
  requested aspect (diagnosis score -2.26; the chunk is mostly about
  pharmacotherapy and author affiliations).
- **Generation.** With only the two eTable fragments and the flowchart
  passage, the model assigned the increased-risk values to "diagnosis". It
  ignored the explicit label "Laboratory values in the range of increased
  risk" in S3.
- **Conclusion.** The error is produced by extraction, chunking, retrieval
  and interpretation together. The two upstream stages (extraction,
  chunking) are in the offline pipeline, which this task may not change.

**Q16 (MS clinical forms, false refusal).**
- The classification aspect query "Classification and types of multiple
  sclerosis" scored -7.06 against the WHO passage that lists CIS, RRMS,
  SPMS and PPMS.
- MedCPT does not match "classification" with a passage that says "MS can
  present in a variety of ways including ...".

**Q20 (mania/hypomania vs depressive episodes).**
- The WHO passage that describes depressive episodes (rank 2, question
  score 9.46) is rejected because its classification aspect score is
  -1.77.
- Of eleven query wordings tried, the best reached only 1.67 for this
  passage. Accepting it would need a lower threshold or a rule that
  accepts passages without aspect support, and the task excludes both.

**Q21 (depression treatment).**
- A bipolar-disorder passage on "acute depressive episodes" passes both
  checks: question score 3.77, treatment score 5.19. The passage is about
  treating depression, but within bipolar disorder.
- The model saw only passage text, not which document it came from.

**Q22 (PTSD) and Q27 (osteoarthritis).**
- The passages state the direction (social support reduces risk) and the
  uncertainty (effects "remain controversial"; most guidelines find
  glucosamine "not effective").
- The model dropped them. This is a generation problem only.

### Changes

1. **System prompt** (`src/generation/prompt.py`): new evidence
   interpretation rules 6-10.
   - Rule 6: keep the direction of every effect, and never list a
     protective factor as a risk factor.
   - Rule 7: keep the strength of evidence (controversial, unproven, not
     effective) and report disagreements with both citations.
   - Rule 8: state a number only with the category the passage explicitly
     assigns to it, and warn that passage text may come from flattened
     tables.
   - Rule 9: use a passage only for the condition it is about.
   - Rule 10: answer every part of the question, and state uncovered parts
     with "The available documents do not describe ...", without a
     citation.
   - The PARTIAL instruction now says not to write a note about the listed
     unsupported aspects, since the application adds it, which keeps it
     consistent with rule 10.
2. **Evidence labels** (`src/generation/generator.py`, `build_user_prompt`).
   Each passage is shown with its document, for example
   `[S1] (document: Bipolar disorder (PubMed)) "..."`, built from the
   chunk metadata (`disease`, `source_type`).
3. **Classification query by phrasing** (`src/validation/aspects.py`,
   `_PHRASED_TEMPLATES`).
   - Questions asking for the "forms", "types", "kinds" or "subtypes" of a
     disease now use "Clinical forms and types of {topic}". Only Q16 among
     the 30 questions uses this wording.
   - Questions phrased with "classified", "distinguish" or "difference
     between" keep "Classification and types of {topic}". A blanket change
     would also have accepted epilepsy passages that do not describe seizure
     types (scores 5.4-6.4), turning Q15's honest PARTIAL into a false
     SUFFICIENT.
   - Probe scores for "Clinical forms and types of multiple sclerosis":
     3.73 for the WHO passage and 3.77 for the PubMed passage (before: -7.06
     and 1.84).
4. **Regression checks** (`eval/answer_checks.py`).
   - One pattern check per target question (Q05, Q16, Q20, Q21, Q22, Q27),
     each encoding the exact Task 2.5 error.
   - `ungrounded_numbers()` reports numbers in a cited line that the cited
     passages do not contain, with the comparator: "< 126" does not support
     "≥ 126".
5. **Evaluation logging** (`eval/run_evaluation.py`). Gap sentences ("The
   available documents do not ...") are recorded as `gap_statements` and
   not counted as uncited statements.
6. **Tests** (`tests/test_answer_quality.py`, 24 tests).
   - Each check catches the recorded Task 2.5 answer and accepts a faithful
     answer from the same passages.
   - Further tests cover the prompt rules, the document labels, the
     classification query routing and the number-grounding check.

### Before / after (Task 2.5 -> Task 2.6, same questions)

| Question | Task 2.5 | Task 2.6 | Result |
|---|---|---|---|
| Q05 | Increased-risk ranges given as diagnostic cut-offs | Correct three-category structure (no diabetes / increased risk / diabetes). But "Diabetes: ≥ 126 mg/dL [S1]" and "≥ 6.5 % [S3]" are **not in the cited passages**: the model supplied correct values from its own knowledge. The HbA1c increased-risk range is mislabelled "impaired glucose tolerance". | **Medical error removed, grounding failure introduced.** Not acceptable yet. |
| Q16 | Refused | Answered: CIS, RRMS, SPMS, PPMS, all from S1. The relapse/progression sentence adds "sudden onset", which is not in the passage. | **Fixed** (minor inferred wording) |
| Q20 | Mania vs hypomania only | Unchanged; no gap sentence despite rule 10 | **Not fixed** |
| Q21 | Half the answer on bipolar depression | Bipolar treatment now labelled "for bipolar depression" and separated from "unipolar depression", but still included | **Not fixed** (less misleading) |
| Q22 | Social support without direction; women omitted | "Receiving social support ... can reduce the risk" is correct and women are added. It also adds "Lack of social support [S1]", which the passage does not state, and "cultural factors" that concern how PTSD is expressed, not its development | **Partly fixed** |
| Q27 | Glucosamine as an established benefit | Unchanged; neither the "controversial" hedge nor the WHO "not effective" statement is reported | **Not fixed** |

Pattern checks: Q05 and Q16 now pass; Q20, Q21, Q22 and Q27 still fail.
The number-grounding check fails Q05 in both runs:
- Task 2.6: unsupported "≥ 126", "≥ 7.0", "≥ 6.5" and "≥ 48".
- Task 2.5: "< 110" cited to S3 but found only in S2.

All other questions pass it.

**Controls (no regression found):**
- Q04 is still correctly refused.
- Q15 and Q29 are still PARTIAL with the missing-aspect line, and do not
  answer the missing aspect.
- Q09's additional risk factors (physical inactivity, poor nutrition,
  hypoxemia) are in S3.
- Q26 is unchanged in substance.
- Q18 is more complete: it now contrasts migraine with tension-type and
  cluster headache, with citations.
- No citation failures and no retries.

**Cost regression:**
- On the 10 questions answered in both runs, generation took 385 s on
  average instead of 261 s (+48 %).
- Answers are 158 words instead of 117, above the prompt's 120-word
  guideline. Q18 and Q26 took about 11 minutes each.

### Assessment

- **What the prompt rules did.** They removed the most dangerous error:
  prediabetes ranges given as diabetes thresholds. They also improved
  Q22's direction and Q18's completeness. Together with the query change
  they fixed Q16.
- **What they did not do.** llama3.1:8b does not reliably follow rules 7,
  9 and 10: Q27, Q21 and Q20 are unchanged. On Q05 it followed rule 8 by
  using categories, but filled in values that the passages do not contain.
- **Why this needs code, not more prompting.** Prompt instructions alone
  cannot guarantee these properties with this model. They need
  deterministic support:
  - for Q05, getting the explicit criteria chunks into the evidence, and a
    hard grounding check on numbers;
  - for Q21, passage filtering by disease;
  - for Q20 and Q27, semantic verification such as RAGAS faithfulness, or
    a different model.
- **What the checks can and cannot do.** They detect the six known errors
  and ungrounded numbers. They use patterns and can miss new wordings of
  the same error, so they do not replace human review or a faithfulness
  score.
