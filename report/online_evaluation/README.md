# STETHOSCOPE: Online LLM Evaluation report (LaTeX)

## Files

| File | Content |
|---|---|
| `main.tex` | The full report |
| `references.bib` | The bibliography (BibTeX, style `unsrturl`) |
| `figures/architecture.tex` | TikZ diagram: the shared pipeline and the two generators |
| `figures/workflow.tex` | TikZ diagram: the comparison workflow |
| `figures/faithfulness_difference.tex` | pgfplots chart: the Faithfulness difference for each question |
| `figures/context_precision.tex` | pgfplots chart: the shared Context Precision for each question |
| `figures/faithfulness_comparison.png` | The chart produced by the evaluation notebook |

## Compile on Overleaf

1. Zip the `online_evaluation` folder. On Overleaf, choose **New Project → Upload Project** and upload the zip.
2. In **Menu**, set the compiler to **pdfLaTeX** and the main document to `main.tex`.
3. Click **Recompile**. Overleaf runs pdfLaTeX, BibTeX and pdfLaTeX again. This fills in the bibliography, the table of contents and the lists of figures, tables and listings.

## Before you submit

- At the top of `main.tex`, fill in `\studentname`, `\colleaguename` and `\submissiondate`.
- The human evaluation (1–5) was not performed, and the report says so. If you collect human ratings, add them to Table "Comparison of the two generation models".
