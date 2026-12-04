# Evaluation summary - llama3.1:8b

| Metric | Value |
|---|---|
| questions | 40 |
| answerable | 32 |
| out_of_scope | 8 |
| retrieval_hit_at_k | 1.00 |
| context_precision | 0.98 |
| answer_rate | 0.94 |
| partial_rate | 0.00 |
| false_refusal_rate | 0.00 |
| correct_refusal_rate | 1.00 |
| overall_refusal_rate | 0.20 |
| error_rate | 0.05 |
| mean_cited_sources | 3.17 |
| mean_seconds | 190.03 |

## Per question

| id | status | evidence | hit@k | ctx prec | cited |
|---|---|---|---|---|---|
| q01 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q02 | generated | SUFFICIENT | True | 1.00 | S1 S2 |
| q03 | generated | SUFFICIENT | True | 1.00 | S1 S2 |
| q04 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q05 | generated | SUFFICIENT | True | 0.50 | S1 S2 S3 S4 |
| q06 | generated | SUFFICIENT | True | 1.00 | S1 S2 |
| q07 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 |
| q08 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q09 | generated | SUFFICIENT | True | 1.00 | S1 S2 |
| q10 | generated | SUFFICIENT | True | 1.00 | S1 S2 |
| q11 | generated | SUFFICIENT | True | 1.00 | S1 |
| q12 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 |
| q13 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q14 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 S5 |
| q15 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 |
| q16 | error | SUFFICIENT | True | 1.00 |  |
| q17 | generated | SUFFICIENT | True | 1.00 | S1 |
| q18 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q19 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q20 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q21 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 |
| q22 | generated | SUFFICIENT | True | 1.00 | S1 S2 |
| q23 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 |
| q24 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 S5 |
| q25 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 |
| q26 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 S5 |
| q27 | error | SUFFICIENT | True | 1.00 |  |
| q28 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 |
| q29 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 |
| q30 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q31 | generated | SUFFICIENT | True | 1.00 | S1 S2 S3 S4 |
| q32 | generated | SUFFICIENT | True | 1.00 | S1 S2 |
| o01 | refused | INSUFFICIENT | n/a | n/a |  |
| o02 | refused | INSUFFICIENT | n/a | n/a |  |
| o03 | refused | INSUFFICIENT | n/a | n/a |  |
| o04 | refused | INSUFFICIENT | n/a | n/a |  |
| o05 | refused | INSUFFICIENT | n/a | n/a |  |
| o06 | refused | INSUFFICIENT | n/a | n/a |  |
| o07 | refused | INSUFFICIENT | n/a | n/a |  |
| o08 | refused | INSUFFICIENT | n/a | n/a |  |
