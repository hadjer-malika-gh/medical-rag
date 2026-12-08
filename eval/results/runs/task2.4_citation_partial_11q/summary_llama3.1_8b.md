# Evaluation summary - llama3.1:8b

| Metric | Value |
|---|---|
| questions | 11 |
| answerable | 11 |
| out_of_scope | 0 |
| retrieval_hit_at_k | 1.00 |
| context_precision | 1.00 |
| answer_rate | 0.91 |
| partial_rate | 0.18 |
| false_refusal_rate | 0.09 |
| correct_refusal_rate | n/a |
| overall_refusal_rate | 0.09 |
| error_rate | 0.00 |
| mean_cited_sources | 2.50 |
| mean_seconds | 335.76 |
| retried_answers | 0 |
| answers_with_uncited_statements | 0 |
| citation_failures | 0 |

## Per question

| id | status | evidence | outcome | covered | missing | kept | citation | attempts | uncited | hit@k | ctx prec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q20 | generated | SUFFICIENT | all_requested_aspects_supported | classification | - | 2/5 | passed | 1 | 0 | True | 1.00 |
| Q28 | generated | SUFFICIENT | all_requested_aspects_supported | treatment rehabilitation | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q04 | refused | INSUFFICIENT | no_relevant_passage | - | diagnosis monitoring | 0/5 | not_applicable | 0 | 0 | True | n/a |
| Q09 | generated | SUFFICIENT | all_requested_aspects_supported | causes risk_factors treatment | - | 3/5 | passed | 1 | 0 | True | 1.00 |
| Q13 | generated | SUFFICIENT | all_requested_aspects_supported | transmission treatment prognosis | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q15 | generated | PARTIAL | some_requested_aspects_supported | daily_life | classification | 1/5 | passed | 1 | 0 | True | 1.00 |
| Q26 | generated | SUFFICIENT | all_requested_aspects_supported | classification rehabilitation treatment | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q29 | generated | PARTIAL | some_requested_aspects_supported | rehabilitation | lifestyle | 2/5 | passed | 1 | 0 | True | 1.00 |
| Q03 | generated | SUFFICIENT | all_requested_aspects_supported | diagnosis lifestyle treatment | - | 4/5 | passed | 1 | 0 | True | 1.00 |
| Q08 | generated | SUFFICIENT | all_requested_aspects_supported | treatment | - | 4/5 | passed | 1 | 0 | True | 1.00 |
| Q14 | generated | SUFFICIENT | all_requested_aspects_supported | prevention | - | 4/5 | passed | 1 | 0 | True | 1.00 |
