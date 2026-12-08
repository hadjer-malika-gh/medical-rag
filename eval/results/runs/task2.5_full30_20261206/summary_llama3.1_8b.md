# Evaluation summary - llama3.1:8b

| Metric | Value |
|---|---|
| questions | 30 |
| answerable | 30 |
| out_of_scope | 0 |
| retrieval_hit_at_k | 1.00 |
| context_precision | 0.97 |
| answer_rate | 0.93 |
| partial_rate | 0.07 |
| false_refusal_rate | 0.07 |
| correct_refusal_rate | n/a |
| overall_refusal_rate | 0.07 |
| error_rate | 0.00 |
| mean_cited_sources | 2.39 |
| mean_seconds | 255.12 |
| retried_answers | 0 |
| answers_with_uncited_statements | 4 |
| citation_failures | 0 |

## Per question

| id | status | evidence | outcome | covered | missing | kept | citation | attempts | uncited | hit@k | ctx prec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q01 | generated | SUFFICIENT | all_requested_aspects_supported | diagnosis | - | 2/5 | passed | 1 | 0 | True | 1.00 |
| Q02 | generated | SUFFICIENT | all_requested_aspects_supported | symptoms | - | 4/5 | passed | 1 | 0 | True | 1.00 |
| Q03 | generated | SUFFICIENT | all_requested_aspects_supported | diagnosis lifestyle treatment | - | 4/5 | passed | 1 | 0 | True | 1.00 |
| Q04 | refused | INSUFFICIENT | no_relevant_passage | - | diagnosis monitoring | 0/5 | not_applicable | 0 | 0 | True | n/a |
| Q05 | generated | SUFFICIENT | all_requested_aspects_supported | diagnosis | - | 3/5 | passed | 1 | 0 | True | 1.00 |
| Q06 | generated | SUFFICIENT | all_requested_aspects_supported | classification | - | 2/5 | passed | 1 | 0 | True | 1.00 |
| Q07 | generated | SUFFICIENT | general_question_supported | - | - | 5/5 | passed | 1 | 1 | True | 1.00 |
| Q08 | generated | SUFFICIENT | all_requested_aspects_supported | treatment | - | 4/5 | passed | 1 | 0 | True | 1.00 |
| Q09 | generated | SUFFICIENT | all_requested_aspects_supported | causes risk_factors treatment | - | 3/5 | passed | 1 | 0 | True | 1.00 |
| Q10 | generated | SUFFICIENT | all_requested_aspects_supported | symptoms | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q11 | generated | SUFFICIENT | all_requested_aspects_supported | prevention diagnosis | - | 3/5 | passed | 1 | 0 | True | 1.00 |
| Q12 | generated | SUFFICIENT | all_requested_aspects_supported | transmission prevention | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q13 | generated | SUFFICIENT | all_requested_aspects_supported | transmission treatment prognosis | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q14 | generated | SUFFICIENT | all_requested_aspects_supported | prevention | - | 4/5 | passed | 1 | 0 | True | 1.00 |
| Q15 | generated | PARTIAL | some_requested_aspects_supported | daily_life | classification | 1/5 | passed | 1 | 0 | True | 1.00 |
| Q16 | refused | INSUFFICIENT | no_requested_aspect_supported | - | classification | 0/5 | not_applicable | 0 | 0 | True | n/a |
| Q17 | generated | SUFFICIENT | all_requested_aspects_supported | symptoms | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q18 | generated | SUFFICIENT | all_requested_aspects_supported | symptoms classification daily_life | - | 5/5 | passed | 1 | 1 | True | 1.00 |
| Q19 | generated | SUFFICIENT | all_requested_aspects_supported | symptoms | - | 4/5 | passed | 1 | 1 | True | 1.00 |
| Q20 | generated | SUFFICIENT | all_requested_aspects_supported | classification | - | 2/5 | passed | 1 | 0 | True | 1.00 |
| Q21 | generated | SUFFICIENT | all_requested_aspects_supported | treatment | - | 2/5 | passed | 1 | 0 | True | 0.50 |
| Q22 | generated | SUFFICIENT | general_question_supported | - | - | 4/5 | passed | 1 | 0 | True | 1.00 |
| Q23 | generated | SUFFICIENT | general_question_supported | - | - | 2/5 | passed | 1 | 0 | True | 1.00 |
| Q24 | generated | SUFFICIENT | all_requested_aspects_supported | lifestyle | - | 1/5 | passed | 1 | 0 | True | 1.00 |
| Q25 | generated | SUFFICIENT | all_requested_aspects_supported | diagnosis | - | 3/5 | passed | 1 | 0 | True | 1.00 |
| Q26 | generated | SUFFICIENT | all_requested_aspects_supported | classification rehabilitation treatment | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q27 | generated | SUFFICIENT | all_requested_aspects_supported | treatment | - | 2/5 | passed | 1 | 0 | True | 1.00 |
| Q28 | generated | SUFFICIENT | all_requested_aspects_supported | treatment rehabilitation | - | 5/5 | passed | 1 | 0 | True | 1.00 |
| Q29 | generated | PARTIAL | some_requested_aspects_supported | rehabilitation | lifestyle | 2/5 | passed | 1 | 0 | True | 1.00 |
| Q30 | generated | SUFFICIENT | all_requested_aspects_supported | transmission prevention diagnosis | - | 5/5 | passed | 1 | 3 | True | 0.80 |
