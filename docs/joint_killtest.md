# §24 KILL TEST: one joint detector per LLM on all four datasets (VALIDATION ONLY; exploratory, after §21 / §22)

JOINT = §20 G + a dataset embedding, trained on the union of the §20 1.2k-arm training sets (5 TruthfulQA-fold runs x 5
seeds). Per-dataset G / SAPLMA from docs/mllm_validation_<preset>.json. No sealed set was opened.

## qwen2-7b-instruct: **FAIL** (SciQ gain -0.0230, TruthfulQA gain -0.1059; TriviaQA JOINT − G -0.0257 BELOW −0.01)

| dataset | JOINT | joint SAPLMA | per-dataset G | per-dataset SAPLMA | base = max |
|---|---|---|---|---|---|
| triviaqa | 0.8493 ± 0.0056 | 0.8420 ± 0.0132 | 0.8750 ± 0.0055 | 0.8762 ± 0.0059 | 0.8762 |
| sciq | 0.7406 ± 0.0103 | 0.7497 ± 0.0132 | 0.7509 ± 0.0073 | 0.7635 ± 0.0061 | 0.7635 |
| halueval | 0.9799 ± 0.0025 | 0.9724 ± 0.0051 | 0.9771 ± 0.0037 | 0.9853 ± 0.0013 | 0.9853 |
| truthfulqa | 0.6762 ± 0.0214 | 0.7186 ± 0.0251 | 0.7169 ± 0.0160 | 0.7821 ± 0.0108 | 0.7821 |

## llama2-7b-chat: **FAIL** (SciQ gain -0.0213, TruthfulQA gain -0.0835; TriviaQA JOINT − G -0.0189 BELOW −0.01)

| dataset | JOINT | joint SAPLMA | per-dataset G | per-dataset SAPLMA | base = max |
|---|---|---|---|---|---|
| triviaqa | 0.7704 ± 0.0103 | 0.7560 ± 0.0120 | 0.7893 ± 0.0055 | 0.7608 ± 0.0089 | 0.7893 |
| sciq | 0.7368 ± 0.0094 | 0.7285 ± 0.0127 | 0.7581 ± 0.0084 | 0.7481 ± 0.0041 | 0.7581 |
| halueval | 0.9781 ± 0.0020 | 0.9714 ± 0.0054 | 0.9734 ± 0.0018 | 0.9831 ± 0.0035 | 0.9831 |
| truthfulqa | 0.7092 ± 0.0177 | 0.7393 ± 0.0216 | 0.7911 ± 0.0097 | 0.7927 ± 0.0128 | 0.7927 |

## mistral-7b-instruct: **FAIL** (SciQ gain -0.0426, TruthfulQA gain -0.0263; TriviaQA JOINT − G -0.0445 BELOW −0.01)

| dataset | JOINT | joint SAPLMA | per-dataset G | per-dataset SAPLMA | base = max |
|---|---|---|---|---|---|
| triviaqa | 0.7794 ± 0.0154 | 0.7614 ± 0.0140 | 0.8239 ± 0.0062 | 0.7984 ± 0.0077 | 0.8239 |
| sciq | 0.7228 ± 0.0123 | 0.7216 ± 0.0139 | 0.7653 ± 0.0027 | 0.7593 ± 0.0028 | 0.7653 |
| halueval | 0.9683 ± 0.0063 | 0.9692 ± 0.0039 | 0.9656 ± 0.0034 | 0.9769 ± 0.0038 | 0.9769 |
| truthfulqa | 0.7628 ± 0.0139 | 0.7569 ± 0.0207 | 0.7674 ± 0.0138 | 0.7891 ± 0.0104 | 0.7891 |

## Overall: **FAIL** (0 of 3 LLMs pass, need 2; TriviaQA within −0.01 of G in every LLM: no)

