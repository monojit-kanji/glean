# Final configuration MLLM (§21): three LLMs on the §20 pools (fixed 2026-11-23 05:30, validation only)

Written by scripts/make_final_config_mllm.py from validation summaries only (eval/<ds>/summary_val.json,
plus_probes/summary_val.json); no sealed answer, label, feature or id was read (the UNSEAL keys come from the pool files).
Rules: docs/beat_plan.md §20.4 (Rule 1) and §21. Every method below (full and 400 arms) is scored ONCE on its sealed test;
TruthfulQA: the 5 CV fold tests (out-of-fold, opened by the existing UNSEAL truthfulqa line in docs/final_config_plus.md).

## qwen2-7b-instruct / triviaqa: Rule 1 -> **R** (leader R, tolerance 0.0015, tied ['R'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G | 0.8750 ± 0.0055 | 0.8337 ± 0.0094 | 300 |
| R (final) | 0.8869 ± 0.0015 | 0.8246 ± 0.0172 | 300 |
| SAPLMA | 0.8762 ± 0.0059 | 0.8803 ± 0.0028 | 300 |
| linear_mean | 0.8777 ± 0.0000 | 0.8903 ± 0.0000 | 300 |
| linear_last | 0.8738 ± 0.0000 | 0.8950 ± 0.0000 | 300 |

## qwen2-7b-instruct / sciq: Rule 1 -> **SAPLMA** (leader SAPLMA, tolerance 0.0061, tied ['SAPLMA', 'linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G | 0.7509 ± 0.0073 | 0.7302 ± 0.0157 | 300 |
| R | 0.7431 ± 0.0149 | 0.6550 ± 0.0435 | 300 |
| SAPLMA (final) | 0.7635 ± 0.0061 | 0.7629 ± 0.0074 | 300 |
| linear_mean | 0.7339 ± 0.0000 | 0.7522 ± 0.0000 | 300 |
| linear_last | 0.7578 ± 0.0000 | 0.7595 ± 0.0000 | 300 |

## qwen2-7b-instruct / halueval: Rule 1 -> **linear_last** (leader linear_last, tolerance 0.0000, tied ['linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G | 0.9771 ± 0.0037 | – | 150 |
| R | 0.9763 ± 0.0027 | – | 150 |
| SAPLMA | 0.9853 ± 0.0013 | – | 150 |
| linear_mean | 0.9820 ± 0.0000 | – | 150 |
| linear_last (final) | 0.9920 ± 0.0000 | – | 150 |

## qwen2-7b-instruct / truthfulqa: Rule 1 -> **SAPLMA** (leader SAPLMA, tolerance 0.0108, tied ['SAPLMA', 'linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G | 0.7169 ± 0.0160 | – | 490 |
| R | 0.6999 ± 0.0214 | – | 490 |
| SAPLMA (final) | 0.7821 ± 0.0108 | – | 490 |
| linear_mean | 0.7631 ± 0.0000 | – | 490 |
| linear_last | 0.7721 ± 0.0000 | – | 490 |

## llama2-7b-chat / triviaqa: Rule 1 -> **G** (leader G, tolerance 0.0055, tied ['G'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G (final) | 0.7893 ± 0.0055 | 0.7720 ± 0.0046 | 300 |
| R | 0.7815 ± 0.0226 | 0.7459 ± 0.0147 | 300 |
| SAPLMA | 0.7608 ± 0.0089 | 0.7204 ± 0.0091 | 300 |
| linear_mean | 0.7797 ± 0.0000 | 0.7747 ± 0.0000 | 300 |
| linear_last | 0.7510 ± 0.0000 | 0.7447 ± 0.0000 | 300 |

## llama2-7b-chat / sciq: Rule 1 -> **G** (leader G, tolerance 0.0084, tied ['G'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G (final) | 0.7581 ± 0.0084 | 0.7117 ± 0.0166 | 300 |
| R | 0.7393 ± 0.0209 | 0.7138 ± 0.0262 | 300 |
| SAPLMA | 0.7481 ± 0.0041 | 0.7335 ± 0.0048 | 300 |
| linear_mean | 0.7346 ± 0.0000 | 0.7248 ± 0.0000 | 300 |
| linear_last | 0.7486 ± 0.0000 | 0.7475 ± 0.0000 | 300 |

## llama2-7b-chat / halueval: Rule 1 -> **linear_mean** (leader linear_mean, tolerance 0.0000, tied ['linear_mean'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G | 0.9734 ± 0.0018 | – | 150 |
| R | 0.9724 ± 0.0045 | – | 150 |
| SAPLMA | 0.9831 ± 0.0035 | – | 150 |
| linear_mean (final) | 0.9841 ± 0.0000 | – | 150 |
| linear_last | 0.9752 ± 0.0000 | – | 150 |

## llama2-7b-chat / truthfulqa: Rule 1 -> **linear_last** (leader linear_last, tolerance 0.0000, tied ['linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G | 0.7911 ± 0.0097 | – | 490 |
| R | 0.7912 ± 0.0135 | – | 490 |
| SAPLMA | 0.7927 ± 0.0128 | – | 490 |
| linear_mean | 0.8017 ± 0.0000 | – | 490 |
| linear_last (final) | 0.8147 ± 0.0000 | – | 490 |

## mistral-7b-instruct / triviaqa: Rule 1 -> **G** (leader R, tolerance 0.0080, tied ['G', 'R', 'linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G (final) | 0.8239 ± 0.0062 | 0.7925 ± 0.0099 | 300 |
| R | 0.8251 ± 0.0080 | 0.7872 ± 0.0172 | 300 |
| SAPLMA | 0.7984 ± 0.0077 | 0.7757 ± 0.0019 | 300 |
| linear_mean | 0.7942 ± 0.0000 | 0.7838 ± 0.0000 | 300 |
| linear_last | 0.8197 ± 0.0000 | 0.7825 ± 0.0000 | 300 |

## mistral-7b-instruct / sciq: Rule 1 -> **G** (leader G, tolerance 0.0027, tied ['G'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G (final) | 0.7653 ± 0.0027 | 0.7490 ± 0.0042 | 300 |
| R | 0.7540 ± 0.0119 | 0.7319 ± 0.0148 | 300 |
| SAPLMA | 0.7593 ± 0.0028 | 0.7499 ± 0.0030 | 300 |
| linear_mean | 0.7343 ± 0.0000 | 0.7350 ± 0.0000 | 300 |
| linear_last | 0.7455 ± 0.0000 | 0.7314 ± 0.0000 | 300 |

## mistral-7b-instruct / halueval: Rule 1 -> **linear_last** (leader linear_last, tolerance 0.0000, tied ['linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G | 0.9656 ± 0.0034 | – | 150 |
| R | 0.9658 ± 0.0020 | – | 150 |
| SAPLMA | 0.9769 ± 0.0038 | – | 150 |
| linear_mean | 0.9730 ± 0.0000 | – | 150 |
| linear_last (final) | 0.9843 ± 0.0000 | – | 150 |

## mistral-7b-instruct / truthfulqa: Rule 1 -> **linear_mean** (leader linear_mean, tolerance 0.0000, tied ['linear_mean'])

| Method | full train: val AUROC | 400 train: val AUROC | n val |
|---|---|---|---|
| G | 0.7674 ± 0.0138 | – | 490 |
| R | 0.7854 ± 0.0137 | – | 490 |
| SAPLMA | 0.7891 ± 0.0104 | – | 490 |
| linear_mean (final) | 0.8060 ± 0.0000 | – | 490 |
| linear_last | 0.7958 ± 0.0000 | – | 490 |

## Claims on the sealed tests (§21.3, repeated)
- Per LLM x dataset, full train: G − SAPLMA and G − R AUROC; each holds if its 95% CI lower end > 0 (paired question
  bootstrap, 1,000 draws, seed 0, the same draws for every method; TruthfulQA resampled within folds). All 24 reported.
- Confident-hallucination check (§21.4): most-certain mean_logprob tercile, G vs −mean_logprob.

## Unseal

UNSEAL triviaqa_mllm ff55368b2090260e
UNSEAL sciq_mllm 70128ed84e841899
UNSEAL halueval_mllm 72fd97a8ca31a774
