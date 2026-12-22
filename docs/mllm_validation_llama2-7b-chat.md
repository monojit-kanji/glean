# §20 MLLM validation: llama2-7b-chat (validation only; Rule 1 §20.4)

## triviaqa: Rule 1 -> **G** (leader G, tied ['G'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.7893 ± 0.0055 | 0.7720 ± 0.0046 |
| R | 0.7815 ± 0.0226 | 0.7459 ± 0.0147 |
| SAPLMA | 0.7608 ± 0.0089 | 0.7204 ± 0.0091 |
| linear_mean | 0.7797 ± 0.0000 | 0.7747 ± 0.0000 |
| linear_last | 0.7510 ± 0.0000 | 0.7447 ± 0.0000 |

## sciq: Rule 1 -> **G** (leader G, tied ['G'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.7581 ± 0.0084 | 0.7117 ± 0.0166 |
| R | 0.7393 ± 0.0209 | 0.7138 ± 0.0262 |
| SAPLMA | 0.7481 ± 0.0041 | 0.7335 ± 0.0048 |
| linear_mean | 0.7346 ± 0.0000 | 0.7248 ± 0.0000 |
| linear_last | 0.7486 ± 0.0000 | 0.7475 ± 0.0000 |

## halueval: Rule 1 -> **linear_mean** (leader linear_mean, tied ['linear_mean'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.9734 ± 0.0018 | – |
| R | 0.9724 ± 0.0045 | – |
| SAPLMA | 0.9831 ± 0.0035 | – |
| linear_mean | 0.9841 ± 0.0000 | – |
| linear_last | 0.9752 ± 0.0000 | – |

## truthfulqa: Rule 1 -> **linear_last** (leader linear_last, tied ['linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.7911 ± 0.0097 | – |
| R | 0.7912 ± 0.0135 | – |
| SAPLMA | 0.7927 ± 0.0128 | – |
| linear_mean | 0.8017 ± 0.0000 | – |
| linear_last | 0.8147 ± 0.0000 | – |

