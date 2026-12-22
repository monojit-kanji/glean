# §20 MLLM validation: mistral-7b-instruct (validation only; Rule 1 §20.4)

## triviaqa: Rule 1 -> **G** (leader R, tied ['G', 'R', 'linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.8239 ± 0.0062 | 0.7925 ± 0.0099 |
| R | 0.8251 ± 0.0080 | 0.7872 ± 0.0172 |
| SAPLMA | 0.7984 ± 0.0077 | 0.7757 ± 0.0019 |
| linear_mean | 0.7942 ± 0.0000 | 0.7838 ± 0.0000 |
| linear_last | 0.8197 ± 0.0000 | 0.7825 ± 0.0000 |

## sciq: Rule 1 -> **G** (leader G, tied ['G'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.7653 ± 0.0027 | 0.7490 ± 0.0042 |
| R | 0.7540 ± 0.0119 | 0.7319 ± 0.0148 |
| SAPLMA | 0.7593 ± 0.0028 | 0.7499 ± 0.0030 |
| linear_mean | 0.7343 ± 0.0000 | 0.7350 ± 0.0000 |
| linear_last | 0.7455 ± 0.0000 | 0.7314 ± 0.0000 |

## halueval: Rule 1 -> **linear_last** (leader linear_last, tied ['linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.9656 ± 0.0034 | – |
| R | 0.9658 ± 0.0020 | – |
| SAPLMA | 0.9769 ± 0.0038 | – |
| linear_mean | 0.9730 ± 0.0000 | – |
| linear_last | 0.9843 ± 0.0000 | – |

## truthfulqa: Rule 1 -> **linear_mean** (leader linear_mean, tied ['linear_mean'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.7674 ± 0.0138 | – |
| R | 0.7854 ± 0.0137 | – |
| SAPLMA | 0.7891 ± 0.0104 | – |
| linear_mean | 0.8060 ± 0.0000 | – |
| linear_last | 0.7958 ± 0.0000 | – |

