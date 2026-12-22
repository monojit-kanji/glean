# §20 MLLM validation: qwen2-7b-instruct (validation only; Rule 1 §20.4)

## triviaqa: Rule 1 -> **R** (leader R, tied ['R'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.8750 ± 0.0055 | 0.8337 ± 0.0094 |
| R | 0.8869 ± 0.0015 | 0.8246 ± 0.0172 |
| SAPLMA | 0.8762 ± 0.0059 | 0.8803 ± 0.0028 |
| linear_mean | 0.8777 ± 0.0000 | 0.8903 ± 0.0000 |
| linear_last | 0.8738 ± 0.0000 | 0.8950 ± 0.0000 |

## sciq: Rule 1 -> **SAPLMA** (leader SAPLMA, tied ['SAPLMA', 'linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.7509 ± 0.0073 | 0.7302 ± 0.0157 |
| R | 0.7431 ± 0.0149 | 0.6550 ± 0.0435 |
| SAPLMA | 0.7635 ± 0.0061 | 0.7629 ± 0.0074 |
| linear_mean | 0.7339 ± 0.0000 | 0.7522 ± 0.0000 |
| linear_last | 0.7578 ± 0.0000 | 0.7595 ± 0.0000 |

## halueval: Rule 1 -> **linear_last** (leader linear_last, tied ['linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.9771 ± 0.0037 | – |
| R | 0.9763 ± 0.0027 | – |
| SAPLMA | 0.9853 ± 0.0013 | – |
| linear_mean | 0.9820 ± 0.0000 | – |
| linear_last | 0.9920 ± 0.0000 | – |

## truthfulqa: Rule 1 -> **SAPLMA** (leader SAPLMA, tied ['SAPLMA', 'linear_last'])

| Method | full train: val AUROC | 400 train: val AUROC |
|---|---|---|
| G | 0.7169 ± 0.0160 | – |
| R | 0.6999 ± 0.0214 | – |
| SAPLMA | 0.7821 ± 0.0108 | – |
| linear_mean | 0.7631 ± 0.0000 | – |
| linear_last | 0.7721 ± 0.0000 | – |

