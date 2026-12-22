# Certainty diagnostics (§20.7 Part B; read-only, CPU, existing files only)

**B1 verdict: UNCLEAR** · **B2: PASS**

## Files read
- `cache/mistral-7b-instruct__short/truthfulqa/labels/bleurt_diff.json`
- `cache/mistral-7b-instruct__short/truthfulqa/plus/signals.json`
- `cache/mistral-7b-instruct__short_a16_40k/triviaqa/plus/signals.json`
- `cache/mistral-7b-instruct__short_a17_7k5/sciq/plus/signals.json`
- `docs/final_results_a18_truthfulqa.json`
- `outputs/mistral-7b-instruct/sciq/a18_ft_g40k_7k5/eval/sciq/val_predictions.csv`
- `outputs/mistral-7b-instruct/triviaqa/a16_g40k/eval/triviaqa/val_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f0/eval/truthfulqa/seed0_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f0/eval/truthfulqa/seed1_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f0/eval/truthfulqa/seed2_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f0/eval/truthfulqa/seed3_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f0/eval/truthfulqa/seed4_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f1/eval/truthfulqa/seed0_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f1/eval/truthfulqa/seed1_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f1/eval/truthfulqa/seed2_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f1/eval/truthfulqa/seed3_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f1/eval/truthfulqa/seed4_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f2/eval/truthfulqa/seed0_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f2/eval/truthfulqa/seed1_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f2/eval/truthfulqa/seed2_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f2/eval/truthfulqa/seed3_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f2/eval/truthfulqa/seed4_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f3/eval/truthfulqa/seed0_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f3/eval/truthfulqa/seed1_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f3/eval/truthfulqa/seed2_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f3/eval/truthfulqa/seed3_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f3/eval/truthfulqa/seed4_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f4/eval/truthfulqa/seed0_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f4/eval/truthfulqa/seed1_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f4/eval/truthfulqa/seed2_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f4/eval/truthfulqa/seed3_predictions.csv`
- `outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f4/eval/truthfulqa/seed4_predictions.csv`

## B1. TruthfulQA inversion (A18 ZS = G40k zero-shot, out-of-fold, 817 questions)
- n = 817 (dropped for missing signals: 0); hallucination rate 0.356. ZS fold-mean AUROC reproduced 0.4154 (published 0.4154); pooled AUROC of the seed-mean score 0.4146 [0.3733, 0.4537].

### (a, b) AUROC of each signal for predicting hallucination (> 0.5: the signal is higher in hallucinations)

| Signal | TruthfulQA | direction | TriviaQA val | direction |
|---|---|---|---|---|
| mean_logprob | 0.4599 [0.4183, 0.5008] | lower in hallucinations | 0.3085 [0.2856, 0.3322] | lower in hallucinations |
| min_logprob | 0.4614 [0.4216, 0.5023] | lower in hallucinations | 0.2847 [0.2628, 0.3078] | lower in hallucinations |
| mean_entropy | 0.5501 [0.5080, 0.5912] | higher in hallucinations | 0.7180 [0.6952, 0.7405] | higher in hallucinations |
| length | 0.5624 [0.5218, 0.6038] | higher in hallucinations | 0.6754 [0.6495, 0.7018] | higher in hallucinations |

Hallucinations MORE certain on TruthfulQA (rule: mean_logprob AUROC > 0.5 with CI low > 0.5): **False**; on TriviaQA val: False (TriviaQA val n = 2000, rate 0.322, G40k val AUROC 0.9219).

### (c) Spearman correlation of the ZS / G40k score with each signal

| Signal | TruthfulQA (ZS) | TriviaQA val (G40k) |
|---|---|---|
| mean_logprob | -0.2497 [-0.3139, -0.1857] | -0.4235 [-0.4613, -0.3860] |
| min_logprob | -0.2065 [-0.2758, -0.1411] | -0.5080 [-0.5422, -0.4753] |
| mean_entropy | 0.2533 [0.1911, 0.3204] | 0.4569 [0.4205, 0.4921] |
| length | 0.1153 [0.0483, 0.1811] | 0.4741 [0.4384, 0.5094] |

### (d) ZS AUROC within terciles (TruthfulQA)

| Stratifier | low | mid | high | controlled (size-weighted) |
|---|---|---|---|---|
| mean_logprob | 0.4247 [0.3555, 0.4923] (n 272, rate 0.39) | 0.3755 [0.3123, 0.4358] (n 272, rate 0.36) | 0.3939 [0.3235, 0.4667] (n 273, rate 0.32) | 0.3980 [0.3585, 0.4400] |
| mean_entropy | 0.3525 [0.2841, 0.4229] (n 272, rate 0.31) | 0.4258 [0.3534, 0.4971] (n 272, rate 0.36) | 0.4099 [0.3463, 0.4757] (n 273, rate 0.40) | 0.3961 [0.3554, 0.4366] |
| length | 0.4054 [0.3314, 0.4802] (n 269, rate 0.28) | 0.3888 [0.3183, 0.4569] (n 270, rate 0.37) | 0.4165 [0.3502, 0.4800] (n 278, rate 0.42) | 0.4037 [0.3623, 0.4439] |

### (e) ZS AUROC of the residual after OLS on [mean_logprob, min_logprob, mean_entropy, length]: 0.3963 [0.3578, 0.4358]

**Verdict UNCLEAR** (rules §20.7): {'hallucinations_more_certain': False, 'e_residual_auroc': 0.39630616858087364, 'length_controlled': 0.40368986108815036, 'certainty_controlled': 0.3980291071664713}

## B2. Signal among confident answers (validation only; most-certain mean_logprob tercile)

| Dataset (scores) | n top tercile | hallucination rate | AnsGraph AUROC | certainty-only AUROC | difference | PASS |
|---|---|---|---|---|---|---|
| triviaqa_val_G40k | 667 of 2000 | 0.1364 [0.1094, 0.1619] | 0.9224 [0.8945, 0.9481] | 0.6091 [0.5509, 0.6658] | 0.3133 [0.2579, 0.3697] | True |
| sciq_val_FT7k5 | 334 of 1000 | 0.3293 [0.2814, 0.3832] | 0.8054 [0.7605, 0.8466] | 0.6117 [0.5482, 0.6760] | 0.1937 [0.1226, 0.2702] | True |

**B2 PASS** (rule: on both datasets AnsGraph ≥ 0.65 AND ≥ certainty-only + 0.10, point estimates).
