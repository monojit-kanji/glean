# E1: GLEAN-5k vs R-5k on the sealed TriviaQA test triviaqa_e1 (docs/beat_plan.md §32)

Mistral-7B-Instruct-v0.2, n = 1000 test questions (hallucination rate 0.329; empty answers 1). Each method scored once (§32.5). Two-level bootstrap, B = 10,000, seed 0.

**Primary (confirmatory):** GLEAN-5k − R-5k = +0.0044, 90% two-level interval [-0.0067, +0.0150]; margin −0.015: non-inferiority **holds**.

| Method | Test AUROC, seed mean ± SD | 95% question-bootstrap interval | Per seed (0–4) | Length-controlled AUROC |
|---|---|---|---|---|
| GLEAN-5k | 0.8829 ± 0.0057 | [0.8603, 0.9034] | 0.8768, 0.8783, 0.8844, 0.8912, 0.8840 | 0.8710 |
| R-5k | 0.8785 ± 0.0062 | [0.8550, 0.9007] | 0.8738, 0.8832, 0.8869, 0.8752, 0.8733 | 0.8662 |
| SAPLMA-5k | 0.8444 ± 0.0054 | [0.8195, 0.8679] | 0.8475, 0.8475, 0.8431, 0.8356, 0.8485 | 0.8254 |

Length-only AUROC (answer tokens): 0.6636.

**Secondary (descriptive, no claim):**

| Difference | Δ | 95% two-level | 95% question-level |
|---|---|---|---|
| GLEAN-5k - SAPLMA-5k | +0.0385 | [+0.0221, +0.0547] | [+0.0242, +0.0526] |
| R-5k - SAPLMA-5k | +0.0341 | [+0.0197, +0.0496] | — |
| GLEAN-5k - R-5k | +0.0044 | [-0.0092, +0.0170] | [-0.0060, +0.0149] |

Draws: questions f48b4fc4932c8d79; seeds GLEAN-5k 0b9541dd4a5db203, R-5k b59564029a57fbf1, SAPLMA-5k 784d2b0a1f6305ce.

Efficiency (§32.6): see docs/e1_results.json, key `efficiency`.
