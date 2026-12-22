# Final sealed-test results (TrackLGD+ phase, Mistral-7B), 2026-11-13

**Sources:**
- Chain F (jobs 43067–43084), with each configuration scored once on the sealed test fixed in `docs/final_config_plus.md`.
- Tables computed by `scripts/final_tables.py` from the saved predictions; full numbers in `docs/final_results.json`.

**Metrics:**
- **AUROC:** the mean over 5 seeds. The 95% CI comes from a question bootstrap (1,000 draws, the same draws for every seed and every configuration).
- **LC:** length-controlled AUROC, using answer-length bins with edges from validation.
- **F1:** hallucination-class F1, using each seed's validation max-F1 threshold.
- **TruthfulQA:** the mean over the 5 CV test folds; its CI resamples questions within each fold.
- **Δ vs X:** the paired bootstrap difference in AUROC, with its 95% CI. It is descriptive and decides nothing.

**Proposed method:** after A14, the method is the labeller-noise model `fam` alone. It runs on the TrackLGD+ backbone and on the linear backbone. HaluEval has none: it has a single labeller.

## TriviaQA (short answers; 1,000 fresh questions; 31.0% hallucinations)

Evaluation labels: fuzzy.
- Development eval half: 1/50 errors (2%).
- Fresh set, against the user's blind labels: 2/50 (4% [1.1, 13.5]; both errors are misses).

| Configuration | AUROC [95% CI] | LC | F1 |
|---|---|---|---|
| TrackLGD reproduced (R) | 0.842 [0.817, 0.866] | 0.816 | 0.650 |
| Best TrackLGD+ (ansgraph) | 0.846 [0.820, 0.868] | 0.823 | 0.654 |
| **Proposed, TrackLGD+ backbone** | **0.849** [0.824, 0.871] | 0.827 | 0.654 |
| **Proposed, linear backbone** | 0.848 [0.825, 0.871] | 0.830 | 0.661 |
| linear_mean (best baseline on val and on test) | 0.849 [0.824, 0.871] | **0.832** | **0.668** |
| linear_last / SAPLMA / SEP / signals_lr / HaloScope | 0.822 / 0.812 / 0.765 / 0.758 / 0.598 | | |

- **Proposed vs the best baseline: a tie, not a win.**
  - TrackLGD+ backbone: Δ +0.000 [−0.015, +0.015].
  - Linear backbone: Δ −0.001 [−0.012, +0.011].
- **The noise model vs its own base:**
  - Δ +0.003 [+0.000, +0.006] over ansgraph;
  - Δ +0.007 [−0.001, +0.015] over R.

## SciQ (short answers; 1,000 fresh questions from SciQ train; 39.4% hallucinations)

Evaluation labels: fuzzy.
- Development eval half: 3/50 errors (6%).
- Fresh set, against the user: 3/50 (6% [2.1, 16.2]; all three are false alarms).

| Configuration | AUROC [95% CI] | LC | F1 |
|---|---|---|---|
| R | 0.716 [0.686, 0.745] | 0.665 | 0.609 |
| Best TrackLGD+ (sce) | 0.715 [0.687, 0.742] | 0.668 | 0.611 |
| **Proposed, TrackLGD+ backbone** | **0.720** [0.692, 0.749] | **0.671** | **0.615** |
| **Proposed, linear backbone** | 0.680 [0.649, 0.711] | 0.639 | 0.588 |
| SEP (best baseline on val) | 0.648 [0.614, 0.682] | 0.592 | 0.570 |
| linear_mean (best baseline on test) | 0.683 [0.653, 0.715] | 0.647 | 0.607 |
| signals_lr / linear_last / SAPLMA / HaloScope | 0.683 / 0.679 / 0.678 / 0.541 | | |

- **Proposed (TrackLGD+ backbone) beats every baseline:**
  - Δ +0.072 [+0.042, +0.103] vs SEP;
  - Δ +0.037 [+0.015, +0.061] vs linear_mean.
- **It does not beat R:** Δ +0.004 [−0.003, +0.011].
  - The win over the baselines therefore comes from the TrackLGD backbone, not from the noise model.
  - The baselines lost far more from validation to the fresh test (SEP 0.750 → 0.648, SAPLMA 0.744 → 0.678) than TrackLGD did.
- **The noise model vs sce:** Δ +0.005 [+0.000, +0.011].
- **Proposed (linear backbone):** ties linear_mean (Δ −0.003 [−0.023, +0.016]) and is below R (Δ −0.036 [−0.056, −0.015]).

## HaluEval (provided answers; 1,000 fresh questions; 50% hallucinated)

Evaluation labels: provided labels (not human-checked). **There is no proposed-method row.**

| Configuration | AUROC [95% CI] | LC | F1 [95% CI] |
|---|---|---|---|
| R | 0.988 [0.980, 0.995] | 0.911 | 0.980 [0.971, 0.987] |
| Best TrackLGD+ (combo) | 0.986 [0.978, 0.993] | 0.884 | 0.978 [0.970, 0.986] |
| linear_last (best baseline on test) | **0.992** [0.985, 0.997] | **0.957** | 0.981 [0.972, 0.989] |
| linear_mean (best baseline on val) | 0.988 [0.980, 0.994] | 0.919 | 0.976 [0.965, 0.984] |
| SAPLMA / signals_lr / HaloScope / SEP | 0.989 / 0.969 / 0.838 / 0.492 | | |

Answer length alone scores 0.962 AUROC on this fresh set.

## TruthfulQA (short answers; 5-fold CV test folds, 817 questions; 35.6% hallucinations)

Evaluation labels: bleurt_diff.
- Development eval half: 9/50 errors (18% [9.8, 30.8]).
- κ between annotators is 0.39, so this accuracy figure rests on a single annotator.

| Configuration | AUROC, fold mean [95% CI] | Pooled 817 | LC | F1 |
|---|---|---|---|---|
| R | 0.726 [0.694, 0.760] | 0.710 | 0.718 | 0.584 |
| Best TrackLGD+ (combo, transfer; below R on validation) | 0.699 [0.667, 0.734] | 0.669 | 0.692 | 0.583 |
| **Proposed, TrackLGD+ backbone** | 0.716 [0.685, 0.751] | 0.707 | 0.708 | 0.585 |
| **Proposed, linear backbone** | 0.696 [0.663, 0.732] | 0.697 | 0.685 | 0.561 |
| linear_last (best baseline on val) | 0.740 [0.707, 0.773] | 0.731 | 0.726 | 0.587 |
| SAPLMA (best baseline on test) | **0.740** [0.710, 0.772] | 0.718 | 0.729 | 0.581 |
| linear_mean / SEP / HaloScope / signals_lr | 0.738 / 0.559 / 0.557 / 0.545 | | 0.732 | **0.606** |

- **Proposed does not beat the best baseline:**
  - TrackLGD+ backbone: Δ −0.024 [−0.054, +0.008] vs linear_last.
  - Linear backbone: Δ −0.044 [−0.078, −0.008], significantly worse.
- **The noise model vs its own base:** Δ +0.018 [+0.007, +0.028] over combo, but Δ −0.010 [−0.027, +0.007] vs R.

## Against the TrackLGD paper (Table 2, Mistral-7B) and the +5% goal

The goal: the CI lower end must be above paper × 1.05.

| Dataset | Paper AUROC / F1 | Target AUROC / F1 | Our best AUROC (CI low) | Our best F1 | Paper beaten? | +5% target met? |
|---|---|---|---|---|---|---|
| TriviaQA | 0.931 / 0.834 | 0.977 / 0.875 | 0.849 (0.824) | 0.668 | no (−0.08 AUROC, −0.17 F1) | no |
| SciQ | 0.909 / 0.831 | 0.954 / 0.873 | 0.720 (0.692) | 0.615 | no (−0.19, −0.22) | no |
| HaluEval | 0.945 / 0.912 | 0.992 / 0.958 | 0.992 (0.985) | 0.981 (CI low 0.972) | yes, AUROC and F1 | F1 met; AUROC not (CI low 0.985 < 0.992) |
| TruthfulQA | 0.911 / 0.837 | 0.956 / 0.879 | 0.740 (0.710) | 0.606 | no (−0.17, −0.23) | no |

**Caveats on the comparison** (paper_targets.md §4):
- Our answers, labels and splits differ from the paper's.
- On HaluEval, answer length alone (0.962) already exceeds the paper. The length-controlled AUROC is 0.88–0.96.

## D4: blind human labels on 50 fresh answers (the user's labels are ground truth)

| | TriviaQA | SciQ |
|---|---|---|
| Hallucinations: user / Claude (sealed) / fuzzy | 19 / 20 / 17 | 15 / 10 / 18 |
| κ user vs Claude (sealed labels) | 0.958 (agreement 0.98) | **0.105** (agreement 0.66): Claude's transcription error, see below |
| κ user vs Claude, intended labels (post-hoc, not sealed) | – | 0.737 (agreement 0.90) |
| fuzzy errors vs user | 2/50 = 4% [1.1, 13.5] (2 misses) | 3/50 = 6% [2.1, 16.2] (3 false alarms) |
| κ fuzzy vs user | 0.913 | 0.865 |
| Detector AUROC vs user labels, n = 50 | 0.86–0.88 for R, TrackLGD+, both proposed versions, linear and SAPLMA (CIs about ±0.10) | 0.77–0.78 for R, TrackLGD+, both proposed versions and linear_mean (CIs about ±0.13) |

**Claude's SciQ fresh labels contain a transcription error.**
- In items 10–29 and 40–49, the sealed 0/1 values are shifted one position left of the labels Claude decided while labelling.
- The ambiguous list is correct, and the TriviaQA file is correct.
- The sealed file is kept unchanged and its κ (0.105) is the official figure. The intended labels (κ 0.737) are a post-hoc check that cannot be proven blind.
- No result depends on Claude's labels: they are used only for agreement.
- The same shift test on the five 2026-11-05 files finds no shift: offset 0 agrees best in every block of 10. Their κ values stand.

## A15 (2026-11-17): TriviaQA with 5,200 training questions; second sealed fresh set (fresh2)

**Source:** `docs/final_config_a15.md`, chain V′ (jobs 43558–43564). Each configuration was scored once on 1,000 new, never-used TriviaQA questions (31.0% hallucinations). Tables come from `scripts/final_tables_a15.py`; the full numbers are in `docs/final_results_a15.json`. The 2026-11-13 results above are unchanged.
- **Labels:** fuzzy. 1/50 errors on the development eval half; 2/50 against the user's blind labels on the first fresh set. fresh2 has no human-label check.
- **Training:**
  - 5k models: 5,200 train / 650 validation questions; 700 references: 700 / 150.
  - Every model uses thresholds from its own validation set.
- **Metrics:** as in the sections above. F1 now also has a bootstrap CI, from the same draws.

| Configuration | AUROC [95% CI] | LC | F1 [95% CI] |
|---|---|---|---|
| TrackLGD reproduced, 5k (R5k) | **0.885** [0.862, 0.905] | 0.871 | 0.717 [0.680, 0.752] |
| **TrackLGD+ ansgraph, 5k (G5k; headline)** | 0.884 [0.862, 0.904] | **0.872** | 0.713 [0.676, 0.746] |
| Proposed noise model fam, 5k (F5k) | 0.884 [0.862, 0.904] | 0.871 | **0.719** [0.683, 0.753] |
| SAPLMA, 5k (SP5k; best baseline on val) | 0.861 [0.837, 0.884] | 0.846 | 0.701 [0.667, 0.735] |
| linear_mean, 5k (LM5k) | 0.837 [0.811, 0.863] | 0.822 | 0.665 [0.625, 0.706] |
| TrackLGD reproduced, 700 (R700) | 0.834 [0.805, 0.859] | 0.813 | 0.640 [0.603, 0.676] |
| Proposed fam, 700 (F700) | 0.837 [0.809, 0.864] | 0.818 | 0.655 [0.619, 0.691] |

**Pre-declared claims (A15.3.5):**
- **Headline beats reproduced TrackLGD: NOT MET.** G5k − R5k = −0.000 [−0.008, +0.007]. F5k − R5k = −0.001 [−0.010, +0.008]. With 5,200 training questions, TrackLGD+ and the noise model add nothing over TrackLGD.
- **Headline beats the best baseline: MET.** G5k − SP5k = +0.023 [+0.009, +0.038] (F1 +0.012 [−0.013, +0.035], not significant). R5k beats SP5k by the same margin, so this is a win of the graph detectors over the probes, not of TrackLGD+ specifically.
- **Beats the paper: NOT MET** for any configuration. The best AUROC CI lower end is 0.862 (needed above 0.931); the best F1 CI lower end is 0.683 (needed above 0.834).
- **+5% goal: NOT MET.**
- **More training data (descriptive):**
  - R700 → R5k: +0.051 AUROC [+0.035, +0.068], +0.077 F1 [+0.052, +0.103].
  - F700 → F5k: +0.046 [+0.028, +0.065], +0.064 F1 [+0.038, +0.092].
  - It is the largest TriviaQA improvement in the project. It closes about half of the AUROC gap to the paper (R: 0.834 → 0.885 against 0.931).

| Against the paper | Paper AUROC / F1 | Our best AUROC (CI low) | Our best F1 (CI low) | Paper beaten? |
|---|---|---|---|---|
| TriviaQA, A15 fresh2 | 0.931 / 0.834 | 0.885 R5k (0.862) | 0.719 F5k (0.683) | no (−0.046 AUROC, −0.115 F1) |
