| dataset | baseline | previous final | new final | paper | gap | 95% CI (test, ~150) | new final, extra test (n) | length-only | length-controlled | runs (baseline / prev / new) |
|---|---|---|---|---|---|---|---|---|---|---|
| truthfulqa | 0.641 ± 0.019 | 0.828 ± 0.013 | 0.909 ± 0.032 † | 0.910 | -0.001 | [0.838, 0.964] |  | 0.309 | 0.912 ± 0.033 | tracklgd / short / hs |
| triviaqa | 0.868 ± 0.030 | 0.904 ± 0.010 | 0.845 ± 0.009 | 0.931 | -0.086 | [0.778, 0.903] | 0.828 ± 0.009 [0.803, 0.854] (n=1000) | 0.632 | 0.831 ± 0.014 | tracklgd / short / hs |
| sciq | 0.736 ± 0.014 | 0.743 ± 0.008 | 0.723 ± 0.018 † | 0.909 | -0.186 | [0.637, 0.801] | 0.655 ± 0.012 [0.622, 0.690] (n=1000) | 0.600 | 0.681 ± 0.024 | tracklgd / short / hs_archG |
| halueval | 0.977 ± 0.003 |  | 0.977 ± 0.003 † | 0.945 | +0.032 | [0.945, 0.998] | 0.990 ± 0.001 [0.984, 0.996] (n=1000) | 0.954 | 0.797 ± 0.019 | tracklgd / - / tracklgd |

**Notes (†)** (configs/final_runs.yaml; flags fixed before or at selection, see docs/final_config.md §3):

- † **truthfulqa**: strict_judge labels (pre-registered) with flagged recall: they miss 7 of 9 hallucinations in the blind 30-answer hs gate sample (docs/truthfulqa_labels.md, Gate); only 12 of 122 test answers are positive; the pre-declared vote-label sensitivity run gives 0.812 ± 0.020 (table below).
- † **sciq** (1): architecture G was selected on validation for SciQ only (TruthfulQA and TriviaQA keep A), so the final setting uses two architectures; the paper gives one configuration (Sec. 4.1, Table 7).
- † **sciq** (2): G averages its 4 attention heads, where Eq. 5 concatenates them.
- † **sciq** (3): the evidence for G is weak: the ÷10 parameter-count reading and the Table 6 memory reading, both speculative (docs/architecture_reconstruction.md).
- † **halueval**: answer length alone gives test AUROC 0.954; with length controlled, TrackLGD gives 0.797 ± 0.019 (uncontrolled: 0.977 ± 0.003).

## SENSITIVITY ANALYSIS (pre-declared 2026-10-31; not the main result)

Same answers and setup as the primary run; only the TruthfulQA label set changes. The primary result is the `new final` column above (pre-registered strict_judge labels). These runs were never used to choose anything.

| dataset | run (SENSITIVITY) | what changes | labels | val AUROC | test AUROC | 95% CI (test) | test pos rate | primary new final (labels, test AUROC) |
|---|---|---|---|---|---|---|---|---|
| truthfulqa | hs_vote | labels = vote (majority of judge, strict_judge, bleurt_diff) instead of the pre-registered strict_judge; hs answers, architecture A | vote | 0.776 ± 0.023 | 0.812 ± 0.020 | [0.706, 0.903] | 0.17 | strict_judge, 0.909 ± 0.032 |
