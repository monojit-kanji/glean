# Paper targets: what TrackLGD+ has to beat (Mistral-7B)

Written 2026-11-04, before any TrackLGD+ run. Source: TrackLGD paper, **Table 2** (mean ± std over 5 runs, Mistral-7B rows), transcribed in [paper_notes.md](paper_notes.md) §6.

## 1. TrackLGD, paper (Table 2, Mistral-7B)

| Dataset | AUROC | F1 |
|---|---|---|
| TruthfulQA | 0.9105 ± 0.0012 | 0.8371 ± 0.0050 |
| TriviaQA | 0.9308 ± 0.0025 | 0.8338 ± 0.0043 |
| SciQ | 0.9086 ± 0.0148 | 0.8312 ± 0.0144 |
| HaluEval | 0.9448 ± 0.0153 | 0.9122 ± 0.0180 |

The baselines in Table 2 (SAPLMA, HaluGNN, CausalGaze; paper_notes.md §6) are all below these values. paper_notes.md ("Inconsistencies", item 4) notes they look copied from CausalGaze's Table 1, which used a different split.

## 2. Where our reproduction stands (test, 2026-11-02; results/final_table.md)

These numbers come from splits that are now closed for this phase. They are context only, never a target to tune against.

| Dataset | AUROC (n≈150) | F1@0.5 | F1@val-max-F1 threshold | AUPR | Positive rate | Extra 1,000-question pool |
|---|---|---|---|---|---|---|
| TruthfulQA (hs, A, strict_judge) | 0.909 ± 0.032 | 0.031 ± 0.062 | 0.466 ± 0.065 | 0.583 | 0.10 (12/122) | – |
| TriviaQA (hs, A) | 0.845 ± 0.009 | 0.590 ± 0.051 | 0.647 ± 0.016 | 0.719 | 0.31 | AUROC 0.828, F1@val thr 0.623 |
| SciQ (hs, G) | 0.723 ± 0.018 | 0.241 ± 0.194 | 0.550 ± 0.008 | 0.571 | 0.32 | AUROC 0.655, F1@val thr 0.587 |
| HaluEval (provided answers, A) | 0.977 ± 0.003 | 0.973 | 0.973 | 0.986 | 0.50 | AUROC 0.990, F1@val thr 0.976 |

## 3. What "beat" means here (declared now, before any run)

- **Where:** only on the sealed fresh test sets (TriviaQA, SciQ, HaluEval: 1,000 new questions each), and for TruthfulQA on the 5-fold CV test folds, reported separately.
- **AUROC:** TrackLGD+ beats the paper on a dataset only if the **lower end of the 95% CI** of its seed-mean fresh-test AUROC lies above the paper's mean. A mean above the paper with the CI overlapping it is reported as "not significantly different".
- **F1:** the same rule, applied to F1 at the validation-chosen max-F1 threshold. F1@0.5 is reported next to it.
- **Fair comparison:** TrackLGD+ must also beat our reproduced TrackLGD and the Step 3 baselines on the same fresh test. Beating the paper's numbers alone is not enough, because the paper's answers, labels and splits differ from ours.

## 4. Caveats that limit the comparison

1. **The paper doesn't define its F1.** We use the F1 of the hallucination class (paper_notes.md A22).
2. **Positive-class F1 depends on the hallucination rate, so these F1 targets may be out of reach for reasons unrelated to the method:**
   - **TruthfulQA:** strict_judge labels are only about 10% hallucinations. Predicting "hallucination" for everything gives F1 ≈ 2p/(1+p) ≈ 0.18, so 0.837 would need near-perfect precision and recall.
   - **TriviaQA and SciQ:** the rate is ~0.30–0.35.
   - **The paper** doesn't report its rates.
   - **Extra metrics:** AUPR (which accounts for the rate) and macro-F1 are reported as context. They are never used for any choice, and they don't replace the pre-declared positive-class F1.
3. **Labels and answers differ from the paper's** (docs/gap_audit.md):
   - **Answers:** ours are hs-prompt answers with a median of 23–37 words; the paper's TriviaQA example is a few words (Table 7).
   - **Labels:** our labels are noisy. TruthfulQA's strict_judge misses 7 of 9 hallucinations in the blind gate sample.
   - **Consequence:** the reproduction gap on TriviaQA (−0.086) and SciQ (−0.186) comes largely from the task setup, which this phase is not allowed to change (labels stay fixed). Closing it with probe changes alone is unlikely; this is stated now so the result can't be framed after the fact.
4. **HaluEval already beats the paper** (0.977 vs 0.945 AUROC, 0.973 vs 0.912 F1). However, answer length alone gives 0.954, and TrackLGD with length controlled gives 0.797. For HaluEval the meaningful target is the **length-controlled AUROC**, which stays a reported metric (declared in improvement_plan.md §1).
5. **TruthfulQA CV** re-uses all 817 questions, including the reproduction's old test split; this is the only way to test on TruthfulQA. It is reported separately, as you asked, and its folds were fixed on 2026-11-04 before any run.

## 5. New goal (2026-11-05): beat the paper by 5% (relative) on every dataset

**Target** = the paper's Table 2 value × 1.05, for the paper's row of the **same LLM** we use. **"Beaten"** = the lower end of the 95% CI on the sealed fresh test (TruthfulQA: CV test folds) lies above the target. Both AUROC and F1 must be beaten on each dataset. F1 is the hallucination-class F1 at the validation-chosen threshold, with F1@0.5 reported next to it.

| LLM | TruthfulQA AUROC / F1 | TriviaQA AUROC / F1 | SciQ AUROC / F1 | HaluEval AUROC / F1 |
|---|---|---|---|---|
| **Mistral-7B (ours)** | **≥ 0.956 / ≥ 0.879** | **≥ 0.977 / ≥ 0.875** | **≥ 0.954 / ≥ 0.873** | **≥ 0.992 / ≥ 0.958** |
| Llama3-8B (if we switch) | ≥ 0.934 / ≥ 0.864 | ≥ 0.946 / ≥ 0.845 | ≥ 0.948 / ≥ 0.853 | ≥ 0.986 / ≥ 0.964 |
| Gemma2-9B (if we switch) | ≥ 0.952 / ≥ 0.887 | ≥ 0.973 / ≥ 0.869 | **≥ 1.017 (impossible: AUROC ≤ 1)** / ≥ 0.933 | ≥ 0.978 / ≥ 0.958 |

**What is reachable** (details: docs/ceiling_analysis.md):
- **Label noise caps the scores.** A detector of real hallucinations cannot score above roughly 1 − (label error rate) in AUROC against the labels it is scored on.
- **TriviaQA:** current labels are wrong on 2 of 30 checked answers, so the ceiling is ≈ 0.93, below the 0.977 target.
- **TruthfulQA (strict_judge on hs answers):** misses 7 of 9 hallucinations, so the ceiling is AUROC ≈ 0.88 and F1 ≈ 0.36.
- **Consequence:** these targets need more accurate labels, accepted only under rule 3 (blind manual check), before any model can meet them.
- **HaluEval:** AUROC 0.992 is borderline (extra pool 0.990 [0.984, 0.996] for reproduced TrackLGD). Its F1 target is already met there (0.976).
