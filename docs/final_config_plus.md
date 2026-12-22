# TrackLGD+ final configurations (Step 5): FIXED on validation, 2026-11-13

Fixed on 2026-11-13 from validation results only (N2a, N2b, N2c; run_log.md), under amendments A13 (beat_plan.md §12) and A14 (§13), at the user's request. No sealed fresh test set and no TruthfulQA CV test fold had been opened before this file was written (`docs/fresh_test_ids/access_log.jsonl` did not exist).

Each configuration below is tested **once** on its dataset's sealed test. Nothing is refitted, re-chosen or re-thresholded on test data:
- layers, C, epochs and checkpoints come from training and validation;
- F1 thresholds are each seed's validation max-F1 threshold;
- length bins come from validation.

The code refuses a second test of any configuration (`src/evaluate.py --fresh` / `eval_test`, `src/plus/fresh_linear.py`).

## 1. Setups and labels (fixed before N2; label_scoring.md)

| Dataset | Answers | Evaluation labels (same labeller on the sealed test) | Label accuracy (adjudicated human labels, D3 eval half) |
|---|---|---|---|
| TriviaQA | short (rule B, adjudicated) | fuzzy (generation-time; rule D: unchanged) | 1/50 errors = 2% [0.4%, 10.5%] (FA 0, miss 1) |
| SciQ | short (rule B) | fuzzy (generation-time; rule D: unchanged) | 3/50 = 6% [2.1%, 16.2%] (FA 3, miss 0) |
| HaluEval | provided answers | provided labels | not human-checked (the dataset's own labels) |
| TruthfulQA | short (user-approved; CV over 817) | bleurt_diff (D2) | 9/50 = 18% [9.8%, 30.8%] (FA 2, miss 7); κ 0.39 between annotators, one-annotator figure (limitation) |

**Secondary evaluation (D4):** 50 blind human labels each on TriviaQA and SciQ fresh answers. They give the fresh-set label accuracy and a human-label AUROC.

## 2. Outcome of the A14 keep rule: the length adversary is NOT kept

- **(a) No-loss check: passes** on both datasets:
  - SciQ short: fam_advb 0.7250 ± 0.0384 vs fam 0.7200 ± 0.0397;
  - TriviaQA short: 0.8137 ± 0.0134 vs 0.8171 ± 0.0133.
- **(b) Leakage reduction: fails** on both. Leakage is the mean within-class fresh-ridge R² of h on the linear backbone. The bounded adversary *raises* it instead of lowering it by more than 0.05:
  - SciQ: fam 0.504 → fam_advb 0.813;
  - TriviaQA: fam 0.620 → fam_advb 0.872.

**Consequence (A14.3/A14.4 and the user's conditions):**
- The proposed method on the sealed test is the **noise model alone (`fam`)**, on both backbones.
- Both adversary versions are reported as negative results. No further adversary variant is run.
- HaluEval has no proposed-method row: there is a single labeller, so there is no noise model, and the adversary was dropped.

## 3. Configurations tested on the sealed test (A13 item 5)

Run folders are under `outputs/mistral-7b-instruct/<dataset>/`.
- `$SCE` = `train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0`
- `$ANSG` = `graph.token_scope=answer`
- `$COMBO` = `model.readout_scope=answer graph.token_scope=answer` + `$SCE`
- `$TL` = `labels.set=bleurt_diff labels.method=bleurt_diff`

Validation numbers are the mean ± std over 5 seeds; for TruthfulQA, the mean over the 5 folds ± the std of the fold means.

### TriviaQA (EXP=plus_short; sealed: `docs/fresh_test_ids/triviaqa.json`, 1,000 fresh questions)

| Role | Run / folder (method) | Overrides | Val AUROC | Val length-controlled AUROC |
|---|---|---|---|---|
| TrackLGD reproduced (R) | plus_short_ref | – | 0.7917 ± 0.0068 | 0.7760 |
| Best TrackLGD+ | plus_short_ansgraph | $ANSG | 0.8166 ± 0.0123 | 0.8047 |
| **Proposed, TrackLGD+ backbone** | plus_short_ansgraph_nsrfam | $ANSG nsr.noise=fam | 0.8171 ± 0.0133 | 0.8029 |
| **Proposed, linear backbone** | plus_short_nsr/nsr_linear (fam; layer 14, inputs state + cons) | – | 0.8391 ± 0.0056 | 0.8247 |
| Baselines | plus_short_baselines/plus_probes (signals_lr, linear_last, linear_mean, saplma, haloscope); plus_short_baselines/plus_sep (sep) | – | 0.7596 / 0.7916 / 0.8319 / 0.7792 / 0.6999; SEP 0.8211 | |

### SciQ (EXP=plus_short; sealed: `docs/fresh_test_ids/sciq.json`, 1,000 fresh questions from SciQ train)

| Role | Run / folder (method) | Overrides | Val AUROC | Val length-controlled AUROC |
|---|---|---|---|---|
| R | plus_short_ref | – | 0.7107 ± 0.0315 | 0.6767 |
| Best TrackLGD+ | plus_short_sce | $SCE | 0.7201 ± 0.0517 | 0.6952 |
| **Proposed, TrackLGD+ backbone** | plus_short_sce_nsrfam | $SCE nsr.noise=fam | 0.7200 ± 0.0397 | 0.6899 |
| **Proposed, linear backbone** | plus_short_nsr/nsr_linear (fam; layer 19, state + cons) | – | 0.7093 ± 0.0093 | 0.6796 |
| Baselines | plus_short_baselines/plus_probes (signals_lr, linear_last, linear_mean, saplma, haloscope); plus_short_baselines/plus_sep (sep) | – | 0.6779 / 0.7284 / 0.7123 / 0.7439 / 0.5764; SEP 0.7502 | |

### HaluEval (EXP=plus_base; sealed: `docs/fresh_test_ids/halueval.json`, 1,000 questions, 500/500 provided answers)

| Role | Run / folder (method) | Overrides | Val AUROC | Val length-controlled AUROC |
|---|---|---|---|---|
| R | plus_ref | – | 0.9978 ± 0.0007 | 0.9884 |
| Best TrackLGD+ (transfer configuration, A3) | plus_combo | $COMBO | 0.9982 ± 0.0004 | 0.9909 |
| Proposed method | **none** (single labeller, adversary dropped: A14.4) | | | |
| Baselines | plus_baselines/plus_probes (signals_lr, linear_last, linear_mean, saplma, haloscope); plus_baselines/plus_sep (sep) | – | 0.9708 / 0.9977 / 0.9986 / 0.9981 / 0.8476; SEP 0.5996 | |

### TruthfulQA (EXP=plus_short, FOLDS 0–4; sealed: the CV test folds of `docs/fresh_test_ids/truthfulqa_cv_folds.json`, 817 questions in all)

| Role | Run / folder (method) | Overrides | Val AUROC (fold mean) | Val length-controlled AUROC |
|---|---|---|---|---|
| R | plus_short_ref_f* | $TL | 0.7474 ± 0.0574 | 0.7452 |
| Best TrackLGD+ (transfer configuration; **FLAG: below R on validation**) | plus_short_combo_f* | $COMBO $TL | 0.7132 ± 0.0812 | 0.7099 |
| **Proposed, TrackLGD+ backbone** | plus_short_combo_nsrfam_f* | $COMBO $TL nsr.noise=fam | 0.7324 ± 0.0694 | 0.7287 |
| **Proposed, linear backbone** | plus_short_nsr_f*/nsr_linear (fam; state + cons) | $TL | 0.7299 ± 0.0438 | 0.7241 |
| Baselines | plus_short_baselines_f*/plus_probes (signals_lr, linear_last, linear_mean, saplma, haloscope); plus_short_baselines_f*/plus_sep (sep) | $TL | 0.5456 / 0.7732 / 0.7708 / 0.7613 / 0.6500; SEP 0.6375 | |

**Flags:**
- **No re-gating on short answers.** On short answers each dataset uses its hs gate choice (A13.2).
- **TruthfulQA takes the transfer configuration** (A3), which is below R on validation.
- **All baselines' layers and C were chosen on the same validation set.** Their validation numbers are therefore optimistic.

## 4. Reporting rules, fixed before any test result

1. **Headline number per configuration:** test AUROC averaged over the 5 seeds. Its 95% CI comes from a question bootstrap with the same draws for every seed (`bootstrap_mean_auroc_ci`, `eval.bootstrap` draws).
   - A claim to beat a target needs the CI's lower end above the target (beat_plan targets: AUROC TruthfulQA 0.956, TriviaQA 0.977, SciQ 0.954, HaluEval 0.992).
2. **F1:** each seed's validation max-F1 threshold applied to test; mean ± std over seeds. F1 targets: TruthfulQA 0.879, TriviaQA 0.875, SciQ 0.873, HaluEval 0.958.
3. **Plain and length-controlled AUROC** for every row. Length-controlled AUROC uses answer-length bins with edges from validation. The length-only AUROC is reported as a reference.
4. **TruthfulQA:**
   - Headline: the mean over the 5 test folds of each fold's seed-mean test AUROC (each fold scored by the models trained without it).
   - 95% CI: questions are resampled within each fold's test part, with the same draws for all seeds, and the fold AUROCs are averaged.
   - Secondary: AUROC pooled over all 817 out-of-fold predictions.
   - F1 per fold uses that fold's validation thresholds.
5. **Label accuracy** (§1) is printed next to every result. On TriviaQA and SciQ it is also printed with the D4 fresh-set accuracy once the user's blind labels exist.
6. **Configuration counts** per dataset (run_log.md) are reported with the tables. They include every adversary attempt.
7. **Ablations stay validation-only:** ind, ind_adv, fam_adv, fam_b0_adv, fam_madv, the bce variants, all adversary variants and the TrackLGD+ hook variants.

Seal lines go below this heading only when the table is complete:

## Seal

Fixed 2026-11-13 after the configurations above; each line opens that dataset's sealed test for the configurations above only.

UNSEAL triviaqa 796d13140091ef73
UNSEAL sciq 175162f759cdb317
UNSEAL halueval 22d3da634548da62
UNSEAL truthfulqa 833dc907358eea06
