# Final configurations A15: TriviaQA, fresh test set 2 (fixed 2026-11-17, validation only)

Written after chain N4 (jobs 43495–43502, all exit 0) and before any fresh2 question, answer or label was read.
Rules: docs/beat_plan.md §15, A15.3 (pre-declared 2026-11-16). All 2026-11-13 results in
docs/final_results.md stay exactly as reported; nothing here replaces them.

## 1. Data and labels

- **Sealed test:** `docs/fresh_test_ids/triviaqa_fresh2.json`. It holds 1,000 TriviaQA questions never used anywhere (seed 2030; ids sha256 prefix 4d5d15e657a3ccce). It is opened only by the line in §5, and each configuration in §3 is scored on it exactly once.
- **Training data:** cache `mistral-7b-instruct__short_a15`.
  - Train: 5,200 questions (the old 700 plus 4,500 from pool5k).
  - Validation: 650 questions (the old 150 plus 500 from pool5k).
  - Both splits are 32.0% hallucinations.
  - None of these questions overlap the old test split, the first fresh set or fresh2 (checked after K1).
- **Answers and labels:** short answers from Mistral-7B-Instruct-v0.2, labelled by fuzzy match at generation time (unchanged).
- **Label accuracy:**
  - against the user's adjudicated labels on the evaluation half: 1/50 errors = 2% [0.4%, 10.5%];
  - on the first fresh set (D4): 2/50.
  - These figures are printed next to every result.

## 2. Validation decisions (A15.3)

Validation set: 650 questions; mean ± std over 5 seeds. The 700-train figures are on the old 150-question validation set, so they are not comparable with the 650 column. The last column compares all runs on the same 150 questions (docs/a15_val_compare.json, recomputed on CPU from the saved predictions).

| Config | Run / folder | Overrides | Val AUROC (650) | Val LC-AUROC (650) | Same 150 Qs: AUROC / LC |
|---|---|---|---|---|---|
| R5k (TrackLGD reproduced) | a15_r5k | $A15 | 0.8904 ± 0.0035 | 0.8804 | 0.8763 / 0.8685 |
| G5k (TrackLGD+ ansgraph) | a15_g5k | $A15 $ANSG | 0.8886 ± 0.0026 | 0.8766 | 0.8696 / 0.8617 |
| F5k (noise model fam) | a15_g5k_fam | $A15 $ANSG nsr.noise=fam | 0.8898 ± 0.0025 | 0.8763 | 0.8709 / 0.8603 |
| LM5k (linear_mean; layer 14, C 0.01) | a15_baselines/plus_probes | $A15 | 0.8475 ± 0.0000 | 0.8259 | 0.8330 / 0.8091 |
| SP5k (SAPLMA; layer 16) | a15_baselines/plus_probes | $A15 | 0.8519 ± 0.0063 | 0.8390 | 0.8218 / 0.8092 |
| E5k (stack of G5k + LM5k, out-of-fold, seed 0) | plus_stack__a15_g5k | $A15 $ANSG | 0.8874 ± 0.0019 | 0.8753 | 0.8709 / 0.8622 |
| R700 | plus_short_ref | – | – | – | 0.7917 / 0.7760 |
| G700 | plus_short_ansgraph | $ANSG | – | – | 0.8166 / 0.8047 |
| F700 | plus_short_ansgraph_nsrfam | $ANSG nsr.noise=fam | – | – | 0.8171 / 0.8029 |
| LM700 | plus_short_baselines/plus_probes | – | – | – | 0.8319 / 0.8168 |
| SP700 | plus_short_baselines/plus_probes | – | – | – | 0.7792 / 0.7563 |

Variables: `A15="cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh2"`, `ANSG="graph.token_scope=answer"`.

**Decisions:**
1. **No re-gating:** the TrackLGD+ option stays ansgraph.
2. **E5k is not kept.** It scores 0.8874, which is 0.0011 *below* the better base, G5k (0.8886); keeping it needed more than one std (0.0026) above. E5k is not tested on fresh2.
3. **Headline (TrackLGD+ best) is G5k.**
   - F5k leads G5k by 0.0012, which is within one std (0.0025–0.0026), so it is a tie, and a tie goes to the simpler configuration.
   - Explicit: on validation, the reproduced TrackLGD (R5k, 0.8904) scores *above* both G5k and F5k. All differences are within one std.
4. **Best baseline for the claim test is SP5k** (0.8519 vs LM5k 0.8475).
5. **Data-size effect (descriptive, same 150 questions):**
   - R +0.085, G +0.053, F +0.054, SP +0.043; linear_mean +0.001.
   - The graph models gain most and overtake the linear probes; with 700 training questions linear_mean led.

## 3. Configurations tested once on fresh2

R5k, G5k (headline), F5k, LM5k, SP5k, plus the data-size references R700 (plus_short_ref) and F700 (plus_short_ansgraph_nsrfam). That makes 7 configurations, and E5k is excluded.
- **Folder layout:** the eval runs write `eval/triviaqa_fresh2/`; the linear probes write `plus_probes/fresh2/`.
- **Thresholds:** each seed's validation max-F1 threshold, taken from the run's own validation set (650 for the 5k runs, 150 for the 700 runs).

## 4. Claims on fresh2 (fixed in A15.3.5, repeated here)

All claims use the paired bootstrap of the seed-mean AUROC (1,000 draws, the same for all configurations). Plain and length-controlled AUROC, F1 and 95% CIs are reported for every row, with the label accuracy from §1 alongside.
- **"Beats reproduced TrackLGD":** the 95% CI of (G5k − R5k) lies above 0.
- **"Beats the best baseline":** the 95% CI of (G5k − SP5k) lies above 0.
- **"Beats the paper":** the AUROC CI lower end is above 0.9308, and the F1 CI lower end is above 0.8338.
- **"+5% goal":** above 0.977 AUROC and 0.875 F1.
- **Data size:** R700 vs R5k and F700 vs F5k are reported descriptively.

## 5. Unseal

UNSEAL triviaqa_fresh2 4d5d15e657a3ccce
