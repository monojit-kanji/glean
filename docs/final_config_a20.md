# Final configuration A20: SciQ, sealed set fresh_a20 (fixed 2026-11-21 14:09, validation only)

Written by scripts/make_final_config_a20.py from validation summaries, run configs and split files only, before any fresh_a20
answer or label was read through the seal (no fresh_a20 cache existed and the access log had no fresh_a20 line). Rules:
docs/beat_plan.md §19 (A20, fixed 2026-11-21 01:21 IST). All earlier results stay exactly as reported; fresh_a17 and the first
SciQ sealed set are closed and were not read.

## 1. Data
- **Sealed test fresh_a20:** `docs/fresh_test_ids/sciq_fresh_a20.json`, 1,000 questions drawn (seed 2060) from the A17
  training block t7k5_add (ids sha256 prefix 754ed4c58dbbcfcf). **fresh_a20 was carved from former training data**: G7k5, FT7k5, SP7k5
  and ENS trained on it and are never scored on it. **No model evaluated in A20 trained on any fresh_a20 question, and these
  questions were never scored before.** Their answers were generated in A17 (same prompt and sampling as every short setup) and
  are read only through the seal (`src.plus.a20.build_fresh`).
- **Training data (6k5):** t5k (5,000) + the 1,500 t7k5_add questions not in fresh_a20; hallucination rate 0.408.
  **Validation:** the A17 validation set (1,000; rate 0.435), the same for every candidate.
- **V2 samples:** 19,500 sampled answers (3 per training question; T 0.6, top-k 50, top-p 0.9, first line +
  first sentence; fuzzy labels at generation time; rate 0.409). V2 trains on 26,000 answers.

## 2. Validation (A17 validation set, 1,000 questions; mean ± std over 5 seeds; 13 Nov references: their own 150-question validation)

| Config | Run | Val AUROC | n val | Source |
|---|---|---|---|---|
| B | `a20_b` | 0.7903 ± 0.0034 | 1000 | `outputs/mistral-7b-instruct/sciq/a20_b/eval/sciq/summary_val.json` |
| V2 | `a20_v2` | 0.7917 ± 0.0032 | 1000 | `outputs/mistral-7b-instruct/sciq/a20_v2/eval/sciq/summary_val.json` |
| V1 (final) | `a20_v1` | 0.7937 ± 0.0009 | 1000 | `outputs/mistral-7b-instruct/sciq/a20_v1/eval/sciq/summary_val.json` |
| G5k | `a17_g5k` | 0.7813 ± 0.0045 | 1000 | `outputs/mistral-7b-instruct/sciq/a17_g5k/eval/sciq/summary_val.json` |
| SP5k | `a17_baselines5k` | 0.7345 ± 0.0066 | 1000 | `outputs/mistral-7b-instruct/sciq/a17_baselines5k/plus_probes/summary_val.json` |
| ZS | `a18_zs_g40k` | 0.7407 ± 0.0050 | 1000 | `outputs/mistral-7b-instruct/sciq/a18_zs_g40k/eval/sciq/summary_val.json` |
| R0.7k | `plus_short_ref` | 0.7107 ± 0.0315 | 150 | `outputs/mistral-7b-instruct/sciq/plus_short_ref/eval/sciq/summary_val.json` |
| SCE0.7k | `plus_short_sce` | 0.7201 ± 0.0517 | 150 | `outputs/mistral-7b-instruct/sciq/plus_short_sce/eval/sciq/summary_val.json` |
| PROP0.7k | `plus_short_sce_nsrfam` | 0.7200 ± 0.0397 | 150 | `outputs/mistral-7b-instruct/sciq/plus_short_sce_nsrfam/eval/sciq/summary_val.json` |

## 3. Decision (Rule 1, applied mechanically by the script)
- **Final configuration: V1.** V1 leads (0.7937 ± 0.0009); tied within the leader's std: V1 (0.7937, gap 0.0000); among tied B wins, otherwise V2 > V1 -> V1.
- **Scored once on fresh_a20:** B, V2, V1 (candidates) and G5k, SP5k, ZS, R0.7k, SCE0.7k, PROP0.7k (descriptive references; thresholds from
  their own validation sets). F1 uses each seed's validation max-F1 threshold.
- **Never scored on fresh_a20 (HARD RULE, §19.1):** G7k5 (a17_g7k5), FT7k5 (a18_ft_g40k_7k5), SP7k5 (a17_baselines7k5), ENS (A17b, from G7k5 + SP7k5).

| Config | Run / folder | EXTRA_OVERRIDES (scoring) |
|---|---|---|
| B | `a20_b` | `cache_tag=short_a20_6k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a20` |
| V2 | `a20_v2` | `cache_tag=short_a20_6k5v2 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a20` |
| V1 | `a20_v1` | `cache_tag=short_a20_6k5full graph.token_scope=all dataset.fresh_set=fresh_a20` |
| G5k | `a17_g5k` | `cache_tag=short_a17_5k graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a20` |
| SP5k | `a17_baselines5k/plus_probes` | `cache_tag=short_a17_5k graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a20` |
| ZS | `a18_zs_g40k` | `cache_tag=short_a20_6k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a20` |
| R0.7k | `plus_short_ref` | `dataset.fresh_set=fresh_a20` |
| SCE0.7k | `plus_short_sce` | `train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0 dataset.fresh_set=fresh_a20` |
| PROP0.7k | `plus_short_sce_nsrfam` | `train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0 nsr.noise=fam dataset.fresh_set=fresh_a20` |

Training (B, V2, V1) used the same overrides plus `train.init_from=outputs/mistral-7b-instruct/triviaqa/a16_g40k/seed{seed}/best.pt`.

## 4. HARD RULE check (src.plus.a20; repeated by every scoring job before the seal opens)

| Config | Runs and caches it trained / validated on (init chain included) | fresh_a20 questions among them |
|---|---|---|
| B | outputs/mistral-7b-instruct/sciq/a20_b (short_a20_6k5); outputs/mistral-7b-instruct/triviaqa/a16_g40k (short_a16_40k) | 0 |
| V2 | outputs/mistral-7b-instruct/sciq/a20_v2 (short_a20_6k5v2); outputs/mistral-7b-instruct/triviaqa/a16_g40k (short_a16_40k) | 0 |
| V1 | outputs/mistral-7b-instruct/sciq/a20_v1 (short_a20_6k5full); outputs/mistral-7b-instruct/triviaqa/a16_g40k (short_a16_40k) | 0 |
| G5k | outputs/mistral-7b-instruct/sciq/a17_g5k (short_a17_5k) | 0 |
| SP5k | outputs/mistral-7b-instruct/sciq/a17_baselines5k (short_a17_5k) | 0 |
| ZS | outputs/mistral-7b-instruct/sciq/a18_zs_g40k (short_a20_6k5); outputs/mistral-7b-instruct/triviaqa/a16_g40k (short_a16_40k) | 0 |
| R0.7k | outputs/mistral-7b-instruct/sciq/plus_short_ref (short) | 0 |
| SCE0.7k | outputs/mistral-7b-instruct/sciq/plus_short_sce (short) | 0 |
| PROP0.7k | outputs/mistral-7b-instruct/sciq/plus_short_sce_nsrfam (short) | 0 |

## 5. Claims on fresh_a20 (beat_plan.md §19.5, repeated)
Paired question bootstrap, 1,000 draws (seed 0), the same draws for every configuration (scripts/final_tables_a20.py).
- **Primary, "the variant improves SciQ":** the 95% CI of (V1 − B) lies above 0.
- **Also reported:** every variant − B (V2 − B, V1 − B), B − G5k, V1 − PROP0.7k, V1 − SP5k; the paper's 0.9086
  (descriptive only).

## 6. Unseal

UNSEAL sciq_fresh_a20 754ed4c58dbbcfcf
