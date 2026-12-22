# Final configuration A17/A18: SciQ, new sealed test set fresh_a17 (fixed 2026-11-20 17:30, validation only)

Written by scripts/make_final_config_a17.py from validation summaries only, before any fresh_a17 question, answer or label
was read (no fresh_a17 cache existed and the access log had no fresh_a17 line). Rules: docs/beat_plan.md §17 (A17, A18,
fixed 2026-11-20). All earlier results (13 Nov SciQ fresh set included) stay exactly as reported.

## 1. Data and labels
- **Sealed test:** `docs/fresh_test_ids/sciq_fresh_a17.json`, 1,000 never-used SciQ train questions (seed 2050; ids sha256
  prefix f75f640dee4e65b6). Opened only by the line in §5; each configuration in §3 is scored on it once.
- **Training data** (data/plus/sciq_a17_ids.json, nested): 5k = t5k, 7k5 = t5k + t7k5_add; one validation set of 1,000.
  Hallucination rate: 5k train 0.407, 7k5 train 0.407, validation 0.435.
- **Answers:** Mistral-7B-Instruct-v0.2 short answers (same prompt and sampling as every short setup), CPU offload, batch 64;
  labels: fuzzy at generation time (SciQ's TrackLGD+ primary labels; rule D unchanged). Label accuracy (dev eval half):
  3/50 = 6% [2.1%, 16.2%]; first SciQ fresh set vs the user: 3/50.

## 2. Validation (A17 validation set, 1,000 questions; mean ± std over 5 seeds; SAPLMA: its validation-chosen layer)

| Config | Run | Val AUROC | n val | Source |
|---|---|---|---|---|
| G5k | `a17_g5k` | 0.7813 ± 0.0045 | 1000 | `outputs/mistral-7b-instruct/sciq/a17_g5k/eval/sciq/summary_val.json` |
| G7k5 | `a17_g7k5` | 0.7871 ± 0.0023 | 1000 | `outputs/mistral-7b-instruct/sciq/a17_g7k5/eval/sciq/summary_val.json` |
| FT7k5 (final) | `a18_ft_g40k_7k5` | 0.7943 ± 0.0020 | 1000 | `outputs/mistral-7b-instruct/sciq/a18_ft_g40k_7k5/eval/sciq/summary_val.json` |
| ZS | `a18_zs_g40k` | 0.7407 ± 0.0050 | 1000 | `outputs/mistral-7b-instruct/sciq/a18_zs_g40k/eval/sciq/summary_val.json` |
| SP5k | `a17_baselines5k` | 0.7345 ± 0.0066 | 1000 | `outputs/mistral-7b-instruct/sciq/a17_baselines5k/plus_probes/summary_val.json` |
| SP7k5 (comparator) | `a17_baselines7k5` | 0.7459 ± 0.0012 | 1000 | `outputs/mistral-7b-instruct/sciq/a17_baselines7k5/plus_probes/summary_val.json` |
| ENS | `a17_g7k5+a17_baselines7k5` | 0.7782 ± 0.0007 | 1000 | `derived from outputs/mistral-7b-instruct/sciq/a17_g7k5/eval/sciq/val_predictions.csv + outputs/mistral-7b-instruct/sciq/a17_baselines7k5/plus_probes/val_predictions.csv` |

## 3. Decisions (rule 1, applied mechanically by the script)
- **Final configuration: FT7k5.** FT7k5 leads (0.7943 ± 0.0020); tied within one std of the leader: FT7k5 (0.7943, gap 0.0000); preference G (largest N) > FT > ENS > ZS -> FT7k5.
- **SAPLMA comparator: SP7k5.**
- **Tested once on fresh_a17:** G5k, G7k5, FT7k5, ZS, SP5k, SP7k5, and ENS (A17b; computed from the saved G7k5 and SP7k5 fresh predictions,
  standardised with their validation statistics, F1 threshold from ENS's own validation scores; no GPU job); descriptive references (never final, thresholds from their own 150-question
  validation set of 13 Nov): R0.7k, SCE0.7k, PROP0.7k.
- **Thresholds for F1:** each seed's validation max-F1 threshold from the run's own validation set.

| Config | Run / folder | EXTRA_OVERRIDES |
|---|---|---|
| G5k | `a17_g5k` | `cache_tag=short_a17_5k graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a17` |
| G7k5 | `a17_g7k5` | `cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a17` |
| FT7k5 | `a18_ft_g40k_7k5` | `cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a17` |
| ZS | `a18_zs_g40k` | `cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a17` |
| SP5k | `a17_baselines5k/plus_probes` | `cache_tag=short_a17_5k graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a17` |
| SP7k5 | `a17_baselines7k5/plus_probes` | `cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a17` |
| R0.7k | `plus_short_ref` | `dataset.fresh_set=fresh_a17` |
| SCE0.7k | `plus_short_sce` | `train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0 dataset.fresh_set=fresh_a17` |
| PROP0.7k | `plus_short_sce_nsrfam` | `train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0 nsr.noise=fam dataset.fresh_set=fresh_a17` |

## 4. Claims on fresh_a17 (beat_plan.md §17, repeated)
Paired question bootstrap, 1,000 draws (seed 0), the same draws for every configuration (scripts/final_tables_a17.py).
- **"Beats the paper" (single primary claim):** FT7k5's AUROC 95% CI lower end > 0.9086 (TrackLGD paper, SciQ, Mistral-7B).
  F1 reported against 0.8312, descriptively.
- **"Improves on our 13 Nov SciQ method":** the 95% CI of (FT7k5 − PROP0.7k) lies above 0 (same questions).
- **"Beats SAPLMA":** the 95% CI of (FT7k5 − SP7k5) lies above 0.
- **Descriptive:** data size (G5k, G7k5; R0.7k) and transfer (ZS, FT7k5 vs G7k5).

## 5. Unseal

UNSEAL sciq_fresh_a17 f75f640dee4e65b6
