# Final configuration A16: TriviaQA, fresh test set 3 (fixed 2026-11-20 04:36, validation only)

Written by scripts/make_final_config_a16.py after chain X, from validation summaries only, before any fresh3 question,
answer or label was read (no fresh3 cache existed and the access log had no fresh3 line). Rules: docs/beat_plan.md §16
A16.4 (fixed 2026-11-17), A16b (2026-11-18), A16c (engineering), A16d (2026-11-19: 40k cut, F20k not trained, the
tie tolerance is the leader's reported std), A16e (2026-11-19: 40k reinstated, F40k not trained). All earlier results
stay exactly as reported.

## 1. Data and labels
- **Sealed test:** `docs/fresh_test_ids/triviaqa_fresh3.json`, 1,000 never-used TriviaQA questions from the rc train files
  (seed 2040; ids sha256 prefix 0c3d5b03cad1d7c3). Opened only by the line in §5; each configuration in §3 is scored on it once.
- **Training data** (data/plus/triviaqa_a16_ids.json, nested): 10k = t10k, 20k = + t20k_add, 40k = + t40k_add; one
  validation set of 2,000 questions for all. Hallucination rate: 10k train 0.323, 20k train
  0.324, 40k train 0.323, validation 0.322.
- **Answers:** Mistral-7B-Instruct-v0.2 short answers, sampled (T 0.6, top-k 50, top-p 0.9), labelled by fuzzy match at
  generation time. A16c: answers 1–720 all-GPU, 721–4,512 CPU offload (both batch 16), 4,513–22,000 CPU offload at
  batch 64 (t40k_add included); fresh3 answers are generated with CPU offload at batch 64.
- **Label accuracy** (printed next to every result): fuzzy 1/50 = 2% [0.4%, 10.5%] on the dev evaluation half;
  2/50 on the first fresh set.

## 2. Validation (mean ± std over 5 seeds; SAPLMA: its validation-chosen layer)

| Config | Run | Val AUROC | n val | Source |
|---|---|---|---|---|
| G10k | `a16_g10k` | 0.9035 ± 0.0018 | 2000 | `outputs/mistral-7b-instruct/triviaqa/a16_g10k/eval/triviaqa/summary_val.json` |
| F10k | `a16_f10k` | 0.9038 ± 0.0022 | 2000 | `outputs/mistral-7b-instruct/triviaqa/a16_f10k/eval/triviaqa/summary_val.json` |
| G40k (final) | `a16_g40k` | 0.9189 ± 0.0017 | 2000 | `outputs/mistral-7b-instruct/triviaqa/a16_g40k/eval/triviaqa/summary_val.json` |
| SP10k | `a16_baselines10k` | 0.8766 ± 0.0027 | 2000 | `outputs/mistral-7b-instruct/triviaqa/a16_baselines10k/plus_probes/summary_val.json` |
| SP20k | `a16_baselines20k` | 0.8882 ± 0.0017 | 2000 | `outputs/mistral-7b-instruct/triviaqa/a16_baselines20k/plus_probes/summary_val.json` |
| SP40k (comparator) | `a16_baselines40k` | 0.8919 ± 0.0013 | 2000 | `outputs/mistral-7b-instruct/triviaqa/a16_baselines40k/plus_probes/summary_val.json` |
| G5k | `a15_g5k` | 0.8886 ± 0.0026 | 650 (A15 set, not comparable) | `outputs/mistral-7b-instruct/triviaqa/a15_g5k/eval/triviaqa/summary_val.json` |
| F5k | `a15_g5k_fam` | 0.8898 ± 0.0025 | 650 (A15 set, not comparable) | `outputs/mistral-7b-instruct/triviaqa/a15_g5k_fam/eval/triviaqa/summary_val.json` |
| SP5k | `a15_baselines` | 0.8519 ± 0.0063 | 650 (A15 set, not comparable) | `outputs/mistral-7b-instruct/triviaqa/a15_baselines/plus_probes/summary_val.json` |

## 3. Decisions (rule 1, applied mechanically by the script)
- **Final configuration: G40k.** G40k leads (0.9189 ± 0.0017); tied within one std of the leader: G40k (0.9189, gap 0.0000); G preferred over F -> G40k.
- **SAPLMA comparator: SP40k** (best SAPLMA size on validation: SP10k 0.8766, SP20k 0.8882, SP40k 0.8919).
- **Tested once on fresh3 (rule 3, A16d, A16e):** G10k, F10k, G40k, SP10k, SP20k, SP40k and the A15 references G5k, F5k, SP5k.
  F20k and F40k were not trained (A16d, A16e: time). **G20k: excluded from rule 1 and fresh3 (A16g: time; trained afterwards for validation only)**, declared before any validation result of it; never eligible as final. R5k (full graph) cannot run on compact features.
- **Thresholds for F1:** each seed's validation max-F1 threshold from the run's own validation set.

| Config | Run / folder | EXTRA_OVERRIDES |
|---|---|---|
| G10k | `a16_g10k` | `cache_tag=short_a16_10k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3` |
| F10k | `a16_f10k` | `cache_tag=short_a16_10k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3 nsr.noise=fam` |
| G40k | `a16_g40k` | `cache_tag=short_a16_40k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3` |
| SP10k | `a16_baselines10k/plus_probes` | `cache_tag=short_a16_10k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3` |
| SP20k | `a16_baselines20k/plus_probes` | `cache_tag=short_a16_20k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3` |
| SP40k | `a16_baselines40k/plus_probes` | `cache_tag=short_a16_40k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3` |
| G5k | `a15_g5k` | `cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh3 graph.token_scope=answer` |
| F5k | `a15_g5k_fam` | `cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh3 graph.token_scope=answer nsr.noise=fam` |
| SP5k | `a15_baselines/plus_probes` | `cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh3` |

## 4. Claims on fresh3 (A16.4 rule 4 and A16b, repeated)
Paired question bootstrap, 1,000 draws (seed 0), the same draws for every configuration (scripts/final_tables_a16.py).
- **"Beats the paper" (single primary claim):** G40k's fresh3 AUROC 95% CI lower end > 0.9308. F1 reported against 0.8338, descriptively.
- **"Beats SAPLMA":** the 95% CI of (G40k − SP40k) lies above 0.
- **Data size:** G5k / G10k / G40k and F5k / F10k against N on fresh3, descriptive. G20k enters only the VALIDATION scaling curve (10k / 20k / 40k on the same 2,000 questions), trained after the fresh3 scoring (A16g).
- **A16b (secondary, descriptive):** G40k's fresh3 seed-mean AUROC against the paper's 0.931, with its 95% CI and the
  share of the same bootstrap draws above 0.931 (also shown above 0.9308).

## 5. Unseal

UNSEAL triviaqa_fresh3 0c3d5b03cad1d7c3
