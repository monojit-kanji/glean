# A19 final configuration (SciQ consistency; first SciQ sealed set), written 2026-11-21T00:12:15+05:30

Declared in docs/beat_plan.md §18 (2026-11-20 20:49 IST), §18.1 (20:57) and §18.2 (21:04; FT7k5 input = logit(p),
p clipped to [1e-6, 1 - 1e-6]), all before any code change or result. Written by
scripts/make_final_config_a19.py from VALIDATION data only (the 1,000 A17 validation answers), before the first
SciQ sealed set was touched for A19. fresh_a17 is CLOSED and is not read.

## Protocol

- Sealed set: docs/fresh_test_ids/sciq.json (1000 questions), opened 13 Nov by the EXISTING line `UNSEAL sciq 175162f759cdb317` in docs/final_config_plus.md (present: True).
- No new UNSEAL line is needed; this file fixes the A19 configurations and their fitted models before scoring.
- Each configuration below is scored ONCE (scripts/final_tables_a19.py); every result is reported.

## Configurations

- **(i) FT7k5** = a18_ft_g40k_7k5, eval_fresh with `cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh`.
- **(ii) FT7k5+CONS**: per seed, logistic regression on [logit(FT7k5 seed-s score), c_agree, c_rouge, c_entropy, c_nclusters, c_pair_rouge];
  inputs standardised with validation mean / population std; sklearn defaults (L2, C=1), max_iter=1000; fitted on
  validation only; F1 threshold = validation max-F1. Coefficients in final_config_a19.json (applied, never refit).
- **(iii) CONS** (descriptive): the same recipe on the 5 consistency features alone (one model).

## Claims (fixed in §18)

- "Consistency helps" = 95% CI of (FT7k5+CONS − FT7k5) > 0 (paired question bootstrap, 1,000 draws, seed 0).
- Paired differences against every 13 Nov SciQ configuration on the same set (their saved predictions).
- Secondary: AUROC on the user's 50 blind human labels (D4). The paper's 0.9086 is compared descriptively.

## Consistency settings

- Validation samples: {"k": 10, "seed": 20261106, "batch_questions": 6, "temperature": 0.6, "top_k": 50, "top_p": 0.9, "max_new_tokens": 32, "first_line_only": true, "first_sentence_only": true, "jaccard_equiv": 0.6}
- First fresh set's samples (13 Nov): {"k": 10, "seed": 20261106, "batch_questions": 2, "temperature": 0.6, "top_k": 50, "top_p": 0.9, "max_new_tokens": 32, "first_line_only": true, "first_sentence_only": true, "jaccard_equiv": 0.6}
- Differences (validation vs fresh 13 Nov vs plus_short.yaml) other than batch_questions: none

## Validation (A17 validation set, 1,000 answers; fuzzy labels)

| Configuration | Val AUROC (in-sample for the LR) | 5-fold CV inside validation (descriptive) |
|---|---|---|
| FT7k5 | 0.7943 ± 0.0020 | – |
| FT7k5+CONS | 0.7981 ± 0.0016 | 0.7912 ± 0.0017 |
| CONS | 0.6671 ± 0.0000 | 0.6587 ± 0.0000 |

Single features on validation (descriptive AUROC, raw orientation): c_agree 0.347, c_rouge 0.370, c_entropy 0.655, c_nclusters 0.653, c_pair_rouge 0.366, length_only (n_answer) 0.638

