# §25c CWSE comparison, CORRECTED 7B re-run (Llama-2-7B-chat): G (GLEAN) and baselines

DECLARED second look at the §25 sealed questions (already scored once in §25, docs/cwse_comparison.md) under the corrected answer
cleaning of §25b.4 (lead-in lines ending with ':' skipped) and max_new_tokens 64; everything else as §25. The paper reports this run;
the original §25 numbers are shown alongside and kept in the log.

§20 decoding (T 0.6, top-k 50, top-p 0.9) with the §25 filler cleaning; labels as §25 (TriviaQA / SQuAD / NQ-Open: fuzzy_match vs
all gold answers; SVAMP: first number). (a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style:
mean ± std over 3 random 400-question subsets (SVAMP: all 300). CWSE values are REPORTED for LLaMA-2 7B (Wang, Liao & Zhang
2026, Table 2) on other questions with entailment labels: C1 is indicative, not a controlled comparison.

## squad (n 1200; hallucination rate 0.095; length-only AUROC 0.4957 [0.4348, 0.5606]; CWSE 7B reported 0.748)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC | §25 original protocol (a) / (b) |
|---|---|---|---|
| G | 0.8334 ± 0.0068 [0.7981, 0.8633] | 0.8127 ± 0.0164 | 0.8060 / 0.7956 |
| SAPLMA | 0.7416 ± 0.0088 [0.6933, 0.7883] | 0.7236 ± 0.0219 | 0.7911 / 0.7652 |
| linear_mean | 0.7477 ± 0.0000 [0.6965, 0.7920] | 0.7417 ± 0.0167 | 0.7528 / 0.7473 |
| linear_last | 0.7591 ± 0.0000 [0.7079, 0.8026] | 0.7472 ± 0.0345 | 0.7626 / 0.7273 |
| certainty-only | 0.7398 ± 0.0000 [0.6947, 0.7861] | 0.7491 ± 0.0460 | 0.6546 / 0.6441 |

- **C1** G (b) 0.8127 vs CWSE 7B 0.748 → holds (indicative)
- **C2** G − SAPLMA +0.0918 [+0.0551, +0.1315] → holds

## nq_open (n 1200; hallucination rate 0.695; length-only AUROC 0.5560 [0.5223, 0.5901]; CWSE 7B reported 0.722)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC | §25 original protocol (a) / (b) |
|---|---|---|---|
| G | 0.7249 ± 0.0079 [0.6952, 0.7541] | 0.7203 ± 0.0145 | 0.7081 / 0.7068 |
| SAPLMA | 0.6955 ± 0.0040 [0.6653, 0.7238] | 0.6921 ± 0.0186 | 0.7323 / 0.7304 |
| linear_mean | 0.7103 ± 0.0000 [0.6787, 0.7421] | 0.6994 ± 0.0186 | 0.6970 / 0.6825 |
| linear_last | 0.7244 ± 0.0000 [0.6952, 0.7511] | 0.7146 ± 0.0089 | 0.7325 / 0.7282 |
| certainty-only | 0.6782 ± 0.0000 [0.6417, 0.7093] | 0.6869 ± 0.0304 | 0.6680 / 0.6733 |

- **C1** G (b) 0.7203 vs CWSE 7B 0.722 → does not hold (indicative)
- **C2** G − SAPLMA +0.0294 [+0.0050, +0.0528] → holds

## svamp (n 300; hallucination rate 0.790; length-only AUROC 0.4650 [0.3874, 0.5408]; CWSE 7B reported 0.843)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC | §25 original protocol (a) / (b) |
|---|---|---|---|
| G | 0.7753 ± 0.0096 [0.7195, 0.8351] | 0.7753 ± 0.0000 | 0.8590 / 0.8590 |
| SAPLMA | 0.7607 ± 0.0089 [0.6997, 0.8183] | 0.7607 ± 0.0000 | 0.8274 / 0.8274 |
| linear_mean | 0.7979 ± 0.0000 [0.7398, 0.8521] | 0.7979 ± 0.0000 | 0.8635 / 0.8635 |
| linear_last | 0.8005 ± 0.0000 [0.7399, 0.8571] | 0.8005 ± 0.0000 | 0.8447 / 0.8447 |
| certainty-only | 0.5687 ± 0.0000 [0.4772, 0.6514] | 0.5687 ± 0.0000 | 0.6631 / 0.6631 |

- **C1** G (b) 0.7753 vs CWSE 7B 0.843 → does not hold (indicative)
- **C2** G − SAPLMA +0.0146 [-0.0322, +0.0605] → does not hold

## Claims summary (§25c; 6 claims, no multiplicity correction; §25 original in brackets)

| dataset | C1 (indicative) | C2 |
|---|---|---|
| squad | holds (holds) | holds (does not hold) |
| nq_open | does not hold (does not hold) | holds (does not hold) |
| svamp | does not hold (holds) | does not hold (does not hold) |
