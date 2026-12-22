# §25 CWSE comparison: G (GLEAN) and baselines on SQuAD, NQ-Open, SVAMP (llama2-7b-chat; sealed tests, scored once)

§20 decoding (T 0.6, top-k 50, top-p 0.9); labels fixed in beat_plan.md §25 (SQuAD / NQ-Open: the TriviaQA fuzzy_match function vs all gold answers;
SVAMP: first number, |pred − gold| < 1e-6). (a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0];
(b) CWSE-style: mean ± std over 3 random 400-question subsets (SVAMP: all 300). CWSE values are REPORTED by Wang, Liao &
Zhang (2026) for LLaMA-2 7B on other questions with entailment labels: C1 is indicative, not a controlled comparison.

## squad (n 1200; hallucination rate 0.114; length-only AUROC 0.5802 [0.5239, 0.6402]; CWSE reported 0.748)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC |
|---|---|---|
| G | 0.8060 ± 0.0202 [0.7698, 0.8391] | 0.7956 ± 0.0275 |
| SAPLMA | 0.7911 ± 0.0203 [0.7537, 0.8298] | 0.7652 ± 0.0269 |
| linear_mean | 0.7528 ± 0.0000 [0.7072, 0.7939] | 0.7473 ± 0.0407 |
| linear_last | 0.7626 ± 0.0000 [0.7166, 0.8099] | 0.7273 ± 0.0279 |
| certainty-only | 0.6546 ± 0.0000 [0.6050, 0.7017] | 0.6441 ± 0.0035 |

- **C1** G (b) 0.7956 vs CWSE 0.748 → holds (indicative)
- **C2** G − SAPLMA +0.0149 [-0.0106, +0.0423] → does not hold

## nq_open (n 1200; hallucination rate 0.693; length-only AUROC 0.5468 [0.5119, 0.5816]; CWSE reported 0.722)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC |
|---|---|---|
| G | 0.7081 ± 0.0066 [0.6754, 0.7390] | 0.7068 ± 0.0172 |
| SAPLMA | 0.7323 ± 0.0089 [0.7035, 0.7577] | 0.7304 ± 0.0161 |
| linear_mean | 0.6970 ± 0.0000 [0.6643, 0.7276] | 0.6825 ± 0.0282 |
| linear_last | 0.7325 ± 0.0000 [0.6988, 0.7621] | 0.7282 ± 0.0129 |
| certainty-only | 0.6680 ± 0.0000 [0.6345, 0.6995] | 0.6733 ± 0.0278 |

- **C1** G (b) 0.7068 vs CWSE 0.722 → does not hold (indicative)
- **C2** G − SAPLMA -0.0242 [-0.0487, +0.0029] → does not hold

## svamp (n 300; hallucination rate 0.800; length-only AUROC 0.4799 [0.4066, 0.5523]; CWSE reported 0.843)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC |
|---|---|---|
| G | 0.8590 ± 0.0072 [0.8062, 0.9053] | 0.8590 ± 0.0000 |
| SAPLMA | 0.8274 ± 0.0065 [0.7795, 0.8733] | 0.8274 ± 0.0000 |
| linear_mean | 0.8635 ± 0.0000 [0.8092, 0.9077] | 0.8635 ± 0.0000 |
| linear_last | 0.8447 ± 0.0000 [0.7939, 0.8925] | 0.8447 ± 0.0000 |
| certainty-only | 0.6631 ± 0.0000 [0.5871, 0.7276] | 0.6631 ± 0.0000 |

- **C1** G (b) 0.8590 vs CWSE 0.843 → holds (indicative)
- **C2** G − SAPLMA +0.0316 [-0.0079, +0.0691] → does not hold

## TriviaQA (not rerun; earlier results, labelled; CWSE reported 0.783; no claim)

| Source | G | SAPLMA | linear_mean | linear_last |
|---|---|---|---|---|
| §20 (1.2k train) | 0.8417 [0.8053, 0.8744] | 0.8356 [0.8018, 0.8647] | 0.8274 [0.7856, 0.8626] | 0.8307 [0.7923, 0.8646] |
| §22 (5k train) | 0.8827 [0.8503, 0.9093] | 0.8591 [0.8249, 0.8876] | 0.8420 [0.8084, 0.8751] | 0.8005 [0.7549, 0.8391] |

## Claims summary (§25.5; 6 claims, no multiplicity correction)

| dataset | C1 (indicative) | C2 |
|---|---|---|
| squad | holds | does not hold |
| nq_open | does not hold | does not hold |
| svamp | holds | does not hold |
