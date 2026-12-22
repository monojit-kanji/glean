# §26 NQ-Open: 5k vs 1.2k training on the FRESH sealed NQ-Open test (llama2-7b-chat, scored once)

§26 was decided AFTER the §25c NQ-Open result (G (b) 0.7203 vs CWSE 0.722); everything was fixed before this test was opened
(docs/beat_plan.md §26). Protocol = §25c (§20 decoding, §25b.4 cleaning, fuzzy_match labels). 5k = the §25 train 1,200 + 3,800
new; 1.2k = the EXISTING §25c models (no retraining). Both on the same 1,200 fresh questions (disjoint from the §25 sealed test).
(a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style: mean ± std over 3 random 400-question
subsets. The CWSE value is REPORTED (LLaMA-2 7B, Table 2) on other questions with entailment labels: C1 is indicative.

n 1200; hallucination rate 0.674; length-only AUROC 0.5297 [0.4938, 0.5665]; CWSE 7B reported 0.722

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC |
|---|---|---|
| G5k | 0.7789 ± 0.0054 [0.7532, 0.8047] | 0.7723 ± 0.0111 |
| SAPLMA5k | 0.7192 ± 0.0060 [0.6919, 0.7477] | 0.7195 ± 0.0078 |
| linear_mean5k | 0.7388 ± 0.0000 [0.7098, 0.7703] | 0.7376 ± 0.0073 |
| linear_last5k | 0.7336 ± 0.0000 [0.7045, 0.7634] | 0.7314 ± 0.0091 |
| G1.2k | 0.7418 ± 0.0047 [0.7132, 0.7693] | 0.7303 ± 0.0213 |
| SAPLMA1.2k | 0.6951 ± 0.0075 [0.6675, 0.7231] | 0.6867 ± 0.0101 |
| linear_mean1.2k | 0.7061 ± 0.0000 [0.6736, 0.7362] | 0.6925 ± 0.0210 |
| linear_last1.2k | 0.6892 ± 0.0000 [0.6567, 0.7194] | 0.6749 ± 0.0066 |
| certainty-only | 0.6662 ± 0.0000 [0.6319, 0.6987] | 0.6512 ± 0.0172 |

## Claims (§26.5; 3 claims, no multiplicity correction)

- **C1** G5k (b) 0.7723 vs CWSE 7B 0.722 → holds (indicative)
- **C2** G5k − SAPLMA5k +0.0597 [+0.0423, +0.0800] → holds
- **C3** G5k − G1.2k +0.0371 [+0.0183, +0.0571] → holds
