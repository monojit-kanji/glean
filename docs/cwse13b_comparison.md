# §25b CWSE comparison with Llama-2-13B-chat: G (GLEAN) and baselines (sealed tests, scored once)

§20 decoding (T 0.6, top-k 50, top-p 0.9) with the §25 filler cleaning; labels as §25 (TriviaQA / SQuAD / NQ-Open: fuzzy_match vs
all gold answers; SVAMP: first number). (a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style:
mean ± std over 3 random 400-question subsets (SVAMP: all 300). CWSE values are REPORTED for LLaMA-2 13B (Wang, Liao & Zhang
2026, Table 3) on other questions with entailment labels: C1 is indicative, not a controlled comparison.

## squad: not run: compute cost (§25b.6, amendment 6 of 2026-11-25: 13B SQuAD was dropped before any 13B sealed result was seen, to free GPU time for §26; its sealed test was never opened)

## triviaqa (n 500; hallucination rate 0.306; length-only AUROC 0.5143 [0.4601, 0.5694]; CWSE 13B reported 0.738)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC | 7B (§25) (a) AUROC |
|---|---|---|---|
| G | 0.8137 ± 0.0064 [0.7743, 0.8480] | 0.8262 ± 0.0147 | – (not run for 7B) |
| SAPLMA | 0.8073 ± 0.0075 [0.7670, 0.8408] | 0.8214 ± 0.0089 | – (not run for 7B) |
| linear_mean | 0.7939 ± 0.0000 [0.7486, 0.8315] | 0.8048 ± 0.0156 | – (not run for 7B) |
| linear_last | 0.8296 ± 0.0000 [0.7912, 0.8657] | 0.8393 ± 0.0103 | – (not run for 7B) |
| certainty-only | 0.6689 ± 0.0000 [0.6169, 0.7192] | 0.6690 ± 0.0031 | – (not run for 7B) |

- **C1** G (b) 0.8262 vs CWSE 13B 0.738 → holds (indicative)
- **C2** G − SAPLMA +0.0064 [-0.0190, +0.0310] → does not hold

## nq_open (n 1200; hallucination rate 0.637; length-only AUROC 0.5512 [0.5183, 0.5854]; CWSE 13B reported 0.706)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC | 7B (§25) (a) AUROC |
|---|---|---|---|
| G | 0.7146 ± 0.0037 [0.6834, 0.7433] | 0.7131 ± 0.0238 | 0.7081 |
| SAPLMA | 0.7100 ± 0.0029 [0.6814, 0.7352] | 0.7143 ± 0.0268 | 0.7323 |
| linear_mean | 0.7002 ± 0.0000 [0.6699, 0.7314] | 0.7002 ± 0.0253 | 0.6970 |
| linear_last | 0.7142 ± 0.0000 [0.6847, 0.7428] | 0.7250 ± 0.0249 | 0.7325 |
| certainty-only | 0.6081 ± 0.0000 [0.5749, 0.6389] | 0.6046 ± 0.0215 | 0.6680 |

- **C1** G (b) 0.7131 vs CWSE 13B 0.706 → holds (indicative)
- **C2** G − SAPLMA +0.0046 [-0.0204, +0.0289] → does not hold

## svamp (n 300; hallucination rate 0.943; length-only AUROC 0.7029 [0.5769, 0.8240]; CWSE 13B reported 0.879)

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC | 7B (§25) (a) AUROC |
|---|---|---|---|
| G | 0.9188 ± 0.0097 [0.8815, 0.9500] | 0.9188 ± 0.0000 | 0.8590 |
| SAPLMA | 0.8909 ± 0.0049 [0.8361, 0.9363] | 0.8909 ± 0.0000 | 0.8274 |
| linear_mean | 0.8786 ± 0.0000 [0.8057, 0.9396] | 0.8786 ± 0.0000 | 0.8635 |
| linear_last | 0.8557 ± 0.0000 [0.7737, 0.9267] | 0.8557 ± 0.0000 | 0.8447 |
| certainty-only | 0.3328 ± 0.0000 [0.2162, 0.4468] | 0.3328 ± 0.0000 | 0.6631 |

- **C1** G (b) 0.9188 vs CWSE 13B 0.879 → holds (indicative)
- **C2** G − SAPLMA +0.0279 [-0.0081, +0.0655] → does not hold

## Claims summary (§25b; 6 claims over 3 datasets, no multiplicity correction)

| dataset | C1 (indicative) | C2 |
|---|---|---|
| triviaqa | holds | does not hold |
| nq_open | holds | does not hold |
| svamp | holds | does not hold |
| squad | not run (compute; §25b.5) | not run (compute; §25b.5) |
