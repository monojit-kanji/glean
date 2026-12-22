# §28 Part A: Llama-2-13B SQuAD, GLEAN vs SAPLMA vs CWSE (sealed test, scored once)

Protocol = §25c 7B SQuAD except the LLM (same 1,200 train / 300 val, the same 1,200 sealed ids, passage in the prompt, §20 decoding,
max_new_tokens 64, §25b.4 cleaning, fuzzy_match vs all gold answers). 13B SQuAD was dropped by amendment 6 and resumed by §28 after
the other 13B and §26 results were seen; the seal was closed until this run. (a) AUROC seed mean ± std [paired bootstrap 95% CI,
1,000 draws, seed 0]; (b) CWSE-style: mean ± std over 3 random 400-question subsets. The CWSE value is REPORTED (Wang, Liao & Zhang
2026) on other questions with entailment labels: C2 is descriptive.

n 1200; hallucination rate 0.087; length-only AUROC 0.5514 [0.4910, 0.6155]; CWSE 13B SQuAD reported 0.754

| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC |
|---|---|---|
| CWSE (reported) | – | 0.754 |
| GLEAN (G) | 0.8739 ± 0.0082 [0.8457, 0.8994] | 0.8618 ± 0.0154 |
| SAPLMA | 0.8043 ± 0.0089 [0.7581, 0.8437] | 0.8033 ± 0.0272 |
| linear_mean | 0.7804 ± 0.0000 [0.7337, 0.8258] | 0.7669 ± 0.0162 |
| linear_last | 0.8486 ± 0.0000 [0.8058, 0.8854] | 0.8329 ± 0.0183 |
| certainty-only | 0.5010 ± 0.0000 [0.4425, 0.5630] | 0.5418 ± 0.0529 |

## Claims (§28.A; 2 claims, no multiplicity correction)

- **C1** GLEAN − SAPLMA +0.0696 [+0.0408, +0.1011] → holds
- **C2** GLEAN (b) 0.8618 vs CWSE 13B 0.754 → holds (descriptive)
