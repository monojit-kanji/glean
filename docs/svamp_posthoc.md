# SVAMP post-hoc relabelling (§28 Part B): Llama-2 13B and 7B

**post-hoc (number_eq relabelling; test results under the first-number rule were already seen).**

The first-number rule mislabelled equation-style answers; this was found AFTER the 7B and 13B SVAMP sealed results were seen
(docs/filler_robustness.md Part 3). The rule number_eq (§28.B) takes the first number after the LAST '='. It was accepted by the
user's blind check of 50 13B test answers (48/50 agree, threshold >= 45; §28.13 / §28.14). The reported first-number results are NOT
replaced; 13B SVAMP stays excluded from the paper's claims (§25b.7) unless the user decides otherwise. No claim is attached here.

(a) AUROC seed mean ± std [paired question bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style AUROC (SVAMP: all 300 answers, so
(b) equals the seed mean of (a)). CWSE values are REPORTED (Wang, Liao & Zhang 2026) on other answers with other labels: descriptive only.

## Llama-2 13B (n 300; CWSE reported 0.879)

| Method | old models, first-number labels (REPORTED) | old models, number_eq test labels | number_eq models, number_eq test labels |
|---|---|---|---|
| G | 0.9188 ± 0.0097 [0.8815, 0.9500] | 0.3934 ± 0.0393 [0.3232, 0.4614] | 0.9048 ± 0.0059 [0.8658, 0.9373] |
| SAPLMA | 0.8909 ± 0.0049 [0.8361, 0.9363] | 0.3339 ± 0.0247 [0.2650, 0.4058] | 0.8807 ± 0.0032 [0.8396, 0.9157] |
| linear_last | 0.8557 ± 0.0000 [0.7737, 0.9267] | 0.4559 ± 0.0000 [0.3809, 0.5292] | 0.8889 ± 0.0000 [0.8477, 0.9247] |
| linear_mean | 0.8786 ± 0.0000 [0.8057, 0.9396] | 0.4305 ± 0.0000 [0.3556, 0.4938] | 0.8889 ± 0.0000 [0.8485, 0.9265] |
| certainty-only | 0.3328 ± 0.0000 [0.2162, 0.4468] | 0.7047 ± 0.0000 [0.6439, 0.7618] | 0.7047 ± 0.0000 [0.6439, 0.7618] |
| (b) CWSE-style, G | 0.9188 | 0.3934 | 0.9048 |
| G − SAPLMA [95% CI] | +0.0279 [-0.0081, +0.0655] | +0.0596 [+0.0191, +0.1006] | +0.0241 [+0.0049, +0.0435] |
| length-only AUROC | 0.7029 | 0.3224 | 0.3224 |
| hallucination rate | 0.943 | 0.697 | 0.697 |

Validation AUROC of G (validation only): first-number models 0.8731; number_eq models 0.9573 (on their own labels). old-label AUROCs and hallucination rate = docs/cwse13b_comparison.json (identical)

Label changes (first-number -> number_eq):

| cache | split | n | changed | 0->1 | 1->0 | hallucinations old -> new |
|---|---|---|---|---|---|---|
| cwse13b | train | 560 | 150 | 2 | 148 | 530 -> 384 |
| cwse13b | val | 140 | 41 | 1 | 40 | 133 -> 94 |
| cwse13b_sealed | test | 300 | 74 | 0 | 74 | 283 -> 209 |

## Llama-2 7B (n 300; CWSE reported 0.843)

| Method | old models, first-number labels (REPORTED) | old models, number_eq test labels | number_eq models, number_eq test labels |
|---|---|---|---|
| G | 0.7753 ± 0.0096 [0.7195, 0.8351] | 0.6286 ± 0.0099 [0.5530, 0.7017] | 0.8117 ± 0.0082 [0.7588, 0.8639] |
| SAPLMA | 0.7607 ± 0.0089 [0.6997, 0.8183] | 0.6185 ± 0.0095 [0.5482, 0.6880] | 0.7759 ± 0.0175 [0.7196, 0.8275] |
| linear_last | 0.8005 ± 0.0000 [0.7399, 0.8571] | 0.6623 ± 0.0000 [0.5891, 0.7363] | 0.7863 ± 0.0000 [0.7237, 0.8444] |
| linear_mean | 0.7979 ± 0.0000 [0.7398, 0.8521] | 0.6574 ± 0.0000 [0.5814, 0.7290] | 0.7966 ± 0.0000 [0.7428, 0.8474] |
| certainty-only | 0.5687 ± 0.0000 [0.4772, 0.6514] | 0.6202 ± 0.0000 [0.5385, 0.6902] | 0.6202 ± 0.0000 [0.5385, 0.6902] |
| (b) CWSE-style, G | 0.7753 | 0.6286 | 0.8117 |
| G − SAPLMA [95% CI] | +0.0146 [-0.0322, +0.0605] | +0.0101 [-0.0314, +0.0523] | +0.0357 [-0.0104, +0.0810] |
| length-only AUROC | 0.4650 | 0.3614 | 0.3614 |
| hallucination rate | 0.790 | 0.730 | 0.730 |

Validation AUROC of G (validation only): first-number models 0.7918; number_eq models 0.7970 (on their own labels). old-label AUROCs and hallucination rate = docs/cwse7r_comparison.json (identical)

Label changes (first-number -> number_eq):

| cache | split | n | changed | 0->1 | 1->0 | hallucinations old -> new |
|---|---|---|---|---|---|---|
| cwse7r | train | 560 | 21 | 0 | 21 | 425 -> 404 |
| cwse7r | val | 140 | 4 | 0 | 4 | 105 -> 101 |
| cwse7r_sealed | test | 300 | 18 | 0 | 18 | 237 -> 219 |

Reading guide: column 1 = the reported numbers; column 2 isolates the TEST-label effect (same models); column 3 adds the
TRAIN-label effect (models retrained on number_eq train / val labels, same settings and seeds, no tuning).
