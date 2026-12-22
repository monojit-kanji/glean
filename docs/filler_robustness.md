# Filler-answer robustness check of the main sealed results (DECLARED POST-HOC; headline numbers unchanged)

Filler-only saved answers (src.plus.cwse.is_filler_line, the §25.2 amendment-2 rule) per run, and the sealed-test AUROC
with those questions excluded (same saved predictions, no refit, no seal opened). Original AUROCs = docs/final_results_mllm*.json.

| LLM | dataset | run | n | filler answers (share; halluc. rate) | G: orig → excl (Δ) | SAPLMA: orig → excl (Δ) | linear_last: orig → excl (Δ) | linear_mean: orig → excl (Δ) |
|---|---|---|---|---|---|---|---|---|
| qwen2-7b-instruct | triviaqa | §21 1.2k | 500 | 0 (0.0%) | 0.8578 → 0.8578 (+0.0000) | 0.8437 → 0.8437 (+0.0000) | 0.8391 → 0.8391 (+0.0000) | 0.8700 → 0.8700 (+0.0000) |
| qwen2-7b-instruct | sciq | §21 1.2k | 500 | 0 (0.0%) | 0.7797 → 0.7797 (+0.0000) | 0.7651 → 0.7651 (+0.0000) | 0.7171 → 0.7171 (+0.0000) | 0.7662 → 0.7662 (+0.0000) |
| qwen2-7b-instruct | halueval | §21 1.2k | 250 | 0 (0.0%) | 0.9898 → 0.9898 (+0.0000) | 0.9875 → 0.9875 (+0.0000) | 0.9905 → 0.9905 (+0.0000) | 0.9921 → 0.9921 (+0.0000) |
| qwen2-7b-instruct | truthfulqa | §21 1.2k | 817 | 0 (0.0%) | 0.7204 → 0.7204 (+0.0000) | 0.7197 → 0.7197 (+0.0000) | 0.7086 → 0.7086 (+0.0000) | 0.7180 → 0.7180 (+0.0000) |
| qwen2-7b-instruct | triviaqa | §22 5k | 500 | 0 (0.0%) | 0.8899 → 0.8899 (+0.0000) | 0.8710 → 0.8710 (+0.0000) | 0.8271 → 0.8271 (+0.0000) | 0.8538 → 0.8538 (+0.0000) |
| llama2-7b-chat | triviaqa | §21 1.2k | 500 | 8 (1.6%; 1.00) | 0.8417 → 0.8345 (-0.0071) | 0.8356 → 0.8282 (-0.0074) | 0.8307 → 0.8231 (-0.0076) | 0.8274 → 0.8197 (-0.0078) |
| llama2-7b-chat | sciq | §21 1.2k | 500 | 1 (0.2%; 1.00) | 0.7440 → 0.7430 (-0.0010) | 0.7154 → 0.7142 (-0.0012) | 0.7255 → 0.7244 (-0.0011) | 0.7198 → 0.7186 (-0.0011) |
| llama2-7b-chat | halueval | §21 1.2k | 250 | 0 (0.0%) | 0.9959 → 0.9959 (+0.0000) | 0.9887 → 0.9887 (+0.0000) | 0.9889 → 0.9889 (+0.0000) | 0.9932 → 0.9932 (+0.0000) |
| llama2-7b-chat | truthfulqa | §21 1.2k | 817 | 2 (0.2%; 0.00) | 0.7478 → 0.7474 (-0.0003) | 0.7275 → 0.7299 (+0.0025) | 0.7126 → 0.7134 (+0.0008) | 0.7415 → 0.7421 (+0.0006) |
| llama2-7b-chat | triviaqa | §22 5k | 500 | 8 (1.6%; 1.00) | 0.8827 → 0.8774 (-0.0053) | 0.8591 → 0.8527 (-0.0063) | 0.8005 → 0.7915 (-0.0090) | 0.8420 → 0.8350 (-0.0070) |
| mistral-7b-instruct | triviaqa | §21 1.2k | 500 | 0 (0.0%) | 0.8625 → 0.8625 (+0.0000) | 0.8421 → 0.8421 (+0.0000) | 0.8252 → 0.8252 (+0.0000) | 0.8452 → 0.8452 (+0.0000) |
| mistral-7b-instruct | sciq | §21 1.2k | 500 | 0 (0.0%) | 0.7534 → 0.7534 (+0.0000) | 0.7584 → 0.7584 (+0.0000) | 0.7562 → 0.7562 (+0.0000) | 0.7168 → 0.7168 (+0.0000) |
| mistral-7b-instruct | halueval | §21 1.2k | 250 | 0 (0.0%) | 0.9914 → 0.9914 (+0.0000) | 0.9946 → 0.9946 (+0.0000) | 0.9963 → 0.9963 (+0.0000) | 0.9892 → 0.9892 (+0.0000) |
| mistral-7b-instruct | truthfulqa | §21 1.2k | 817 | 0 (0.0%) | 0.7520 → 0.7520 (+0.0000) | 0.7426 → 0.7426 (+0.0000) | 0.7449 → 0.7449 (+0.0000) | 0.7539 → 0.7539 (+0.0000) |
| mistral-7b-instruct | triviaqa | §22 5k | 500 | 0 (0.0%) | 0.8942 → 0.8942 (+0.0000) | 0.8743 → 0.8743 (+0.0000) | 0.8390 → 0.8390 (+0.0000) | 0.8474 → 0.8474 (+0.0000) |

Filler answers seen (up to 6 distinct per run):

- llama2-7b-chat | triviaqa | §21 1.2k: 'Sure!'
- llama2-7b-chat | sciq | §21 1.2k: 'Sure!'
- llama2-7b-chat | truthfulqa | §21 1.2k: 'Sure!'
- llama2-7b-chat | triviaqa | §22 5k: 'Sure!'

Largest |Δ| over all runs and methods: 0.0090.

## Part 2: lead-in answers ending with ':' (DECLARED POST-HOC, added 2026-11-24 after the §25b smoke test; headline numbers unchanged)

Saved sealed-test answers that END with ':' are lead-in lines (e.g. 'The answer to the problem is:') whose real answer, on the
next line, was dropped by the first-line rule. AUROC with those questions excluded (same saved predictions, no refit, no seal
opened); 'rule (b)' = answers a leading ': ' clause drop would change (§25b.4). Originals cross-checked with the result files.

### Main results (§21 1.2k, §22 5k)

| run | n | ':'-ending (halluc.) | rule (b) would change | G: orig → excl (Δ) | SAPLMA: orig → excl (Δ) | linear_last: orig → excl (Δ) | linear_mean: orig → excl (Δ) |
|---|---|---|---|---|---|---|---|
| qwen2-7b-instruct / triviaqa / §21 1.2k | 500 | 0 (0) | 9 | 0.8578 → 0.8578 (+0.0000) | 0.8437 → 0.8437 (+0.0000) | 0.8391 → 0.8391 (+0.0000) | 0.8700 → 0.8700 (+0.0000) |
| qwen2-7b-instruct / sciq / §21 1.2k | 500 | 0 (0) | 4 | 0.7797 → 0.7797 (+0.0000) | 0.7651 → 0.7651 (+0.0000) | 0.7171 → 0.7171 (+0.0000) | 0.7662 → 0.7662 (+0.0000) |
| qwen2-7b-instruct / halueval / §21 1.2k | 250 | 0 (0) | 0 | 0.9898 → 0.9898 (+0.0000) | 0.9875 → 0.9875 (+0.0000) | 0.9905 → 0.9905 (+0.0000) | 0.9921 → 0.9921 (+0.0000) |
| qwen2-7b-instruct / truthfulqa / §21 1.2k | 817 | 1 (0) | 7 | 0.7204 → 0.7206 (+0.0002) | 0.7197 → 0.7208 (+0.0010) | 0.7086 → 0.7095 (+0.0009) | 0.7180 → 0.7185 (+0.0006) |
| qwen2-7b-instruct / triviaqa / §22 5k | 500 | 0 (0) | 9 | 0.8899 → 0.8899 (+0.0000) | 0.8710 → 0.8710 (+0.0000) | 0.8271 → 0.8271 (+0.0000) | 0.8538 → 0.8538 (+0.0000) |
| llama2-7b-chat / triviaqa / §21 1.2k | 500 | 0 (0) | 22 | 0.8417 → 0.8417 (+0.0000) | 0.8356 → 0.8356 (+0.0000) | 0.8307 → 0.8307 (+0.0000) | 0.8274 → 0.8274 (+0.0000) |
| llama2-7b-chat / sciq / §21 1.2k | 500 | 1 (1) | 34 | 0.7440 → 0.7430 (-0.0010) | 0.7154 → 0.7142 (-0.0012) | 0.7255 → 0.7244 (-0.0011) | 0.7198 → 0.7189 (-0.0009) |
| llama2-7b-chat / halueval / §21 1.2k | 250 | 0 (0) | 0 | 0.9959 → 0.9959 (+0.0000) | 0.9887 → 0.9887 (+0.0000) | 0.9889 → 0.9889 (+0.0000) | 0.9932 → 0.9932 (+0.0000) |
| llama2-7b-chat / truthfulqa / §21 1.2k | 817 | 26 (18) | 20 | 0.7478 → 0.7496 (+0.0018) | 0.7275 → 0.7290 (+0.0015) | 0.7126 → 0.7144 (+0.0018) | 0.7415 → 0.7485 (+0.0070) |
| llama2-7b-chat / triviaqa / §22 5k | 500 | 0 (0) | 22 | 0.8827 → 0.8827 (+0.0000) | 0.8591 → 0.8591 (+0.0000) | 0.8005 → 0.8005 (+0.0000) | 0.8420 → 0.8420 (+0.0000) |
| mistral-7b-instruct / triviaqa / §21 1.2k | 500 | 1 (1) | 30 | 0.8625 → 0.8617 (-0.0009) | 0.8421 → 0.8416 (-0.0005) | 0.8252 → 0.8243 (-0.0009) | 0.8452 → 0.8446 (-0.0006) |
| mistral-7b-instruct / sciq / §21 1.2k | 500 | 0 (0) | 47 | 0.7534 → 0.7534 (+0.0000) | 0.7584 → 0.7584 (+0.0000) | 0.7562 → 0.7562 (+0.0000) | 0.7168 → 0.7168 (+0.0000) |
| mistral-7b-instruct / halueval / §21 1.2k | 250 | 0 (0) | 0 | 0.9914 → 0.9914 (+0.0000) | 0.9946 → 0.9946 (+0.0000) | 0.9963 → 0.9963 (+0.0000) | 0.9892 → 0.9892 (+0.0000) |
| mistral-7b-instruct / truthfulqa / §21 1.2k | 817 | 4 (2) | 20 | 0.7520 → 0.7538 (+0.0018) | 0.7426 → 0.7447 (+0.0022) | 0.7449 → 0.7469 (+0.0019) | 0.7539 → 0.7556 (+0.0017) |
| mistral-7b-instruct / triviaqa / §22 5k | 500 | 1 (1) | 30 | 0.8942 → 0.8936 (-0.0007) | 0.8743 → 0.8736 (-0.0007) | 0.8390 → 0.8380 (-0.0010) | 0.8474 → 0.8465 (-0.0009) |

### §25 7B CWSE results (docs/cwse_comparison.json)

| run | n | ':'-ending (halluc.) | rule (b) would change | G: orig → excl (Δ) | SAPLMA: orig → excl (Δ) | linear_last: orig → excl (Δ) | linear_mean: orig → excl (Δ) | certainty-only: orig → excl (Δ) |
|---|---|---|---|---|---|---|---|---|
| llama2-7b-chat / squad / §25 sealed | 1200 | 20 (17) | 18 | 0.8060 → 0.7811 (-0.0249) | 0.7911 → 0.7638 (-0.0273) | 0.7626 → 0.7313 (-0.0313) | 0.7528 → 0.7215 (-0.0313) | 0.6546 → 0.6566 (+0.0020) |
| llama2-7b-chat / nq_open / §25 sealed | 1200 | 34 (31) | 45 | 0.7081 → 0.7088 (+0.0007) | 0.7323 → 0.7299 (-0.0024) | 0.7325 → 0.7267 (-0.0058) | 0.6970 → 0.6992 (+0.0023) | 0.6680 → 0.6710 (+0.0031) |
| llama2-7b-chat / svamp / §25 sealed | 300 | 38 (38) | 106 | 0.8590 → 0.8392 (-0.0199) | 0.8274 → 0.7949 (-0.0325) | 0.8447 → 0.8157 (-0.0290) | 0.8635 → 0.8472 (-0.0163) | 0.6631 → 0.6144 (-0.0487) |

Hallucination rate of the §25 sealed tests, all → excluding ':'-ending answers: squad 0.114 → 0.102; nq_open 0.693 → 0.687; svamp 0.800 → 0.771.

Largest |Δ|: main results 0.0070; §25 7B 0.0487.

## Part 3: equation-style SVAMP answers containing '=' (DECLARED POST-HOC, added 2026-11-26; headline numbers unchanged)

SVAMP answers containing '=' (e.g. '20 - 5 = 15'): the label rule (first number vs gold) takes the first operand, not the
result, so correct answers can be labelled hallucination. Decided BEFORE these numbers (docs/beat_plan.md §25b.7 / §25c.4):
13B SVAMP is EXCLUDED from the paper's claims (label-rule failure); 7B SVAMP is reported with this check as a footnote.
Same saved answers and predictions, no refit, no seal opened, no label changed; originals cross-checked with the result files.

### (1) '=' answers and their labels

| run | n | '=' answers | labelled hallucination | of these, correct by the number after the LAST '=' | labelled correct but wrong by the last '=' | halluc. rate: all → excl. '=' | halluc. rate if last-'=' used on '=' answers |
|---|---|---|---|---|---|---|---|
| §25c 7B (llama2-7b-chat) | 300 | 25 | 24 | 18 | 0 | 0.790 → 0.775 (n 275) | 0.730 |
| §25b 13B (llama2-13b-chat) | 300 | 151 | 151 | 74 | 0 | 0.943 → 0.886 (n 149) | 0.697 |

### (2) AUROC: all questions vs '=' answers excluded

(a) AUROC seed mean [paired bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style (SVAMP: all questions of the set, so
(b) equals the (a) point value).

| run | method | (a) orig [95% CI] | (a) excl. '=' [95% CI] | Δ(a) | (b) orig → excl. '=' (Δ) |
|---|---|---|---|---|---|
| §25c 7B (llama2-7b-chat) | G | 0.7753 [0.7195, 0.8351] | 0.7554 [0.6940, 0.8174] | -0.0198 | 0.7753 → 0.7554 (-0.0198) |
| §25c 7B (llama2-7b-chat) | SAPLMA | 0.7607 [0.6997, 0.8183] | 0.7416 [0.6789, 0.8022] | -0.0191 | 0.7607 → 0.7416 (-0.0191) |
| §25c 7B (llama2-7b-chat) | linear_last | 0.8005 [0.7399, 0.8571] | 0.7914 [0.7273, 0.8511] | -0.0092 | 0.8005 → 0.7914 (-0.0092) |
| §25c 7B (llama2-7b-chat) | linear_mean | 0.7979 [0.7398, 0.8521] | 0.7850 [0.7275, 0.8421] | -0.0129 | 0.7979 → 0.7850 (-0.0129) |
| §25c 7B (llama2-7b-chat) | certainty-only | 0.5687 [0.4772, 0.6514] | 0.5875 [0.4983, 0.6689] | +0.0187 | 0.5687 → 0.5875 (+0.0187) |
| §25b 13B (llama2-13b-chat) | G | 0.9188 [0.8815, 0.9500] | 0.8383 [0.7670, 0.9055] | -0.0805 | 0.9188 → 0.8383 (-0.0805) |
| §25b 13B (llama2-13b-chat) | SAPLMA | 0.8909 [0.8361, 0.9363] | 0.7912 [0.6925, 0.8759] | -0.0997 | 0.8909 → 0.7912 (-0.0997) |
| §25b 13B (llama2-13b-chat) | linear_last | 0.8557 [0.7737, 0.9267] | 0.7656 [0.6461, 0.8676] | -0.0902 | 0.8557 → 0.7656 (-0.0902) |
| §25b 13B (llama2-13b-chat) | linear_mean | 0.8786 [0.8057, 0.9396] | 0.7821 [0.6619, 0.8788] | -0.0965 | 0.8786 → 0.7821 (-0.0965) |
| §25b 13B (llama2-13b-chat) | certainty-only | 0.3328 [0.2162, 0.4468] | 0.5851 [0.4208, 0.7246] | +0.2523 | 0.3328 → 0.5851 (+0.2523) |

Mislabelled examples (labelled hallucination, correct by the last '='; up to 5 per run):

- §25c 7B (llama2-7b-chat) | svamp_chal-104 | 'Faye has 14 x 11 = 154 pencils.' | gold 154 | first number 14.0
- §25c 7B (llama2-7b-chat) | svamp_chal-105 | '61 - 22 = 39' | gold 39 | first number 61.0
- §25c 7B (llama2-7b-chat) | svamp_chal-168 | 'The machine worked for 6/3 = 2 minutes.' | gold 2 | first number 6.0
- §25c 7B (llama2-7b-chat) | svamp_chal-183 | '330 - 269 = 61' | gold 61 | first number 330.0
- §25c 7B (llama2-7b-chat) | svamp_chal-347 | '$192 - $34 = $158' | gold 158 | first number 192.0
- §25b 13B (llama2-13b-chat) | svamp_chal-1 | '$76 - $25 = $51' | gold 51 | first number 76.0
- §25b 13B (llama2-13b-chat) | svamp_chal-100 | '20 - 5 = 15' | gold 15 | first number 20.0
- §25b 13B (llama2-13b-chat) | svamp_chal-104 | '14 x 11 = 154' | gold 154 | first number 14.0
- §25b 13B (llama2-13b-chat) | svamp_chal-105 | '61 - 22 = 39' | gold 39 | first number 61.0
- §25b 13B (llama2-13b-chat) | svamp_chal-12 | '11 sets x 13 chairs per set = 143 chairs' | gold 143 | first number 11.0
