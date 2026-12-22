# Gap audit: our TrackLGD reproduction vs the paper

**Comparison:** paper = Kong et al., *Information Sciences* 758 (2027), read again in full (Secs. 3–4, Tables 2–7, App. A). Ours = the code in this repo and the run in `outputs/mistral-7b-instruct/*/tracklgd/`.

**Evidence:** every "ours" entry comes from the code or the logs; the figures quoted were measured on our cache files on 2026-10-29.

**Headline gap** (Mistral-7B, test AUROC):

| Dataset | Ours | Paper | Gap |
|---|---|---|---|
| TruthfulQA | 0.641 | 0.911 | −0.27 |
| TriviaQA | 0.868 | 0.931 | −0.06 |
| SciQ | 0.736 | 0.909 | −0.17 |
| HaluEval | 0.977 | 0.945 | +0.03 |

## 1. Line-by-line comparison

Legend: ✅ match · ⚠️ paper silent (our choice) · ❌ mismatch or evidence against ours.

### Model, prompt, generation

| Item | Paper | Ours | Match? | Likely impact on AUROC |
|---|---|---|---|---|
| Base model | "Mistral-7B-Instruct" [30] (Jiang et al. 2023); version not given | `mistralai/Mistral-7B-Instruct-v0.2` | ⚠️ (v0.1 / v0.2 / v0.3 unknown) | Low–medium |
| Prompt / chat template | Not given. Fig. 1 shows a TriviaQA QA pair as nodes | Mistral chat template + "Answer the question concisely.\nQ: {q}" | ⚠️ | Medium (see next row) |
| Answer length | Not stated. **Table 7: a TriviaQA test example has N = 38 tokens in total** (template + question + answer) | TriviaQA averages **80 tokens**: answers have median 27 words (TruthfulQA 43, SciQ 37), and 42% of TruthfulQA / 35% of SciQ answers are cut mid-sentence by the 64-token limit | ❌ (indirect but strong evidence) | **High.** Long explanations hurt the labels (§3) and fill the graph with explanation tokens |
| Few-shot examples | None mentioned | None | ✅ | – |
| Decoding | Not given. HaluGNN, by the same group, uses T = 0.6, top-k 50, top-p 0.9 | Same as HaluGNN | ⚠️ | Low–medium. Greedy decoding is offered as an ablation |
| Max new tokens / stopping | Not given | 64 tokens, then the first line kept | ⚠️ | Medium. 29 TruthfulQA answers end in ":" (a heading with no content) |

### Data and splits

| Item | Paper | Ours | Match? | Likely impact on AUROC |
|---|---|---|---|---|
| Dataset sizes | All of TruthfulQA; 1,000 each of TriviaQA, SciQ, HaluEval | 817 / 1,000 / 1,000 / 1,000 | ✅ | – |
| Split | 700 / 150 / rest | 700 / 150 / 150; TruthfulQA 572 / 123 / 122, since 700/150 doesn't fit 817 | ✅ (TruthfulQA impossible as written) | – |
| Test-set size | **≈150**, the same as ours | 122–150 | ✅ | Doesn't explain the gap. A 95% CI on AUROC is about ±0.05 at n = 150, so the paper's ±0.001–0.015 std reflects only training seeds |
| Which TriviaQA / SciQ / HaluEval subset | Not given | rc dev deduplicated / SciQ test split / HaluEval QA data file | ⚠️ | Low |
| HaluEval answers | Not stated. Fig. 7 shows dataset-style answers | The dataset's ChatGPT answers, balanced | ⚠️ | Explains why HaluEval exceeds the paper: length alone gives 0.954 |

### Labels

| Item | Paper | Ours | Match? | Likely impact on AUROC |
|---|---|---|---|---|
| Labeling method | **Not described.** HaluGNN: "manually labeled"; HaloScope (the dataset source): ROUGE / BLEURT > 0.5 | TruthfulQA: ROUGE-L(correct) > ROUGE-L(incorrect). Others: alias substring or ROUGE-L ≥ 0.5 | ⚠️ | **High.** The manual check finds **17% (TruthfulQA) and 21% (SciQ) of labels wrong**; for SciQ, half of the sampled "hallucination" labels are correct answers |
| References used | Not given | TruthfulQA: all correct + incorrect references. TriviaQA: Value + Aliases + NormalizedAliases. SciQ: `correct_answer` only (distractors unused) | ⚠️ | SciQ misses plurals and word forms ("colonies" vs "colony") |

### Feature extraction

| Item | Paper | Ours | Match? | Likely impact on AUROC |
|---|---|---|---|---|
| Layers | All L = 32 layers | `hidden_states[1..32]` + `attentions[0..31]` | ✅ | – |
| Token positions | All tokens of the QA pair are nodes (Fig. 1) | All tokens, template included | ✅ (template tokens unclear) | Low |
| Node features | x = f_φ(LN(h)), d_gnn = 256 | Same | ✅ | – |
| Intra-layer edges | Head-averaged attention, top-k = 10 per query token | Same, causal | ✅ | – |
| Inter-layer edges | Identity edges l → l+1, c = 1 | Same | ✅ | – |

### Model and training

| Item | Paper | Ours | Match? | Likely impact on AUROC |
|---|---|---|---|---|
| GATv2 | One GATv2Conv layer with edge encoder φ, partitioned softmax with learnable γ, residual | Same; heads (4), edge dim (16) and dropout (0.1) are our picks | ✅ / ⚠️ | Low |
| LA2 + readout | ω = softmax over nodes, β = Σω, Z = [Σωz ‖ maxpool], 2-layer MLP | Same | ✅ | – |
| Entropy term | L = CE + λ·H(Ω), λ = 1, ε = 1e-9. Normalisation not stated | λ = 1, raw H summed over about 3,000 nodes | ⚠️ / ❌ | **High.** H starts at 7.9 vs CE 0.68 and **collapses to ~0.003 by epoch 3–5**: LA2 becomes one-hot, so the weighted pooling reads a single node |
| Overfitting | Not discussed | Train CE falls to 0.05 by epoch 15 while val AUROC plateaus near 0.71 (TruthfulQA); best epochs 0–13 | – | Medium. A symptom of noisy labels, too few examples, and the collapse above |
| Parameter count | 86 K (Table 7) | 1.42 M (1.05 M in the 4096 → 256 projection) | ❌ (the paper's 86 K cannot include the projection) | Unknown; an architecture detail we cannot recover |
| Optimiser / schedule | AdamW 1e-4; ReduceLROnPlateau ×0.5 after 2 epochs; 100 epochs; early stop 10; batch 16; 5 runs | Same; weight decay 0.01 and val-AUROC monitor are our picks | ✅ / ⚠️ | Low |

### Metrics and calibration

| Item | Paper | Ours | Match? | Likely impact on AUROC |
|---|---|---|---|---|
| AUROC | Standard; positive class not stated | sklearn, positive = hallucination | ✅ | – |
| F1 threshold | Not given | 0.5, plus thresholds chosen on validation (new) | ⚠️ | F1 only |
| ECE / Brier | Bins not given | 10 top-label bins | ⚠️ | Calibration columns only |
| Beta calibration | Eq. 11, "trainable a, b, c" | Fitted on validation after training | ⚠️ | Not AUROC |
| Statistical test | Paired t-test over 5 runs | Mean ± std over 5 seeds + bootstrap CI | – | – |

### Class balance

| Item | Paper | Ours | Match? | Likely impact on AUROC |
|---|---|---|---|---|
| Hallucination rate | Not reported | TruthfulQA 44%, TriviaQA 33%, SciQ 42%, HaluEval 50% | ⚠️ | Low on AUROC; explains the unstable F1@0.5 |

### Reproducibility of the paper itself

| Item | Paper | Ours | Match? | Likely impact on AUROC |
|---|---|---|---|---|
| Code and data | "On request". Baseline rows are identical to CausalGaze's Table 1 despite a different split | – | – | The targets themselves are unverified |

## 2. Mismatches ranked by likely impact on AUROC

1. **Label noise from long answers + string-matching labels (TruthfulQA, SciQ, part of TriviaQA).**
   - Confirmed by the manual check: about 1 in 5 labels is wrong.
   - The noise sits mostly in one direction: correct but verbose answers get labeled *hallucination*.
   - A detector can't score above what noisy labels allow. With about 20% flipped labels, even a perfect detector's measured AUROC drops by roughly 0.2, which is the size of our TruthfulQA and SciQ gaps.
   - Fixes: `fuzzy_labels` and `judge_labels` (same features), and `short` (new answers).
2. **Answer format.** Table 7's 38-token TriviaQA example implies the paper's answers are a few words; ours are paragraphs.
   - This changes the task: the graph is dominated by explanation tokens, and truncation leaves headings with no content.
   - Fix: `short` / `short_greedy` (regenerate + re-extract).
3. **Entropy regulariser collapse.** With λ = 1 on raw entropy over about 3,000 nodes, LA2 becomes one-hot within 3–5 epochs (logged in `history.csv`).
   - The paper gives λ = 1 but not whether H is normalised, so this is a genuine ambiguity, not a bug.
   - Fix: `lam01` / `lam001` / `lam0` / `entnorm`, with λ picked on validation.
4. **Decoding and checkpoint version** (sampling vs greedy, v0.1 vs v0.2). Not specified; probably smaller effects. Fix: `short_greedy` tests decoding; the checkpoint would need a new download.
5. **Unrecoverable architecture details** (86 K parameters, heads, dropout). Can't be matched from the text.

**Not a cause of the gap:** test-set size. Ours equals the paper's (about 150), though both are too small for differences under about 0.05 to mean much. `large_pool` (non-paper, n_test = 450) is offered only to reduce noise.

**HaluEval is a separate story.** We beat the paper because the provided answers carry a length shortcut (0.954 from length alone). The new length-controlled AUROC and the "gain over length" logistic regression measure what TrackLGD adds beyond that.
