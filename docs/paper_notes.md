# TrackLGD: paper notes

**Paper:** L. Kong, H. Fu, A. Li, L. Wu, J. Heng, X. Zhong, Y. Wang. *TrackLGD: Tracking layer-wise graph dynamics for reliable hallucination detection in large language models.* Information Sciences 758 (2027) 123976. DOI 10.1016/j.ins.2026.123976. Code and data: "on request" (not public).

**Source used:** `M.Tech Project/NLP/literature/core/tracklgd.pdf`. I read the full text, including Appendix A. The `CASE_STUDY` folder contains only datasets, so the PDF came from the `NLP/literature` folder of the same project.

---

## 1. Problem setup

- **Task:** binary, response-level hallucination detection. The input is one question–answer (QA) pair. The output is *fact* (y = 0) or *hallucination* (y = 1).
- **Setting:** white-box. The detector reads the internal states of the LLM that produced the answer. It needs one forward pass and no sampling or external resources.
- **Claim:** single-layer probes (SAPLMA, HaluGNN, CausalGaze) miss how information evolves across layers. TrackLGD models all layers jointly as a *multiplex graph*.

## 2. Method

### 2.1 Multiplex graph representation (Sec. 3.1)

The LLM has L layers and the QA sequence has N tokens.

**Intra-layer graph G^(l), one per layer l:**
- **Nodes.** Each token i at layer l is a node with hidden state h_i^(l) ∈ R^{d_model}. It is projected to x_i^(l) = f_φ(LN(h_i^(l))) ∈ R^{d_gnn} (Eq. 1, LayerNorm then a learnable linear projection).
- **Edges.** A^(l) is the attention map averaged over all H heads: A^(l) = (1/H) Σ_h softmax(Q K^T / √d_k) (Eq. 2).
- **Top-k filter (k = 10).** An edge n_j → n_i exists only if a_ij is among the k largest weights of row i, i.e. the k keys that query token i attends to most. The edge weight is a_ij.

**Inter-layer edges:**
- Identity edges n_i^(l) → n_i^(l+1) with constant weight c = 1, for l = 1 … L−1 (Sec. 3.1.2). They are directed upward, following the residual stream.

**Multiplex graph:** G = (G^(1), …, G^(L), E_inter), with E = E_intra ∪ E_inter.

### 2.2 TrackLGD probe (Sec. 3.2, Sec. 4.1 "Implementation Details")

The probe has five parts: normalise + project → GATv2Conv with residual → LA2 → hybrid pooling → two-layer MLP.

1. **Projection** to d_gnn = 256 (Eq. 1).
2. **GATv2 message passing.**
   - Score (Eq. 3): s(x_i, x_j) = vᵀ LeakyReLU(W [x_i ‖ x_j ‖ φ(a_ij)]). Here φ(·) is an edge-attribute encoder that tells intra-layer and inter-layer paths apart.
   - Partitioned softmax (Eq. 4): α_ij = exp(s_ij) / (Σ_{j'∈N_intra(i)} exp(s_ij') + γ · Σ_{j'∈N_inter(i)} exp(s_ij')), where γ is a learnable scale. Its purpose is to stop the many intra-layer edges from drowning out the single identity edge.
   - Update (Eq. 5): z_i^(l) = GELU( Concat_{m=1..M}( Σ_{j∈N(i)} α_ij^(m) W_h^(m) x_j ) + W x_i ), with M attention heads and a residual W x_i.
3. **LA2: adaptive layer-wise attention awareness.**
   - Node score (Eq. 6): ω_i^(l) = Softmax( wᵀ LeakyReLU(W z_i^(l)) ).
   - Layer score (Eq. 7): β^(l) = Σ_{i ∈ V^(l)} ω_i^(l).
4. **Readout (Eq. 8):** Z_combined = [ Σ_l Σ_i ω_i^(l) z_i^(l) ‖ GlobalMaxPool(Z) ], i.e. weighted mean plus max pooling.
5. **Classifier:** a two-layer MLP produces the label.

**Loss (Eqs. 9–10):**
- L = L_CE + λ · H(Ω), where H(Ω) = −Σ_{i,l} ω_i log(ω_i + ε).
- λ = 1 and ε = 1e-9. This adds an entropy penalty on the LA2 weights.

**Calibration (Eq. 11):**
- Beta calibration: p̂ = 1 / (1 + exp(−(a ln p − b ln(1−p) + c))), with trainable a, b, c.
- The paper compares it with temperature scaling and isotonic regression (Table 5).

### 2.3 Scores reported

- AUROC and F1 for detection.
- ECE and Brier before and after calibration.
- LA2 layer scores β^(l), averaged over test samples (Figs. 3 and A.8).
- Token scores ω_i (Fig. 7 case study).

## 3. Base LLMs

| Paper name | Checkpoint used here | Layers | d_model |
|---|---|---|---|
| Mistral-7B-Instruct | `mistralai/Mistral-7B-Instruct-v0.2` | 32 | 4096 |
| Llama-3-8B-Instruct | `meta-llama/Meta-Llama-3-8B-Instruct` | 32 | 4096 |
| Gemma2-9B | `google/gemma-2-9b` (base) | 42 | 3584 |

## 4. Training details (Sec. 4.1)

| Item | Paper value |
|---|---|
| Optimizer | AdamW, initial LR 1e-4 |
| LR schedule | ReduceLROnPlateau, halves the LR after 2 epochs without improvement |
| Epochs | 100, early stopping with patience 10 |
| Batch size | 16 |
| d_gnn | 256 |
| Top-k | 10 |
| λ, ε | 1, 1e-9 |
| Runs | 5 independent runs, results averaged; two-tailed paired t-test over runs |
| Data | TruthfulQA: all samples. TriviaQA, SciQ, HaluEval: 1,000 each. Split 700 train / 150 val / rest test |
| Seeds, weight decay, dropout, heads | not given |

## 5. Evaluation metrics

- **AUROC and F1-Score** (main).
- **ECE and Brier Score** (calibration).
- **Cross-dataset generalization:** F1 heatmap, train on the row dataset and test on the column dataset (Fig. 6, Fig. A.9).

## 6. Results to reproduce

### Table 2, TrackLGD (mean ± std over 5 runs)

| LLM | TruthfulQA AUROC / F1 | TriviaQA AUROC / F1 | SciQ AUROC / F1 | HaluEval AUROC / F1 |
|---|---|---|---|---|
| Mistral-7B | 0.9105±0.0012 / 0.8371±0.0050 | 0.9308±0.0025 / 0.8338±0.0043 | 0.9086±0.0148 / 0.8312±0.0144 | 0.9448±0.0153 / 0.9122±0.0180 |
| Llama3-8B | 0.8897±0.0102 / 0.8225±0.0013 | 0.9010±0.0010 / 0.8052±0.0163 | 0.9030±0.0120 / 0.8120±0.0020 | 0.9395±0.0113 / 0.9177±0.0230 |
| Gemma2-9B | 0.9068±0.0121 / 0.8447±0.0059 | 0.9271±0.0039 / 0.8277±0.0041 | 0.9684±0.0039 / 0.8889±0.0173 | 0.9311±0.0191 / 0.9127±0.0136 |

### Table 2, baselines on Mistral-7B (AUROC / F1)

| Method | TruthfulQA | TriviaQA | SciQ | HaluEval |
|---|---|---|---|---|
| SAPLMA | 0.8112 / 0.7883 | 0.8290 / 0.7984 | 0.7884 / 0.7790 | 0.7880 / 0.7729 |
| HaluGNN | 0.8647 / 0.7747 | 0.8735 / 0.8000 | 0.8343 / 0.7273 | 0.8647 / 0.8030 |
| CausalGaze | 0.8851 / 0.7971 | 0.8880 / 0.8113 | 0.8550 / 0.7860 | 0.9127 / 0.8292 |

### Table 4, AUROC on Gemma2-9B (ablation)

| Variant | TruthfulQA | TriviaQA | SciQ | HaluEval |
|---|---|---|---|---|
| GNN-LSTM | 0.8180 | 0.7983 | 0.7629 | 0.8407 |
| TrackLGD w/o LA2 | 0.8736 | 0.9153 | 0.9418 | 0.9162 |
| TrackLGD | 0.9068 | 0.9271 | 0.9684 | 0.9311 |

Run the w/o-LA2 variant with `--override model.use_la2=false train.run_name=no_la2`.

### Table 5, ECE / Brier (LLM not stated)

| Calibrator | TruthfulQA | TriviaQA | SciQ | HaluEval |
|---|---|---|---|---|
| Before | 0.1630 / 0.1608 | 0.1236 / 0.1251 | 0.0782 / 0.0901 | 0.0403 / 0.0391 |
| Temperature | 0.1106 / 0.1308 | 0.0717 / 0.1102 | 0.0695 / 0.0750 | 0.0322 / 0.0366 |
| Isotonic | 0.0536 / 0.1220 | 0.0735 / 0.1141 | 0.0572 / 0.0814 | 0.0350 / 0.0345 |
| Beta | 0.0776 / 0.1204 | 0.0469 / 0.1067 | 0.0536 / 0.0813 | 0.0248 / 0.0359 |

### Table 3 / Fig. 4, single-layer and top-5 ablations

The best single layers were 21 / 18 / 19 / 17 (TruthfulQA / TriviaQA / SciQ / HaluEval). The top-5 windows were {19–23}, {15–19}, {17–21}, {15–19}.

Run these with `--override "graph.layers=[21]"` or `--override "graph.layers=[19,20,21,22,23]"`.

### Sec. 4.4, cross-dataset generalization

Gemma2-9B, average F1 over 12 train→test pairs = 0.7028. Run with `python -m src.evaluate --dataset A --eval-dataset B`.

---

## Inconsistencies noticed in the paper

1. **TruthfulQA split is impossible as written.** The paper says it uses all 817 TruthfulQA samples split 700 / 150 / remainder, which leaves −33 for test.
2. **Layer indices don't fit Gemma2-9B.** Table 3 lists U = {0, …, 31} (32 layers) for the Fig. 4 study, which it says is on Gemma2-9B. Gemma-2-9B has 42 layers.
3. **Table 7 mixes models.** It is labelled Mistral-7B, but the TrackLGD row's "0.9271" matches the Gemma2-9B TriviaQA AUROC, not Mistral's (0.9308).
4. **Baselines look copied.** The Mistral-7B baseline rows are identical to CausalGaze's Table 1, which used a different 400/200/400 split. The baselines were probably not re-run.
5. **Parameter count doesn't fit the architecture.** Table 7 gives TrackLGD 86 K parameters, but a 4096 → 256 projection alone has 1.05 M. This implementation has 1.42 M parameters with d_model 4096.
6. **No labeling procedure.** The paper doesn't say how model answers were generated or labeled, or whether HaluEval answers were the dataset's ChatGPT answers or the LLM's own.

---

## Assumptions

Every choice below fills a gap in the paper. All of them are config keys in `configs/default.yaml`.

| # | Topic | Choice made | Config key |
|---|---|---|---|
| A1 | Checkpoints | Mistral-7B-Instruct **v0.2**, Meta-Llama-3-8B-**Instruct**, gemma-2-9b **base** (the paper writes "Gemma2-9B" with no "-it") | `llm_presets` |
| A2 | Answer generation | The LLM answers each question itself. Sampling uses HaluGNN's stated settings (same group, same pipeline): T = 0.6, top-k 50, top-p 0.9, max 64 new tokens, fixed seed; only the first line is kept | `generation.*` |
| A3 | Prompt | HaloScope style: "Answer the question concisely. Q: … A:". Instruct models get it inside their chat template; Gemma base gets the plain prompt | `generation.prompt`, `chat_prompt`, `use_chat_template` |
| A4 | Labels | TruthfulQA: fact iff max ROUGE-L to the correct references > max ROUGE-L to the incorrect ones (TruthfulQA "ROUGE acc"). TriviaQA / SciQ: fact iff a normalised gold alias occurs in the answer, or ROUGE-L ≥ 0.5. 1 = hallucination | `generation.label_method`, `rouge_threshold` |
| A5 | HaluEval | Uses the dataset's own answers: one per question, balanced 500 right / 500 hallucinated. This matches the paper's Fig. 7 examples. `answer_source: generate` is available instead | `halueval.yaml` |
| A6 | Dataset versions | TriviaQA = rc dev (web + wikipedia), deduplicated by question (9,961), then 1,000 sampled. SciQ = the 1,000-row test split. HaluEval = the QA `data` parquet | dataset yamls |
| A7 | Splits | 700/150/rest for 1,000-sample sets; **70/15/15 for TruthfulQA (572/123/122)**. Stratified by label, seed 42, fixed across the 5 runs. One answer per question, so no question appears in two splits | `dataset.split` |
| A8 | Class balance | Not rebalanced. Generated labels keep their natural rate; split.json records the counts | none |
| A9 | Graph tokens | All tokens of the full input (chat template + question + answer), including BOS, as in Fig. 1. Answer-only scope is available | `graph.token_scope`, `drop_bos` |
| A10 | Hidden states | Output of each transformer block (`hidden_states[1..L]`), paired with that block's attention. HF applies the final norm to the last entry | `features.hidden_source` |
| A11 | Top-k ties / short rows | Row i only has i+1 causal keys, so rows with i < k keep all of them and pad with masked slots | none |
| A12 | φ(a_ij) | Linear(3 → 16) on [a_ij, is_intra, is_inter]; inter-layer edges use a = c = 1 | `model.edge_dim` |
| A13 | Eq. 4 | γ multiplies the inter-layer exp-scores in both the numerator and the denominator, so the weights still sum to 1. γ = exp(log γ), initialised at 1 | `model.gamma_init` |
| A14 | Eq. 5 | W_h is GATv2's source transform (the PyG GATv2Conv convention). M = 4 heads of size 64, concatenated to 256. One GATv2 layer. No self-loops besides the residual W x_i | `model.heads`, `gnn_layers` |
| A15 | LA2 softmax | Over all L × N nodes of a graph, so Σ_l β^(l) = 1. Scorer hidden size 128 | `model.la2_hidden` |
| A16 | Entropy term | Summed over nodes, averaged over the batch, λ = 1 as stated. With ~3,000 nodes this term (up to ln 3000 ≈ 8) is much larger than the cross-entropy (~0.7), so it strongly pushes ω toward few nodes. If training collapses, try `train.entropy_lambda=0.01` | `train.entropy_lambda` |
| A17 | Classifier | Linear(512 → 256) → GELU → Dropout 0.1 → Linear(256 → 2), softmax cross-entropy | `model.mlp_hidden`, `dropout` |
| A18 | Optimiser details | AdamW weight decay 0.01 (PyTorch default). No gradient clipping | `train.weight_decay`, `grad_clip` |
| A19 | Monitored metric | Validation AUROC drives both early stopping and ReduceLROnPlateau. The best-val-AUROC checkpoint is evaluated | `train.monitor` |
| A20 | Seeds | Five runs use seeds 0–4 for model initialisation and batch order on a fixed data split | `train.seeds` |
| A21 | Calibration | Post-hoc: a, b, c are fitted on the validation predictions by logistic regression on [ln p, −ln(1−p)] (Kull et al.). A negative coefficient is dropped to keep the map monotone. Temperature scaling and isotonic regression are fitted the same way | `eval.calibrators` |
| A22 | F1 / ECE | F1 on the hallucination class at threshold 0.5. ECE is top-label with 10 equal-width bins. Brier is on P(hallucination) | `eval.*` |
| A23 | Precision | LLM in bf16 with eager attention (needed to return attention maps). Features stored in bf16. Probe trained under bf16 autocast | `llm.dtype`, `features.store_dtype`, `train.bf16` |
| A24 | Long inputs | Truncated to the last 512 tokens (rare for these datasets) | `features.max_seq_len` |
