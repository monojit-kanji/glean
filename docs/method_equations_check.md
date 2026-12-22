# Method equations vs code (read-only check, 2026-11-29)

Scope: GLEAN (= run "G", `configs/experiments/mllm.yaml` + `graph.token_scope=answer`) and the full-sequence model R
(= run "R", the same config with the default `graph.token_scope=all`). G and R use the SAME model code
(`src/models/tracklgd.py`); they differ only in which tokens become nodes. Settings below were checked against the configs
saved with the trained runs (`outputs/llama2-7b-chat/triviaqa/mllm_g/seed0/config.json` and `.../mllm_r/seed0/config.json`):
identical except `graph.token_scope` (answer vs all). Mistral-7B and Qwen2-7B G runs: same settings; `llm.attn_implementation=eager`,
bf16; L = 32 layers (Qwen2-7B: 28).

Effective settings (both runs): `features.top_k=10`, `max_seq_len=512`, `hidden_source=layer_output`, `graph.layers=null` (all L
layers), `drop_bos=false`, `inter_layer_weight=1.0`; `model.d_gnn=256`, `gnn_layers=1`, `heads=4`, `head_dim=null` (= 64),
`head_reduce=concat`, `share_weights=false`, `residual=linear`, `edge_dim=16`, `gamma_init=1.0`, `la2_hidden=128`, `mlp_hidden=256`,
`dropout=0.1`, `use_la2=true`, `readout_scope=all`, no side features, `mean_rep=none`; `train.loss=ce`, `label_smoothing=0`,
`class_weight=none`, `entropy_lambda=1.0`, `entropy_eps=1e-9`, `entropy_norm=none`, AdamW lr 1e-4, weight decay 0.01, batch 8, bf16.

Notation: layer l = 1..L, token (node) i, d = LLM hidden size, h_i^(l) in R^d.

---

## 0. Feature extraction (what is stored)

```
src/features/extract.py:98   out = model(input_ids=ids, attention_mask=att, output_hidden_states=True,
src/features/extract.py:99               output_attentions=True, use_cache=False)
src/features/extract.py:100  hs = out.hidden_states[1:] if fcfg["hidden_source"] == "layer_output" else out.hidden_states[:-1]
src/features/extract.py:102  attn = torch.stack([a.float().mean(1) for a in out.attentions], dim=1)  # [B, L, T, T]
src/features/extract.py:107  recs.append({"hidden": hs[b, :, :n].to(store_dtype).cpu().contiguous(),
```
One forward pass over prompt + " " + answer (the last 512 tokens; `extract.py:81`). Stored per layer: the output of each
transformer block (hidden_states[1..L], not the embedding layer), all tokens, bf16; and the top-10 edges of the head-averaged
attention map (§3). Compact records (`store_scope=answer`, `extract.py:54-65`) keep only tokens from answer_start − 1 on; with
token_scope=answer they give the same graph as the full record (`extract.py:13-17`).

## 1. Attention: averaged over heads?

**Yes: arithmetic mean over all heads of each layer, in fp32, after the model's softmax** (`extract.py:102`, `.mean(1)` over
the head axis). No max, no head selection, no renormalisation after the mean (each row of the mean still sums to 1 over the
causal keys). Requires `attn_implementation=eager` (saved configs: eager).

  Ā^(l) = (1/H_LLM) Σ_h A^(l,h)

## 2. Node features: projection

```
src/models/tracklgd.py:157   self.norm = nn.LayerNorm(d_model)
src/models/tracklgd.py:158   self.proj = nn.Linear(d_model, d_gnn)
src/models/tracklgd.py:207   x = self.proj(self.norm(hidden))                                      # Eq. 1
src/models/tracklgd.py:209   x = x * node_f
```
**One LayerNorm (with affine parameters) and one Linear(d → 256, with bias), SHARED across all layers and tokens.** No
activation after the projection. Padded nodes are zeroed (`:208-209`).

  x_i^(l) = W_p LN(h_i^(l)) + b_p,   W_p in R^{256×d}, the same for every l

## 3. Intra-layer edges

```
src/features/extract.py:39   a = attn_mean[:, :n, :n].float()
src/features/extract.py:40   causal = torch.ones(n, n, dtype=torch.bool, device=a.device).tril()
src/features/extract.py:41   a = a.masked_fill(~causal, float("-inf"))
src/features/extract.py:43   w, idx = a.topk(kk, dim=-1)
src/features/extract.py:44   mask = torch.isfinite(w)
```
- **Causal: keys j ≤ i** (lower triangle INCLUDING the diagonal, so a token can select itself; a self-edge j = i is possible).
- **Directed: edge j → i** (key → query); each query node i receives at most k = 10 in-edges, the 10 keys with the largest
  head-averaged attention Ā^(l)[i, j] in its row (`graph_dataset.py:5-6`). Rows with fewer than 10 causal keys are masked (`:44`).
- **Top-k is computed over ALL causal keys of the full sequence (prompt + question + answer), at extraction time; it is NOT
  re-selected among the answer tokens for G.** For G (`token_scope=answer`) the prompt nodes are removed afterwards and any edge
  whose source is a removed token is dropped:
  ```
  src/data/graph_dataset.py:64   start = int(d["answer_start"]) - off if token_scope == "answer" else (1 if drop_bos else 0)
  src/data/graph_dataset.py:76   h, idx, w, m = h[:, keep], idx[:, keep], w[:, keep], m[:, keep]
  src/data/graph_dataset.py:77   new = remap[idx]
  src/data/graph_dataset.py:78   m = m & (new >= 0)
  ```
  So in G an answer node keeps only those of its original top-10 sources that are answer tokens (0 to 10 in-edges; often fewer
  than 10). The kept weights are not renormalised. In R all nodes are kept, so every node has min(10, i+1) in-edges.
  Empty answer (G): the last prompt token is kept as a single node (`graph_dataset.py:65-70`).
- **Attention values as edge weights: only as an edge ATTRIBUTE**, not as a multiplier of messages. The stored a_ij (fp16,
  `extract.py:109`) is the first component of the 3-d edge attribute [a_ij, is_intra = 1, is_inter = 0], encoded by φ and added
  inside the GATv2 score:
  ```
  src/models/tracklgd.py:82    e_intra = torch.stack([nbr_w, ones, torch.zeros_like(nbr_w)], dim=-1)            # [B,L,N,K,3]
  src/models/tracklgd.py:85    e = self.lin_edge(self.edge_enc(torch.cat([e_intra, e_inter], dim=3).to(x.dtype)))
  src/models/tracklgd.py:88    s = F.leaky_relu(xd.unsqueeze(3) + xs_all + e, self.slope)
  ```
  φ = `edge_enc` Linear(3 → 16, bias) followed directly by `lin_edge` Linear(16 → 4·64, no bias): two linear maps, no
  activation between them (`:54-55`).

## 4. Inter-layer edges

```
src/models/tracklgd.py:77    xs_inter = torch.cat([torch.zeros_like(xs[:, :1]), xs[:, :-1]], dim=1).unsqueeze(3)
src/models/tracklgd.py:83    e_inter = torch.tensor([inter_weight, 0.0, 1.0], device=x.device, dtype=nbr_w.dtype)
src/models/tracklgd.py:92    inter_mask = torch.zeros(B, L, N, 1, dtype=torch.bool, device=x.device)
src/models/tracklgd.py:93    inter_mask[:, 1:] = True
```
**One directed identity edge per node, from the same token one layer below: n_i^(l−1) → n_i^(l), only upward (l−1 → l), never
downward.** Layer 1 has no inter-layer in-edge (masked, `:93`). Edge attribute [c = 1, 0, 1] (`inter_layer_weight = 1.0`).
Each node therefore has K + 1 = 11 candidate in-edges (10 intra + 1 inter).

## 5. GATv2 encoder

```
src/models/tracklgd.py:51    self.lin_src = nn.Linear(dim, heads * c, bias=share_weights)    # also the message transform W_h
src/models/tracklgd.py:52    self.lin_dst = self.lin_src if share_weights else nn.Linear(dim, heads * c, bias=True)
src/models/tracklgd.py:56    self.att = nn.Parameter(torch.empty(1, 1, 1, 1, heads, self.c))
src/models/tracklgd.py:58    self.res = nn.Linear(dim, dim, bias=False) if residual == "linear" else nn.Identity()  # W x_i, Eq. 5
src/models/tracklgd.py:88    s = F.leaky_relu(xd.unsqueeze(3) + xs_all + e, self.slope)
src/models/tracklgd.py:89    s = (s * self.att).sum(-1).float()                                     # [B,L,N,K+1,H]
src/models/tracklgd.py:101   alpha_d = self.drop(alpha).to(xs_all.dtype)
src/models/tracklgd.py:103   msg = (alpha_d.unsqueeze(-1) * xs_all).sum(3)                          # [B,L,N,H,C]
src/models/tracklgd.py:104   msg = msg.reshape(B, L, N, Fd) if self.reduce == "concat" else msg.mean(3)  # Concat (Eq. 5) or mean
src/models/tracklgd.py:105   z = F.gelu(msg + self.res(x) + self.bias)
```
- **Layers: 1** (`gnn_layers=1`, `:159-162`). **Heads: 4, 64 channels each, concatenated → 256.**
- **Weights: shared across the two relation types** (intra and inter edges use the same W_src, W_dst, a); the relations are
  told apart only by the edge attribute φ(e_ij) and by γ (§6). W_src ≠ W_dst (`share_weights=false`). W_src is also the
  message transform. The same weights are used at every LLM layer l (the GNN runs on all layers at once).
- Score: s_ij^m = a_m^T LeakyReLU_0.2(W_dst^m x_i + W_src^m x_j + W_e^m φ(e_ij)) (W_dst has a bias, W_src none).
- **Activation:** LeakyReLU (slope 0.2) inside the score; **GELU** on the output.
- **Residual: linear**, W_r x_i (no bias), plus a separate bias vector b.
- **Dropout 0.1 on the attention coefficients α** (`:101`); no dropout on node features inside the GNN. Padded nodes zeroed (`:106`).

  z_i = GELU( ‖_{m=1..4} Σ_{j ∈ N(i)} α_ij^m W_src^m x_j + W_r x_i + b )

## 6. Partitioned softmax and γ

```
src/models/tracklgd.py:57    self.log_gamma = nn.Parameter(torch.tensor(float(gamma_init)).log())  # gamma > 0
src/models/tracklgd.py:96    part = torch.zeros(K + 1, device=x.device)
src/models/tracklgd.py:97    part[K] = self.log_gamma
src/models/tracklgd.py:98    s = s + part.view(1, 1, 1, K + 1, 1)
src/models/tracklgd.py:99    s = s.masked_fill(~valid.unsqueeze(-1), NEG_INF)
src/models/tracklgd.py:100   alpha = torch.softmax(s, dim=3) * valid.unsqueeze(-1)                 # zero for empty rows
```
One softmax over the 11 in-edges of node i (per head m), with log γ ADDED to the inter-layer score, i.e. **γ MULTIPLIES the
inter-layer term**:

  α_ij^m = exp(s_ij^m) / ( Σ_{k ∈ N_intra(i)} exp(s_ik^m) + γ exp(s_i,inter^m) )                for intra-layer j
  α_i,inter^m = γ exp(s_i,inter^m) / ( Σ_{k ∈ N_intra(i)} exp(s_ik^m) + γ exp(s_i,inter^m) )

- γ = exp(log_gamma): **learned, initialised at 1.0, constrained > 0 by the log parametrisation**; ONE scalar per GATv2 layer,
  shared by the 4 heads. It is in the AdamW parameter group with weight decay 0.01 (`src/train.py:242,248`), so log γ is
  decayed towards 0 (γ towards 1). Masked edges get −1e9 before the softmax; rows with no valid edge give α = 0 (`:100`).

## 7. Readout

```
src/models/tracklgd.py:225   omega, beta = self.la2(x, ro)
src/models/tracklgd.py:229   weighted = (omega.unsqueeze(-1).to(x.dtype) * x).sum((1, 2))         # [B,F]
src/models/tracklgd.py:230   maxpool = x.masked_fill(~m.unsqueeze(-1), torch.finfo(x.dtype).min).amax((1, 2))
src/models/tracklgd.py:231   feats = [weighted, maxpool]
```
**There is no per-layer pooling.** Both pools run jointly over ALL (layer, node) pairs of the graph:
(1) the LA2-weighted sum Σ_{l,i} ω_i^(l) z_i^(l) and (2) the element-wise max over all (l, i); concatenated → 512-d.
`readout_scope=all` = all nodes of the graph (in G these are the answer tokens; in R all tokens). The layer scores β^(l) are
computed but used only for reporting (`src/evaluate.py:203-204`), not in the readout or the loss.

  Z = [ Σ_{l,i} ω_i^(l) z_i^(l) ‖ max_{l,i} z_i^(l) ]

## 8. LA2 scoring function

```
src/models/tracklgd.py:115   self.W = nn.Linear(dim, hidden)
src/models/tracklgd.py:116   self.w = nn.Linear(hidden, 1, bias=False)
src/models/tracklgd.py:120   score = self.w(F.leaky_relu(self.W(z), 0.2)).squeeze(-1).float()     # [B,L,N]
src/models/tracklgd.py:123   omega = torch.softmax(score.view(B, -1), dim=-1).view(B, L, N) * m    # softmax over all nodes
src/models/tracklgd.py:124   return omega, omega.sum(-1)                                           # omega, beta [B,L]
```
  ω_i^(l) = softmax_{over all (l', i') of the graph} ( w^T LeakyReLU_0.2(W z_i^(l) + b) ),  W in R^{128×256} (bias), w in R^128 (no bias)
  β^(l) = Σ_i ω_i^(l)

The softmax is ONE softmax over every (layer, node) pair jointly (not per layer); padded nodes masked with −1e9.

## 9. Classifier

```
src/models/tracklgd.py:166   self.classifier = nn.Sequential(nn.Linear(n_rep * d_gnn + self.n_side, mlp_hidden), nn.GELU(),
src/models/tracklgd.py:167                                   nn.Dropout(dropout), nn.Linear(mlp_hidden, 2))
src/train.py:168             ps.append(torch.softmax(out["logits"].float(), -1)[:, 1].cpu())
```
Linear(512 → 256) → GELU → Dropout(0.1) → Linear(256 → 2): **two logits**, not one. The hallucination score used for AUROC is
the softmax probability of class 1, p = softmax(logits)_1 (`src/train.py:168`).

## 10. Loss

```
src/models/tracklgd.py:251   ce = F.cross_entropy(logits, labels, weight=w, label_smoothing=label_smoothing)
src/models/tracklgd.py:275   ce = ce_fn(out["logits"], labels) if ce_fn is not None else F.cross_entropy(out["logits"], labels)
src/models/tracklgd.py:277   ent = -(om * torch.log(om + eps)).sum((1, 2))
src/models/tracklgd.py:283   ent = ent.mean()
src/models/tracklgd.py:284   return ce + lam * ent, ce.detach(), ent.detach()
src/train.py:294             loss, ce, ent = tracklgd_loss(outp, b["label"], t["entropy_lambda"], t["entropy_eps"],
src/train.py:295                                           t.get("entropy_norm", "none"), b["node_mask"], ce_fn=ce_fn)
```
- **Classification term: 2-class softmax cross-entropy** on the two logits, averaged over the batch (no class weights, no
  label smoothing). It equals binary cross-entropy on σ(logit_1 − logit_0); it is not implemented as BCEWithLogits.
- **Entropy term: computed PER ANSWER (graph), summed over all its (layer, node) pairs, then averaged over the batch**
  (`:277`, `:283`); not normalised by the number of nodes (`entropy_norm=none`), ε = 1e-9.
- **Sign: + λ·H with H = −Σ ω log(ω + ε) ≥ 0, so minimising the loss LOWERS the entropy (pushes ω to be peaked).**
- **λ = 1.0** (`train.entropy_lambda`).

  ℒ = (1/B) Σ_b CE(y_b, softmax(logits_b)) + λ (1/B) Σ_b ( − Σ_{l,i} ω_{b,i}^(l) log(ω_{b,i}^(l) + ε) ),   λ = 1

---

### Points the Method section should state exactly as the code does
1. Attention = head mean (fp32) of the eager softmax maps; top-10 per query row, causal j ≤ i including the self-edge.
2. GLEAN's answer-only graph is a SUBGRAPH of the full-sequence top-10 graph (edges from prompt tokens dropped, no re-selection);
   answer nodes can have fewer than 10 intra-layer in-edges.
3. Attention weights enter only as an edge attribute inside the GATv2 score (via a linear φ), not as message weights.
4. Inter-layer edges go upward only (l−1 → l); layer 1 has none.
5. One GATv2 layer, 4 heads × 64 (concat), relation-shared weights, LeakyReLU 0.2 score, GELU output, linear residual,
   attention dropout 0.1.
6. γ multiplies exp(score) of the inter-layer edge inside one softmax; learned, init 1, γ > 0 by exp; one γ per GNN layer.
7. Readout = LA2-weighted sum + global max over all (layer, node) pairs; no per-layer pooling; β only for analysis.
8. LA2 softmax is over all (layer, node) pairs jointly.
9. Classifier outputs 2 logits; score = softmax probability of "hallucination".
10. Loss = mean 2-class CE + 1.0 × batch-mean of per-answer (un-normalised) entropy of ω.
