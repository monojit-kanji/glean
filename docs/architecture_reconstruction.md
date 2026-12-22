# Architecture reconstruction: can the probe have 86K parameters? (Step 1)

TrackLGD Table 7 reports **86K parameters**. Our model, built from the paper's equations, has **1,423,427**. All counts below are exact; reproduce them with `python scripts/count_params.py`, which only builds the models.

## What the paper fixes

| Hint | Source | Consequence |
|---|---|---|
| d_model = 4096 (Mistral / Llama), LN, then a **learnable** projection f_φ to d_gnn | Eq. 1, Sec. 4.1 | LN (8,192) + Linear 4096→256 (1,048,832) = **1,057,024** |
| d_gnn = 256 | Sec. 4.1, Table 6 | – |
| One GATv2Conv layer with edge-attribute encoder φ, partitioned softmax with learnable γ | Eqs. 3–4, Sec. 4.1 | W on [x_i ‖ x_j ‖ φ(a)], attention vector v, γ |
| z = GELU(Concat_m Σ α W_h^m x_j + **W x_i**), "**W ∈ R^{d_gnn × d_gnn}** is a residual connection" | Eq. 5 | message W_h: 256 → 256 (65,536); residual W: 65,536 |
| LA2: ω = softmax(w^T LeakyReLU(W z)) | Eq. 6 | W: 256 → hidden, w: hidden → 1 |
| Readout [Σ ω z ‖ max pool] (512-d) into a "two-layer MLP" | Eq. 8, Sec. 4.1 | 512 → h → 2 |
| "5 core network layers" | Sec. 4.1 | projection, GATv2, LA2, pooling, MLP (one reading) |
| Input memory scales with d_gnn: 2.50 / 5.01 / 10.02 MB for d_gnn = 128 / 256 / 512 | Table 6 | the "input" is measured **after** the projection |

## The two impossibilities

1. **The projection alone is 1.06M parameters**, 12× the reported total. So 86K cannot include the learnable projection of Eq. 1. If the number counts only what comes after the projection, Table 6's memory scaling is consistent with that reading.
2. **After the projection, Eq. 5 alone needs at least 131,072 weights:** W_h (256×256) plus W (256×256). The smallest model that keeps every stated part (candidate F) has **145,251**. **86K is reachable only by dropping the residual matrix W stated in Eq. 5** (candidate D).

**Counting conventions differ within this author group:**
- SAPLMA's standard MLP (4096→256→128→64→1) has 1,090,049 parameters, which TrackLGD Table 7 (copied from HaluGNN Table 2) lists as **"109K"**, i.e. a factor of 10 off.
- CausalGaze's "575K" does include its 4096→128 projection (524,416 parameters).

So the reported counts aren't reliable evidence on their own. Under the "÷10" reading, 86K would mean ~860K after the projection. Candidates G and H (4 heads × 256 channels, averaged) fall in that range, and they also match one reading of Table 6's input memory: 38 tokens × 32 layers × (4 × 256) fp32 values ≈ 4.98 MB, plus edges, ≈ 5.01 MB. That reading is speculative.

## Candidates

All candidates keep: LN + learnable 4096→256 projection, one GATv2 layer with φ and γ, LA2, [weighted ‖ max] readout, two-layer MLP, d_gnn = 256.

| Candidate | Change vs ours | Total params | After projection | Matches | Contradicts |
|---|---|---:|---:|---|---|
| **A** (ours) | 4 heads × 64, separate W_src/W_dst, linear residual W, edge dim 16, LA2 128, MLP 256 | 1,423,427 | 366,403 | Eqs. 1–8 as written | 86K |
| B | shared W_src = W_dst (PyG `share_weights=True`) | 1,357,891 | 300,867 | Eq. 3 has a single W | 86K |
| C | B + identity residual | 1,292,355 | 235,331 | – | Eq. 5 (W ∈ R^{d×d}) |
| **D** | C + LA2 hidden 32, MLP hidden 16 | 1,143,987 | **86,963** | **86K after projection (within 1%)**; Table 6 memory reading | **Eq. 5's W** |
| E | C + LA2 32, MLP 32 | 1,152,227 | 95,203 | ≈ 86K | Eq. 5's W |
| F | B + LA2 16, MLP 16, edge dim 4, W kept | 1,202,275 | 145,251 | all equations (the minimum) | 86K (+69%) |
| G | 4 heads × 256 channels, averaged | 1,830,467 | 773,443 | Table 6 memory reading; "÷10" convention (~860K) | **Eq. 5's Concat** (heads are averaged, PyG `concat=False`; corrected 2026-11-02, this cell said "–" before) |
| H | G + LA2 256 | 1,863,491 | 806,467 | same as G | Eq. 5's Concat (as G) |
| I | G + shared W | 1,568,323 | 511,299 | – | – |
| J | 1 head × 256 | 1,423,427 | 366,403 | – | – |

**Conclusion:** no architecture satisfies Eq. 1, Eq. 5 and "86K" at the same time.

- **Exact counting, projection excluded:** candidate D is the only near-exact match (86,963). It requires dropping the Eq. 5 residual matrix.
- **The ÷10 convention, as seen for SAPLMA:** the count is ~860K after the projection, and candidates G/H match.

Both readings exclude the projection. Our current model A sits between them (366K after the projection).

## Implemented options

`configs/default.yaml` → `model` (defaults = A):

```yaml
head_dim: null          # channels per head (null = d_gnn / heads)
head_reduce: concat     # concat (Eq. 5) | mean
share_weights: false    # one W for source and target (Eq. 3 / PyG)
residual: linear        # linear (Eq. 5) | identity
la2_hidden: 128
mlp_hidden: 256
edge_dim: 16
```

| Run | Overrides |
|---|---|
| D (86K) | `model.share_weights=true model.residual=identity model.la2_hidden=32 model.mlp_hidden=16` |
| G (÷10 reading) | `model.heads=4 model.head_dim=256 model.head_reduce=mean` |

Both are trained only on features we already have, so they need no new answers or features. They're chosen **on validation within one answer/label setting** (docs/final_config.md). **Flag:** D contradicts Eq. 5. If it wins on validation, the report must say the 86K match was bought by dropping a stated component.
