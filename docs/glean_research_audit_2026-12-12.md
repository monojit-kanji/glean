# GLEAN critical research audit — 2026-12-12 (read-only)

Nothing was trained, scored, submitted, changed or deleted. All numbers come from existing files or from CPU reads of existing caches /
saved predictions (printed, not stored elsewhere). Access log: 245 lines, unchanged. No GLEAN manuscript or supplement exists in the
repository (searched /Data4/da_25201811 to depth 6): manuscript claims are checked against the descriptions given in the request.

Naming used throughout: **TrackLGD (paper)** = the published numbers; **R** = our full-sequence reimplementation (run `mllm_r`);
**G / GLEAN** = answer-only graph (run `mllm_g`). The table labelled "TrackLGD" in the request is **R**, not the published model.

## Evidence table

| # | Research claim | Evidence available | Code verified? | Experiment verified? | Confidence | Status | Remaining gap |
|---|---|---|---|---|---|---|---|
| 1 | G uses answer tokens **plus the final prompt token** as nodes | src/data/graph_dataset.py:64-70 | yes | – | high | **Contradicted by implementation** | nodes = answer tokens only; the last prompt token is a node only for an EMPTY answer |
| 2 | Edges = top-k attention over the full causal context, then restricted to answer nodes | extract.py:31-50; graph_dataset.py:71-80 | yes | – | high | Verified | weights not renormalised after pruning (must be stated) |
| 3 | LLM attention heads averaged for edges; GATv2 heads concatenated | extract.py:102; tracklgd.py:104; all §20/§25/§28 configs `head_reduce=concat` | yes | yes | high | Verified (GLEAN) | the 2-Nov TrackLGD *reproduction* SciQ row used `head_reduce=mean`, 4×256 ("arch G", 1,830.5K params) |
| 4 | ≈1.42 M trainable parameters | train.log: 1,423.4K (d 4096: Llama-2, Mistral); 1,291.3K (Qwen2, d 3584) | yes | yes | high | Partially verified | Qwen2 = 1.29 M; identical for G and R |
| 5 | G improves detection over the full-sequence graph | §21 sealed, 12 cells x 5 seeds, configs differ only in token_scope | yes | yes | high | **Unsupported** | G−R CI > 0 in 3/12, < 0 in 2/12, mean +0.007 (non-HaluEval) |
| 6 | G beats SAPLMA / probes on the §20 benchmark | §21 claim G − SAPLMA | – | yes | high | **Unsupported** | holds in 0/12 cells; linear_mean within ~0.02 of G |
| 7 | G beats SAPLMA with long prompts / more training data | 7B SQuAD +0.092 [+0.055, +0.131]; 13B SQuAD +0.070 [+0.041, +0.101]; 7B NQ +0.029 [+0.005, +0.053]; 5k TriviaQA +0.019–0.024 (all 3 LLMs, CI > 0) | – | yes | medium | Verified (vs SAPLMA only) | R never run there; 13B TriviaQA/NQ, SVAMP: not significant |
| 8 | Fewer nodes / edges | all 13,500 §20 dev records: nodes −72…−94%, intra edges −84…−98%; SQuAD computed −94.6% nodes | yes | yes | high | Verified | – |
| 9 | Lower persistent storage | same 300 answers: 15.42 → 4.48 MiB (−70.9%); size formula exact (1.000) → SQuAD 64.6 → 3.7 MiB (−94.2%) | yes | yes | high | Verified | "25.5% reduction" in the request is inverted: compact = 25.5% OF full (A16 TriviaQA) |
| 10 | Lower peak GPU memory (GNN training) | §30 resources: G 0.79–2.35 GiB vs R 3.84–9.06 GiB (−73…−79%), H100 PCIe MIG 3g.40gb | yes | yes | high | Verified | inference memory not measured |
| 11 | Lower GNN training time | history.csv (λ 1): G 45–108 s/seed vs R 250–294 s (−60…−82%) | – | yes | high | Verified | – |
| 12 | Lower hidden-state extraction cost | extraction runs the FULL sequence with all-layer attentions for both (top-k needs every key) | yes | – | high | **Contradicted by implementation** | no extraction saving exists |
| 13 | Lower graph-construction cost | graph_item from cache: R 0.3–0.7 ms, G 3.2–10.7 ms | yes | yes (CPU) | high | **Contradicted** (G slightly slower; both negligible) | – |
| 14 | Lower inference latency | none | – | no | – | Unsupported | not measured |
| 15 | LA2 learns layer importance | §30 diagnostics: at λ 1 ω is one-hot (val H_norm ≈ 0.000–0.008); seed 0 → layer 3 / first token, seed 1 → layer 30 / last token | yes | yes | high | **Contradicted** | LA2 selects one (layer, position) per seed |
| 16 | Entropy regularisation (λ 1) helps / limits G | §30 sweep, validation only | yes | yes | high | Neither: no condition better or worse in any G cell | R Llama SciQ / Mistral SciQ improve with λ 0.1 (val only) |
| 17 | High HaluEval AUROC = hallucination detection | length-only 0.958–0.964; only 1.3–1.4% of (pos, neg) pairs share a length | – | yes (descriptive) | high | **Unsupported** | provided answers; hallucinated median 13–16 tokens vs 3–5 |
| 18 | Comparison with the published TrackLGD | different data, labels, splits; our reproduction 0.845 vs paper 0.931 (TriviaQA) | – | – | high | **Unsupported** | no controlled comparison possible |
| 19 | 5k results reproducible from cache | 3,800 of 5,300 feature links per LLM dangling (deleted for disk) | – | – | high | Partially | predictions / checkpoints exist; retraining needs re-extraction |
| 20 | Hardware "H100" | resources_train.json: NVIDIA H100 PCIe **MIG 3g.40gb** slice, shared | – | yes | high | Partially | report the slice, not a full H100 |

## Efficiency–performance (absolute; reduction = (R − G) / R)

| Quantity | R (full sequence) | G (answer only) | Reduction | Source |
|---|---|---|---|---|
| Nodes per answer, §20 (mean) | 52–64 | 3.8–18.3 | 72–94% | all dev records |
| Nodes per answer, SQuAD 7B (mean) | 257 | 13.9 | 94.6% | compact records' n_tokens |
| Intra-layer edges per answer, all layers (§20) | 14,800–19,055 | 284–2,850 | 84–98% | all dev records |
| Persistent features, same 300 answers (Mistral SciQ) | 15.42 MiB | 4.48 MiB | 70.9% | measured file sizes |
| Persistent features, SQuAD 7B / 13B | 64.6 / 100.6 MiB (computed) | 3.7 / 5.7 MiB | 94.2% / 94.3% | exact size formula |
| Peak GPU memory, GNN training | 3.84–9.06 GiB | 0.79–2.35 GiB | 73–79% | §30 measured |
| GNN training time per seed | 250–294 s | 45–108 s | 60–82% | history.csv |
| LLM forward + extraction | full sequence | full sequence | **0%** | extract.py |
| Graph assembly from cache | 0.3–0.7 ms | 3.2–10.7 ms | **−** (G slower) | CPU timing |
| Inference latency | not measured | not measured | – | gap |
| Sealed AUROC, §21 (G − R) | | | −0.017 … +0.033 (mean +0.007) | final_results_mllm.json |

## HaluEval length analysis (sealed §21 predictions, descriptive)

| LLM | median length halluc / correct | length-only AUROC | equal-length pairs | within-length AUROC G / R / SAPLMA / linear_mean / certainty |
|---|---|---|---|---|
| Qwen2-7B | 13 / 3 | 0.958 | 204 (1.3%) | 0.858 / 0.961 / 0.887 / 0.907 / 0.623 |
| Llama-2-7B | 16 / 5 | 0.964 | 221 (1.4%) | 0.950 / 0.846 / 0.833 / 0.887 / 0.615 |
| Mistral-7B | 15 / 4 | 0.962 | 214 (1.4%) | 0.893 / 0.911 / 0.939 / 0.832 / 0.710 |

TriviaQA / SciQ: length-only 0.51–0.68; within-length AUROC equals the overall AUROC (e.g. Qwen2 TriviaQA G 0.872 vs 0.858
overall) → not length-driven.
