# GLEAN audit, Phases 1–2: answer-only graph (G) vs full-sequence graph (R) — 2026-12-11

Read-only. Nothing was run on a GPU, trained, scored, submitted, changed or deleted. Numbers below are read from existing files.
Naming: **original TrackLGD** = the published paper's numbers (docs/paper_targets.md); **R** = our full-sequence reimplementation
(run `mllm_r`, `graph.token_scope=all`); **G / GLEAN** = the answer-only graph (run `mllm_g`, `graph.token_scope=answer`).

## A. Implementation audit

| Component | Where (verified in source) | What the code does |
|---|---|---|
| Attention extraction | `src/features/extract.py:98-102` (`forward_features`) | one forward pass over prompt + " " + answer (last 512 tokens); per layer the head-MEAN attention map (fp32, eager attention) and the output hidden states of every block |
| Top-k edge selection | `src/features/extract.py:31-50` (`topk_edges`) | for every query token, the 10 largest causal keys (j ≤ i, self included) of the **full sequence**, chosen at extraction time |
| Full-sequence graph (R) | `src/data/graph_dataset.py:53-93` (`graph_item`, `token_scope="all"`) | every token is a node; every node keeps its min(10, i+1) in-edges |
| Answer graph (G) | same function, `token_scope="answer"`, lines 64-80 | nodes = tokens from `answer_start` on; edges whose source is a removed (prompt) token are DROPPED; kept weights NOT renormalised. Top-k is NOT re-selected inside the answer: it is "top-10 over the full context, then intersect with answer nodes", as you describe |
| Final prompt token | `graph_dataset.py:64-70`; `extract.py:13-17, 52-63` | **NOT a node in G**, except for an empty answer (then it is the single node). Compact caches store it (for log-probabilities) but the graph starts at `answer_start`. → **Discrepancy** with "answer tokens plus the final prompt token" |
| `answer_start` | `extract.py:68-77` (`build_sequences`) | = len(prompt ids + answer ids) − len(answer ids), the answer tokenised separately as " " + answer |
| Node projection | `src/models/tracklgd.py:157-158, 207` | one shared LayerNorm + Linear(d → 256) for all layers / tokens |
| GATv2 | `tracklgd.py:51-105` | 1 layer, 4 heads × 64, concat; LeakyReLU 0.2 in the score; GELU out; linear residual; attention dropout 0.1; intra and inter edges share W_src, W_dst, a |
| Edge features | `tracklgd.py:82-85` | attribute [a_ij, 1, 0] (intra) / [1, 0, 1] (inter) → Linear(3→16) → Linear(16→256), ADDED inside the GATv2 score; attention is never a message multiplier |
| Inter-layer identity edges | `tracklgd.py:77, 83, 92-93` | one edge per node from the same token one layer BELOW (l−1 → l), upward only; layer 1 has none |
| γ | `tracklgd.py:57, 96-100` | learned scalar (init 1, log-parametrised, weight-decayed) multiplying the inter-layer term inside ONE softmax over the 11 in-edges |
| LA2 pooling | `tracklgd.py:115-124, 225-231` | ω = ONE softmax over all (layer, node) pairs; readout = [Σ ω z ‖ max over all (layer, node)]; β^(l) = Σ_i ω (reporting only) |
| Entropy regulariser | `tracklgd.py:268-285` (`tracklgd_loss`); `src/train.py:294-295` | L = CE + λ·H(ω), H summed over all (layer, node) pairs per graph, averaged over the batch; **λ = `train.entropy_lambda` = 1.0**, `entropy_norm=none` (an existing option `log_nodes` divides H by ln(#nodes)) |
| Classifier / loss | `tracklgd.py:166-167, 251`; `train.py:168` | Linear(512→256) → GELU → Dropout → Linear(256→2); 2-class CE; score = softmax(logits)[1] |
| Model selection | `configs/default.yaml:197-208` | AdamW lr 1e-4, wd 0.01, ≤100 epochs, LR patience 2, early stop patience 10 on **validation AUROC** (best checkpoint) |
| Evaluation | `src/evaluate.py`; tables `scripts/final_tables_mllm.py` | same code for G and R; sealed scored once; paired bootstrap 1,000 draws seed 0 |

Full equation-by-equation quotes: `docs/method_equations_check.md` (2026-11-29). No GLEAN manuscript text is in the project, so the
manuscript comparison is limited to the description you gave; the one discrepancy found is the final prompt token.

## B. Comparability (Phase 2)

**The A-vs-B experiment you specify already exists, pre-registered (§20) and scored once on the sealed tests (§21):** 3 LLMs (Qwen2-7B,
Llama-2-7B, Mistral-7B) × TriviaQA / SciQ / HaluEval / TruthfulQA (5 CV folds), 5 seeds each (120 training runs in all).

| Requirement | G vs R (main §20 runs) | Evidence |
|---|---|---|
| Same questions and answers | yes: the SAME cache files (`cache/<llm>__mllm`, `__mllm_sealed`; `store_scope=all`, full records) | index.json |
| Same splits | yes (same split.json; TruthfulQA same 5 CV folds) | saved configs |
| Same labels | yes (TriviaQA / SciQ fuzzy_match, HaluEval match_or_rouge, TruthfulQA bleurt_diff) | saved configs |
| Same hidden states / attention | yes: G is a sub-graph of R's record | graph_item |
| Same architecture / parameter count | yes: no parameter depends on the number of nodes | tracklgd.py |
| Same optimisation, seeds 0–4, evaluation | yes | **diff of the saved `seed0/config.json`: only `graph.token_scope` (and the run name) differ, in all 12 cells** |

**Inherent differences (not settings, but consequences of the node choice) — they confound "answer-only" with other factors:**
1. **Graph size** (sample of 40 dev answers per cell): R 50–66 nodes vs G 3–18; intra edges per layer R 460–616 vs G 9–92.
2. **G keeps only 20–42% of its answer nodes' original top-10 in-edges** (most attention sources of answer tokens are prompt tokens,
   which G removes). Nearly no answer node is left without an intra edge (the self-edge usually survives).
3. **The entropy term is not size-neutral.** H(ω) is unnormalised, max ln(L·N): ≈ 5.3 for G vs ≈ 7.5 for R (L 32). With λ = 1 the
   regulariser weighs differently in G and R, so A vs B is also a comparison of two regulariser strengths.
4. **Information:** G sees the prompt only through the answer tokens' hidden states (causal attention) and the surviving edges; R sees
   the prompt tokens directly. Training time per seed: G 44–108 s, R 131–294 s.
5. **Not recorded:** peak GPU memory of the §20 training runs (not logged); AUPRC exists per seed in the scoring files.

**Caches that can NOT support R:** every `store_scope=answer` (compact) cache: the CWSE arm (7B/13B SQuAD, NQ-Open, SVAMP), the 5k
TriviaQA arm, NQ-Open 5k, the A16/A17/A20 Mistral arms. R on those needs new feature extraction (excluded by your instructions).

## C. Existing results (already seen; sealed, scored once, §21) and diagnostics from existing logs

| LLM | dataset | n | G AUROC [95% CI] | R AUROC [95% CI] | G − R [95% CI] | G LC / R LC | length-only |
|---|---|---|---|---|---|---|---|
| Qwen2-7B | TriviaQA | 500 | 0.858 [0.823, 0.887] | 0.874 [0.844, 0.901] | −0.017 [−0.032, −0.002] | 0.855 / 0.872 | 0.512 |
| Qwen2-7B | SciQ | 500 | 0.780 [0.741, 0.817] | 0.771 [0.733, 0.808] | +0.008 [−0.006, +0.022] | 0.769 / 0.758 | 0.605 |
| Qwen2-7B | TruthfulQA | 817 | 0.720 [0.688, 0.752] | 0.688 [0.656, 0.721] | **+0.033 [+0.008, +0.058]** | 0.703 / 0.668 | 0.426 |
| Qwen2-7B | HaluEval | 250 | 0.990 | 0.995 | −0.005 [−0.014, +0.001] | 0.901 / 0.953 | **0.958** |
| Llama-2-7B | TriviaQA | 500 | 0.842 [0.805, 0.874] | 0.824 [0.787, 0.857] | **+0.017 [+0.007, +0.028]** | 0.841 / 0.823 | 0.520 |
| Llama-2-7B | SciQ | 500 | 0.744 [0.706, 0.785] | 0.734 [0.694, 0.774] | +0.010 [−0.007, +0.028] | 0.735 / 0.726 | 0.587 |
| Llama-2-7B | TruthfulQA | 817 | 0.748 [0.716, 0.779] | 0.745 [0.713, 0.776] | +0.003 [−0.005, +0.012] | 0.721 / 0.719 | 0.554 |
| Llama-2-7B | HaluEval | 250 | 0.996 | 0.992 | +0.004 [+0.001, +0.009] | 0.971 / 0.922 | **0.964** |
| Mistral-7B | TriviaQA | 500 | 0.863 [0.827, 0.894] | 0.855 [0.818, 0.887] | +0.008 [−0.003, +0.019] | 0.855 / 0.841 | 0.675 |
| Mistral-7B | SciQ | 500 | 0.753 [0.712, 0.790] | 0.745 [0.705, 0.782] | +0.008 [−0.003, +0.020] | 0.726 / 0.717 | 0.637 |
| Mistral-7B | TruthfulQA | 817 | 0.752 [0.720, 0.784] | 0.762 [0.729, 0.794] | −0.010 [−0.023, +0.002] | 0.744 / 0.751 | 0.551 |
| Mistral-7B | HaluEval | 250 | 0.991 | 0.995 | −0.004 [−0.008, −0.000] | 0.930 / 0.957 | **0.962** |

G − R: CI above 0 in 3 of 12 cells (Qwen2 TruthfulQA, Llama-2 TriviaQA, Llama-2 HaluEval), below 0 in 2 (Qwen2 TriviaQA, Mistral
HaluEval), overlapping 0 in 7. Mean difference over the 9 non-HaluEval cells: +0.007. HaluEval is length-dominated (length-only AUROC
0.96) and is not evidence for either graph. Original TrackLGD paper (Mistral, its own setup and labels): TriviaQA 0.931, SciQ 0.909,
TruthfulQA 0.911, HaluEval 0.945 — R does not reproduce these, so no claim against the original paper is controlled.

**LA2 entropy (all 120 runs, history.csv):** median H(ω) after epoch 0 / 1 / 2 — TriviaQA & SciQ: G 2.7–3.8 → 0.005–0.11 → ≤ 0.07; R
4.5–5.1 → 0.001–0.18 → ≤ 0.015. HaluEval / TruthfulQA collapse one epoch later (≤ 0.21 by epoch 2), G and R alike. Best epoch (val AUROC):
G 2.4–4.6 on TriviaQA/SciQ (0–11 elsewhere), R 4.4–8.6. **So ω is near one-hot after 1–2 epochs in BOTH variants** — this is verified,
but whether it HURTS AUROC is not: that needs the λ sweep. No earlier λ experiment exists in the docs.

## D. Proposed plan for approval (nothing launched)

1. **CPU, no model run (≈ 1 day):** full graph-size and edge statistics on every cached answer (memory-mapped reads: ~4 s / 480
   files); answer-length strata (terciles of n_answer) for G and R from the SAVED sealed and validation predictions (descriptive, like
   §29); AUPRC and F1 at the validation threshold from the saved per-seed files; entropy / val-AUROC learning-curve plots from
   history.csv; per-layer β from the saved layer_scores.csv.
2. **GPU, validation only (the λ sweep):** λ ∈ {0, 0.001, 0.01, 0.1} (λ = 1 exists), for BOTH G and R, one factor changed
   (`train.entropy_lambda` only), same caches / splits / labels / seeds 0–4, new run names under a separate output root
   (`paths.output_dir=outputs_audit_20261211`), peak GPU memory recorded by a new wrapper (no change to src/train.py). Estimated from
   the logged times: TriviaQA + SciQ × 3 LLMs ≈ 12 GPU-h (G ≈ 2.7 h, R ≈ 9 h); TruthfulQA (5 folds) ≈ 6.4 GPU-h per LLM. Proposed order:
   TriviaQA + SciQ (all LLMs) first, then TruthfulQA for as many LLMs as fit by 15 Dec. ω concentration across layers and answer
   tokens from inference of the saved checkpoints on VALIDATION features.
3. **Sealed tests:** not used for any choice. The λ = 1 G and R sealed results already exist and were seen; scoring a val-selected λ
   on the same sealed tests would be a NEW configuration, labelled post-hoc, and only if you pre-register it before any sweep result.
4. **GPU:** the standing rule is the one fixed MIG slice (pbs_gpu_policy.sh), one job at a time. You mention an H100: I will keep the
   fixed slice unless you tell me otherwise.
