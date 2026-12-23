# E3 graph-component ablations of GLEAN (validation set; exploratory)

docs/beat_plan.md §31, §31.1a. Mistral-7B-Instruct, TriviaQA, the 300 validation questions (also the early-stopping set, so every
AUROC is optimistic, equally for all variants). Δ = seed-mean val AUROC minus V1's; 95% two-level bootstrap interval, B = 10,000
(questions shared within an arm, seeds resampled independently per model; seed 0). "Detected" = the interval excludes 0;
an interval containing 0 means the component's contribution was NOT DETECTED (not that it is useless).

## Arm A (§31-A, 5,000 training questions)

V1 reproducibility vs mllm_g5k: mean diff +0.0000; per seed +0.0000, +0.0000, +0.0000, +0.0000, +0.0000; rule |mean diff| <= 0.003 and every |seed diff| <= 0.005: **PASS**

| Variant | Parameters | Val AUROC mean ± SD | Δ vs full GLEAN [95% two-level CI] | Median final H(ω) (nats) | Epochs to best, median (range) | Train wall time (5 seeds) |
|---|---|---|---|---|---|---|
| V1 Full GLEAN | 1,423,427 | 0.8536 ± 0.0031 | — | 0.016 | 3 (2–6) | 60.9 min |
| V2 No intra-layer edges | 1,423,427 | 0.8532 ± 0.0064 | -0.0004 [-0.0145, +0.0129] | 0.017 | 2 (2–9) | 30.5 min |
| V3 No inter-layer edges | 1,423,427 | 0.8534 ± 0.0036 | -0.0002 [-0.0163, +0.0152] | 0.024 | 2 (1–2) | 51.6 min |
| V4 No message passing (node-wise) | 1,287,682 | 0.8497 ± 0.0062 | -0.0039 [-0.0184, +0.0090] | 0.019 | 7 (2–12) | 27.6 min |
| V5 γ fixed at 1 | 1,423,426 | 0.8535 ± 0.0031 | -0.0002 [-0.0099, +0.0098] | 0.023 | 3 (2–5) | 59.8 min |
| V6 λ = 0 (no entropy term) | 1,423,427 | 0.8543 ± 0.0026 | +0.0006 [-0.0106, +0.0119] | 5.701 | 1 (1–10) | 57.8 min |
| V7 Uniform [mean ∥ max] read-out (no LA2) | 1,390,403 | 0.8545 ± 0.0052 | +0.0009 [-0.0108, +0.0130] | 5.992 | 3 (1–19) | 70.8 min |
| V8 Node set + last prompt token P | 1,423,427 | 0.8555 ± 0.0063 | +0.0019 [-0.0168, +0.0193] | 0.000 | 1 (1–2) | 51.8 min |

Retained intra-layer in-edges per node, V1 graphs (k = 10): train: mean 4.52 (layer 1 4.74, layers 2+ 4.51; per-layer 3.42–6.02); val: mean 4.64 (layer 1 4.79, layers 2+ 4.64; per-layer 3.52–6.14)

## Arm B (§31-B, 1,200 training questions)

V1 reproducibility vs mllm_g: mean diff +0.0000; per seed +0.0000, +0.0000, +0.0000, +0.0000, +0.0000; rule |mean diff| <= 0.003 and every |seed diff| <= 0.005: **PASS** (reported; the rule binds §31-A only)

| Variant | Parameters | Val AUROC mean ± SD | Δ vs full GLEAN [95% two-level CI] | Median final H(ω) (nats) | Epochs to best, median (range) | Train wall time (5 seeds) |
|---|---|---|---|---|---|---|
| V1 Full GLEAN | 1,423,427 | 0.8239 ± 0.0070 | — | 0.044 | 3 (2–3) | 15.0 min |
| V2 No intra-layer edges | 1,423,427 | 0.8211 ± 0.0081 | -0.0028 [-0.0178, +0.0111] | 0.057 | 3 (2–3) | 14.8 min |
| V3 No inter-layer edges | 1,423,427 | 0.8234 ± 0.0060 | -0.0005 [-0.0148, +0.0136] | 0.055 | 2 (2–4) | 15.0 min |
| V4 No message passing (node-wise) | 1,287,682 | 0.8176 ± 0.0060 | -0.0063 [-0.0209, +0.0083] | 0.054 | 3 (2–19) | 8.8 min |
| V5 γ fixed at 1 | 1,423,426 | 0.8246 ± 0.0067 | +0.0007 [-0.0113, +0.0125] | 0.043 | 3 (2–3) | 14.7 min |
| V6 λ = 0 (no entropy term) | 1,423,427 | 0.8297 ± 0.0042 | +0.0058 [-0.0090, +0.0207] | 5.962 | 1 (1–1) | 13.4 min |
| V7 Uniform [mean ∥ max] read-out (no LA2) | 1,390,403 | 0.8322 ± 0.0016 | +0.0083 [-0.0062, +0.0235] | 5.992 | 1 (1–2) | 13.2 min |
| V8 Node set + last prompt token P | 1,423,427 | 0.8277 ± 0.0038 | +0.0038 [-0.0159, +0.0232] | 0.000 | 3 (2–4) | 16.3 min |

Retained intra-layer in-edges per node, V1 graphs (k = 10): train: mean 4.52 (layer 1 4.74, layers 2+ 4.52; per-layer 3.42–6.02); val: mean 4.64 (layer 1 4.79, layers 2+ 4.64; per-layer 3.52–6.14)

## Size dependence (descriptive): Δ at 5k minus Δ at 1.2k, 95% two-level interval (independent bootstraps per arm)

| Variant | Δ_A − Δ_B [95% CI] |
|---|---|
| V2 | +0.0024 [-0.0171, +0.0221] |
| V3 | +0.0002 [-0.0213, +0.0209] |
| V4 | +0.0024 [-0.0176, +0.0218] |
| V5 | -0.0008 [-0.0158, +0.0145] |
| V6 | -0.0052 [-0.0237, +0.0137] |
| V7 | -0.0074 [-0.0265, +0.0113] |
| V8 | -0.0020 [-0.0285, +0.0245] |

The two arms share the same 300 validation questions; they are not independent evidence about the components.
