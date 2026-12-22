# Ceiling analysis: how much of the gap is the task setup? (Step 1, 2026-11-05, CPU only)

This uses only the manual label checks, answer lengths and the reproduction's earlier results. No new GPU work, and no fresh-test data. The ceilings are reproduced by `python scripts/label_ceiling.py`.

## 1. Label noise caps the score

Treat a blind manual check as the truth on its sample, and let

- a = P(truly hallucinated | labelled hallucinated)
- b = P(truly correct | labelled correct).

A detector that ranks every **real** hallucination above every real fact then scores, against the automatic labels:

- AUROC_max = ab + ½[a(1−b) + (1−a)b], which is 1 − e when a = b = 1 − e;
- F1_max = 2·TP / (n_predicted + n_labelled positive).

A probe can go above these only by learning the labeler's own systematic mistakes. That raises the score without catching more hallucinations.

| Dataset | Answers | Labels | Blind sample | Errors | a | b | AUROC ceiling (Wilson range) | F1 ceiling (range) |
|---|---|---|---|---|---|---|---|---|
| TriviaQA | hs | fuzzy (generate-time) | 30 (2026-11-01) | 2 (1 false alarm, 1 miss) | 0.933 | 0.933 | **0.933** (0.70–0.99) | 0.933 (0.70–0.99) |
| TruthfulQA | hs | strict_judge (primary) | 30 (gate, 2026-10-31) | 7 (all misses) | 1.000 | 0.750 | **0.875** (0.45–0.94) | **0.364** (0.09–0.53) |
| TruthfulQA | hs | vote (sensitivity) | the same 30 | 7 | 1.000 | 0.750 | 0.875 | 0.364 |
| TruthfulQA | short | strict_judge | 40 (2026-10-30) | 0 | 1.000 | 1.000 | 1.000 (0.73–1.00), but only 5 positives | 1.000 (0.50–1.00) |
| SciQ | long (baseline) | fuzzy | 29 (label_check_sciq.md) | 1 | – | – | ≈ 0.97 (rule of thumb) | – |
| SciQ | hs / short | fuzzy | **no blind check** | ? | | | unknown | unknown |
| TriviaQA | short | fuzzy | **no blind check** | ? | | | unknown | unknown |
| HaluEval | provided | provided | none (dataset labels) | assumed ≈ 0 | | | ≤ 1.0 | ≤ 1.0 |

**Error rate each AUROC target needs, even for a perfect detector:** TruthfulQA ≤ 4.4%, TriviaQA ≤ 2.3%, SciQ ≤ 4.6%, HaluEval ≤ 0.8%. Because "beaten" means the CI's lower end is above the target, the real requirement is tighter (roughly half these errors).

**Showing such a low error rate** needs bigger blind samples. With 0 errors in n answers, the Wilson upper bound is 2.5% at n = 150 and 1.9% at n = 200. Our current samples have 30–40 answers.

## 2. Answer length and setup

| Setup | Median words (TruthfulQA / TriviaQA / SciQ) | Paper evidence |
|---|---|---|
| long (chat, baseline) | 43 / 27 / 37 | – |
| hs (HaloScope prompt; current) | 37 / 23 / 32 | HaloScope / HaluGNN lineage (related_work_protocols.md §2) |
| **short** (chat, "a few words") | **13 / 9 / 10** | Table 7: a TriviaQA example has N = 38 tokens **in total** (template + question + answer), so the paper's answers are a few words (gap_audit.md) |

**Results of the same TrackLGD (A) on the same old test questions**, under different answers and labels. These are earlier results, used here only as evidence about the setup; no choice in this phase uses them.

| Dataset | short: val / test AUROC | hs: val / test AUROC | short F1 at val threshold (test) | hs F1 at val threshold (test) |
|---|---|---|---|---|
| TriviaQA | 0.777 / **0.904** | 0.747 / 0.845 | 0.712 | 0.647 |
| SciQ | 0.706 / 0.743 | 0.685 / – (A untested; G 0.723) | 0.638 | 0.550 (G) |
| TruthfulQA | 0.774 / 0.828 (judge labels) | 0.916 / 0.909 (strict_judge) | – | 0.466 |

**Reading the evidence:**
- **TriviaQA:** short answers explain about +0.06 of the −0.086 gap to the paper (0.904 vs 0.931). That leaves about 0.03, which is about what label noise allows (ceiling ≈ 0.93 at the hs error rate).
- **SciQ:** short answers explain only about +0.02 of a −0.17 gap. Something else in the paper's SciQ setup (format, labels or questions) is very different and can't be recovered from the text (sciq_format.md). The target 0.954 is 0.21 above our best SciQ test result.
- **TruthfulQA:** the 0.909 on hs answers is partly the probe learning strict_judge's misses (the ceiling for real hallucinations is 0.875). With short answers, strict_judge had 0 errors on 40, but those features were deleted (13 GB).
- **Validation is noisy:** on TriviaQA short, val 0.777 vs test 0.904 on 150 questions each. A 150-question validation set has a 95% CI of about ±0.05 to ±0.08, so validation choices between close options are mostly noise.

## 3. Levers ranked by expected gain and cost

| Rank | Lever | Expected gain (AUROC) | Why | GPU | Disk |
|---|---|---|---|---|---|
| 1 | **B + D: short answers, plus a verified label set** (TriviaQA, SciQ; TruthfulQA if re-extracted) | TriviaQA +0.05–0.06, SciQ +0.02, TruthfulQA unknown | the only lever with measured gains; moves answers to the paper's format | **TriviaQA/SciQ: 0** for features (short caches exist); ~0.5 h per candidate run | 0 (features exist); TruthfulQA short needs re-extraction (compact: ~0.4 GB pooled only) |
| 2 | **D: blind label checks** (≥ 100–150 per dataset) and, if needed, a better labeler under rule 3 | raises the ceiling; required for every AUROC target | targets need label error ≤ 2–4% | 0 (manual, CPU) | 0 |
| 3 | **C: sampling consistency** (K = 10 answers per question; agreement and semantic-entropy-style clustering) | +0.02–0.05 when combined (literature: semantic entropy ≈ 0.80–0.85 alone on TriviaQA-type QA, Farquhar et al. 2024) | an independent signal from the internal states | ~0.75 h per dataset (development) + ~0.75 h (fresh set, final) | text only, ~20 MB |
| 4 | **A: stacking / ensembles** of TrackLGD + linear_mean + SAPLMA + signals | +0.01–0.02 | the models make different errors (chain 1: linear_mean beats R on TriviaQA, R beats it on SciQ) | probes: minutes; TrackLGD out-of-fold: ~5 runs per dataset | ~0.1 GB |
| 5 | A: TrackLGD+ single options (chain 2) | ≤ +0.01 so far (side +0.005 tie, meanrep −0.016) | small changes to an already-fitted probe | 0.5 h per run | 30 MB per run |
| 6 | F: more training data (+1,000 questions) | +0.01–0.02 for probes | 700 → 1,700 training questions | ~0.3 h generation + extraction per dataset | full features 15–18 GB (impossible); pooled-only ~0.5 GB |
| 7 | E: another LLM (Llama3-8B) | unknown; the paper's Llama numbers are lower, so the targets are easier (TriviaQA 0.946) | model download 16 GB + every cache rebuilt | ~3 h per dataset | ≥ 16 GB + compact caches; impossible on today's disk |

## 4. Bottom line

- **TriviaQA, SciQ and TruthfulQA:** under the current labels, the AUROC and F1 targets lie **at or above what a perfect detector of real hallucinations can score**. Reaching them legitimately needs labels shown to be more accurate first (rule 3), and even then:
  - **TriviaQA** needs about 0.985 on 1,000 fresh questions;
  - **SciQ** needs +0.21 over our best;
  - **TruthfulQA's F1** of 0.879 at a hallucination rate of 7.5–12% would need near-perfect precision and recall.
- **HaluEval** is the only dataset where both targets look reachable: F1 is already met on the extra pool, and AUROC needs a lower CI end above 0.992.
- **Plan:** go after the levers in the order above and report the outcome dataset by dataset, whatever it is.
