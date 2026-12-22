# GLEAN manuscript review for Neurocomputing — 2026-12-13

Manuscript reviewed: `GLEAN_NEUROCOMPUTING.pdf` (24 pp., line-numbered; uploaded by the user). Repository: `/Data4/da_25201811/M.Tech Project/TrackLGD`.
Supporting audits: `docs/glean_research_audit_2026-12-12.md`, `docs/glean_audit_2026-12-11.md`, `docs/method_equations_check.md`.
Read-only: nothing in the manuscript, code, configs, results or other documents was changed; no job was run. References to the
manuscript use page (p.) and line (L.) numbers of the PDF. "R" = our full-sequence reimplementation; "TrackLGD (paper)" = the published
method; "GLEAN" = the answer-only graph. AUROC is never called accuracy here.

Status labels: **VERIFIED** (matches code and/or a result file), **PARTIAL**, **UNSUPPORTED**, **CONTRADICTED** (by code or results),
**NOT VERIFIED** (no file or source found; not assumed false).

---

## 1. Executive verdict

The manuscript is unusually honest about its negative results (Tables 3, 4, 7; §5.1, §5.4; L.348–353) and almost every number in its
main tables reproduces exactly from the saved results. Its weaknesses are (i) the framing, which turns an engineering change (pruning
TrackLGD's node set to the answer tokens) and a data-scaling observation into the paper's headline; (ii) several claims that are stronger
than the evidence: "without loss of accuracy" / "costs nothing" (equivalence never tested; R is significantly better in 2 of 12 cells),
"six of seven" CWSE pairs (5 of 7 at the pre-registered configurations), "each opened once" for SciQ-A (opened in two sessions), "sealed
test sets of 500 to 1,000" (HaluEval 250, SVAMP 300, TruthfulQA CV folds of ~163), and "one forward pass that the LLM performs anyway"
(the implementation runs a second, eager-attention pass); (iii) implementation mismatches in the method (final prompt token in Eq. 3 /
Fig. 1; Table 2's TruthfulQA split; §3.7 memory complexity); (iv) the central comparison that would justify "scalable" — GLEAN vs R where
R is expensive — is absent; and (v) three key references (TrackLGD, HaluGNN, CWSE) could not be verified online.

**Recommendation: Major revision (borderline reject) as submitted.** After the Priority-1 corrections and one or two targeted measurements
(§15), the paper becomes a defensible empirical study ("when do graph detectors beat probes, and what does answer-only pruning save"), with
moderate novelty at best.

---

## 2. Section-by-section review

| Section (p., L.) | Correct | Unclear / incorrect / unsupported | Action | Severity |
|---|---|---|---|---|
| Highlights (p.1, L.5–9) | 5k > SAPLMA on 3 LLMs (VERIFIED, Table 5); sealed, pre-registered evaluation on 4 LLMs / 7 benchmarks (VERIFIED) | "beats a 2026 label-free detector on 6 of 7" — 5/7 at pre-registered configs; indicative, uncontrolled comparison; "Internal-state detectors catch hallucinations the model is confident about" — shared by SAPLMA/probes (the paper says so at L.459–461) | Rewrite highlight 3 as "is higher than reported CWSE values on 5 of 7 pre-registered Llama-2 pairs (indicative; different questions and labels)" | Major |
| Title (p.2, L.10–11) | "Answer-focused layer graphs" describes the node set | "Scalable": only storage and GNN training cost were reduced; LLM extraction cost is unchanged and no comparison with R exists at the scales where it matters; "answer-focused" omits that the final prompt token is NOT a node | e.g. "When Do Layer-Graph Detectors Beat Probes? Answer-Only Layer Graphs for Hallucination Detection at Scale" | Major |
| Abstract (L.14–28) | Negative 400/1,200 results stated (L.20–21); 5k / 40k numbers VERIFIED; confident-tercile ranges VERIFIED | (a) "cuts the stored features to a quarter **without loss of accuracy**" (L.18): equivalence not tested, R significantly better in 2/12 cells (Table 4); (b) CWSE "higher on six of seven … lower only on SVAMP with 7B" (L.25–26): 7B NQ-Open 0.720 < 0.722 at 1.2k; (c) "improves accuracy up to 12 percentage points" (L.27–28): the gain is from abstention per se; SAPLMA gives the same within 1.5 points (Table 10); (d) does not separate GNN savings from LLM extraction cost | Rewrite (a)–(d); see §4 | Critical (a,b), Major (c,d) |
| Keywords (L.29–30) | fine | "label noise" is an analysis, not a contribution; consider "probing", "selective prediction" | Optional | Minor |
| 1 Introduction (L.31–94) | Motivation (small eval sets, label uncertainty, unclear signal source) is sound and cited | L.44–45 HaluGNN "100 training + 100 validation" NOT VERIFIED; L.58–60 "only the relevant signal is considered" is an assertion (no ablation shows prompt tokens are irrelevant; R is better in 2 cells); L.59–60 "about one-fourth (3.95 vs 15.5 GiB)" measured on Mistral TriviaQA-short only (other caches: 8–31% of tokens; 29.1% on identical SciQ answers); L.65–67 "beats a strong probe on every LLM tested" true only at 5k TriviaQA; L.89–90 "all 42 pre-declared claims … 23 that failed": correct only for §21 (36) + §22 (6); the CWSE (§25–§28) and A16–A20 claims are not counted | Qualify; state the scope of the 42 claims | Major |
| 2 Related work (L.95–150) | Good coverage of probes, SE, graph detectors, evaluation reliability | L.126–127 "All the aforementioned models … trained on a couple of hundred pairs" — NOT VERIFIED for CHARM/CHORD/LapEigvals and likely too strong; L.123 "This is the initial design idea of GLEAN" — fine but then GLEAN must be positioned as a variant of TrackLGD; missing: selective prediction / AURC origin (Geifman & El-Yaniv 2017), GAT (Veličković et al. 2018), Kadavath et al. 2022 (P(IK)), attention-based detectors (e.g. Lookback Lens, Chuang et al. 2024) | Add citations; soften L.126–127 | Major |
| 3 / Fig. 1 (p.4) | Pipeline stages match the code | Fig. 1(a,b) draws the last prompt token (t = P) as a kept node (CONTRADICTED, graph_dataset.py:64–70); "n·L nodes instead of T·L" correct with n = n_a | Redraw without the t = P node (or as "kept only for an empty answer") | Critical |
| 3.1 Notation (L.159–169, Table 1) | Consistent | "P tokens" includes system/chat template; Table 1 "k: intra-layer edges per token before restriction" fine; λ = 1 stated | — | Minor |
| 3.2 Extraction (L.170–175, Eq. 2) | VERIFIED (extract.py:98–102): block outputs, head mean in fp32, bf16 storage, eager attention | "Sequences longer than 512 tokens use only the last 512" — the CWSE runs (SQuAD) used max_seq_len 1,024 (configs/experiments/cwse7r.yaml, cwse13b.yaml); in practice extraction is a SECOND teacher-forced pass, not the generation pass | State 512 (§20) / 1,024 (CWSE); state it is a separate pass | Major |
| 3.3 Graph (L.176–202, Eqs. 3–7) | Eqs. 4–7 VERIFIED; L.193–195 correctly states top-k before restriction | Eq. 3 / L.179–181 CONTRADICTED: V = answer tokens only; L.185 "If the post-processed answer is empty, the graph retains only one node t = P" is the ONLY case where t = P is used; retained edge weights not renormalised (unstated); L.184–185 "reduces both the computational costs and the memory footprint" — true for the GNN, not for extraction | Fix Eq. 3; add "edge weights are kept as extracted (not renormalised); on average G keeps 2–16% of R's intra-layer edges" | Critical |
| 3.4 GATv2 (L.203–216, Eqs. 8–10) | VERIFIED (tracklgd.py:51–106) | W_dst has a bias, W_src none; log γ is weight-decayed (train.py param groups); dropout on α only | Add the three details | Minor |
| 3.5 LA2 / readout / classifier (L.217–225, Eqs. 11–13) | VERIFIED (tracklgd.py:115–124, 225–231, 166–167) | L.220–221 "show which layers the detector relies on" — at λ = 1 ω is one-hot at the best checkpoint and the selected layer differs by seed (e.g. layer 3 vs 30; docs/la2_sweep.md), so β does not identify reliable layers | Rewrite the interpretation; report the collapse | Major |
| 3.6 Objective (L.226–233, Eqs. 14–15) | VERIFIED (tracklgd.py:268–285): unnormalised, λ = 1, ε = 1e-9 | L.230–232 "pushes the detector to commit to the nodes that carry the signal" — unsupported: the λ sweep (λ ∈ {0, 0.001, 0.01, 0.1}, log-normalised λ = 1) changed no G cell on validation (better 0/6, worse 0/6), and at λ = 0 ω stays diffuse (H_norm 0.90–0.99) with no AUROC change | Replace with the measured behaviour | Major |
| Algorithm 1 (p.8) | Steps match | Step 2 "store h and Ā for t ∈ V_i": the main §21 runs stored FULL records (store_scope all) — both G and R read them; compact storage was used for A16–A20, the 5k arm and the CWSE arm | State which experiments used compact storage | Minor |
| 3.7 Complexity (L.234–239) | Node/edge counts correct | "O(L·\|V\|²) for the attention" is incorrect for what is stored (top-k: O(L·\|V\|·k)); the extraction itself needs O(L·T²) attention for BOTH G and R; "25.5% of R" is one dataset (Mistral TriviaQA-short) | Correct the complexity; report the measured range | Major |
| 3.8 Transfer (L.240–243) | fine | — | — | — |
| 3.9 Training (L.244–248) | VERIFIED: AdamW 1e-4, effective batch 16 (8×2 TriviaQA; 4×4 SciQ/HaluEval/TruthfulQA), bf16, patience 10, seeds 0–4; 1,423.4K params for d = 4096 | Qwen2 (d = 3,584) has 1,291.3K; early stopping AND reported validation numbers use the same validation set | Add both | Minor |
| 4.1 LLMs (L.249–261) | VERIFIED: prompt, T 0.6, top-k 50, top-p 0.9, 32 tokens, first line + first sentence, repetition_penalty 1.0 (src/features/generate.py:85), bf16, eager | "same model families as HaluGNN" NOT VERIFIED | — | Minor |
| 4.2 Datasets / Table 2 (L.262–286) | TriviaQA/SciQ 1,200/300/500 and HaluEval 600/150/250 VERIFIED; large-scale and CWSE sizes VERIFIED | **TruthfulQA row "500 / 150 / 167" is wrong**: the 5 CV folds hold train 554–556, val 98, test 163–165 (docs/fresh_test_ids/truthfulqa_cv_folds.json; train.log "train 554 val 98"); TriviaQA rc ≡ HF rc.nocontext NOT VERIFIED here | Correct Table 2 | Major |
| 4.3 Labels (L.287–295) | fuzzy match + ROUGE-L ≥ 0.5 VERIFIED (src/data/labeling.py, default.yaml:152–153); BLEURT-20 difference VERIFIED; 1/50, 3/50, 9/50 and κ = 0.39 VERIFIED (run_log.md:404–422) | The 50-answer blind checks were done on **Mistral-7B answers of an earlier stage**, not on the Qwen2/Llama-2/Mistral §20 answers; SciQ κ = 0.57 omitted; the second annotator marked far fewer hallucinations (docs/label_scoring.md:15); no test-set labels are human-validated | Disclose all four | Major |
| 4.4 Baselines (L.296–306) | SAPLMA (5 depths; src/plus/probes.py:58–63), linear probes, R VERIFIED | L.304–305 HaloScope, SEP, signals-LR "on Mistral-7B" are not shown in any table of the PDF (they exist in A18/A19 files); linear probes choose layer and C on the same validation set (optimistic; run_log.md:123) | Show or drop; disclose | Minor |
| 4.5 Protocol (L.307–317) | §20/§21 were pre-registered and each configuration scored once (access log: 60 openings on 23 Nov) | L.308 "established **prior to any observation**" is false for the project: GLEAN's answer-only design came from earlier validation work and the same design was scored on earlier sealed sets (13 Nov); the efficiency framing was adopted after the results | Reword: "fixed before the corresponding sealed results"; disclose the design history | Critical |
| 4.6 Metrics (L.318–340, Eqs. 16–21) | VERIFIED (final_tables_mllm.py; selective_answering.py) | F1 is defined (Eq. 20) but never reported in the main tables; ECE/Brier exist but are not reported | Report or remove | Minor |
| 4.7 Compute (L.341–345) | 40 GB slice of H100 VERIFIED (resources: "NVIDIA H100 PCIe MIG 3g.40gb"); offload bit-identity VERIFIED (run_log.md:887) | "one GPU-hour … six" NOT VERIFIED precisely; the slice was shared with other users (memory pressure, OOM retries) | Add "shared" | Minor |
| 5.1 / Tables 3–4 (L.346–356) | Every value VERIFIED against docs/final_results_mllm.json (rounding); "highest in 7/12", "above SAPLMA in 10/12", "+0.010", "3 of 12", R better in 2 cells VERIFIED | L.354–356 LC "within about 0.03" VERIFIED | Keep; it is the paper's strongest honest result | — |
| 5.2 / Table 5 / Fig. 2 (L.357–369) | VERIFIED (final_results_mllm5k.json, final_results_a16.json): 0.890/0.883/0.894; +0.019/+0.024/+0.020; +0.032/+0.041/+0.032; LC 0.882–0.887; 0.887 → 0.914; +0.027 vs SP40k; LC 0.905 | GLEAN gains more from data than SAPLMA, but R was never trained at 5k (its full-feature cache was not built), so "graph detectors beat probes with enough data" is shown for GLEAN only; the 5k training features were later deleted (3,800 dangling links per LLM) → not retrainable from cache | Say "GLEAN" not "graph detectors"; disclose | Major |
| 5.3 / Table 6 (L.370–380) | Values VERIFIED (final_results_a19/a17/a20.json) | (a) "three independent sealed sets … each opened once": SciQ-A was opened on 13 Nov AND 21 Nov (access log: 8 SciQ openings over two dates); SciQ-C was carved from former A17 training data (final_results_a20 "statement"); (b) SciQ-A compares GLEAN fine-tuned on 7.5k SciQ from a TriviaQA-40k model against R/SAPLMA on 700 questions — data size differs by >10×, uncontrolled; (c) SciQ-C "full-graph variant" was ALSO initialised from the answer-only TriviaQA G40k (beat_plan.md:1756, 1809) and was the configuration selected on validation (final = V1); (d) L.377–379 "**costs nothing in accuracy**" rests on −0.004 [−0.010, +0.004]: a CI containing 0 is not equivalence | Rewrite (a)–(d); report as "no detectable difference (CI −0.010 to +0.004)" | Critical |
| 5.4 / Table 7 (L.381–388) | All values VERIFIED | L.385–386 the capacity explanation is speculative | Mark as hypothesis | Minor |
| 5.5 / Table 8 (L.389–446) | Values VERIFIED (cwse7r/cwse13b/cwse13b_squad/nq26/svamp_posthoc); footnote on 13B SQuAD batch history VERIFIED (run_log.md:1334); SVAMP equation counts (151/74, 0.775 → 0.755, ≤ 0.009) VERIFIED (docs/filler_robustness.md); post-hoc relabelling disclosed | (a) L.390–391 "higher on six of the seven pre-registered pairs": 5/7 at 1.2k (7B NQ 0.720 vs 0.722); (b) L.421–422 "from 0.730 to 0.772 (+0.037 [+0.018, +0.057])" mixes CWSE-style point values (+0.042) with the full-test difference (+0.037); (c) Table 8 mixes full-test (TriviaQA 7B*) and 400-subset values in one column; (d) L.394–396 "about a tenth of CWSE's generation cost" NOT VERIFIED and ignores GLEAN's extra eager-attention pass | Fix (a)–(d) | Major |
| 6.1 / Table 9 (L.447–463) | VERIFIED (10 of 12; 22/167; every Table 9 value; 5k values) | L.454–455 "three HaluEval cells are trivial … response length" — correct; good | Keep | — |
| 6.2 Transfer (L.464–482) | VERIFIED (0.798 vs 0.798; +0.001 [−0.009, +0.012]; 0.415 [0.375, 0.453]; 0.685 vs 0.726; 0.460, 0.398, 0.404, 0.396 — docs/check_certainty.md, final_results_a18_truthfulqa.json) | "R trained from scratch (0.726)" — SAPLMA and linear probes are higher still (0.740) | Add | Minor |
| 6.3 Labels (L.483–494) | SciQ BLEURT 86% / length 0.946 VERIFIED (docs/label_sensitivity_sciq.md:17; A17 validation, Mistral) | TruthfulQA spread 0.669–0.777 NOT VERIFIED (no file found); ceilings 0.92 (0.79–0.97) / 0.84 (0.72–0.91) NOT VERIFIED (docs/ceiling_analysis.md gives older values 0.933 / 0.875); L.493–494 implying other papers' 0.88+ are "close to or above this bound" is speculative | Add the source or remove | Major |
| 6.4 Length (L.495–499) | VERIFIED | HaluEval: only 1.3–1.4% of (hallucinated, correct) pairs share a length; within them GLEAN is not consistently best (docs/glean_research_audit_2026-12-12.md) | Add the within-length numbers | Minor |
| 6.5 Efficiency (L.500–506) | 3.95 GiB / 1,000 (job 43776), 17,488 answers in 10,034 s, 12,000 files in 1,939 s, 2.9 h G10k VERIFIED (run_log.md:890–893) | "Scoring needs one forward pass that the LLM performs anyway" CONTRADICTED by the implementation (separate teacher-forced eager pass with all-layer attentions); no R costs given; measured G-vs-R costs exist and are omitted: nodes −72…−94%, intra edges −84…−98%, storage −70.9% (same answers), GNN training memory −73…−79%, GNN training time −60…−82%; extraction 0%; inference latency NOT measured | Replace with a G-vs-R cost table | Critical |
| 6.6 / Table 10 (L.507–525) | All values VERIFIED (docs/selective_answering.json); descriptive status disclosed | Abstract/contribution 3 attribute the abstention gain to GLEAN; it is ≈ equal for SAPLMA | Keep §6.6; fix the abstract | Major |
| 7.1 Discussion (L.527–548) | Graph-needs-data and dataset-specificity statements fair | L.536–538 "The answer tokens are enough … costs no accuracy" — see §5.3(d) | Rewrite | Major |
| 7.2 Limitations (L.549–575) | TrackLGD reimplementation limitation (86K vs 1.42M; paper_notes.md:145) disclosed; HaluEval disclosed | Missing: post-hoc efficiency framing; unchanged extraction cost; LA2 collapse; no inference-latency measurement; label audits from an earlier stage/LLM; SciQ-A opened twice; G-vs-R untested at scale | Add | Major |
| 8 Conclusion (L.576–597) | Mostly consistent with results | L.577–579 "keeps the signal of a full-sequence layer graph at a quarter of the storage, which makes training on thousands of answers practical" — overstated (see §12 proposal) | Rewrite | Major |
| Data availability (L.609–612) | — | "available on request" is weak for a reproducibility-focused paper; the 5k features are deleted | Commit to a public release of code, IDs, predictions | Minor |
| References (L.613–713) | see §10 | 3 key references NOT VERIFIED online; Kulkarni venue outdated | see §10 | Major |

---

## 3. Equation-by-equation audit

| Eq. | Meaning | Notation defined | Dimensions | Valid | Matches code (file:line) | Origin | Correction |
|---|---|---|---|---|---|---|---|
| 1 | ŷ = f_θ({h_t^(l)}, {Ā^(l)}), t ∈ V | yes (Table 1) | ok | yes | yes | standard | none |
| 2 | h^(l) = Block^(l)(h^(l−1)_{1:t}); Ā^(l) = (1/H) Σ_m A^(l,m) | yes | Ā ∈ R^{T×T} | yes | extract.py:98–102 (layer_output; .mean(1) over heads, fp32) | TrackLGD (paper) | add: eager attention, last 512 (1,024 for CWSE) tokens, separate teacher-forced pass |
| 3 | V = {P,…,T}, n = n_a + 1 | yes | — | yes | **CONTRADICTED**: graph_dataset.py:64–70 → V = {P+1,…,T}, n = n_a; V = {P} only if n_a = 0 | GLEAN | V = {P+1,…,T} (n = n_a); {P} if the cleaned answer is empty |
| 4 | x = W_p LN(h) + b_p, d′ = 256 | yes | W_p ∈ R^{256×d} | yes | tracklgd.py:157–158, 207 (shared LN + Linear) | TrackLGD (paper) | none |
| 5 | N^(l)(t) = TopK_{s≤t}(Ā_ts, k); N_intra = N ∩ V | yes | k = 10 | yes | extract.py:31–50; graph_dataset.py:71–80 | TrackLGD + GLEAN restriction | add: self-edge possible (s = t), weights not renormalised, G keeps 2–16% of R's intra edges |
| 6 | N_inter(t) = {(t, l−1)}, 2 ≤ l ≤ L | yes | — | yes | tracklgd.py:77, 92–93 (upward only; layer 1 none) | TrackLGD (paper) | none |
| 7 | e_intra = [Ā_ts, 1, 0]; e_inter = [c, 0, 1], c = 1 | yes | R³ | yes | tracklgd.py:82–83 | TrackLGD (paper) | none |
| 8 | s = a^T LeakyReLU_0.2(W_dst x_i + W_src x_j + W_e φ(e)) | yes | per head 64 | yes | tracklgd.py:51–56, 85–89 (φ = Linear(3→16), W_e = Linear(16→256, no bias)) | GATv2 (Brody et al.) + edge features | state biases: W_dst with, W_src without |
| 9 | partitioned softmax, inter edge × γ | yes | — | yes | tracklgd.py:57, 96–100 (log γ added to the inter score; one γ shared by heads) | TrackLGD (paper) | add: log γ is weight-decayed |
| 10 | z = GELU(‖_m Σ_j α W_src x_j + W_r x_i + b) | yes | 4×64 = 256 | yes | tracklgd.py:101–106 (dropout on α; padded nodes zeroed) | GATv2 + TrackLGD residual | none |
| 11 | ω = softmax over all (l, t) of w^T LeakyReLU(W_a z + b_a); β = Σ_t ω | yes | W_a ∈ R^{128×256} | yes | tracklgd.py:115–124 | TrackLGD (paper) LA2 | interpretation of β (L.220–221) unsupported: ω collapses |
| 12 | g = [Σ ω z ‖ max z] ∈ R^512 | yes | 512 | yes | tracklgd.py:225–231 (readout_scope all = every graph node) | TrackLGD (paper) | none |
| 13 | o = W_2 GELU(W_1 g + b_1) + b_2; ŷ = softmax(o)_1 | yes | W_1 ∈ R^{256×512} | yes | tracklgd.py:166–167; train.py:168 | standard | none |
| 14 | L = mean CE + λ·mean H(ω) | yes | — | yes | tracklgd.py:268–285; train.py:294–295 | TrackLGD (paper) | none |
| 15 | H = −Σ ω log(ω + ε), ε = 1e-9, unnormalised | yes | — | yes | tracklgd.py:277 | TrackLGD (paper) | add the measured collapse (val H_norm ≈ 0.000–0.008 at λ = 1) |
| 16 | Mann–Whitney AUROC | yes | — | yes | sklearn roc_auc_score (final_tables_mllm.py) | standard | none |
| 17 | seed-mean AUROC | yes | — | yes | final_tables_mllm.stat_auc | — | none |
| 18 | paired bootstrap Δ, CI quantiles | yes | — | yes | final_tables_mllm.draws/q (seed 0, 1,000) | standard | none |
| 19 | CWSE-style mean over 3×400 subsets | yes | — | yes | scripts/cwse_table.py subsets | CWSE protocol | none |
| 20 | F1 at validation max-F1 τ* | yes | — | yes | final_tables_mllm.stat_f1 | standard | F1 is never reported in the tables |
| 21 | risk(k), Acc(c) = 1 − risk(⌊cn + ½⌋), AURC | yes | — | yes | scripts/selective_answering.py | Geifman & El-Yaniv (uncited) | cite the AURC source |
| §3.7 (no number) | memory O(L·\|V\|·d) + O(L·\|V\|²) | — | — | **incorrect** for storage (top-k ⇒ O(L·\|V\|·k)); extraction needs O(L·T²) for both | — | — | correct the statement |

---

## 4. Contribution audit (L.79–94)

| # | Original claim | Evidence | Missing / contradictory | Verdict | Defensible replacement |
|---|---|---|---|---|---|
| 1 | Graph > probe depends on training size; none at 400/1,200; significant on all 3 LLMs at 5k TriviaQA and on 7B at 5k NQ-Open | Tables 3, 4, 5, 7; nq26 C2 +0.060 [+0.042, +0.080] | Shown for GLEAN only (R not trained at 5k); one dataset (TriviaQA) for 3 LLMs, one LLM for NQ-Open | PARTIAL | "GLEAN's advantage over SAPLMA grows with training data: not significant at 400–1,200 questions, significant at 5,000 TriviaQA questions on three LLMs and at 5,000 NQ-Open questions on Llama-2 7B." |
| 2 | Higher than CWSE on 6 of 7 Llama-2 pairs | Table 8 values VERIFIED | 5/7 at pre-registered configs; questions, labels and evaluation differ | CONTRADICTED (count) / indicative | "Against the values reported for CWSE (different questions and labels; indicative only), GLEAN is higher on 5 of 7 pre-registered Llama-2 pairs, equal within 0.002 on 7B NQ-Open, and lower on 7B SVAMP." |
| 3 | Abstaining on the least-trusted 20% raises accuracy up to 12 points; fewer errors than SAPLMA on SQuAD and SVAMP | Table 10 VERIFIED | The 12-point gain is shared by SAPLMA (±1.5 points); "fewer errors" significant only as AURC on 7B/13B SQuAD and 13B SVAMP† (post-hoc labels) | PARTIAL | "Both detectors support abstention (+5.7 to +12.4 points at 80% coverage); GLEAN's AURC is significantly lower than SAPLMA's on 3 of 18 sets and never significantly higher (descriptive, post hoc)." |
| 4 | Sealed, pre-registered comparison; all 42 claims reported, 23 failed | 42/23 reproduce for §21 + §22 | Other pre-declared claims (§25–§28, A16–A20) not in the count; protocol not "prior to any observation" | PARTIAL | "…with all 42 claims pre-declared for the three-LLM study reported (23 failed); claims of the follow-up arms are reported in their sections." |
| 5 | Answer-focused graph whose compact features make large-scale training practical, with no loss against the full-sequence graph | Storage −70.9% (same answers); GNN memory −73…−79%; Table 4 | "No loss": R significantly better in 2/12; equivalence untested; SciQ-C full-graph variant initialised from G | CONTRADICTED ("no loss") / PARTIAL | "Restricting the layer graph to the answer tokens cuts stored features by 69–92% and GNN training memory by 73–79%, with AUROC differences to the full-sequence graph between −0.017 and +0.033 (significant in 5 of 12 cells, 3 in favour of GLEAN). LLM extraction cost is unchanged." |
| 6 | Analyses of confident hallucinations, transfer, label noise, length, format | §6.1–6.4 VERIFIED except two NOT VERIFIED numbers (§6.3) | ceilings and TruthfulQA label spread unsourced | PARTIAL | keep, after sourcing or removing the two numbers |

---

## 5. Novelty

- Inherited from TrackLGD (paper): multiplex layer graph, head-averaged top-k attention edges, identity inter-layer edges, GATv2 with
  partitioned softmax and γ, LA2, CE + λH. GLEAN's only methodological change is the node set (answer tokens), i.e. a fixed, rule-based
  node pruning, plus compact caching. It introduces no new learning principle; LA2 collapses (one-hot ω) so it contributes little
  beyond max/weighted pooling of one node.
- Rating for Neurocomputing: **weak** as a method; **moderate** as an empirical study (data-scaling of graph vs probe detectors, sealed
  protocol, benchmark-artefact analyses). Reviewers will read GLEAN as incremental engineering unless the paper is framed as a study.
- The paper must not claim superiority over the published TrackLGD (it correctly avoids this at L.559–564).

## 6. Labels (Part 6)

- TriviaQA/SciQ: fuzzy_match (all content words of one alias, or ROUGE-L ≥ 0.5) — an operational proxy for correctness.
- TruthfulQA: BLEURT-20 difference (correct vs incorrect references) — 9/50 errors (18%) on an earlier Mistral sample; κ = 0.39.
- HaluEval: provided answers and labels (not model generations) — mainly a length artefact.
- SVAMP: first number (13B post-hoc number_eq, 48/50 blind agreement).
- The manuscript should call these "automatic labels", state that no test set has human labels, and that the 50-answer audits were done
  on an earlier Mistral-7B stage (not on the Qwen2/Llama-2 §20 answers). It never calls them human ground truth — good.

## 7. HaluEval (Part 7)

Length alone 0.958–0.964; hallucinated answers median 13–16 tokens vs 3–5; only 1.3–1.4% of (pos, neg) pairs share a length; within
those, GLEAN 0.86–0.95 and not consistently best (R 0.96 for Qwen2, SAPLMA 0.94 for Mistral). The manuscript discloses the length issue
(L.354, 498, 557) but still lists HaluEval in Tables 3–4 and the 42 claims. Recommended: keep HaluEval in a supplementary table with
length-only, length-controlled and within-length AUROC (with CIs), and exclude it from every claim and from the "7 benchmarks" count.

## 8. Statistics and reproducibility (Part 8)

- Sound: 5 seeds, paired question bootstrap (same draws per test set), pre-declared claims, length-only/LC AUROC, failures reported.
- Problems: CI-includes-zero read as "no loss" (L.18, 377–379, 536–537, 577–578); validation used for both early stopping and model
  choice (optimistic validation numbers, disclosed nowhere); the protocol statement (L.308) overstates; SciQ-A opened twice; test access
  for the earlier stages not disclosed; hardware is a shared MIG slice; code "on request"; 5k features deleted.
- Calibration (ECE/Brier) is computed but not reported — either report or drop from the metric list.

## 9. Claim–evidence matrix (numbers)

| Manuscript number (p./L./table) | Source | Status |
|---|---|---|
| Table 3 (all 60 values), Table 4 (24 differences + CIs) | docs/final_results_mllm.json | VERIFIED |
| 7/12 highest, 10/12 > SAPLMA, mean +0.010 (L.349–350) | same | VERIFIED (+0.0096) |
| Table 5 (all), +0.032–0.041 / +0.023–0.032 / −0.030…+0.015 / 0.036–0.047 / LC 0.882–0.887 (L.362–364) | docs/final_results_mllm5k.json | VERIFIED |
| 0.887 → 0.914 (+0.027 [+0.017, +0.039]); +0.027 [+0.016, +0.039] vs SAPLMA; LC 0.905 (L.367–369) | docs/final_results_a16.json | VERIFIED |
| Table 6 SciQ-A/B/C values; −0.004 [−0.010, +0.004]; −0.002 [−0.007, +0.004] | final_results_a19/a17/a20.json | VERIFIED (values); interpretation CONTRADICTED (see §2) |
| Table 7 (all) | final_results_mllm.json (400 arms) | VERIFIED |
| Table 8 (all values) | cwse7r, cwse13b, cwse13b_squad, nq26, svamp_posthoc .json | VERIFIED; "6 of 7" CONTRADICTED; "0.730 → 0.772 (+0.037)" inconsistent |
| SVAMP 151/74, 0.775 → 0.755, ≤ 0.009; 74 and 18 relabelled; 94% → 70%, 79% → 73%; 48/50 | filler_robustness.md, svamp_posthoc.json, svamp_blindcheck.json | VERIFIED |
| Table 9, 10/12, 22/167, 5k confident values | final_results_mllm.json, final_results_mllm5k.json | VERIFIED |
| §6.2 transfer numbers | check_certainty.md, final_results_a17.json, final_results_a18_truthfulqa.json | VERIFIED |
| §6.3 TruthfulQA 0.669–0.777 | — | NOT VERIFIED |
| §6.3 SciQ 86%, 0.946 | label_sensitivity_sciq.md | VERIFIED (validation, Mistral) |
| §6.3 ceilings 0.92 (0.79–0.97), 0.84 (0.72–0.91) | — | NOT VERIFIED |
| §6.5 3.95 GiB, 15.5 GiB, 17,488 / 10,034 s, 12,000 / 1,939 s, 2.9 h | run_log.md:887–893; beat_plan.md:968, 1197 | VERIFIED (one dataset/LLM) |
| Table 10 (all), 15/18, 12.4 / 5.7 / 7.2 points | selective_answering.json | VERIFIED |
| 1.42 M parameters | train.log 1,423.4K | VERIFIED for d = 4096 only |
| Table 2 TruthfulQA 500/150/167 | truthfulqa_cv_folds.json, train.log | CONTRADICTED (554–556/98/163–165) |
| 42 claims / 23 failed | reconstructed from §21 + §22 | VERIFIED for that scope only |

## 10. Citation audit

Checked by web search on 2026-12-13 where newer than the reviewer's knowledge; older ones checked against known bibliographic facts.

| Ref | Status | Note |
|---|---|---|
| [1] Alansari & Luqman, CSR 61, 100970 (2026) | VERIFIED ([KFUPM](https://pure.kfupm.edu.sa/en/publications/large-language-models-hallucination-a-comprehensive-survey/), arXiv:2510.06265) | taxonomy statement (L.96–99) matches the abstract |
| [2] Azaria & Mitchell, Findings EMNLP 2023 | VERIFIED (known) | — |
| [3] Orgad et al., ICLR 2025 | VERIFIED (known) | supports L.113–115 |
| [4] HaluGNN, ESWA 306, 130857 | **NOT VERIFIED** (no online record found) | check DOI/volume against the PDF; also the "100 + 100 questions" claim (L.44) |
| [5] CausalGaze, Findings ACL 2026, pp. 39015–39028 | VERIFIED ([ACL Anthology](https://aclanthology.org/2026.findings-acl.1943/)) | — |
| [6] TrackLGD, Information Sciences 758, 123976 (2027) | **NOT VERIFIED** (no online record found) | the base method: confirm year (2027 volume vs 2026 DOI), volume, article number |
| [7] Janiak et al., EMNLP 2025, pp. 34728–34745 | VERIFIED ([ACL Anthology](https://aclanthology.org/2025.emnlp-main.1761/)) | supports L.131–134 |
| [8] PARALLAX, arXiv:2605.17028 | VERIFIED ([arXiv](https://arxiv.org/pdf/2605.17028)) | title differs between versions; supports L.136–138 |
| [9] Simhi et al., Findings EMNLP 2025, pp. 14665–14688 | VERIFIED ([ACL Anthology](https://aclanthology.org/2025.findings-emnlp.792)) | — |
| [10]–[13], [15]–[17], [30]–[42] | VERIFIED (known bibliographic facts) | [28] pages NOT VERIFIED |
| [14] CWSE, Neurocomputing 704, 134859 (2026) | **NOT VERIFIED online**; the user read the PDF earlier (values 0.754 / 0.879 / 0.843 confirmed by the user) | check volume/article number |
| [18] Park et al., ICML 2025, PMLR 267: 47971–47990 | VERIFIED ([PMLR](https://proceedings.mlr.press/v267/park25a.html)) | — |
| [19] DRIFT, arXiv:2601.14210 | VERIFIED ([arXiv](https://arxiv.org/abs/2601.14210v2)) | — |
| [20] Binkowski et al., EMNLP 2025 | VERIFIED ([ACL Anthology](https://aclanthology.org/2025.emnlp-main.1239/)) | add pages 24354–24385 |
| [21] HalluZig, arXiv:2601.01552 | VERIFIED ([arXiv](https://arxiv.org/html/2601.01552v2)) | — |
| [22] CHARM, ICLR 2026 | VERIFIED ([ICLR](https://iclr.cc/virtual/2026/poster/10011517)) | L.124–125 description matches |
| [23] CHORD, NeurIPS 2026, arXiv:2610.38314 | VERIFIED ([NeurIPS](https://neurips.cc/virtual/2026/poster/153626)) | — |
| [24] Kulkarni et al. | VERIFIED, but **venue outdated**: accepted at EMNLP 2025 Findings ([arXiv](https://arxiv.org/abs/2504.18114)) | update |
| [25] Dubanowska et al., Findings EMNLP 2025, pp. 17563–17575 | VERIFIED ([ACL Anthology](https://preview.aclanthology.org/dashboard/2025.findings-emnlp.952)) | supports L.135–136 |
| [26] Chen et al., ACL 2026, pp. 14912–14931 | VERIFIED ([ACL Anthology](https://aclanthology.org/2026.acl-long.680/)) | — |
| [27] Agnes, NeurIPS 2026 | VERIFIED ([NeurIPS](https://neurips.cc/virtual/2026/157985)) | — |
| [29] Li et al. (SALA), KDD 2026 | VERIFIED ([UTS](https://opus.lib.uts.edu.au/handle/10453/197183)) | pages 2802–2813 NOT VERIFIED |
| Missing | — | Geifman & El-Yaniv (2017) for risk–coverage/AURC; Veličković et al. (2018) GAT; Kadavath et al. (2022); an attention-based detector such as Lookback Lens (Chuang et al., 2024) |

## 11. Figures and tables

| Item | Finding | Action |
|---|---|---|
| Fig. 1 | Draws t = P as a node (contradicts code); legend "kept only for t ∈ V = {P,…,T}"; otherwise accurate; dense — likely illegible at column width | Remove the t = P node; enlarge or move equations to text |
| Fig. 2 | Values match the stored results (docs/figures/fig2_training_size.json); two test sets kept separate and labelled — good | Keep; caption fine |
| Table 1 | fine | — |
| Table 2 | TruthfulQA row wrong | 554–556 / 98 / 163–165 per fold (817 out of fold) |
| Tables 3, 4, 7 | correct; Table 3 bolds the highest mean even when differences are not significant | add "bold = highest mean; differences mostly not significant" |
| Table 5 | correct | — |
| Table 6 | correct values; SciQ-A comparisons uncontrolled (data size); SciQ-C row reports the full-graph variant vs SAPLMA instead of GLEAN vs SAPLMA, and both variants share a G initialisation | add training sizes and initialisation to every row |
| Table 8 | correct values; mixed evaluation sizes in one column; "bold" implies wins in an uncontrolled comparison | separate the CWSE column visually; mark it "reported, not re-run" |
| Table 9 | correct | — |
| Table 10 | correct | — |

## 12. Discussion, limitations, conclusion

The discussion is honest about probes matching GLEAN at small sizes, about HaluEval and about label noise. Missing: post-hoc efficiency
framing, unchanged extraction cost, LA2 collapse, no inference-time measurement, the G-vs-R gap at scale, and the earlier-stage label
audits. **Proposed revision of the conclusion's first paragraph (a proposal, not a new result):**

> We asked when a graph-based hallucination detector beats a hidden-state probe. Restricting a TrackLGD-style layer graph to the answer
> tokens (GLEAN) reduces the stored features by 69–92% and the graph model's training memory by about three quarters, while the LLM
> forward pass needed to extract the features is unchanged. At 400–1,200 training questions neither GLEAN nor the full-sequence graph
> reliably beats SAPLMA or linear probes, and AUROC differences between the two graphs range from −0.017 to +0.033. With 5,000 TriviaQA
> questions, which the compact features make cheap to store, GLEAN beats SAPLMA on all three LLMs (+0.019 to +0.024 AUROC), and on
> Mistral-7B it keeps improving up to 40,000 questions. Whether the full-sequence graph would show the same gains at that scale was not
> tested.

## 13. Reviewer scorecard (1–10)

| Criterion | Score | Reason |
|---|---|---|
| Novelty | 3 | node-set pruning of TrackLGD; no new learning principle |
| Technical soundness | 6 | sound pipeline and protocol; several claims stronger than the evidence |
| Mathematical correctness | 6 | Eqs. 1–21 correct except Eq. 3 (mismatch) and the §3.7 memory statement |
| Experimental completeness | 6 | broad (4 LLMs, 7 benchmarks, 3 sizes) but no G-vs-R at scale, no inference cost |
| Baseline fairness | 6 | G vs R/probes controlled; SciQ-A and CWSE comparisons uncontrolled |
| Statistical reliability | 7 | paired bootstrap, 5 seeds, pre-declared claims; CI-as-equivalence errors |
| Reproducibility | 5 | detailed protocol; code on request; 5k features deleted; 3 references unverified |
| Writing quality | 6 | clear in most places; some grammatical slips (e.g. L.43–55, L.405–410); dense Fig. 1 |
| Relevance to Neurocomputing | 7 | GNN + LLM reliability fits the scope |
| Overall contribution | 4 | honest empirical study; method contribution small |

**Three strongest aspects:** (1) sealed, pre-registered protocol with every failed claim reported; (2) the training-size finding (no
graph advantage at 400–1,200; consistent GLEAN advantage at 5k–40k) with exact, reproducible numbers; (3) benchmark-artefact analyses
(HaluEval length, label sensitivity, TruthfulQA transfer inversion).

**Ten most serious reviewer objections:**
1. Novelty: GLEAN is TrackLGD with fewer nodes (§3.3, L.177–178).
2. "Without loss of accuracy" / "costs nothing" claimed from CIs including zero; R significantly better in 2/12 cells (L.18, 377–379, 536).
3. "Scalable" not shown: extraction cost unchanged; no G-vs-R at 5k/40k; no inference latency (title, L.500–506).
4. Eq. 3 and Fig. 1 describe a node the implementation does not use (graph_dataset.py:64–70).
5. CWSE comparison: uncontrolled, and "6 of 7" is 5 of 7 at the pre-registered configurations (L.25, 390).
6. SciQ-A/SciQ-C comparisons confounded by training size and shared initialisation; SciQ-A opened twice (L.371–379).
7. LA2 collapses to one node; the entropy term and β interpretation are unsupported (L.220–221, 230–232).
8. Label quality: audits on an earlier Mistral stage; TruthfulQA labels contested (κ 0.39); no human test labels (L.292–295).
9. Protocol "prior to any observation" overstated; efficiency framing post hoc (L.308).
10. Unverifiable references for the base method and main comparators ([4], [6], [14]); code only on request.

**Currently publishable?** No, not as submitted.

## 14. Critical rejection risks

Weak novelty combined with no accuracy gain at the common data sizes; overclaimed equivalence and scalability; method description not
matching the code; uncontrolled headline comparison (CWSE); unverifiable key references.

## 15. Prioritised revision plan

**Priority 1 — fix without new experiments**
1. Eq. 3, L.179–186, Fig. 1, Algorithm 1: answer tokens only (t = P only for empty answers); state that edge weights are not renormalised.
2. Remove "without loss of accuracy" / "costs nothing" / "no loss"; report the AUROC differences and their CIs.
3. CWSE: "5 of 7 pre-registered pairs (indicative)"; fix the 0.730/0.772/+0.037 sentence; separate CWSE-style and full-test values.
4. Table 2 TruthfulQA sizes; "sealed tests of 500–1,000" → list the actual sizes (250, 300, CV folds).
5. §3.2/§6.5: extraction is a separate teacher-forced eager pass; §3.7 memory complexity; replace §6.5 with a G-vs-R cost table using
   the measured values (nodes, edges, storage, GNN training memory/time; extraction 0%; inference latency not measured).
6. LA2: report the collapse and the λ-sweep result; remove the β interpretation and the "commit to the nodes" rationale.
7. Protocol and disclosure: "fixed before the corresponding sealed results"; disclose the design history, the post-hoc efficiency framing,
   SciQ-A's two openings, SciQ-C's origin, label audits from an earlier Mistral stage, shared MIG slice, deleted 5k features.
8. Scope of "42 claims"; abstention gain attributed to detectors in general; "graph detectors" → "GLEAN" where R was not run.
9. Source or remove §6.3's TruthfulQA spread and the label-noise ceilings.
10. References: verify [4], [6], [14] against the PDFs; update [24]; add Geifman & El-Yaniv, Veličković et al., Kadavath et al.
11. HaluEval: move to a supplementary table with within-length AUROC; exclude from claims.
12. Parameter counts per backbone (1.423 M / 1.291 M); report F1/ECE/Brier or drop them from §4.6.

**Priority 2 — essential experiments (only these address objections that existing evidence cannot)**

| Experiment | Question / hypothesis | Data | Variables / controls | Metrics | Cost | GPU/CPU | Val/test | Value |
|---|---|---|---|---|---|---|---|---|
| E1 GNN cost scaling | Does R's GNN cost become prohibitive at long-context graph sizes while G's stays small? | synthetic tensors with real dimensions (L = 32, d = 4,096) or existing caches | node count N ∈ {16, 64, 128, 256, 512}; same model code, batch, precision | peak memory, forward/backward time, inference latency (3 repeats) | ≈ 1 GPU-h | GPU | neither | justifies or refutes "scalable" |
| E2 Inference latency | Per-answer GNN inference time and memory, G vs R | existing §20 validation graphs + saved checkpoints (6 TriviaQA/SciQ cells) | graph scope only | ms/answer, peak memory, mean ± SD over 5 seeds | ≈ 0.5 GPU-h | GPU | validation | completes the efficiency table |

Not essential: R at 5k (storage ≈ 15.5 GiB per 1,000 answers, ~80 GB per LLM; would need re-extraction) — report as a limitation.

**Priority 3 — optional**
Length-matched HaluEval with bootstrap CIs (CPU); calibration table (ECE/Brier exist); per-backbone graph-size statistics; public code and
predictions release; supplementary table for HaloScope/SEP/signals-LR.

## 16. Direct answers

1. **Scientifically defensible?** The experiments are; the current framing and several claims are not (see Priority 1).
2. **Novelty sufficient for Neurocomputing?** Not as a method paper; possibly as an empirical study.
3. **Efficiency contribution strong enough?** Not yet: storage and GNN training savings are real and measured, extraction cost is
   unchanged, inference is unmeasured, and the accuracy-at-scale comparison with R is missing.
4. **Claims to remove:** "without loss of accuracy"/"costs nothing"; "six of seven"; "each opened once" (SciQ-A); "prior to any
   observation"; "one forward pass that the LLM performs anyway"; the β/entropy rationale; "graph detectors" for results shown only for GLEAN.
5. **Essential experiments:** E1 and E2 (≈ 1.5 GPU-h).
6. **Retain the architecture?** Yes; describe it as implemented (including the LA2 collapse). A redesign now would be untested.
7. **Strongest honest contribution:** a sealed, pre-registered study showing that a layer-graph detector beats hidden-state probes only
   with enough training data, enabled by answer-only features that cut storage by 69–92%, plus evidence on benchmark artefacts.
8. **Submit after the revisions?** Yes, after Priority 1 and E1–E2, framed as an empirical study, expecting major revision; not as it stands.
