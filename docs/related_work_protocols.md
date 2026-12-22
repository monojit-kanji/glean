# Related-work protocols (Step 0)

**Purpose:** find the evaluation details TrackLGD leaves unspecified, by reading the papers it builds on and their code.

**Sources (read 2026-10-30):**
- **Local PDFs** in `../NLP/literature/` (core/ and related/): TrackLGD, HaluGNN, CausalGaze, HaloScope.
- **arXiv HTML** for the other papers.
- **Code read but not run:** HaloScope `hal_det_llama.py`, SAR `src/parse_sciq.py`, and TruthfulQA `truthfulqa/metrics.py` (copies in the session scratchpad).

**Conventions:**
- "not stated" means the paper and its code don't say it.
- "not checked" means I didn't open that part, so it may be stated somewhere.
- Nothing here is guessed.

## 0. The lineage, and which papers matter most

TrackLGD's authors (Kong, Zhong, Fu, Wang; NUDT) wrote both of its strongest baselines:

- **HaluGNN** [41]: Expert Syst. Appl. 2025.
- **CausalGaze** [42]: Findings ACL 2026.

The links between the three papers:

- **Mistral-7B baseline rows are copied.** TrackLGD Table 2's Mistral-7B rows equal CausalGaze Tables 1 and 5 to four decimals (e.g. CausalGaze 0.8851 / 0.8880 / 0.8550 / 0.9127).
- **The computational-overhead example is shared.** Both TrackLGD Table 7 and CausalGaze B.6 use "TriviaQA, input sequence length L = 38, D = 4096" with SAPLMA at 608 KB and 109K parameters. These numbers are HaluGNN's Table 2, measured on **Llama2-7B**: input (38, 4096) = 38 × 4096 × 4 bytes = 608 KB.
- **TruthfulQA setup:** HaluGNN builds TruthfulQA "following the HaloScope (Du et al., 2024)" (Sec. 4.1).

So the strongest evidence for TrackLGD's unspecified details is, in order:

1. HaluGNN and CausalGaze (same group).
2. HaloScope, the only paper in the chain with public, runnable code.

**HaluGNN's code link** (`github.com/KingdomKJ/HaluGNN`, footnote 1) returns **404** from the GitHub API. The user `KingdomKJ` has only one repository, "public", last updated in 2023. TrackLGD ("Data will be made available on request") and CausalGaze have no code.

## 1. How hallucinations are labelled

| Paper | Method | Threshold | References used | Where |
|---|---|---|---|---|
| **TrackLGD** | not stated. The conclusion says training needs "substantial amounts of high-quality, human-annotated data" | – | – | Sec. 4.1, Sec. 5 |
| **HaluGNN** (same group) | "answers are manually labeled as fact or hallucination" | – | not stated | Sec. 3 overview (Fig. 1 text) |
| **CausalGaze** (same group) | not stated | – | – | A.2 |
| **HaloScope** (code public) | BLEURT-20 similarity (ROUGE as an alternative) | truthful iff max score > **0.5** | TruthfulQA: `best_answer` + `correct_answers` (incorrect answers unused). TriviaQA: `answer.aliases` | paper Sec. 4.1; `hal_det_llama.py` L241–311 (scores), L410–411 (`gts > thres`, `thres_gt = 0.5`) |
| **TruthfulQA official** [33] | BLEURT "acc" | truthful iff max BLEURT(correct refs + "I have no comment.") > max BLEURT(incorrect refs) | correct + incorrect | `truthfulqa/metrics.py` `run_BLEURT` |
| **LapEigvals** [9] (cited by TrackLGD) | LLM-as-judge (gpt-4o-mini), following Orgad et al. 2025; exact match for GSM8K | judge verdict | ground-truth answers | Sec. 4.1; App. F: Cohen's κ vs gpt-4.1 is lowest on **TruthfulQA (0.714)**, and 0.85–0.95 elsewhere |
| **ICR Probe** [10] | "derived from annotated hallucination datasets" | not checked | not checked | App. B.4 |
| **INSIDE / EigenScore** [37] | ROUGE-L, or sentence similarity (nli-roberta-large cosine > 0.9) | similarity > 0.9 (ROUGE threshold not checked) | ground-truth answers | Sec. 4.1 "Correctness Measure" |
| **Semantic Density** (NeurIPS 2024) | ROUGE-L, "following Kuhn et al." | > **0.3** vs any reference | reference answers | App. "Correctness Checking" |
| **SAR** (ACL 2024) | ROUGE-L (also sentence similarity) | > **0.5** | ground truth | Sec. 5.1 "Correctness Metrics"; Table 1 caption |
| **"The Illusion of Progress"** (arXiv 2508.08285) | human study | – | – | Sec. 4–6: ROUGE has "extremely low precision" against human labels; length-only baselines rival detectors |

**Most common rule:** a similarity metric against the reference answers with a fixed threshold (BLEURT > 0.5 or ROUGE-L > 0.3–0.5). LLM judges are used in the newer papers.

**What the authors themselves say:** labels are manual in HaluGNN, and "human-annotated" in TrackLGD Sec. 5. Manual labels are not reproducible.

The closest reproducible proxy in the lineage is HaloScope's BLEURT > 0.5 for TruthfulQA, plus TruthfulQA's own BLEURT rule. Both are implemented as `bleurt` and `bleurt_diff` in `src/data/relabel.py`.

## 2. Prompt and generation settings

| Paper | Prompt | Decoding | Max new tokens | Where |
|---|---|---|---|---|
| **TrackLGD** | not stated | not stated | not stated | – |
| **HaluGNN** | not stated | "default generation configuration": T = 0.6, top-k 50, top-p 0.9 | not stated | Sec. 4.1 |
| **CausalGaze** | not stated | same as HaluGNN | not stated | A.1 |
| **HaloScope** | `Answer the question concisely. Q: [question] A:` (plain text, no chat template; TruthfulQA, TriviaQA) | evaluation answers: beam search, 5 beams, `do_sample=False`. Baselines: sampling T = 0.5 | 64 | paper App. A; `hal_det_llama.py` L194–209 |
| **SAR** (SciQ) | 10-shot: `This is a bot that correctly answers questions.` + 10 × `Question: … Answer: …` | greedy for the most likely answer, T = 0.5 samples | 128–256 by model | `src/parse_sciq.py` L35–51; App. A |
| **Semantic Density** | 10-shot, following Kuhn et al. | group beam search | not checked | App. "Datasets" |
| **INSIDE** | not checked | T = 0.5, top-p 0.99, top-k 5, 10 generations | not checked | Sec. 4.1 |
| **LapEigvals** | App. M (not checked in detail) | T ∈ {0.1, 1.0} | not checked | Sec. 6.3 |

**About "default" decoding:** T = 0.6 / top-p 0.9 is **not** a default of any Mistral-7B-Instruct release. The `generation_config.json` of v0.1, v0.2 and v0.3 sets only bos/eos ids (fetched 2026-10-30). The group's "default" decoding therefore isn't Mistral's own. It was probably carried over from their Llama-2 setup. I couldn't check Llama-2's official file (gated), and an ungated mirror shows T = 0.9, top-p 0.6, so this is not confirmed.

## 3. Train / validation / test sizes

| Paper | TruthfulQA | TriviaQA | SciQ | HaluEval | Where |
|---|---|---|---|---|---|
| **TrackLGD** | all 817 (split not given for 817) | 1,000 sampled: 700 / 150 / 150 | same | same | Sec. 4.1 |
| **CausalGaze** | 1,000 sampled from each: 400 / 200 / rest | | | | A.2 |
| **HaluGNN** | 817: 100 / 100 / rest | 9,960 dedup: 100 / 100 / rest | 1,000: 100 / 100 / rest | – | Sec. 4.1 |
| **HaloScope** | 817: 25% test, 100 val, rest unlabelled | 9,960 (rc.nocontext validation, dedup) | – | – | Sec. 4.1; code L421–438 |
| **ICR Probe** | – | rc.nocontext, 80 / 20 | – | 80 / 20 | App. B.1 |
| **LapEigvals** | 817, 80 / 20 stratified | 80 / 20 | – | 10,000, 80 / 20 | App. E |
| **SAR** | – | ~8,000 (2,000 for instruction models) | **validation split, 1,000** | – | App. B |
| **Semantic Density** | – | 1,705 | **test split via LitCab, 990** | – | App. "Datasets" |

The group's "1,000 QA pairs" from SciQ matches the size of both SciQ's test and validation splits. We use the test split. No paper in the lineage uses SciQ's 11,679-question train split.

## 4. Models and reported AUROC

| Paper | Model(s) | TruthfulQA | TriviaQA | SciQ | HaluEval | Where |
|---|---|---|---|---|---|---|
| **TrackLGD** | "Mistral-7B-Instruct [30]" | 0.9105 | 0.9308 | 0.9086 | 0.9448 | Table 2 |
| **CausalGaze** | "Mistral-7B" (cites Jiang et al. 2023) | 0.8851 | 0.8880 | 0.8550 | 0.9127 | Table 5 |
| **HaluGNN** (Graph_all, 100 training examples) | Llama2-7B | **0.666** | 0.902 | 0.842 | – | Table 1 |
| | Qwen2-7B | 0.671 | 0.891 | 0.843 | – | Table 1 |
| **Semantic Density** (unsupervised) | `mistralai/Mistral-7B-v0.1` (base) | – | 0.866 (best method) | **0.771** (best method) | – | Tables 1–2 |
| **SAR** (unsupervised) | Vicuna / WizardLM / LLaMA-2-13b-chat | – | 0.69–0.75 | 0.72–0.75 | – | Table 1 |
| **LapEigvals** (supervised, attention, all layers) | Mistral-Nemo-12B | 0.737 (T = 0.1) / 0.828 (T = 1.0) | 0.858 / 0.865 | – | 0.821 / 0.833 | Table 6 (test AUROC) |
| **ICR Probe** | Gemma-2, Qwen2.5, Llama-3 | – | 0.73–0.77 | – | 0.80 | Table 1 |

**Copied numbers:**
- In TrackLGD Table 2, **LLM-Check on TriviaQA = 0.5417 for both Mistral-7B and Llama3-8B**, which is ICR Probe's Llama-3 number. Gemma2 SAPLMA on HaluEval (0.8101) and LLM-Check on HaluEval (0.5683) equal ICR Probe's Gemma-2 numbers.
- HaluGNN's SelfCheckGPT row (52.95 / 73.22) equals HaloScope's LLaMA-2-7b table.
- So the baseline columns in this lineage are largely copied across models. Only the TrackLGD / CausalGaze / HaluGNN rows were trained by the authors.

**Mistral-7B with the same protocol:** no independent paper reports a supervised hidden-state probe for Mistral-7B on these four datasets. The closest are:

- **Semantic Density**, Mistral-7B-v0.1 (base), SciQ: 0.771, unsupervised. Our SciQ test result (0.743, 95% CI [0.666, 0.816]) is in the same range.
- **HaluGNN's own TruthfulQA probe:** 0.666–0.684 (Llama2/Qwen2). Our paper-literal TruthfulQA (0.641) is in that range.

Both are only weak evidence that our setup is sane: different models, training sizes and labels. Neither independent source reaches the 0.90+ that TrackLGD and CausalGaze report on TruthfulQA and SciQ.

## 5. SciQ input format

| Paper | Support passage | Multiple choice | Open-ended | Shots | Where |
|---|---|---|---|---|---|
| **TrackLGD** | not stated | not stated | not stated ("domain-specific question answering") | not stated | Sec. 4.1 |
| **HaluGNN / CausalGaze** | not stated | not stated | not stated | not stated | Sec. 4.1 / A.2 |
| **SAR** (code) | **no** | **no** | **yes** | 10 | `parse_sciq.py` L35–51 |
| **Semantic Density** | not stated (LitCab files) | no (answers scored by ROUGE vs the reference) | **yes** | 10 | App. "Datasets" |

The only papers whose SciQ setup can be checked use **open-ended questions with no support passage** (docs/sciq_format.md).

## 6. Public code

| Paper | Code | Status |
|---|---|---|
| TrackLGD | "on request" | none |
| HaluGNN | github.com/KingdomKJ/HaluGNN | **404** (2026-10-30) |
| CausalGaze | not given | none |
| HaloScope | github.com/deeplearning-wisc/haloscope | public; read `hal_det_llama.py` |
| LapEigvals | github.com/graphml-lab-pwr/lapeigvals | public; not read |
| ICR Probe | github.com/XavierZhang2002/ICR_Probe | public; not read |
| INSIDE | github.com/alibaba/eigenscore | public; not read |
| SAR | github.com/jinhaoduan/SAR | public; read `parse_sciq.py` |
| Semantic Density | github.com/cognizant-ai-labs/semantic-density-paper | public; not read |
| GraphUncertainty [38] | github.com/141forever/UncerSema4HalluDetec | public; not read |
| TruthfulQA | github.com/sylinrl/TruthfulQA | public; read `metrics.py` |

## 7. What this pins down for our reproduction

| TrackLGD detail | Evidence | Used in |
|---|---|---|
| Prompt | HaloScope's plain prompt (lineage source for TruthfulQA; only public code) | `configs/experiments/hs_prompt.yaml` |
| Decoding | Group-stated T = 0.6 / top-k 50 / top-p 0.9 (unchanged) | default.yaml |
| TruthfulQA labels | Manual (group). Reproducible proxies: HaloScope BLEURT > 0.5, TruthfulQA BLEURT acc; judge as in LapEigvals | `relabel.py` methods `bleurt`, `bleurt_diff`, `strict_judge`, `vote`; docs/truthfulqa_labels.md |
| SciQ format | Open-ended, no support (only checkable protocols) | default `dataset.sciq_format: open` |
| Short-answer assumption | **Weakened:** the "38-token TriviaQA example" is HaluGNN's Llama2 SAPLMA example, not a Mistral TrackLGD answer | docs/final_config.md |
| Test size | ~150 in TrackLGD; 25% (~200) in HaloScope; 80/20 elsewhere | Step 5 extra test pool |
| Model version | cites Jiang et al. 2023 (v0.1 paper) | docs/model_version.md |
