# Novelty check: noise- and shortcut-robust hallucination detection (2026-11-06)

Step 1 of amendment A10. Done with web search only; no code written and no experiment run. Searched 2026-11-06 (14 queries).
- **Read in full (abs + HTML):** papers marked **[read]**. The later sections of their HTML pages came from an automatic extract, flagged where it matters.
- **Search snippets only:** papers marked [snippet].
- **From prior knowledge, not re-checked today:** papers marked [known]. Check each link before citing.

A search cannot prove that something has not been done. Concurrent work is likely: the closest paper (2611.04697) appeared on 3 November 2026.

## Verdict in one table

| Idea | Status | Why |
|---|---|---|
| (a) Per-labeller confusion matrices + latent true label, learned **jointly** with a hallucination detector, anchored by human labels | **Technique already done; application to hallucination detection not found → partly new** | Dawid–Skene (1979), Raykar et al. (2010), crowd layer (2018) and Tanno et al. (2019) are exactly this model for generic classifiers. In hallucination detection, the closest work trains one probe per labeller (2611.04697), uses one judge label and leaves soft mixing to future work (2604.06277), or uses Dawid–Skene only to filter human annotators (2605.11330). None learns labeller noise jointly with the detector. |
| (b) Adversarial length head with gradient reversal, so the detector's representation cannot predict answer length | **Technique already done; application not found → partly new** | Gradient reversal (Ganin & Lempitsky 2015) and adversarial removal of a nuisance attribute (Elazar & Goldberg 2018) are standard. Length as a hallucination-detection confound is well documented (Janiak et al. 2025), but nobody removes it from a detector. The only gradient reversal in hallucination work (AOD, 2605.25377) removes the *label* from a residual, for mitigation in vision-language models. |
| (a) + (b) together, on a graph probe of internal states | **Not found** | No paper combines labeller-noise modelling with length removal in a hallucination detector. |

**Plain answer to "novel, not a combination of existing methods":** as specified, the method is a combination of two existing techniques (crowd-label learning and adversarial attribute removal) on an existing backbone (TrackLGD). Its novelty is in the problem and the application, not in the learning machinery. That can be enough for a Transactions/Q1 paper only if the paper also shows something specific to hallucination detection that the generic techniques do not give. A sharpening that would do this is proposed in the last section. It is my suggestion, not part of your specification.

## (a) Learning from multiple noisy labellers

### Generic method (already done)
- Dawid & Skene (1979), *Maximum likelihood estimation of observer error-rates using the EM algorithm*, JRSS-C 28(1). Per-annotator confusion matrices with a latent true label. [known]
- Raykar et al. (2010), *Learning from Crowds*, JMLR 11: <https://jmlr.org/papers/v11/raykar10a.html>. The classifier and the annotator confusions are learned jointly by EM. This is the "jointly with the detector" part. [known]
- Rodrigues & Pereira (2018), *Deep Learning from Crowds* (crowd layer), AAAI: <https://arxiv.org/abs/1709.01779>. [known]
- Tanno et al. (2019), *Learning From Noisy Labels by Regularized Estimation of Annotator Confusion*, CVPR: <https://arxiv.org/abs/1902.03680>. Per-annotator confusion learned jointly with the classifier, with a trace regularizer. It recovers the noise if the average confusion is diagonally dominant. [snippet]
- Chu et al. (2021), *Learning from Crowds by Modeling Common Confusions* (CoNAL), AAAI: <https://arxiv.org/abs/2012.13052>. Adds a shared confusion matrix alongside the per-annotator ones. [snippet]
- Patrini et al. (2017), *Making Deep Neural Networks Robust to Label Noise: a Loss Correction Approach*, CVPR: <https://arxiv.org/abs/1609.03683>. Single-source transition matrix. [snippet]
- Ratner et al. (2017), *Snorkel*: <https://arxiv.org/abs/1711.10160>. A label model over many weak labelling functions, including dependencies between them. [known]

### Aggregating LLM judges (done for evaluation, not for detector training)
- *Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels*: <https://arxiv.org/abs/2605.29800>. Dawid–Skene misestimates error rates when judges are correlated. [snippet]
- *AGORA: Reliability-Aware Aggregation of LLM Judges via Item-Response Theory*: <https://arxiv.org/abs/2611.05556>. [snippet]
- *SkillAggregation* (ACL 2025): <https://arxiv.org/abs/2410.10215>. [snippet]

### Hallucination detection with noisy or multiple labels (closest; none learns the noise)
- **Sen, Kumari & Varshney (2026), *When Ground Truth Is Not Ground Truth: Automatic Labeling for Hallucination Detection*, arXiv 2611.04697 (3 Nov 2026; venue not stated): <https://arxiv.org/abs/2611.04697>** **[read]**
  - 15 automatic judges (BLEURT, ROUGE-L, NLI, MiniCheck, LLM generators, …).
  - Probes (SAPLMA, DRIFT) are trained "one judge at a time", with a 15 × 15 cross-judge transfer matrix.
  - Each judge is checked against human gold labels; BLEURT misclassifies 47%, the best LLM judge 13%.
  - No noise model, no joint learning, no length removal. Data: TruthfulQA and SciQ in 5 languages, Llama-3.2-3B and Sarvam-1.
  - **Closest prior work for (a). It supplies the motivation (judge choice changes detector results) but not the method.**
- Salehmohamed et al. (2026), *Weakly Supervised Distillation of Hallucination Signals into Transformer Representations*, arXiv 2604.06277: <https://arxiv.org/abs/2604.06277> **[read]**
  - Three weak signals (substring/embedding cascade, a Mistral-7B judge, their agreement).
  - Probes are trained on the judge label only; a soft mix is defined but left "for future work".
  - SQuAD v2, LLaMA-2-7B. No noise model, no human anchor, no length.
- Chen et al. (2026), *Rethinking Evaluation for LLM Hallucination Detection*, ACL 2026, arXiv 2605.11330: <https://arxiv.org/abs/2605.11330> **[read]**
  - Dawid–Skene is used only to drop low-quality human annotators.
  - Releases noisy training-label sets (15% noise) and finds that SFT detectors are "hindered by label noise".
  - Trains no noise-robust detector and treats that as an open problem.
- Janiak et al. (2025), *The Illusion of Progress: Re-evaluating Hallucination Detection in LLMs*, arXiv 2508.08285: <https://arxiv.org/abs/2508.08285> **[read]**
  - ROUGE labels vs an LLM judge vs 200 human-labelled pairs: ROUGE precision 0.40 against humans, the judge 0.74.
  - Evaluation only.

**Verdict (a): partly new.** The model is Raykar/Tanno applied to hallucination detection. New here:
- the labellers are automatic metrics, not people;
- a few human labels anchor them;
- the detector is a probe of the LLM's own states.

**Risks a reviewer will raise:**
1. **Conditional independence fails.** Our labellers (fuzzy match, ROUGE rules, BLEURT) all compare the same answer with the same references, so their errors are strongly correlated. Plain Dawid–Skene then over-trusts their shared mistakes (2605.29800).
2. **`vote` is not a labeller.** It is the deterministic majority of judge, strict_judge and bleurt_diff, so it must be left out of the model.
3. **The judges are excluded.** `judge` and `strict_judge` use Mistral-7B, the detector's own model, so the new A10 rule excludes them.
4. **HaluEval has a single labeller.** Its labels come with the dataset, so there is nothing to model there.

## (b) Removing length from a hallucination detector

### Generic method (already done)
- Ganin & Lempitsky (2015), *Unsupervised Domain Adaptation by Backpropagation* (gradient reversal layer): <https://arxiv.org/abs/1409.7495>; Ganin et al. (2016), JMLR: <https://arxiv.org/abs/1505.07818>. [known]
- Elazar & Goldberg (2018), *Adversarial Removal of Demographic Attributes from Text Data*, EMNLP: <https://arxiv.org/abs/1808.06640>.
  - **Key caveat:** after adversarial training, a fresh probe could still recover the attribute well above chance. Removal is incomplete.
  - Our evaluation must therefore test removal with a separately trained length probe, not with the adversary itself. [known]
- Ravfogel et al. (2020), *Null It Out* (INLP), ACL: <https://arxiv.org/abs/2004.07667>. A linear projection alternative and the natural ablation for the adversary. [known]

### Length in hallucination detection (confound shown; never removed from a detector)
- Janiak et al. (2025), above: length alone matches or beats many detectors, and ROUGE labels are biased against long answers. Length is used only as a baseline. **[read]**
- Sen et al. (2026), above: "Answer Length Control" is a baseline only. **[read]**
- Cheng et al. (2026), *Adversarial Orthogonal Disentanglement for LVLM Hallucination Mitigation*, arXiv 2605.25377: <https://arxiv.org/abs/2605.25377> **[read]**
  - Uses a gradient reversal layer, but its adversary removes the hallucination label itself from a residual subspace.
  - The target is mitigation by contrastive decoding in vision-language models, not detection, and length is not involved.
- *Testing the Limits of Truth Directions in LLMs*: <https://arxiv.org/abs/2604.03754>. Says it cannot rule out statement length as a surface confound. [snippet]
- *On the Universal Truthfulness Hyperplane Inside LLMs*: <https://arxiv.org/abs/2407.08582>. Probes overfit dataset-specific spurious features. [snippet]

**Verdict (b): partly new.** Gradient reversal is standard, and the length confound is documented. Removing length from a hallucination detector's representation was not found.

**Risks:**
1. **Length carries real signal.** Hallucinated answers are longer. Removing length will probably *lower* plain AUROC, which works against the goal of beating the paper's plain AUROC. The claim must be about length-controlled AUROC and robustness, not plain AUROC.
2. **Removal is incomplete** (Elazar & Goldberg).
3. **Short answers make it nearly moot.** If the label decision moves TriviaQA/SciQ to short answers, length varies far less there.

## Baselines named in A10
- SAPLMA: Azaria & Mitchell (2023), <https://arxiv.org/abs/2304.13734>. Implemented (`src/plus/probes.py`). [known]
- HaloScope: Du et al. (2024), NeurIPS, <https://arxiv.org/abs/2409.17504>. Reimplemented from the paper (`src/plus/probes.py`). [known]
- Linear probes (last / mean answer state). Implemented.
- Semantic Entropy Probes: Kossen et al. (2024), <https://arxiv.org/abs/2406.15927>. **Not implemented yet.**
  - It needs semantic-entropy targets, which we would take from the chain 3 samples with our lexical clustering instead of NLI.
  - That is a deviation and must be reported.
- TrackLGD (reproduced). Done.

## Proposed sharpening (my suggestion, not your specification; needs your decision)

The two parts of A10 can be one idea instead of two add-ons. **Labeller noise depends on length, and that is one reason detectors learn length.**
- Janiak et al. show ROUGE labels mark long answers as hallucinated whatever their content.
- A detector trained on such labels is rewarded for predicting length.

The method would:
1. **Model each labeller's confusion as a function of answer length:** a length-conditioned noise transition, so the latent true label is not confounded by the labellers' length bias. Instance-dependent noise models exist in general (e.g. part-dependent transitions), but not with length as the covariate in hallucination detection.
2. **Remove length from the representation** only to the extent that the *latent* label does not depend on it. The adversary predicts length within latent-label classes, a conditional rather than marginal removal, so true length signal is not thrown away.

This gives a testable claim specific to this field: "length shortcuts in hallucination detectors are partly label-noise artefacts". It can be checked against your human labels:
- Are automatic labellers' errors length-dependent?
- Does the method's length dependence match the human labels' length dependence, rather than the labellers'?

Novelty of this exact framing: not found in today's searches. It is still built from known pieces (instance-dependent noise, conditional adversarial removal).

## What blocks or limits the method in this project (facts checked today)

1. **Labellers available per dataset** (cache, 2026-11-06):

   | Dataset | Labellers in the cache | Allowed under A10 | Can be added without a new model |
   |---|---|---|---|
   | TruthfulQA | judge, strict_judge, bleurt, bleurt_diff, vote | bleurt, bleurt_diff | rouge rules |
   | TriviaQA, SciQ | generation-time fuzzy labels | fuzzy | match_or_rouge, rouge_diff (CPU), bleurt (GPU; BLEURT-20 is on disk) |
   | HaluEval | dataset-provided labels only | – | none: the noise model does not apply |

   An independent LLM judge needs a model download, which only you may do. Disk would also block it: 14 GB free, and a 7–8B model needs about 15 GB.
2. **TruthfulQA's primary labels are `strict_judge`, made by Mistral-7B, the detector's model.** Under the new A10 rule this is a conflict for TruthfulQA and needs your decision.
3. **Human labels:**
   - Your five 100-answer files are not imported yet; the five `_TODO` files are still there.
   - Existing human sets: triviaqa_hs_30, truthfulqa_hs_30_gate, truthfulqa_short_40, truthfulqa_short_30_v1.
   - The same human labels cannot both anchor the noise model and measure label accuracy, so they must be split once, before any result.
4. **What the test is scored against:** the sealed fresh sets are labelled by an automatic labeller, the same one for all methods.
   - A method that learns truer labels can be *penalised* when scored against noisy test labels.
   - The central claim needs human labels on test items. But "never edit, filter or relabel test examples" forbids adding them. This needs your decision.
5. **Disk for the fresh test:** graph features take about 15 GB per 1,000 questions (TriviaQA hs 17 GB, HaluEval 14 GB). Only 14 GB is free, and the fresh-set generation and extraction pipeline is not written yet.
6. **Targets:** current best val AUROC is TriviaQA 0.789 (target ≥ 0.977) and SciQ 0.765 (target ≥ 0.954). Neither lever is expected to close a gap of about 0.19, and length removal pushes plain AUROC down. HaluEval (0.998 vs target 0.992) is the only dataset where the plain AUROC target is within reach. Its lower CI end still has to clear 0.992.

## Sen, Kumari & Varshney (2026), arXiv 2611.04697, read in full (2026-11-06)

**Coverage:**
- About 90% of the HTML was read verbatim (abstract to Appendix C, Table 6 in part).
- Appendices C.2–F were read from the PDF (pages 15–19): Table 6, Appendix D, the Appendix E transfer matrix (Figure 6), and the Appendix F tables (7–11) and Figure 7.
- Nothing was read only through a summary.

**What they do:**
- **Labels:** 15 automatic "supervision judges" each give a binary label: BLEURT (median split), BLEURT-n, BLEURT-20, COMET, ROUGE-L (0.5), NLI, MiniCheck, FActScore, two Qwen3.5 generative judges, Gemma-3 judges, Laya, JevK5 and SemIf. All judges score against the gold references with max-over-references.
- **Probes:** L2 logistic-regression probes, SAPLMA (layer 17, final token) and DRIFT (layers 8/12/16/17 plus layer differences). They are trained "separately using the binary labels produced by each of the fifteen judges" and evaluated against every judge's labels (a 15 × 15 transfer matrix).
- **Human labels:** 4,550 held-out answers labelled by 3 annotators (Fleiss κ 0.72–0.77), used only to measure each judge's misclassification rate. Results range from QGen-9B 12.9% and ROUGE-L 28.2% up to BLEURT 47.2%.
- **Data:** TruthfulQA and SciQ in English and four machine-translated Indic languages; generators Llama-3.2-3B and Sarvam-1.
- **Findings:** on the diagonal of the transfer matrix (probe scored against its own training judge), mean AUROC is 0.669; off the diagonal (scored against any other judge), it is 0.530 (DRIFT; SAPLMA 0.641 vs 0.524). Their length baseline ("Length Ctrl") averages 0.504 AUROC (Table 9). Their stated future work: "more reliable judging methods", and benchmarking probes "against human-adjudicated test sets".
- **Check before citing their numbers:** the Table 1 caption says "averaged across 22 generator models, 55 languages, and 22 QA datasets", which conflicts with their stated design (2 generators, 5 languages, 2 datasets).

**How our method differs, point by point:**

| | Sen et al. (2026) | Our method (A10/A11, D6) |
|---|---|---|
| Use of several labellers | one probe per judge; labels never combined | all labellers enter one model through a latent true label z |
| Labeller noise | measured against humans after the fact; not modelled | each labeller's (or labeller family's) error rates are parameters learned jointly with the detector |
| Length | a baseline only; "brevity bias" of BLEURT noted qualitatively | labeller error rates are functions of answer length; the detector's representation is made length-free within each latent class (conditional gradient reversal); length-controlled AUROC is reported for every method |
| Human labels | evaluation of judges only | anchor half enters training (fixes the orientation and initial rates of the noise model); eval half measures label accuracy only (D3) |
| Test labels | each judge's own labels; probes never scored against humans | primary: one fixed automatic labeller, the same for all methods; secondary, pre-declared: 50 blind human labels per dataset on the fresh test (D4) |
| Detector | linear probes on one or a few layers | TrackLGD+ multiplex-graph probe and a linear backbone |
| Data, model | TruthfulQA, SciQ (5 languages); Llama-3.2-3B, Sarvam-1 | TruthfulQA, TriviaQA, SciQ, HaluEval (English); Mistral-7B-Instruct |
| Labellers in common | ROUGE-L, BLEURT variants | fuzzy match, match_or_rouge, rouge_diff, BLEURT, bleurt_diff (no LLM judge: A10 rule) |

**Their result is our motivation:** probes learn the judge they were trained on, not hallucination (0.669 → 0.530 across judges). That paper stops at the diagnosis; ours is a method for it. Two consequences for our evaluation:
1. Our primary test labels are themselves one automatic labeller, so part of any gain or loss can be judge-specific. The human-labelled secondary evaluation (D4) is what can show the difference.
2. Reviewers will ask for our probes scored against more than one labeller (a small transfer table); that costs CPU only.

## Addendum (2026-11-06): correlated labellers in the implementation

Synthetic CPU tests (`scripts/test_robust_synthetic.py`) confirm the risk raised above.
- **What breaks:** when two labellers are near-copies (90% identical), the per-labeller model (D6 as specified) misestimates the error rates badly (max error 0.44) and drags z towards their shared errors.
- **What fixes it:** grouping labellers that share a mechanism into a *family* with one joint distribution over its label patterns (`FamilyNoise`) brings the error back to 0.13.
- **Prior work:** this is related to dependency modelling in Snorkel and to CoNAL's common confusion matrix, so the technique is not new.
- **Its role here:** our lexical labellers (fuzzy, match_or_rouge, rouge_diff) are such a family, and length-conditioned family noise for hallucination labellers was not found.

Adopted by the user as the primary configuration (amendment A12, 2026-11-06): {fuzzy, match_or_rouge, rouge_diff} as one family and bleurt separate, for TriviaQA and SciQ. The per-labeller model is an ablation. rouge_diff is kept with its leniency flagged (no incorrect references on TriviaQA/SciQ, so it fires only when an answer shares no word with any gold answer).
