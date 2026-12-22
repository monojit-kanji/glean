# TrackLGD+ improvement plan (written 2026-11-04, before any TrackLGD+ run)

Goal: a method that beats the TrackLGD paper's Mistral-7B AUROC and F1 (docs/paper_targets.md), shown on test data that no decision has touched. Everything below was fixed before the first TrackLGD+ job.

## 0. Protocol

**Data**
- **Closed:** the reproduction's test splits (~150 per dataset) and its 1,000-question extra pools were scored on 2026-11-02. In this phase they are never loaded:
  - with `protocol: plus`, a run's test split is empty (src/plus/protocol.py);
  - `eval_test`, `cross` and `eval_xtest` refuse to run;
  - TrackLGD+ code never reads any file under `eval/*/summary.json`.
- **Development data:** the reproduction's train (700) and validation (150) questions, with the same answers (hs prompt), the same features and the same labels:
  - TriviaQA and SciQ: fuzzy labels;
  - HaluEval: provided labels;
  - TruthfulQA: strict_judge, with vote as the sensitivity run.
- **Fresh test sets (sealed 2026-11-04):** `docs/fresh_test_ids/{triviaqa,sciq,halueval}.json`, 1,000 questions each.
  - They exclude every question in any earlier pool, by id and by question text. I cross-checked them against every cache folder: no overlap.
  - SciQ's set comes from SciQ train, because SciQ test and validation are fully used. HaluEval's is balanced 500/500 on the provided labels.
  - Answers, labels and features for them are produced only in Step 5. All code that touches them calls `require_unsealed()`, which refuses until `docs/final_config_plus.md` contains `UNSEAL <dataset> <hash>`, and logs every opening to `docs/fresh_test_ids/access_log.jsonl`.
- **TruthfulQA:** 5 folds over all 817 questions, fixed 2026-11-04 (`docs/fresh_test_ids/truthfulqa_cv_folds.json`).
  - Folds are stratified on strict_judge labels; each holds 12–13 hallucinations out of 163–165 questions.
  - Each fold has a fixed inner validation part (98 questions, 7 hallucinations).
  - The test folds are sealed like the fresh sets. Results are reported separately.
- **Extra training pool for item 7** (`data/plus/<ds>_train_extra_ids.json`, 1,000 per dataset): disjoint from the fresh sets, and used only by the item 7 runs.

**Training settings:** every TruthfulQA run of this phase uses micro-batches of 4 × 4 accumulation steps (16 per optimizer step). This was introduced after job 41391 ran out of memory at batch 16 on the shared slice. It is pinned in `plus_base.yaml`, and `check_pinned` in src/plus/protocol.py refuses any other value. Other datasets keep their reproduction settings.

**Metrics:** 5 seeds (0–4), mean ± std. On validation:
- AUROC;
- F1@0.5;
- F1 at the max-F1 threshold (in-sample on validation, so optimistic, and only reported);
- AUPR;
- length-controlled AUROC;
- seed-ensemble AUROC with its 95% bootstrap CI.

On the fresh test, the threshold is the one chosen on validation, and every AUROC gets a 95% CI.

## 1. Decision rules (declared now)

1. **Reference R** = TrackLGD with architecture A, trained on the same split: the existing runs `hs` (TriviaQA, SciQ) and `tracklgd` (HaluEval), re-scored on validation; for TruthfulQA, a new `plus_ref` per fold.
   - **TrackLGD+ backbone:** A everywhere (the paper's equations, one architecture for all datasets).
   - **SciQ:** the reproduced row is G, so on the fresh test TrackLGD+ must beat both A and G.
2. **Metric:** validation AUROC, except **HaluEval**, whose validation AUROC is saturated (0.999). There the length-controlled validation AUROC decides. This is the metric where TrackLGD is weak: 0.797 on test against 0.954 for length alone.
3. **Gate for a single option:** it beats R by more than one validation std (the larger of the two stds) on at least 2 of TriviaQA, SciQ and HaluEval, and loses by more than one std on none. An option that helps one dataset only is flagged and dropped; this is your "only one dataset" rule. `scripts/select_plus.py` applies the gate.
4. **TruthfulQA doesn't vote.** Its inner validation sets have 7 positives each, too few to choose anything, and every question is in some fold's test part. Its TrackLGD+ configuration is the one chosen on the other three datasets: the configuration chosen for at least 2 of them, otherwise R. So no TruthfulQA score influences any choice.
5. **Final configuration per dataset (Step 5):**
   - **Candidates:** R, each kept single option, and their combination.
   - **Rule:** the highest validation metric wins. A win by one std or less is a tie, and a tie goes to the simpler configuration (fewer options; R simplest).
   - **Recording:** it goes into `docs/final_config_plus.md` before the seal opens.
6. **Optimism:** about 10 configurations per dataset are compared on 150 validation questions, so the best validation score is inflated, as shown by the `linear_last` smoke test: 0.97 on random data. The fresh test gives the unbiased number, and the claims in paper_targets.md §3 use only fresh-test CIs.

### Amendments, 2026-11-04 (after chain 1; before any candidate run)

Chain 1 produced only the references and the Step 3 baselines; no TrackLGD+ candidate has been trained. Rules 2–5 above were declared before chain 1 and are kept in the file as the record. Where they conflict with the amendments below, the amendments apply.

**A1. HaluEval can't distinguish options; replaces rules 2 and 3.**
- **Finding:** chain 1 shows HaluEval's decision metric is saturated too. Length-controlled val AUROC is 0.9942 ± 0.0029 for the reference, 0.992 for SAPLMA and 0.989 for linear_mean, and val AUROC is 0.9986.
- **Problem:** under rule 3, an option could only "win" on TriviaQA and SciQ, so the gate silently required both. HaluEval's tiny std (0.0029) also made a noise-level "loss" there likely.
- **New rule 3 (val AUROC):** only TriviaQA and SciQ decide.
  - **KEEP:** wins (more than one std) on both. It enters the combination and transfers to TruthfulQA and HaluEval (A3).
  - **FLAG:** wins on one and ties on the other. It may be chosen for that one dataset under rule 5, marked as a one-dataset change in the final table, and is never combined or transferred. This is your "flag, don't adopt silently" rule.
  - **Drop:** anything else, including any loss.
- **HaluEval** is a **no-loss check** only. Neither val AUROC nor length-controlled val AUROC may fall below R's by more than max(one std, 0.005); the 0.005 floor stops a 0.0004 std from turning noise into a "loss". An option that fails the check is dropped.
- **Implementation:** `scripts/select_plus.py`.

**A2. Class weights (`plus_cw`) are judged on F1@0.5 (rule 3b).**
- **Why:** they target F1@0.5 and are not expected to change AUROC, so under rule 3 they would always be dropped as ties.
- **KEEP** when F1@0.5 wins on both TriviaQA and SciQ, val AUROC loses on none of them, and the HaluEval check passes. Run with `scripts/select_plus.py --f1`.

**A3. Final configurations for HaluEval and TruthfulQA; replaces rule 4 and part of rule 5.**
- **Neither dataset can choose:** HaluEval is saturated, and TruthfulQA has 7 positives per fold and test overlap across folds.
- **Rule:** both get the combination of the options marked KEEP (`plus_combo`), or R if nothing was kept. One-dataset (FLAG) choices are never transferred.
- **No score from these two datasets influences any choice,** except HaluEval's no-loss check.

**A4. New candidate 8, `plus_meanrep` (answer-mean representation).**
- **Evidence (chain 1):** the linear_mean baseline matches or beats R on validation.

  | Dataset | linear_mean | R |
  |---|---|---|
  | TriviaQA | 0.753 | 0.747 |
  | TruthfulQA (fold mean) | 0.894 | 0.848 |
  | SciQ | 0.641 | 0.685 (R wins) |

- **Caveat:** linear_mean picked its layer and C from 96 combinations on the same validation set, so its numbers are optimistic, the more so on TruthfulQA, where each fold's validation part has 7 positives.
- **Option:** `model.mean_rep=mix` feeds the mean of the answer tokens' hidden states into TrackLGD's MLP, next to the graph readout.
  - **Layer mix:** a softmax-weighted mix over all 32 layers, with weights **learned on train** (scalar mix, Peters et al. 2018), so no layer is chosen on validation and the probe's optimistic layer choice isn't carried over.
  - **Projection:** LayerNorm, then Linear 4096 → 256; ≈1.1M extra parameters.
  - **Data:** reads the hidden states already in each batch, so no new data and no disk.
- **Not run:** `mean_rep=layer` with the probe's chosen layer (TriviaQA 12, SciQ 13, HaluEval 11). Its layer would come from the optimistic probe selection and would differ per dataset. It stays available in code.
- **Expected effect:** TriviaQA up (towards or beyond linear_mean), SciQ about unchanged (the graph already beats the mean there). It may make the probe rely on pooled states rather than the graph, which `val_length_controlled_auroc` and the gate will show.

**A5. Out-of-memory rule.**
- **Non-TruthfulQA datasets:** a job that runs out of memory on the shared slice is resubmitted **unchanged**. Its reference R was trained at TriviaQA 8 × 2 and SciQ/HaluEval 16 × 1, and candidates must match R.
- **TruthfulQA:** stays pinned at 4 × 4.

**A6 (2026-11-05). SciQ and HaluEval pinned to 4 × 4; their references retrained; meanrep dropped.**
- **Cause:** chain 2 jobs 41457 (SciQ meanrep), 41459 (HaluEval meanrep) and 41480 (SciQ side) ran out of memory in the first epoch, because another process held about 25.6 GB of the fixed slice. None finished a seed or wrote a checkpoint.
- **New setting:** from now on, every SciQ and HaluEval run of this phase uses batch 4 × 4 accumulation steps (16 per optimizer step), as TruthfulQA does, enforced by `check_pinned`. Their references are **retrained at 4 × 4** as `plus_ref`, so candidates and references match (A5). TriviaQA keeps 8 × 2: its reference `hs` and its chain 2 runs used it. `select_plus.py --runs ref …` resolves to `hs` on TriviaQA and to `plus_ref` elsewhere.
- **`plus_meanrep` dropped:** on TriviaQA (41440) it scored 0.7309 ± 0.0096 against R 0.7465 ± 0.0107, a loss of 0.016, more than one std. Under rule A1 a loss on a deciding dataset drops the option whatever SciQ shows, so its SciQ and HaluEval runs are not repeated.
- **`plus_side`:** on TriviaQA (41470) it scored 0.7516 ± 0.0079, a tie (+0.005). It still needs SciQ to decide, so SciQ and HaluEval are rerun.

## 2. Candidate improvements

All of these are config options on top of `configs/experiments/plus_base.yaml` (defaults reproduce TrackLGD). They are tested one at a time against R, then combined.

**Disk:** 9.5 GB free on 2026-11-04 before chain 1; 6.9–8.7 GB after it (shared disk). Items 1–6 add ≈2 GB in total; item 7 needs ≈17 GB per dataset.

| # | Run name | Overrides (`EXTRA_OVERRIDES`) | Motivation (our findings / literature) | Expected effect | Cost | Disk |
|---|---|---|---|---|---|---|
| 1a | `plus_ansro` | `model.readout_scope=answer` | **Graph and readout:** the graph covers prompt + question + answer (paper Sec. 3.1), so the readout also pools prompt tokens. HaloScope and SAPLMA read only the answer's final token. | **AUROC:** higher where the prompt is noise. **Length:** less length-driven, because pooling stays over answer nodes. | cached features; ~25–36 min per dataset | ~30 MB |
| 1b | `plus_ansgraph` | `graph.token_scope=answer` | **Graph and readout:** as 1a, with the graph itself built on answer tokens only. | **AUROC:** similar or lower (loses question context). **Speed:** faster. | cached; faster than 1a | ~30 MB |
| 1c | (baseline rows) | `linear_mean`, `linear_last` in Step 3 | **Mean/max pooling over the answer:** tested as probes on pooled states. | tells whether the graph adds anything over pooling | inside the probes job | pooled arrays ≈2 GB in total |
| 2 | `plus_side` | `model.side_features=[log_n_answer,mean_logprob,min_logprob,mean_entropy,max_entropy]` | **Length:** alone it scores 0.63 (TriviaQA test) and 0.95 (HaluEval). **Log-probs and entropy:** standard uncertainty signals (Kadavath et al. 2022; Malinin & Gales 2021; SelfCheckGPT's mean/min log-prob, Manakul et al. 2023). **Method:** they are fed into TrackLGD's MLP head, standardised on train. | **AUROC:** higher on TriviaQA and SciQ. **Length:** the length-controlled AUROC shows whether the gain is only length. | one plus_feats job per dataset (logits from cached last-layer states via lm_head; no LLM pass), then ~30 min | signals < 1 MB |
| 3 | `plus_lenbal` | `train.sampler=length_balanced` | **Length shortcut:** TrackLGD drops from 0.977 to 0.797 under length control on HaluEval, and from 0.845 to 0.831 on TriviaQA. **Method:** sampling gives each (length tercile, label) cell equal weight (group-balanced sampling, as in Sagawa et al. 2020). | **Length:** higher length-controlled AUROC. **AUROC:** may fall where length really carries information. | cached; ~30 min | ~30 MB |
| 4a | `plus_ls` | `train.label_smoothing=0.1` | **Noise:** the label checks show noisy labels (TriviaQA fuzzy 2/30 errors; TruthfulQA strict_judge misses 7/9). **Method:** label smoothing (Szegedy et al. 2016; Müller et al. 2019). | **Calibration:** better. **AUROC:** small gain if noise hurts. | cached; ~30 min | ~30 MB |
| 4b | `plus_sce` | `train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0` | **Method:** symmetric cross-entropy (Wang et al., ICCV 2019), using their CIFAR-10 setting (α = 0.1, β = 1.0). Co-teaching (Han et al. 2018) is **not implemented**: it needs two networks and an estimate of the noise rate; I'll add it only if 4a/4b show that noise handling matters. | **AUROC:** gain if label noise is the bottleneck. | cached; ~30 min | ~30 MB |
| 5 | `plus_cw` | `train.class_weight=balanced` | **Weak F1@0.5:** 0.03 TruthfulQA, 0.24 SciQ. Probabilities sit below 0.5 for the minority class. | **F1@0.5:** higher. **AUROC:** about unchanged. **F1 at the val threshold:** about unchanged. | cached; ~30 min | ~30 MB |
| 6 | (every run) | no training | **Method:** seed ensembling (Lakshminarayanan et al. 2017). Every evaluation now also reports the AUROC of the 5 seeds' mean probability. | **AUROC:** +0.005–0.02 typically. | free | – |
| 7 | `plus_moredata` | `dataset.split.extra_train=1000` | **Small training set:** 700 questions (TruthfulQA has 42 positives). **Deviation:** using more questions departs from the paper's 700-question train split, and is labelled as such. TruthfulQA has none. | **AUROC:** higher, most on SciQ/TriviaQA. | **New answers + features** (`trainx_gen`): ~10 min generation + ~10 min extraction per dataset | **~17 GB per dataset.** Impossible at 9.5 GB free: first delete the short-answer features (31 GB; final_config.md §4 says they are safe to delete once hs is final, which happened 2026-11-02): `rm -rf cache/mistral-7b-instruct__short/{triviaqa,sciq}/features` |

| 8 | `plus_meanrep` | `model.mean_rep=mix` | added 2026-11-04 (A4): the linear_mean baseline matches or beats R on TriviaQA and TruthfulQA validation | TriviaQA AUROC up; SciQ ≈ R | cached; ~30–40 min per dataset | ~35 MB |

**Combination (`plus_combo`):** all options that pass the gate (§1 rule 3), in one config. Options that touch the same thing (4a and 4b) enter only as the better of the two.

## 3. Baselines under the same protocol (`src/plus/probes.py`)

They use the same answers, labels, train/val split and seeds, and the pooled features from `plus_feats`. All fitting is on train and all choices are on validation.

| Baseline | What | Choices made on validation |
|---|---|---|
| Answer length | 1-feature logistic regression | – |
| Mean token log-prob, min log-prob | the same (negated) | – |
| Predictive entropy (mean, max) | the same | – |
| Signals LR | logistic regression on all five signals | – |
| Linear probe per layer (`linear_last`, `linear_mean`) | logistic regression on one layer's last-token or answer-mean state | layer (1–32) and C ∈ {0.01, 0.1, 1} |
| SAPLMA (Azaria & Mitchell 2023) | MLP 4096-256-128-64-1 on the last token | layer ∈ {16, 20, 24, 28, 32}, their layer set; early stopping on validation instead of their fixed 5 epochs |
| HaloScope (Du et al. 2024) | reimplemented from the paper (their code is not run): SVD membership score on unlabelled train embeddings, then an MLP on pseudo-labels | layer, k ≤ 10, sign |
| TrackLGD, reproduced | R (A); for SciQ also G | – |

**Notes:**
- **Seeds:** deterministic baselines give the same result for all 5 seeds (std 0).
- **Fresh test:** their fitted models are saved (`models.pt`), so Step 5 only applies them.
- **HaloScope:** the original uses the LLM's own sampled answers and BLEURT-based truth labels only for validation. Here it uses our answers and labels, as you asked.

## 4. Ordered experiment list

Cheapest and most informative first. One job at a time, chained with `-W depend=afterany`. No device variables: the fixed slice comes from `pbs_gpu_policy.sh`. Times are measured from the reproduction logs, where A training took 25 min on SciQ, 36 min on TriviaQA and 25 min on TruthfulQA.

| Chain | Jobs | Time | Disk |
|---|---|---|---|
| **1 (now)** | plus_feats + probes for 4 datasets (TruthfulQA per fold); references re-scored on validation (4 runs); TruthfulQA `plus_ref` over 5 folds | ≈ 6–7 h | ≈ 2.2 GB |
| 2 | `plus_side`, `plus_ansro`, `plus_cw` on TriviaQA, SciQ, HaluEval (9 jobs) | ≈ 5 h | ≈ 0.3 GB |
| 3 | `plus_lenbal`, `plus_ls`, `plus_sce`, `plus_ansgraph` (12 jobs) | ≈ 6 h | ≈ 0.4 GB |
| 4 | gate → `plus_combo` on 3 datasets; the TruthfulQA configuration (rule 4) over 5 folds, plus its vote-label sensitivity run | ≈ 6 h | ≈ 0.2 GB |
| 5 (optional) | item 7: delete the short features first, then `trainx_gen` + `plus_moredata` (3 datasets) | ≈ 3 h | ≈ +51 GB, −31 GB |
| Step 5 (only when you say so) | fix `docs/final_config_plus.md`, add the UNSEAL lines, then generate answers + labels for the fresh sets and evaluate once | ≈ 1 h per dataset | answers only (features on the fly) |

Steps 2–4 commands follow the pattern of chain 1. I'll write each chain after reading the previous one's results, so each step is decided from evidence.

### Chain 1 (submit this one)

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
df -h /Data4 | tail -1          # needs >= 5.5 GB free (pooled arrays ~2 GB + 3 GB margin)
P=EXP=plus_base
J1=$(qsub -v DATASET=triviaqa,$P,RUN=plus_baselines,STAGES="plus_feats probes" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=sciq,$P,RUN=plus_baselines,STAGES="plus_feats probes" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=halueval,$P,RUN=plus_baselines,STAGES="plus_feats probes" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=truthfulqa,$P,RUN=plus_baselines,STAGES="plus_feats probes",FOLDS="0 1 2 3 4" run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=triviaqa,EXP=hs_prompt,RUN=hs,STAGES=eval_val run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=sciq,EXP=hs_prompt,RUN=hs,STAGES=eval_val run_experiment.pbs)
J7=$(qsub -W depend=afterany:$J6 -v DATASET=sciq,EXP=hs_prompt,RUN=hs_archG,EXTRA_OVERRIDES="model.head_dim=256 model.head_reduce=mean train.batch_size=4 train.grad_accum_steps=4",STAGES=eval_val run_experiment.pbs)
J8=$(qsub -W depend=afterany:$J7 -v DATASET=halueval,EXP=baseline,STAGES=eval_val run_experiment.pbs)
J9=$(qsub -W depend=afterany:$J8 -v DATASET=truthfulqa,$P,RUN=plus_ref,STAGES="train eval_val",FOLDS="0 1 2 3 4" run_experiment.pbs)
# (ran as 41391: OOM at batch 16; rerun as 41392 with 4 x 4, now the pinned TruthfulQA default)
echo "$J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8 $J9"
# when J9 has finished (CPU only):
python scripts/select_plus.py --runs hs --probes plus_baselines
python scripts/select_plus.py --datasets truthfulqa --runs plus_ref --probes plus_baselines
```

**What each job does:**
- **J1–J4:** read the existing feature caches and write signals plus pooled states under `cache/.../plus/` (one pass, no LLM forward), then fit the baselines on validation. J4 repeats this per TruthfulQA fold; signals are computed once and skipped afterwards.
- **J5–J8:** validation only on the existing reference checkpoints. No training, and no test files.
  - They overwrite those runs' `summary_val.json` with the same AUROC plus the new fields (seed ensemble, in-sample max-F1, AUPR, length-controlled AUROC).
  - HaluEval gets its first validation-only summary.
- **J9:** trains TrackLGD A on each fold's train part (556 questions) and scores the inner validation only. The test folds stay sealed.

### Chain 2 (written 2026-11-04 after chain 1; submit as one chain)

Four candidates on the three decision/check datasets: `plus_meanrep` (A4), `plus_side` (2), `plus_ansro` (1a) and `plus_cw` (5, judged by A2). Each job is `train eval_val` with the reproduction's batch settings (A5): TriviaQA 8 × 2, SciQ and HaluEval 16 × 1. No TruthfulQA runs in this chain (A3).

- **Time:** ≈ 30–40 min per job; 12 jobs ≈ 6.5–7 h.
- **Disk:** ≈ 30 MB per run (`keep_last: false`), ≈ 0.4 GB in total. At 6.9–8.7 GB free, no deletion is needed.
- **Prerequisite:** the signals for `plus_side` come from chain 1's `plus_feats` and exist for all three datasets.

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
df -h /Data4 | tail -1          # needs >= 1 GB free
P=EXP=plus_base
S="train eval_val"
J1=$(qsub -v DATASET=triviaqa,$P,RUN=plus_meanrep,EXTRA_OVERRIDES="model.mean_rep=mix",STAGES="$S" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=sciq,$P,RUN=plus_meanrep,EXTRA_OVERRIDES="model.mean_rep=mix",STAGES="$S" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=halueval,$P,RUN=plus_meanrep,EXTRA_OVERRIDES="model.mean_rep=mix",STAGES="$S" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=triviaqa,$P,RUN=plus_side,EXTRA_OVERRIDES="model.side_features=signals5",STAGES="$S" run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=sciq,$P,RUN=plus_side,EXTRA_OVERRIDES="model.side_features=signals5",STAGES="$S" run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=halueval,$P,RUN=plus_side,EXTRA_OVERRIDES="model.side_features=signals5",STAGES="$S" run_experiment.pbs)
J7=$(qsub -W depend=afterany:$J6 -v DATASET=triviaqa,$P,RUN=plus_ansro,EXTRA_OVERRIDES="model.readout_scope=answer",STAGES="$S" run_experiment.pbs)
J8=$(qsub -W depend=afterany:$J7 -v DATASET=sciq,$P,RUN=plus_ansro,EXTRA_OVERRIDES="model.readout_scope=answer",STAGES="$S" run_experiment.pbs)
J9=$(qsub -W depend=afterany:$J8 -v DATASET=halueval,$P,RUN=plus_ansro,EXTRA_OVERRIDES="model.readout_scope=answer",STAGES="$S" run_experiment.pbs)
J10=$(qsub -W depend=afterany:$J9 -v DATASET=triviaqa,$P,RUN=plus_cw,EXTRA_OVERRIDES="train.class_weight=balanced",STAGES="$S" run_experiment.pbs)
J11=$(qsub -W depend=afterany:$J10 -v DATASET=sciq,$P,RUN=plus_cw,EXTRA_OVERRIDES="train.class_weight=balanced",STAGES="$S" run_experiment.pbs)
J12=$(qsub -W depend=afterany:$J11 -v DATASET=halueval,$P,RUN=plus_cw,EXTRA_OVERRIDES="train.class_weight=balanced",STAGES="$S" run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8 $J9 $J10 $J11 $J12"
# when J12 has finished (CPU only):
python scripts/select_plus.py --runs hs plus_meanrep plus_side plus_ansro plus_cw
python scripts/select_plus.py --f1 --runs hs plus_cw
```

The reference `hs` resolves to `tracklgd` on HaluEval. If a job runs out of memory, resubmit it unchanged (A5) and log the failure.

## 5. Step 5 (later, only on your go-ahead)

1. **Fix the configuration:** one per dataset, by §1 rule 5, written into `docs/final_config_plus.md` with its run name, overrides and validation numbers.
2. **Open the seal:** add `UNSEAL <dataset> <hash>` for each dataset. The hashes are the first 16 hex characters of `ids_sha256` in the sealed files.
3. **Generate the fresh sets:** answers and labels with the same settings. TruthfulQA needs nothing new.
4. **Evaluate once:** TrackLGD+ final, reproduced TrackLGD (A; SciQ also G) and all baselines, on the fresh sets; TruthfulQA on its 5 test folds.
   - Features are computed on the fly, as in `eval_xtest`, so nothing large is stored.
   - Thresholds and calibrators come from validation.
5. **Report:** AUROC (95% CI), F1@0.5 and F1 at the validation threshold, for every method, in one table. The paper comparison uses the rule in paper_targets.md §3.

The fresh-set generation and scoring code (`fresh_gen`, `eval_fresh`) will be written at Step 5, from the fixed configuration. The seal check it must call already exists and is tested.

**A7 (2026-11-06; approved by the user and in force from the same day, before any sampling or stacking result existed). Who decides stacking (lever A) and sampling consistency (lever C).**
- **Conflict:** beat_plan.md §1 decides stacking and lever C "per dataset", but A3 says HaluEval and TruthfulQA take the transferable configuration and may not choose.
- **Rule:** stacking and lever C are decided on TriviaQA and SciQ with the §1 rules (stack vs its best single base; stack_c vs stack; more than one std each).
  - They transfer to HaluEval only if kept on both TriviaQA and SciQ (as A1). Otherwise HaluEval keeps `plus_combo`.
  - TruthfulQA gets no stacking: out-of-fold runs inside its CV folds would cost 125 trainings per configuration, and the code refuses them.
- **Data used:** validation only, as everywhere. No sampling or stacking job had been submitted when this was recorded.

**A8 (2026-11-06; requested by the user and in force from the same day, before any chain 3 result existed (jobs 42210–42214 had been submitted; none had produced output)). Stacking or sampling consistency kept on one dataset only.**
- **Gap in A7:** A7 says what happens when a lever is kept on both TriviaQA and SciQ, but not when it is kept on only one.
- **Rule:** If stacking or sampling consistency is kept on only one of TriviaQA and SciQ, it may be used for that dataset alone under the §1 per-dataset rule, flagged in the final table as a one-dataset choice (as A1 FLAG), and never transferred to HaluEval or TruthfulQA.
- **Data used:** validation only. Recorded before any chain 3 result existed (jobs 42210–42214 had been submitted; none had produced output).

**A9 (2026-11-06; approved by the user and in force from the same day, before any chain 4 result existed (chain 4 not yet submitted)). Stacking decisions follow the chosen answer setup.**
- **Gap:** chain 4 stacks the hs configurations before the label decision (hs vs short) is made, so it was unclear whether an hs stacking result could carry over to a short-answer final configuration.
- **Rule:**
  - The stacking and C decisions that count for a dataset are the ones made on the answer setup the label decision chooses for it.
  - If TriviaQA or SciQ moves to short answers, the hs results of chain 4 stay in run_log as tried configurations but do not decide anything for that dataset. Stacking is then re-run and re-decided on the short base.
  - A7's transfer to HaluEval is decided only once both setups are final, so HaluEval's fold runs wait until then.
- **Data used:** validation only. Recorded before chain 4 was submitted.

**A10 (2026-11-06; new direction from the user, in force from the same day. Recorded after chain 4's results were read and before any code or result of the new method existed).** Novel method for a journal.
- **Goal:** a NOVEL method for a Transactions/Q1 journal, not a reproduction and not a combination of existing methods. Deadline: final sealed test by 2026-11-15; draft to the supervisor by 2026-11-20. The earlier goal (beat the paper by 5% relative on AUROC and F1, lower CI end) is not withdrawn.
- **Steps:**
  1. A literature novelty check (`docs/novelty_check.md`), reported back before any coding.
  2. If the check supports it, "noise- and shortcut-robust detection": a latent-true-label model with one confusion matrix per labeller, learned jointly with the detector and anchored by human labels; an adversarial length head behind a gradient-reversal layer; backbones TrackLGD+ (KEEP options) and a linear probe, plus the chain 3 consistency features and the chain 4 out-of-fold predictions.
  3. Ablations of each part, and baselines under the same protocol: TrackLGD (reproduced), SAPLMA, HaloScope, linear probes, Semantic Entropy Probes.
- **Rules added:**
  - Never use the same model as labeller and detector.
  - The user's human labels are the ground truth for any label-accuracy claim.
  - Report plain AND length-controlled AUROC.
- **Rules kept:** all earlier rules (sealed fresh test once per dataset; decisions on validation only; 5 seeds, mean ± std, 95% CI; log everything).
- **Open points raised when recording (need the user's decision; nothing changed yet):**
  - The `judge` and `strict_judge` labellers grade with the detector's own LLM (`src/data/relabel.py` `_judge` → `load_llm(cfg)` = Mistral-7B). TruthfulQA's primary labels are `strict_judge`. Under the new rule they may not label a Mistral-7B detector's data.
  - `vote` is a deterministic majority of `judge`, `strict_judge` and `bleurt_diff`, so it is not an independent labeller.

**A11 (2026-11-06; the user's decisions D1–D6 on A10's open points, in force from the same day; recorded before any code or result of the new method).**
- **D1 (labellers):** no new judge model. TriviaQA/SciQ: fuzzy, match_or_rouge, rouge_diff, bleurt. TruthfulQA: bleurt, bleurt_diff, rouge. The correlated-labeller limitation is reported.
- **D2 (TruthfulQA evaluation labels):** the allowed labeller with the lowest error on the evaluation half (D3) of the user's TruthfulQA human labels, decided by that rule once the labels are imported. strict_judge and judge are not used.
- **D3 (human-label split):** each human-label file is split once, now, seeded: 50% anchors the noise model, 50% measures label accuracy only. The split ids are recorded in `docs/manual_labels/human_split.json`.
- **D4 (fresh-test labels):**
  - Primary: one fixed automatic labeller per dataset, the same for all methods.
  - Secondary, pre-declared: before the seal is opened, 50 fresh-test answers each for TriviaQA and SciQ are exported for the user to label blind, without any score. Results on that human subset are reported as a secondary evaluation.
- **D5 (disk):** fresh test one dataset at a time (extract, evaluate, delete). The user is asked before each deletion.
- **D6 (method):** the length-conditioned version: length-dependent labeller noise, plus conditional length removal within latent-label classes.

**A12 (2026-11-06; from the user, in force from the same day; recorded 2026-11-06 23:59 IST, before any N1 or N2 result was read. N1 had already started: job 42327 (TriviaQA hs, began 23:58:32) had written fuzzy.json, match_or_rouge.json and rouge_diff.json (23:58:37–41). None of them has been opened, and no N2 code or run exists).** Labeller families.
- **Primary configuration:** the latent-label model uses `FamilyNoise`. For TriviaQA and SciQ, {fuzzy, match_or_rouge, rouge_diff} form one family (one joint, length-dependent distribution over their 8 label patterns) and bleurt is a family of its own.
- **Ablation:** the per-labeller model (`LabellerNoise`, D6 as first specified) is reported as an ablation, next to the other A10 ablations (noise model off; length-dependent noise off; adversary conditional / marginal / off).
- **Reason:** grouping by mechanism (lexical overlap with the same references vs a learned metric). It was fixed from the synthetic test (`scripts/test_robust_synthetic.py`: per-labeller rate error 0.44 vs 0.13 with families when two labellers are near-copies), not from any real label or result.
- **rouge_diff stays in.** Flag: TriviaQA and SciQ have no incorrect references, so rouge_diff is "hallucination iff ROUGE-L with every gold answer is 0", a very lenient labeller.
- **TruthfulQA grouping (added by the user 2026-11-07 00:02 IST, before any TruthfulQA result; N1's TruthfulQA jobs had not run and no TruthfulQA label file had been written since 2026-11-01):** {bleurt, bleurt_diff} form one family (same BLEURT-20 model) and {rouge_diff} is its own family. The per-labeller model is the ablation, as for TriviaQA and SciQ.
- **HaluEval:** no noise model (single labeller: the dataset's provided labels).

**A15 (2026-11-16; from the user and the supervisor, in force from 2026-11-16 23:15 IST; recorded before any A15 run or result).** New goal: beat TrackLGD on TriviaQA (priority 1) and TruthfulQA (priority 2). Report to the supervisor on Thursday 19 November.
- **Earlier results stay as reported:** every final result of 2026-11-13 (docs/final_results.md) stays exactly as reported and is not re-scored or replaced.
- **TriviaQA data:**
  - a new sealed fresh test set, **fresh2** (1,000 questions never used or drawn for anything);
  - training enlarged with a 5,000-question pool (4,500 train + 500 validation), short answers, fuzzy labels.
- **TruthfulQA:** an independent judge labeller from another model family (Qwen2.5-7B-Instruct), adopted only by rule A15.7.
- **Rules carried over:** decisions on validation only; fresh2 scored once per configuration; everything logged; one GPU job at a time.
- **Full rules, configurations and cuts:** beat_plan.md §15.

**A16 (2026-11-17; from the user and the supervisor; recorded at 13:30 IST, before any A16 answer, feature, run or result).** New goal: a data-scaling experiment on TriviaQA, aiming to beat the paper's 0.931 AUROC.
- **Earlier results stay as reported:** every result of 2026-11-13 (final_results.md) and of A15 (final_results_a15.json) stays exactly as reported.
- **TriviaQA data:**
  - a third sealed fresh test set, **fresh3** (1,000 never-used questions, drawn from the rc train files; sha16 0c3d5b03cad1d7c3);
  - a nested training pool (one 2,000-question validation set; train 10k ⊂ 20k ⊂ 40k), short answers, fuzzy labels;
  - COMPACT features: the answer tokens only, plus the one token before them (as the answer-only graph uses); pooled_last for SAPLMA.
- **Models:** TrackLGD with the answer-only graph, the noise model fam on it, and SAPLMA.
- **TruthfulQA:** no further work. No legitimate improvement exists that does not change labels for score (beat_plan §16.6).
- **Full rules, disk and time plan, chains:** beat_plan.md §16.

**A16b (2026-11-18 02:22 IST; recorded by the user in beat_plan.md §16 "A16b", before any A16 answer, feature, run or result).** One secondary, descriptive comparison is added; the strict claim stays primary.
- **Primary, unchanged:** fresh3 AUROC 95% CI lower end above 0.9308 (A16.4 rule 4).
- **Secondary, descriptive:** the final configuration's fresh3 seed-mean AUROC against the paper's 0.931, with its 95% bootstrap CI and the share of bootstrap draws above 0.931. It is descriptive because the paper reports no test-set interval.

**A16c (2026-11-18, ~10:30 IST; engineering change only, no change to the method).** Another user held about 27.5 GB of our fixed slice, leaving about 12.6 GiB, so Mistral-7B could not load.
- **Change:** an option `llm.offload_gpu_gib=8` loads it with accelerate CPU offload:
  - 8 GiB of weights stay on the GPU;
  - the remaining 14 layers, norm and lm_head are held in CPU RAM and copied unchanged to the GPU before each forward, where they run.
- **Expected effect:** the same answers and features as the all-GPU load (same kernels, shapes, dtypes and random stream), only slower. W1 takes about 5–8 h instead of 1.5 h, so it gets a 16 h walltime.
- **Verification:** this is checked on GPU before any A16 answer is generated (stage `offload_check`):
  - 64 replayed pool5k answers must match exactly;
  - 10 pool5k feature files must be bit-identical.
- **Details:** beat_plan.md §16 "A16c".

**A16c addendum and A16d (2026-11-19, before any 20k result; fresh3 unread).**
- **A16c as run:** forced offload (`llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000`).
  - Answers 1–4,512 were made at generation batch 16; answers 4,513–22,000 at batch 64.
  - The batch-64 answers come from the same distribution, but are not the same samples batch 16 would give.
  - The offload check passed (64 answers, 10 feature files; 0 differences).
- **40k cut (O3).** A later 40k would need its own new sealed test set, never fresh3.
  - User's reason: disk and no admin.
  - At 09:19, 568 GiB were free, so the cut rests on time (submission 20 Nov).
- **F20k dropped for time.** F tied G at 5k and at 10k, so 20k trains G20k and SAPLMA20k only.
- **Rule 1:** the tie tolerance is the leader's reported seed std.
- **Scored once on fresh3:** G10k, F10k, G20k, SP10k, SP20k, plus A15's G5k, F5k and SP5k.
- **10k validation:** G10k 0.9035 ± 0.0018, F10k 0.9038 ± 0.0022, SAPLMA10k 0.8766. Details: beat_plan.md §16 A16c addendum, A16d, A16.11.

**A16e (2026-11-19 ~09:35 IST, user; before any 20k or 40k result; fresh3 unread).**
- **40k is reinstated** (rule 2: 568 GiB free; the user approves about 17 h of GPU time). F40k is not trained.
- **Rule-1 candidates:** G10k, F10k, G20k, G40k.
- **fresh3 also scores G40k and SAPLMA40k.** fresh3 stays sealed until their validation results exist.
- **Rule-1 tie tolerance:** the leader's reported std, confirmed.
- Details: beat_plan.md §16 A16e, A16.12.

**A16f (2026-11-19 ~21:00 IST; engineering fix before any valid 20k/40k result; fresh3 unread).**
- **Cause:** two empty answers (one in t20k_add, one in t40k_add) gave 0-node answer-only graphs, so the loss went NaN and G20k / G40k trained on NaN.
- **Fix:** an empty answer now keeps the token before the answer as a single node. Every sample with an answer token is unchanged (7,600 real samples checked, 0 differ), so G10k / F10k / SP10k and A15 stay valid. It also covers fresh3 and A15's G5k / F5k.
- **NaN guards:** training now stops at the first non-finite loss, and prediction refuses non-finite scores.
- G20k and G40k are retrained from scratch.
- Rerun options and timings: beat_plan.md §16 A16f, A16.13.

**A16g (2026-11-19 ~22:15 IST, user; before any valid 20k/40k result; time only).**
- **G20k** is excluded from rule 1 and from fresh3. It is trained after the fresh3 scoring, for the validation scaling curve only, and is never eligible as final.
- **fresh3 opens** once G40k and SAPLMA40k validation exist.
- **Rule-1 candidates:** G10k, F10k, G40k.
- **Scored on fresh3:** G10k, F10k, G40k, SP10k, SP20k, SP40k, plus A15's G5k, F5k and SP5k.
- **Unattended run:** scripts/a16_fresh3_waiter.sh (stops at the first error). Details: beat_plan.md §16 A16g.

**A17 and A18 (2026-11-20 ~10:00 IST, user; recorded before any A17/A18 result; until Monday 23 Nov 09:00).** Improve SciQ and TruthfulQA honestly with what worked on TriviaQA.
- **A17, SciQ data scaling:**
  - 9,558 never-used SciQ questions → a new sealed SciQ test set `fresh_a17` (1,000; sha16 f75f640dee4e65b6), one validation set (1,000) and nested training blocks 5k ⊂ 7k5;
  - answer-only graph G and SAPLMA at each size, 5 seeds, pinned 4 × 4;
  - same fuzzy labels as the TrackLGD+ final; forced offload, batch 64.
  - The first SciQ fresh set is descriptive only.
- **A18, transfer from TriviaQA G40k:**
  - (a) zero-shot;
  - (b) fine-tuned from G40k: TruthfulQA on its CV train folds, SciQ on the A17 7k5 block.
  - SciQ: ZS and FT join rule 1 (in-domain G preferred among ties).
  - TruthfulQA: exactly ZS and FT are declared now, scored once on the already-opened CV test folds, and both reported, good or bad.
- **Rules:** validation-only decisions; sealed sets opened once through UNSEAL; NaN guards and the empty-answer fix on.
- **Claude's addition:** the 13 Nov SciQ configurations are also scored descriptively on fresh_a17, so old vs new is measured on the same questions.
- **Expected (written before results):**
  - SciQ: +0.03 to +0.08 AUROC over 0.720;
  - TruthfulQA: ZS 0.55–0.68, FT 0.70–0.75;
  - the paper level is not expected on either dataset.
- **Details:** beat_plan.md §17.
