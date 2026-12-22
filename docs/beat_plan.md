# Beat plan: paper × 1.05 on every dataset (written 2026-11-05)

**Targets** (paper_targets.md §5, Mistral-7B): AUROC ≥ 0.956 / 0.977 / 0.954 / 0.992 and F1 ≥ 0.879 / 0.875 / 0.873 / 0.958 for TruthfulQA / TriviaQA / SciQ / HaluEval. "Beaten" = the lower end of the 95% CI on the sealed fresh test is above the target.

**Expectation, stated before any result** (ceiling_analysis.md): with the current labels, TriviaQA, SciQ and TruthfulQA cannot reach the AUROC targets even with a perfect detector of real hallucinations. TruthfulQA's F1 target is far out of reach. HaluEval is the only dataset where both targets look reachable. Levers are ordered so that the ones that raise the ceiling (answers, labels) come first.

## 0. Rules (from your message; enforced in code where possible)

1. **Sealed sets:** the fresh test sets and TruthfulQA's CV test folds stay sealed (`src/plus/protocol.py`). Each final configuration is tested once. The old test splits and extra pools stay closed.
2. **No test data in any choice.**
3. **Labels** change only if the new labeler is **more accurate** than the current one on a **new blind manual sample**: 100 answers per setup, drawn on 2026-11-05 before any labeler output was seen (`docs/manual_labels/*_TODO.json`, train + val ids only). Label accuracy, with its Wilson CI, is reported next to every result.
4. **Same setup everywhere:** a change of answers, prompt or LLM is applied identically to the fresh sets, and reproduced TrackLGD plus all baselines are re-run under it.
5. **Logging:** every configuration goes in docs/run_log.md, and each dataset's count of configurations tried goes in the final table.
6. **Seeds:** the same 5 seeds, mean ± std, 95% CIs.

## 1. Decision rules per lever (declared now, before their results)

| Lever | Decision | Data used |
|---|---|---|
| **B. Answer setup** (hs → short), per dataset | Adopt short if (i) it matches the paper's answer format (Table 7: 38 tokens in total → a few words; short is median 9–10 words) **and** (ii) its labels on the new 100-answer blind sample have **no more errors** than the current hs labels on their own new 100-answer sample. **Never by validation AUROC**, because different answers define different tasks. | manual samples only |
| **D. Labeler** | Accept a new labeler only if, on the same new blind sample, it makes strictly fewer errors than the current labeler, and it is not worse on either class's error rate by more than 1 answer. | manual samples only |
| **A. Model-side options** (TrackLGD+, chain 2/3) | Gate A1 (improvement_plan.md): KEEP = wins (> 1 std, val AUROC) on both TriviaQA and SciQ; HaluEval no-loss check. | validation |
| **A. Stacking** | A meta-learner (logistic regression) is fitted on **out-of-fold train** predictions of the base detectors. Per dataset, keep it if its val AUROC beats the best single base detector by more than one std; otherwise use the best single detector. | train (out-of-fold) + validation |
| **C. Sampling consistency** | Added as features to the stacking meta-learner. Per dataset, keep them if stacking with C beats stacking without C by more than one std. | validation |
| **F. More data** | Keep if val AUROC beats the same configuration without it by more than one std; reported as a deviation from the paper's 700 training questions. | validation |
| **E. Another LLM** | Not planned: no disk, see §3. Switching LLM changes the targets (paper_targets.md §5) and is decided by feasibility, never by comparing scores across LLMs. | – |
| **Final configuration** per dataset | The highest validation metric among the kept options. A win by one std or less is a tie, and a tie goes to the simpler configuration. TruthfulQA and HaluEval take the transferable configuration (A3). One-dataset choices are flagged. | validation |
| **F1 threshold** | Max-F1 threshold on validation, applied unchanged to the fresh test. | validation |

## 2. Levers, ordered by expected gain per GPU hour

| Order | Lever | Expected gain | GPU h (development + final) | Disk | Status |
|---|---|---|---|---|---|
| 1 | **Step 0**: finish chain 2 at 4 × 4 | ≤ +0.01 | ~6 | ~0.35 GB | **chain below** |
| 2 | **B + D, labels**: blind checks of the 5 new samples (me, CPU), then the answer-setup decision | raises the ceiling | 0 | 0 | samples drawn; I label next, before any short-answer candidate result |
| 3 | **B, short answers** (TriviaQA, SciQ): `plus_feats` + probes + TrackLGD+ candidates on the existing short caches | TriviaQA +0.05–0.06, SciQ +0.02 | ~0.3 per probes job + 0.5 per candidate | **~1.1 GB pooled; needs the cleanup in §3** | next chain, if rule B passes |
| 4 | **C, sampling**: K = 10 sampled answers per train/val question, fuzzy agreement + cluster entropy features | +0.02–0.05 combined | ~0.75 per dataset, + 0.75 at the final | ~20 MB text | code next |
| 5 | **A, stacking** (out-of-fold TrackLGD + probes + signals + C) | +0.01–0.02 | TrackLGD 5-fold out-of-fold ≈ 2.5 per dataset | ~0.15 GB | code next |
| 6 | **F, more data**: pooled-only features for the extra pool (probes / stacking only; the graph needs full features) | +0.01–0.02 | ~0.5 per dataset | ~0.5 GB per dataset pooled | after 3–5 |
| 7 | TruthfulQA short re-extraction (compact: answer-pooled states only) | unknown; short labels had 0/40 errors | ~0.3 | ~0.45 GB | after its blind check (sample s3105) |
| 8 | E, Llama3-8B | unknown | ~3 per dataset | ≥ 16 GB model + caches | **blocked** by disk |

## 3. Disk and compute

- **Free space:** **1.7 GB on 2026-11-05** (down from 8.7 GB; the disk is shared and 100% full).
- **Full per-token features:** 15–18 GB per dataset per setup, so new setups use compact storage:
  - pooled states (last token + answer mean, 32 layers, fp16): ≈ 0.26 GB per 1,000 answers each;
  - signals: < 1 MB;
  - sampled answers: text only.
- **TrackLGD on a new setup** needs per-token features. It is possible only where they already exist: hs, short TriviaQA / SciQ, and HaluEval.
- **Space you could free** (your decision; nothing is deleted by me):
  - **`last.pt` files in finished runs (≈ 1.8 GB).** They exist only to resume a crashed run; every one of these runs has `done.json`. Command (lists each file before deleting it):
    ```bash
    cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
    find outputs -name last.pt | while read f; do d=$(dirname "$f"); [ -f "$d/done.json" ] && echo "rm $f" && rm "$f"; done
    df -h /Data4 | tail -1
    ```
  - **BLEURT-20 (2.2 GB):** needed only to re-run BLEURT / vote labels on new answers, and re-downloadable.
  - **hs features (51 GB):** only if the answer-setup decision (lever B) moves **all** datasets off hs. Their predictions stay in `outputs/`.
- **Compute:** one job at a time on one 40 GB MIG slice shared with another user (25.6 GB in use at the time of the out-of-memory errors). Every run in this phase uses micro-batches 4 × 4, except TriviaQA's 8 × 2.

## 4. Chain 0 (Step 0: finish chain 2 at 4 × 4)

**Contents:** 10 jobs, about 6 h, about 0.35 GB.
- The SciQ and HaluEval references are retrained at 4 × 4 (`plus_ref`).
- The failed or never-submitted chain 2 runs: `plus_side` on SciQ / HaluEval, and `plus_ansro` / `plus_cw` on all three.
- `plus_meanrep` is not rerun: it was dropped on TriviaQA (A6).

Batch settings come from the pinned config. No device variables.

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
S="train eval_val"
SIDE="model.side_features=signals5"
ANSRO="model.readout_scope=answer"
CW="train.class_weight=balanced"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 0.5 GB free
J1=$(qsub -v DATASET=sciq,$P,RUN=plus_ref,STAGES="$S" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=halueval,$P,RUN=plus_ref,STAGES="$S" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=sciq,$P,RUN=plus_side,EXTRA_OVERRIDES="$SIDE",STAGES="$S" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=halueval,$P,RUN=plus_side,EXTRA_OVERRIDES="$SIDE",STAGES="$S" run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=triviaqa,$P,RUN=plus_ansro,EXTRA_OVERRIDES="$ANSRO",STAGES="$S" run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=sciq,$P,RUN=plus_ansro,EXTRA_OVERRIDES="$ANSRO",STAGES="$S" run_experiment.pbs)
J7=$(qsub -W depend=afterany:$J6 -v DATASET=halueval,$P,RUN=plus_ansro,EXTRA_OVERRIDES="$ANSRO",STAGES="$S" run_experiment.pbs)
J8=$(qsub -W depend=afterany:$J7 -v DATASET=triviaqa,$P,RUN=plus_cw,EXTRA_OVERRIDES="$CW",STAGES="$S" run_experiment.pbs)
J9=$(qsub -W depend=afterany:$J8 -v DATASET=sciq,$P,RUN=plus_cw,EXTRA_OVERRIDES="$CW",STAGES="$S" run_experiment.pbs)
J10=$(qsub -W depend=afterany:$J9 -v DATASET=halueval,$P,RUN=plus_cw,EXTRA_OVERRIDES="$CW",STAGES="$S" run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8 $J9 $J10"
```

**After it finishes,** I read the results (CPU) with:
- `python scripts/select_plus.py --runs ref plus_side plus_ansro plus_cw`
- `python scripts/select_plus.py --f1 --runs ref plus_cw`

**Notes:**
- **Failed run folders:** the SciQ / HaluEval folders of the failed jobs hold only a `config.json` and `train.log` (no checkpoint), so the new runs start clean under the same names.
- **TriviaQA memory:** TriviaQA stays at 8 × 2 (A5/A6). If it runs out of memory on the shared slice, it gets resubmitted unchanged and logged.

## 5. What happens after chain 0

1. **Blind labels (CPU):** I label the five blind samples from question, answer and gold only. Then the labelers are scored, and the setup and label decisions are made by rules B and D. All of this happens before any short-answer candidate is trained.
2. **Code for the next levers,** with a chain each: short-answer baselines and candidates (lever 3, after the disk cleanup), sampling (lever 4), stacking with out-of-fold predictions (lever 5).
3. **Step 5,** only when you say so: fix the configurations in docs/final_config_plus.md, generate the fresh sets' answers and labels with exactly that setup, evaluate once, and build the final table (method / reproduced TrackLGD / baselines / targets, with 95% CIs, label accuracy and the number of configurations tried).

## 6. After chain 0 (2026-11-05)

**Gate results** (A1/A2; run_log.md):
- **`plus_ansro`: KEEP.** TriviaQA +0.034 (one std 0.023); SciQ +0.0243 (one std 0.0242, a marginal win); HaluEval passes.
- **`plus_side`: drop** (ties on both).
- **`plus_cw`: drop** (AUROC and F1@0.5 ties; identical to R on HaluEval, where the training labels are 50/50).

**Labels:** the five blind samples are exported for you as CSVs (`docs/manual_labels/to_label/`, with INSTRUCTIONS.md). My second-annotator labels are written and hashed (`docs/manual_labels/annotator_claude/`, sha256 in run_log.md). No short-answer model is trained until your labels are in and the rule B/D decisions are made.

**HaluEval policy for the remaining singles** (declared now): an option runs on HaluEval only if it wins on TriviaQA or SciQ. One that ties or loses on both is dropped under A1 whatever HaluEval shows, so its HaluEval run would decide nothing.

### Chain 1 (10 jobs, ≈ 5.5 h, ≈ 1.3 GB)

- **The remaining single options on the hs setup**, TriviaQA and SciQ, each against R:
  - length-balanced sampling;
  - label smoothing 0.1;
  - symmetric cross-entropy (α 0.1, β 1.0);
  - the graph built on answer tokens only.
- **Signals and pooled states for the short-answer caches:** feature computation only, with no training and no probes, so the short-answer chain can start as soon as the label decision is made.

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
PS=EXP=plus_short
S="train eval_val"
LENBAL="train.sampler=length_balanced"
LS="train.label_smoothing=0.1"
SCE="train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
ANSG="graph.token_scope=answer"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 5 GB free (pooled arrays ~1.1 GB + 3 GB margin)
J1=$(qsub -v DATASET=triviaqa,$P,RUN=plus_lenbal,EXTRA_OVERRIDES="$LENBAL",STAGES="$S" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=sciq,$P,RUN=plus_lenbal,EXTRA_OVERRIDES="$LENBAL",STAGES="$S" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=triviaqa,$P,RUN=plus_ls,EXTRA_OVERRIDES="$LS",STAGES="$S" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=sciq,$P,RUN=plus_ls,EXTRA_OVERRIDES="$LS",STAGES="$S" run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=triviaqa,$P,RUN=plus_sce,EXTRA_OVERRIDES="$SCE",STAGES="$S" run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=sciq,$P,RUN=plus_sce,EXTRA_OVERRIDES="$SCE",STAGES="$S" run_experiment.pbs)
J7=$(qsub -W depend=afterany:$J6 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",STAGES="$S" run_experiment.pbs)
J8=$(qsub -W depend=afterany:$J7 -v DATASET=sciq,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",STAGES="$S" run_experiment.pbs)
J9=$(qsub -W depend=afterany:$J8 -v DATASET=triviaqa,$PS,STAGES=plus_feats run_experiment.pbs)
J10=$(qsub -W depend=afterany:$J9 -v DATASET=sciq,$PS,STAGES=plus_feats run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8 $J9 $J10"
```

**Settings:** batch settings come from the pinned config (TriviaQA 8 × 2, SciQ 4 × 4). `plus_short.yaml` reproduces exactly the settings the short caches were built with; I checked on CPU that the rebuilt token sequences match the cached features.

**After it finishes,** I read (CPU) `python scripts/select_plus.py --datasets triviaqa sciq --runs ref plus_lenbal plus_ls plus_sce plus_ansgraph`. Then the next chain holds the HaluEval checks of options with a win, the combination with `plus_ansro`, and, once your labels are in, the short-answer chain.

## 7. After chain 1 (2026-11-06)

**Gate results** (A1, val AUROC vs R; run_log.md):

| Option | TriviaQA (R 0.7465 ± 0.0107) | SciQ (R 0.7043 ± 0.0242) | Verdict |
|---|---|---|---|
| `plus_lenbal` | 0.7355, **loss** | 0.6910, tie | **drop** |
| `plus_ls` | 0.7494, tie | 0.7111, tie | **drop** |
| `plus_sce` | 0.7721, **win** (+0.026) | 0.7653, **win** (+0.061) | **KEEP**, provisional on the HaluEval check |
| `plus_ansgraph` | 0.7887, **win** (+0.042) | 0.7335, **win** (+0.029) | **KEEP**, provisional on the HaluEval check |

No FLAG. Both new KEEPs have a low F1@0.5 on one dataset (sce TriviaQA 0.21, ansgraph SciQ 0.15): their scores are shifted, not worse ranked. The final F1 uses the val max-F1 threshold (§1), where both beat R.

**`plus_ansro` inside `plus_ansgraph`:** with `graph.token_scope=answer` every node is an answer token, so `answer_mask` is all true and `readout_scope=answer` changes nothing (`graph_dataset.graph_item`). The combination of the three KEEPs is therefore the model ansgraph + sce. It is run with all three settings, so its config states every kept option.

### Rules for chain 2 (declared before its results)

1. **HaluEval no-loss check** (A1) for `plus_sce` and `plus_ansgraph`. An option that fails it is dropped.
2. **`plus_combo`** = ansro + ansgraph + sce, run on TriviaQA, SciQ and HaluEval. It is the transfer configuration for TruthfulQA and HaluEval (A3) only if both sce and ansgraph pass their check and the combo passes its own. If one of them fails, the transfer configuration is the passing KEEPs alone (ansro + the passing one), in a later chain.
3. **Best hs configuration** for TriviaQA and SciQ: the highest val AUROC among R, ansro, sce, ansgraph and combo. A margin of one std or less is a tie, and a tie goes to the configuration with fewer options (combo counts as two: ansgraph + sce). This is provisional: the short answers, sampling and stacking levers come after it.
4. **No partial combinations** (e.g. ansro + sce) are run, so the count of configurations stays small. One may be added only by a dated amendment before its result.
5. **TruthfulQA CV waits** for the label decision. Its answer setup may change (lever 7), and its 5 folds × 5 seeds would have to be redone.

### Chain 2 (5 jobs, ≈ 2 h, ≈ 0.15 GB)

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
S="train eval_val"
SCE="train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
ANSG="graph.token_scope=answer"
COMBO="model.readout_scope=answer graph.token_scope=answer train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 3 GB free
J1=$(qsub -v DATASET=halueval,$P,RUN=plus_sce,EXTRA_OVERRIDES="$SCE",STAGES="$S" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=halueval,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",STAGES="$S" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=triviaqa,$P,RUN=plus_combo,EXTRA_OVERRIDES="$COMBO",STAGES="$S" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=sciq,$P,RUN=plus_combo,EXTRA_OVERRIDES="$COMBO",STAGES="$S" run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=halueval,$P,RUN=plus_combo,EXTRA_OVERRIDES="$COMBO",STAGES="$S" run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5"
```

Checked on CPU (2026-11-06): all five resolve to protocol plus with the pinned batch settings (TriviaQA 8 × 2, SciQ / HaluEval 4 × 4) and the intended loss, graph scope and readout; none of the run folders exists yet. No short-answer training is in this chain.

**After it finishes,** I read (CPU) `python scripts/select_plus.py --runs ref plus_ansro plus_sce plus_ansgraph plus_combo`.

## 8. After chain 2 (2026-11-06)

- **HaluEval checks:** sce passes marginally (length-controlled −0.0142 against a tolerance of 0.0145, set by its own large std); ansgraph passes (+0.007); combo passes (+0.003).
- **KEEP:** ansro, sce, ansgraph. Nothing dropped.
- **Transfer configuration (rule 2):** `plus_combo` for TruthfulQA and HaluEval.
- **Best hs configuration (rule 3, provisional):** TriviaQA `plus_ansgraph` (0.7887 ± 0.0082), SciQ `plus_sce` (0.7653 ± 0.0141). They differ, which rule 3 allows because both options are KEEP (neither is a one-dataset FLAG).
- **Gap to target:** both remain far below the AUROC targets (TriviaQA 0.977, SciQ 0.954), in line with the label ceiling (ceiling_analysis.md). The next gains have to come from the answer/label levers (B, D) and from sampling and stacking (C, A).
- **No new GPU chain** until the five label files are imported; the next step is the label scoring (INSTRUCTIONS.md), then rule B/D, then the short-answer chain.

## 9. Code for levers C (sampling) and A (stacking), 2026-11-06

Written and checked on CPU only; nothing has run on real data. Both work on either answer setup: every setting comes from the experiment config (`plus_base.yaml` = hs, `plus_short.yaml` = short), so a switch to short answers needs only `EXP=plus_short` and the short base run.

### Design (fixed now, before any result)

**Lever C, `src/plus/sampling.py`.**
- **Samples:** k = 10 per development question (train + val; TruthfulQA: all 817, since each is a training question in 4 of its 5 folds). Never the old test split, never the fresh sets (`--pool fresh` goes through `require_unsealed`).
- **Settings:** each setup's own prompt, cleaning and sampling settings (T 0.6, top-k 50, top-p 0.9: the distribution the judged answer was drawn from; the caches don't store these, but no config overrides the defaults). Seed 20261106 + crc32 of each batch's first id.
- **Features (label-free; gold answers never read):** c_agree (share of samples equivalent to the judged answer), c_rouge (mean ROUGE-L to it), c_entropy (discrete semantic entropy over sample clusters), c_nclusters, c_pair_rouge.
- **Equivalence:** a lexical stand-in for the NLI model of Farquhar et al. (2024). No NLI model is on disk, and none may be downloaded; this is a deviation. Each answer's content stems minus the question's; equivalent if the smaller set is inside the larger or Jaccard ≥ 0.6. The threshold was set on hand-written pairs only ("reducing agents" vs "oxidizing agents" and "United States Army" vs "Navy" must differ; "Noble" vs "Richard Noble" must match). No data was used.

**Lever A, `src/plus/stack.py` + out-of-fold TrackLGD runs.**
- **Folds:** 5 fixed, label-stratified folds of TRAIN (`protocol.oof_folds`, seed 7). A fold run trains on 4/5 of train, picks its checkpoint on validation exactly as every other run does, and predicts only its held-out fold (`oof_predictions.csv`). Validation and test never enter a fold.
- **Bases:** TrackLGD (the dataset's chosen run and its 5 fold runs, 5 seeds each; seed s of the stack uses seed s throughout), signals_lr (five token signals), linear_mean (answer-mean state; layer from {4, 8, …, 32} and C from {0.01, 0.1, 1}, chosen by a nested 3-fold CV inside each training fold, never on validation).
- **Meta-learner:** logistic regression with C fixed at 1.0 on the bases' logits (stack), plus the five consistency features (stack_c), fitted on out-of-fold train predictions. Nothing is tuned on validation.
- **Checks in code:** the stack refuses if any fold run is missing, was trained on another fold, or differs from the base run in any model/train/graph/feature/label/answer setting.

**Decisions** (§1, unchanged): stacking is kept if stack beats the best of its own single bases by more than one std. Lever C is kept if stack_c beats stack by more than one std. Note that linear_mean inside the stack is chosen without validation, so it will usually score below `probes.py`'s linear_mean, whose layer and C were picked on validation.

**Amendment A7 (approved by the user on 2026-11-06; in force from 2026-11-06, before any sampling or stacking result existed):** §1 decides stacking and C "per dataset", but A3 says HaluEval and TruthfulQA take the transferable configuration and may not choose. Proposal: stacking and C are decided on TriviaQA and SciQ. They transfer to HaluEval only if kept on both (as A1); otherwise HaluEval keeps `plus_combo`. TruthfulQA gets no stacking (out-of-fold runs inside its CV folds would cost 125 trainings per configuration; refused in code).

**Amendment A8 (requested by the user on 2026-11-06; in force from 2026-11-06, before any chain 3 result existed (jobs 42210–42214 had been submitted; none had produced output)):** If stacking or sampling consistency is kept on only one of TriviaQA and SciQ, it may be used for that dataset alone under the §1 per-dataset rule, flagged in the final table as a one-dataset choice (as A1 FLAG), and never transferred to HaluEval or TruthfulQA.

### Cost estimates

| Step | GPU time | Disk |
|---|---|---|
| Sampling, hs (TriviaQA, SciQ, HaluEval), per dataset: 8,500 answers × 64 tokens | ≈ 40 min | ≈ 3 MB |
| Sampling, short (TriviaQA, SciQ), per dataset: 32 tokens | ≈ 20 min | ≈ 1 MB |
| Out-of-fold TrackLGD, per dataset: 5 folds × 5 seeds at 4/5 data ≈ 4 × the base run | TriviaQA ansgraph ≈ 1.3 h; SciQ sce ≈ 2.7 h; HaluEval combo ≈ 1.3 h; short runs: probably less (shorter sequences) | ≈ 140 MB |
| Stack stage (CPU inside the job; ≈ 480 small logistic regressions) | ≈ 10 min | ≈ 50 MB |
| Step 5, per dataset: sampling on the 1,000 fresh questions (no extra training) | ≈ 45 min hs / 25 min short | ≈ 4 MB |

### Chain 3: sampling only (5 jobs, ≈ 2.7 h, < 20 MB; no training)

Label-free and needed whichever setup wins, so it can run before your labels are in. J4–J5 generate short-answer samples (generation only, no training); drop them if you want nothing on short answers yet.

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
PS=EXP=plus_short
C="sample consistency"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 2 GB free
J1=$(qsub -v DATASET=triviaqa,$P,STAGES="$C" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=sciq,$P,STAGES="$C" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=halueval,$P,STAGES="$C" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=triviaqa,$PS,STAGES="$C" run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=sciq,$PS,STAGES="$C" run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5"
```

### Stacking chain (template; submitted only after the setup decision)

One job per fold, so no job comes near the 4 h walltime. EXTRA_OVERRIDES must be the base run's own; the stack stage refuses otherwise. Shown for hs TriviaQA (base `plus_ansgraph`); SciQ is the same with `RUN=plus_sce` and the sce overrides.

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
ANSG="graph.token_scope=answer"
# ---- chain ----
cd "$PROJ"
J1=$(qsub -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=0,STAGES=train run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=1,STAGES=train run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=2,STAGES=train run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=3,STAGES=train run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=4,STAGES=train run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=triviaqa,$P,STACK_BASE=plus_ansgraph,STAGES=stack run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5 $J6"
```

**CPU checks done (2026-11-06):**
- Equivalence unit tests.
- Development ids for all 6 dataset/setup pairs: 850 each (TruthfulQA 817), all with a judged answer, and none in the old test split or the fresh sets.
- Folds: stratified, disjoint, deterministic, validation unchanged.
- The fold loaders and the out-of-fold prediction path, run with an untrained model on 6 items.
- Normal runs: splits unchanged (700/150/0) and config hashes unchanged.
- The full sampling-features → stacking pipeline on a synthetic cache in the scratchpad (synthetic labels; no real validation data scored).
- Refusals: a mismatched or missing fold run, `--pool fresh` (sealed), TruthfulQA stacking, and fold runs inside the CV folds. The fresh-set access log is untouched.

## 10. After chain 3: stacking chain on hs (2026-11-06)

Chain 3 is done and checked (run_log.md): samples and consistency features exist for all five dataset/setup pairs, none from test or fresh ids.

**Which setup.** The §9 template said "submitted only after the setup decision". Your labels are not imported yet, and no short-answer training may start, so chain 4 stacks the **hs** best configurations (§8): TriviaQA `plus_ansgraph`, SciQ `plus_sce`. This chain trains only on hs.

**Amendment A9 (approved by the user on 2026-11-06; in force from 2026-11-06, before any chain 4 result existed (chain 4 not yet submitted)):**
- The stacking and C decisions that count for a dataset are the ones made on the answer setup the label decision chooses for it.
- If TriviaQA or SciQ moves to short answers, the hs results of chain 4 stay in run_log as tried configurations but do not decide anything for that dataset. Stacking is then re-run and re-decided on the short base.
- A7's transfer to HaluEval is decided only once both setups are final, so HaluEval's fold runs wait until then.
- Reason: without A9 it was unclear whether an hs stacking result could carry over to a short-answer final configuration.

**Decisions (§1, §9, A7, A8; unchanged):**
- Per dataset, `stack` is kept if it beats its best single base (TrackLGD, signals_lr, linear_mean) by more than one std. C is kept if `stack_c` beats `stack` by more than one std.
- Both are decided on TriviaQA and SciQ. A kept-on-both result transfers to HaluEval (A7). A kept-on-one result is used for that dataset only, flagged, never transferred (A8). TruthfulQA gets no stacking.
- Counts: each stack run adds 2 configurations (stack, stack_c) to its dataset.

### Chain 4 (12 jobs, ≈ 4.3 h GPU, ≈ 0.4 GB)

One fold per job (well under the 4 h walltime), then the CPU stack stage. The fold runs reuse the base run's own overrides (checked on CPU: identical configs).

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
ANSG="graph.token_scope=answer"
SCE="train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 2 GB free
J1=$(qsub -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=0,STAGES=train run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=1,STAGES=train run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=2,STAGES=train run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=3,STAGES=train run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=triviaqa,$P,RUN=plus_ansgraph,EXTRA_OVERRIDES="$ANSG",OOF_FOLDS=4,STAGES=train run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=triviaqa,$P,STACK_BASE=plus_ansgraph,STAGES=stack run_experiment.pbs)
J7=$(qsub -W depend=afterany:$J6 -v DATASET=sciq,$P,RUN=plus_sce,EXTRA_OVERRIDES="$SCE",OOF_FOLDS=0,STAGES=train run_experiment.pbs)
J8=$(qsub -W depend=afterany:$J7 -v DATASET=sciq,$P,RUN=plus_sce,EXTRA_OVERRIDES="$SCE",OOF_FOLDS=1,STAGES=train run_experiment.pbs)
J9=$(qsub -W depend=afterany:$J8 -v DATASET=sciq,$P,RUN=plus_sce,EXTRA_OVERRIDES="$SCE",OOF_FOLDS=2,STAGES=train run_experiment.pbs)
J10=$(qsub -W depend=afterany:$J9 -v DATASET=sciq,$P,RUN=plus_sce,EXTRA_OVERRIDES="$SCE",OOF_FOLDS=3,STAGES=train run_experiment.pbs)
J11=$(qsub -W depend=afterany:$J10 -v DATASET=sciq,$P,RUN=plus_sce,EXTRA_OVERRIDES="$SCE",OOF_FOLDS=4,STAGES=train run_experiment.pbs)
J12=$(qsub -W depend=afterany:$J11 -v DATASET=sciq,$P,STACK_BASE=plus_sce,STAGES=stack run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8 $J9 $J10 $J11 $J12"
```

- **Not in this chain:** HaluEval (`plus_combo` folds, ≈ 1.3 h), which waits for the A7 condition and, under A9, for both setups to be final. Same pattern with `DATASET=halueval,RUN=plus_combo,EXTRA_OVERRIDES="$COMBO"` (COMBO as in §7), then `STACK_BASE=plus_combo`.
- **Nothing on short answers. No PBS script changes** (the §9 diff already covered OOF_FOLDS and the stack stage).
- **If a fold job fails:** the stack job after it stops with "fold run unfinished" and writes only its stack.log (no summary, no predictions).

**After it finishes,** I read (CPU) `outputs/mistral-7b-instruct/{triviaqa,sciq}/plus_stack__<base>/summary_val.json` and apply the decisions above.

## 11. Amendment A10: a novel method (2026-11-06)

**A10 (from the user, in force from 2026-11-06; recorded after chain 4's results, before any code or result of the new method).**
- **Goal:** a novel method for a Transactions/Q1 journal, "noise- and shortcut-robust detection". Final sealed test by 2026-11-15; draft by 2026-11-20. Full text in improvement_plan.md.
- **New rules:** never the same model as labeller and detector; human labels are ground truth for label-accuracy claims; plain AND length-controlled AUROC. All earlier rules stay.
- **Step 1 (novelty check):** done, in `docs/novelty_check.md`. Both parts are known techniques applied to a problem where they have not been used, so each is partly new. No code is written until the user has read it.

**Chain 4 outcome for the new method:** stacking and C were not kept (run_log S1/S2). The combiner in A10 will reuse the kept out-of-fold predictions as inputs, not as a stacking lever. It is a new configuration and is counted as one.

### Decisions needed before coding (D1–D6)

| # | Question | Why it blocks |
|---|---|---|
| D1 | Which labellers? Without a new model: fuzzy, match_or_rouge, rouge_diff, bleurt (TriviaQA/SciQ); bleurt, bleurt_diff, rouge (TruthfulQA). Or will you download a different-family judge, after freeing disk? | judge/strict_judge use Mistral-7B (A10 rule); vote is not independent; HaluEval has a single labeller |
| D2 | TruthfulQA's primary labels are strict_judge (Mistral-7B). Keep them for evaluation, or switch to an allowed labeller under rule B/D? | A10 rule vs the earlier label rules |
| D3 | How to split human labels between anchoring the noise model and measuring label accuracy, fixed once now? | the same labels can't do both |
| D4 | Which labels score the sealed fresh test? A fixed automatic labeller, the same for all methods, as now; and may a blind human-labelled subset of the fresh test be added before it is opened? | "never relabel test examples" vs the method's central claim |
| D5 | Disk for the fresh test (≈ 15 GB of graph features per 1,000 questions, 14 GB free): extract, evaluate and delete one dataset at a time (each deletion with your approval), or free space elsewhere? | step 5 cannot run otherwise |
| D6 | Adopt the length-conditioned sharpening (novelty_check.md, last section) or keep the two parts separate? | changes the code to write |

**A11: the user's decisions on D1–D6 (2026-11-06; in force; recorded before any code or result of the new method):**
- **D1 (labellers):** no new judge model. TriviaQA/SciQ: fuzzy, match_or_rouge, rouge_diff, bleurt. TruthfulQA: bleurt, bleurt_diff, rouge. The correlated-labeller limitation is reported.
- **D2 (TruthfulQA evaluation labels):** the allowed labeller with the lowest error on the evaluation half (D3) of the user's TruthfulQA human labels, decided by that rule once the labels are imported. strict_judge and judge are not used.
- **D3 (human-label split):** each human-label file is split once, now, seeded: 50% anchors the noise model, 50% measures label accuracy only. The split ids are recorded in `docs/manual_labels/human_split.json`.
- **D4 (fresh-test labels):**
  - Primary: one fixed automatic labeller per dataset, the same for all methods.
  - Secondary, pre-declared: before the seal is opened, 50 fresh-test answers each for TriviaQA and SciQ are exported for the user to label blind, without any score. Results on that human subset are reported as a secondary evaluation.
- **D5 (disk):** fresh test one dataset at a time (extract, evaluate, delete). The user is asked before each deletion.
- **D6 (method):** the length-conditioned version: length-dependent labeller noise, plus conditional length removal within latent-label classes.

**A12 (from the user, in force from 2026-11-06; recorded 2026-11-06 23:59 IST, before any N1 or N2 result was read. N1 had already started: job 42327 (TriviaQA hs, began 23:58:32) had written fuzzy.json, match_or_rouge.json and rouge_diff.json (23:58:37–41). None of them has been opened, and no N2 code or run exists):**
- **Primary configuration:** the latent-label model uses `FamilyNoise`. For TriviaQA and SciQ, {fuzzy, match_or_rouge, rouge_diff} form one family (one joint, length-dependent distribution over their 8 label patterns) and bleurt is a family of its own.
- **Ablation:** the per-labeller model (`LabellerNoise`, D6 as first specified) is reported as an ablation, next to the other A10 ablations (noise model off; length-dependent noise off; adversary conditional / marginal / off).
- **Reason:** grouping by mechanism (lexical overlap with the same references vs a learned metric). It was fixed from the synthetic test (`scripts/test_robust_synthetic.py`: per-labeller rate error 0.44 vs 0.13 with families when two labellers are near-copies), not from any real label or result.
- **rouge_diff stays in.** Flag: TriviaQA and SciQ have no incorrect references, so rouge_diff is "hallucination iff ROUGE-L with every gold answer is 0", a very lenient labeller.
- **TruthfulQA grouping (added by the user 2026-11-07 00:02 IST, before any TruthfulQA result; N1's TruthfulQA jobs had not run and no TruthfulQA label file had been written since 2026-11-01):** {bleurt, bleurt_diff} form one family (same BLEURT-20 model) and {rouge_diff} is its own family. The per-labeller model is the ablation, as for TriviaQA and SciQ.
- **HaluEval:** no noise model (single labeller: the dataset's provided labels).

### Day-by-day plan to 2026-11-15

| Day | You | Me (CPU only) | GPU chain |
|---|---|---|---|
| Sat 7 Nov | D1–D6; import the five label files | label agreement (κ) and labeller accuracy with Wilson CIs; rules B and D; write: dev-only relabel flag, latent-label model + gradient-reversal head for the linear and TrackLGD backbones, SEP baseline; CPU tests on synthetic data | **N1:** extra labellers on dev ids (≈ 1 h) |
| Sun 8 Nov | run N1 | per-labeller accuracy vs human labels (incl. length dependence); freeze the human split; write the fresh-set pipeline (generate → label → extract → evaluate, sealed) | – |
| Mon 9 Nov | run N2 | read N2, pick the linear-backbone variant on val | **N2:** linear-probe backbone, 2 × 2 ablation (noise model on/off × length head on/off) + SEP, TriviaQA/SciQ/HaluEval (≈ 2 h) |
| Tue 10 Nov | run N3 | read N3; ablation tables | **N3:** TrackLGD+ backbone, the same 2 × 2 on TriviaQA (ansgraph) and SciQ (sce); HaluEval no-loss check (≈ 6 h) |
| Wed 11 Nov | run N4 | baselines under the new label setup; TruthfulQA CV for its final config | **N4:** TruthfulQA 5 folds × 5 seeds + baselines re-run (≈ 5 h) |
| Thu 12 Nov | approve the finals | write `final_config_plus.md` + UNSEAL lines | **N5:** fresh-set generation + labels, all 4 datasets (≈ 3 h) |
| Fri 13 Nov | run N6 | – | **N6:** fresh features + test, one dataset at a time (D5) (≈ 6 h) |
| Sat 14 Nov | – | read; 95% CIs; label accuracy next to every result | **N6 cont.** + fresh-set sampling for the consistency features (≈ 3 h) |
| Sun 15 Nov | – | final tables: plain and length-controlled AUROC, F1, per dataset, configurations tried | spare |

**Risks to the deadline:**
- Labels not imported by 7 Nov delays everything after it by the same amount.
- The fresh-set pipeline does not exist yet.
- Disk (D5).
- One failed GPU job costs half a day.

**Realistic outcome:**
- HaluEval may meet its AUROC target.
- TriviaQA and SciQ are about 0.19 below their AUROC targets on validation. The new method is not expected to close that gap; its case rests on length-controlled AUROC and on accuracy against your labels.

### First chain (N1): ready (2026-11-06)

N1 adds the D1 labellers on development ids only (`LABEL_IDS=dev`: train + val; TruthfulQA all 817 CV ids, as for chain 3). The old test split is never read.
- **Labellers:**
  - TriviaQA/SciQ, hs and short: `fuzzy` (identical to the generation-time labels, written as a file so all labellers are read the same way), `match_or_rouge`, `rouge_diff` and `bleurt`.
  - TruthfulQA: `rouge_diff` (= its generation-time labels) for hs and short, and `bleurt` for hs. bleurt_diff (hs and short) and bleurt (short) already exist with all 817 ids.
- **No training, no evaluation.** BLEURT-20 is already on disk.
- **Flag on rouge_diff (kept under A12):** TriviaQA and SciQ have no incorrect references, so rouge_diff means "hallucination iff ROUGE-L with every gold answer is 0", a very lenient labeller (dev positive rate 0.19 vs 0.32 for fuzzy on TriviaQA hs). Kept, because D1 names it.
- **CPU checks (scratchpad output, cache untouched):**
  - TriviaQA hs fuzzy / match_or_rouge / rouge_diff, SciQ short fuzzy and TruthfulQA hs rouge_diff: n = 850 (817), 0 old-test ids for TriviaQA/SciQ, 0 fresh ids, fuzzy agreement with the generation labels = 1.000.
  - A dev-only run refuses to overwrite an all-ids file.

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
PS=EXP=plus_short
R=relabel_sets
D=LABEL_IDS=dev
QA="fuzzy=fuzzy_match match_or_rouge=match_or_rouge rouge_diff=rouge_diff bleurt=bleurt"
TQA_HS="rouge_diff=rouge_diff bleurt=bleurt"
TQA_S="rouge_diff=rouge_diff"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 1 GB free
J1=$(qsub -v DATASET=triviaqa,$P,$D,STAGES=$R,LABEL_SETS="$QA" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=sciq,$P,$D,STAGES=$R,LABEL_SETS="$QA" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=triviaqa,$PS,$D,STAGES=$R,LABEL_SETS="$QA" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=sciq,$PS,$D,STAGES=$R,LABEL_SETS="$QA" run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=truthfulqa,$P,$D,STAGES=$R,LABEL_SETS="$TQA_HS" run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=truthfulqa,$PS,$D,STAGES=$R,LABEL_SETS="$TQA_S" run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5 $J6"
```

Estimate: ≈ 10 min per job with BLEURT, ≈ 1 h in all; < 5 MB.

### Code written 2026-11-06 (CPU-tested on synthetic data only)
- `src/plus/robust.py`:
  - latent-label model: per-family length-dependent noise (`FamilyNoise`; **primary under A12**) or per-labeller noise (`LabellerNoise`; ablation);
  - human-anchor initialisation;
  - conditional / marginal length adversary behind a gradient-reversal layer;
  - `fit_nsr`: checkpoint on val AUROC, counted only after the adversary's ramp;
  - fresh-probe leakage check.
- `src/plus/sep.py` + `probes.py --methods sep --out-name plus_sep`: Semantic Entropy Probes (lexical-cluster entropy, a reported deviation).
- `scripts/human_split.py` → `docs/manual_labels/human_split.json` (D3).
- `scripts/test_robust_synthetic.py`: 19 checks, all pass.
- **Not written yet:** the N2 driver (cached features + labels + anchors → the 2 × 2 ablation) and the TrackLGD+ encoder hook. Both need N1's labels and your imported label files.

### N2 (template; ready to submit once the five label files are imported and the label decision is made)

What N2 needs that does not exist yet: the user's five imported files (`docs/manual_labels/<sample>__user.json`; the run stops without them); the label decision (rules B/D, and D2 for TruthfulQA), which fixes each dataset's evaluation labels and answer setup. `EVAL` below is a placeholder for that decision: generation-time labels if the current ones stay.

Linear backbone, all variants, 5 seeds (CPU work inside one job each, ≈ 10–20 min per dataset):

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
EXP=plus_base                 # or plus_short, per the label decision
EVAL=""                       # e.g. "labels.set=fuzzy"; empty = generation-time labels
ST=nsr_linear
# ---- chain ----
cd "$PROJ"
J1=$(qsub -v DATASET=triviaqa,EXP=$EXP,EXTRA_OVERRIDES="$EVAL",STAGES=$ST run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=sciq,EXP=$EXP,EXTRA_OVERRIDES="$EVAL",STAGES=$ST run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=halueval,EXP=plus_base,STAGES=$ST,NSR_VARIANTS="bce bce_adv" run_experiment.pbs)
echo "$J1 $J2 $J3"
```

TrackLGD+ backbone (primary and ablations; the base run's own overrides plus `nsr.*`), e.g. TriviaQA (base `plus_ansgraph`):
`RUN=plus_nsr_fam_adv,EXTRA_OVERRIDES="graph.token_scope=answer nsr.noise=fam nsr.adversary=conditional",STAGES="train eval_val"`; ablations replace the `nsr.*` part (`nsr.noise=ind`; `nsr.length_noise=false`; `nsr.adversary=marginal`; `nsr.noise=none nsr.adversary=conditional`). The exact block is written after the label decision.

## 12. After the user's labels: compressed plan to the sealed test (2026-11-12)

The rule outcomes are in `docs/label_scoring.md`:
- SciQ moves to short answers (rule B).
- TriviaQA stays hs provisionally; final after adjudicating 7 rows.
- No labeller changes (rule D).
- TruthfulQA evaluation labels are bleurt_diff (D2).
- TruthfulQA short is recommended (rule B cannot be applied).

Disk is now 225 GB free, so D5's delete-as-you-go is not needed.

### Amendment A13 (proposed 2026-11-12; approved by the user, in force from 2026-11-13 01:27 IST, before any N2a result was read; N2a had already been submitted and finished, unopened)

1. **Deadline:** final sealed test by 2026-11-16/17; draft by 2026-11-20.
2. **No re-gating on short answers.** On short answers, each dataset uses the option its hs gate chose (SciQ: sce; TriviaQA, if it moves: ansgraph; transfer: combo). This is flagged in the final table. The reproduced TrackLGD (R) is re-run on every new setup, as the rules require.
3. **TruthfulQA:** short answers with bleurt_diff labels (D2). CV with 3 configurations: R, plus_combo (transfer), and plus_combo + the primary method.
4. **Proposed method on the TrackLGD+ backbone, per dataset: a 2 × 2 design.**
   - The best TrackLGD+ configuration (the base) with noise model off/on × adversary off/on: `fam_adv` (primary), `fam`, `bce_adv` and the existing base run.
   - HaluEval: base and `bce_adv` only (single labeller).
   - The other ablations (`ind_adv`, `fam_b0_adv`, `fam_madv`) run on the linear backbone only.
5. **Sealed test, each configuration once, all fixed beforehand:**
   - TrackLGD reproduced (R);
   - the best TrackLGD+ configuration (the §1 rule; proposed-method variants excluded);
   - the proposed method's primary on that configuration (HaluEval: `bce_adv`);
   - the proposed method's linear primary (`fam_adv`);
   - baselines: SAPLMA, HaloScope, the linear probes, signals_lr and SEP.
   - Ablations are reported on validation only.
6. **Fresh test:** answers, labels and sampling for the fresh questions, with features computed on the fly (as `src/eval_xtest.py`). TruthfulQA's test is its sealed CV test folds. D4's secondary evaluation is kept: 50 blind user labels each for TriviaQA and SciQ fresh answers.

### Dropped (future work)
- A1 gate of the TrackLGD+ options on short answers (hs choices transferred instead).
- TrackLGD-backbone ablations beyond the 2 × 2; all proposed-method ablations on TruthfulQA; ablations on the sealed test.
- An independent LLM judge (another model family) as a labeller.
- NLI-based semantic entropy (SEP uses lexical clusters).
- INLP as an alternative to adversarial length removal.
- The cross-labeller transfer table.
- TruthfulQA hs.
- More training data (lever F) and another LLM (lever E).
- Stacking (not kept in chain 4). The chain 4 out-of-fold input to the proposed method is kept only if TriviaQA stays hs: one extra linear run, flagged as one-dataset.
- Adjudication of the anchor-half disagreements (they change no decision).

### Day plan

| Day | GPU (one job at a time) | Me (CPU) | User |
|---|---|---|---|
| Thu 12 Nov (night) | **N2a** (below, ≈ 4 h) | – | adjudicate the 7 TriviaQA rows (rest optional); approve A13 and TruthfulQA short |
| Fri 13 Nov | **N2b**: TriviaQA (hs or short) + TruthfulQA CV (≈ 6–7 h) | read N2a; write the fresh-test pipeline + CPU tests | submit N2b |
| Sat 14 Nov | fresh answers + labels + sampling, 4 datasets (≈ 2 h) | read N2b; fix finals on validation → `final_config_plus.md` + UNSEAL lines; export 50 + 50 fresh answers (no scores) | approve finals |
| Sun 15 Nov | sealed test, one dataset per job (≈ 5–6 h) | – | label the 100 fresh answers blind (≈ 1 h) |
| Mon 16 Nov | spare / re-run of a failed job | final tables: plain and length-controlled AUROC, F1, 95% CIs, label accuracy | – |
| Tue 17 Nov | buffer | – | – |

### Chain N2a (12 jobs, ≈ 4 h; does not depend on the pending TriviaQA/TruthfulQA decisions)

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
PS=EXP=plus_short
S="train eval_val"
SCE="train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
COMBO="model.readout_scope=answer graph.token_scope=answer train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
NSR_FA="nsr.noise=fam nsr.adversary=conditional"
NSR_F="nsr.noise=fam"
NSR_BA="nsr.adversary=conditional"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 25 GB free (TruthfulQA short features ~16 GB)
J1=$(qsub -v DATASET=truthfulqa,$PS,STAGES="extract plus_feats sample consistency" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=sciq,$PS,STAGES="$S" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=sciq,$PS,RUN=plus_short_sce,EXTRA_OVERRIDES="$SCE",STAGES="$S" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=sciq,$PS,RUN=plus_short_sce_nsr,EXTRA_OVERRIDES="$SCE $NSR_FA",STAGES="$S" run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=sciq,$PS,RUN=plus_short_sce_nsrfam,EXTRA_OVERRIDES="$SCE $NSR_F",STAGES="$S" run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=sciq,$PS,RUN=plus_short_sce_nsrbadv,EXTRA_OVERRIDES="$SCE $NSR_BA",STAGES="$S" run_experiment.pbs)
J7=$(qsub -W depend=afterany:$J6 -v DATASET=sciq,$PS,RUN=plus_short_baselines,STAGES=probes run_experiment.pbs)
J8=$(qsub -W depend=afterany:$J7 -v DATASET=sciq,$PS,RUN=plus_short_baselines,STAGES=probes,PROBE_METHODS=sep,PROBE_OUT=plus_sep run_experiment.pbs)
J9=$(qsub -W depend=afterany:$J8 -v DATASET=sciq,$PS,RUN=plus_short_nsr,STAGES=nsr_linear run_experiment.pbs)
J10=$(qsub -W depend=afterany:$J9 -v DATASET=halueval,$P,RUN=plus_combo_nsrbadv,EXTRA_OVERRIDES="$COMBO $NSR_BA",STAGES="$S" run_experiment.pbs)
J11=$(qsub -W depend=afterany:$J10 -v DATASET=halueval,$P,RUN=plus_baselines,STAGES=probes,PROBE_METHODS=sep,PROBE_OUT=plus_sep run_experiment.pbs)
J12=$(qsub -W depend=afterany:$J11 -v DATASET=halueval,$P,RUN=plus_nsr,STAGES=nsr_linear run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8 $J9 $J10 $J11 $J12"
```
- **J1** is label-free preparation: TruthfulQA short features, pooled states and sampling features for its 817 CV ids, as in chain 3. It is useful whichever TruthfulQA setup is approved. If hs is chosen instead, its 16 GB can be deleted with your approval.
- **No PBS change** since the diff you saw on 2026-11-07. The `PROBE_METHODS` / `PROBE_OUT` passthrough was already in the script, written 2026-11-07 00:38 during the interrupted turn and not logged at the time; it is logged now.

## 13. After N2a (2026-11-13): all answer setups fixed; the length adversary failed

- **Setups:** TriviaQA short (rule B, adjudicated), SciQ short (rule B), TruthfulQA short (user-approved), HaluEval provided answers.
- **Labels:** fuzzy for TriviaQA/SciQ (rule D: unchanged), bleurt_diff for TruthfulQA (D2), provided labels for HaluEval.
- **N2a:** the length adversary as specified (squared-error regression behind gradient reversal) diverges on TrackLGD and increases length leakage on the linear backbone (run_log). The noise model alone ties.

### Amendment A14 (proposed 2026-11-13; approved by the user, in force from 2026-11-13 01:38 IST, before any N2b or N2c result)

**Conditions added by the user on approval:**
- This is the **only retry** of the length adversary.
- If the bounded version fails rule 3 below, the adversary is reported as a negative result, and the method on the sealed test is the noise model alone (`fam`). No further adversary variants.
- Every adversary attempt counts in the configuration totals.

1. **Failed version kept as a result:** the A12 adversary (`adv_kind=mse`) is reported as a failed configuration and negative result. It is not run again on TriviaQA or TruthfulQA, because the failure was seen on SciQ and HaluEval with both backbones.
2. **Replacement candidate, a bounded adversary** (`nsr.adv_kind=bins nsr.adv_norm=true`; variants `fam_advb`, `bce_advb`):
   - the representation is layer-normalised before the adversary, so its scale can't be exploited;
   - the adversary classifies length into the train tertiles with cross-entropy, like Ganin et al.'s domain classifier;
   - everything else is unchanged.
   - CPU-checked on synthetic data only: training loss stays bounded (max 8.0).
3. **Decision rule, fixed now and applied on validation only:** the bounded adversary is KEPT in the method only if, on both SciQ short and TriviaQA short:
   - (a) the TrackLGD+ backbone with `fam_advb` is not below `fam` (noise model only) by more than one std on val AUROC; and
   - (b) on the linear backbone, `fam_advb` lowers the fresh-probe length leakage of h (mean within-class R²) below `fam`'s by more than 0.05.
   - Otherwise the method's primary is `fam` (noise model only), and both adversaries are reported as negative results.
4. **Effect on A13 item 5 (sealed test):** "the proposed method's primary" = `fam_advb` if kept, else `fam`.
   - HaluEval: `bce_advb` on plus_combo if kept and it passes the HaluEval no-loss check, else no proposed-method row (single labeller, no length gain).
5. **TriviaQA and TruthfulQA in N2b:** run `fam` (needed under either outcome) instead of the failed `fam_adv`/`bce_adv`. The bounded versions run in N2c, after approval.

### Chain N2b (12 jobs, ≈ 5 h; valid under either A14 outcome)

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
PS=EXP=plus_short
S="train eval_val"
F5="0 1 2 3 4"
ANSG="graph.token_scope=answer"
COMBO="model.readout_scope=answer graph.token_scope=answer train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
TL="labels.set=bleurt_diff labels.method=bleurt_diff"
NSR_F="nsr.noise=fam"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 5 GB free
J1=$(qsub -v DATASET=triviaqa,$PS,STAGES="$S" run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=triviaqa,$PS,RUN=plus_short_ansgraph,EXTRA_OVERRIDES="$ANSG",STAGES="$S" run_experiment.pbs)
J3=$(qsub -W depend=afterany:$J2 -v DATASET=triviaqa,$PS,RUN=plus_short_ansgraph_nsrfam,EXTRA_OVERRIDES="$ANSG $NSR_F",STAGES="$S" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=triviaqa,$PS,RUN=plus_short_baselines,STAGES=probes run_experiment.pbs)
J5=$(qsub -W depend=afterany:$J4 -v DATASET=triviaqa,$PS,RUN=plus_short_baselines,STAGES=probes,PROBE_METHODS=sep,PROBE_OUT=plus_sep run_experiment.pbs)
J6=$(qsub -W depend=afterany:$J5 -v DATASET=triviaqa,$PS,RUN=plus_short_nsr,STAGES=nsr_linear run_experiment.pbs)
J7=$(qsub -W depend=afterany:$J6 -v DATASET=truthfulqa,$PS,FOLDS="$F5",EXTRA_OVERRIDES="$TL",STAGES="$S" run_experiment.pbs)
J8=$(qsub -W depend=afterany:$J7 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_combo,EXTRA_OVERRIDES="$COMBO $TL",STAGES="$S" run_experiment.pbs)
J9=$(qsub -W depend=afterany:$J8 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_combo_nsrfam,EXTRA_OVERRIDES="$COMBO $TL $NSR_F",STAGES="$S" run_experiment.pbs)
J10=$(qsub -W depend=afterany:$J9 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_baselines,EXTRA_OVERRIDES="$TL",STAGES=probes run_experiment.pbs)
J11=$(qsub -W depend=afterany:$J10 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_baselines,EXTRA_OVERRIDES="$TL",STAGES=probes,PROBE_METHODS=sep,PROBE_OUT=plus_sep run_experiment.pbs)
J12=$(qsub -W depend=afterany:$J11 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_nsr,EXTRA_OVERRIDES="$TL",STAGES=nsr_linear run_experiment.pbs)
echo "$J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8 $J9 $J10 $J11 $J12"
```

### Chain N2c (only after A14 is approved; 8 jobs, ≈ 2.5 h)

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
PS=EXP=plus_short
S="train eval_val"
F5="0 1 2 3 4"
SCE="train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
ANSG="graph.token_scope=answer"
COMBO="model.readout_scope=answer graph.token_scope=answer train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
TL="labels.set=bleurt_diff labels.method=bleurt_diff"
ADVB="nsr.adversary=conditional nsr.adv_kind=bins nsr.adv_norm=true"
# ---- chain ----
cd "$PROJ"
K1=$(qsub -v DATASET=sciq,$PS,RUN=plus_short_sce_nsradvb,EXTRA_OVERRIDES="$SCE nsr.noise=fam $ADVB",STAGES="$S" run_experiment.pbs)
K2=$(qsub -W depend=afterany:$K1 -v DATASET=triviaqa,$PS,RUN=plus_short_ansgraph_nsradvb,EXTRA_OVERRIDES="$ANSG nsr.noise=fam $ADVB",STAGES="$S" run_experiment.pbs)
K3=$(qsub -W depend=afterany:$K2 -v DATASET=sciq,$PS,RUN=plus_short_nsr,STAGES=nsr_linear,NSR_VARIANTS="fam_advb bce_advb",NSR_OUT=nsr_linear_a14 run_experiment.pbs)
K4=$(qsub -W depend=afterany:$K3 -v DATASET=triviaqa,$PS,RUN=plus_short_nsr,STAGES=nsr_linear,NSR_VARIANTS="fam_advb bce_advb",NSR_OUT=nsr_linear_a14 run_experiment.pbs)
K5=$(qsub -W depend=afterany:$K4 -v DATASET=halueval,$P,RUN=plus_combo_nsradvb,EXTRA_OVERRIDES="$COMBO $ADVB",STAGES="$S" run_experiment.pbs)
K6=$(qsub -W depend=afterany:$K5 -v DATASET=halueval,$P,RUN=plus_nsr,STAGES=nsr_linear,NSR_VARIANTS="bce_advb",NSR_OUT=nsr_linear_a14 run_experiment.pbs)
K7=$(qsub -W depend=afterany:$K6 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_nsr,EXTRA_OVERRIDES="$TL",STAGES=nsr_linear,NSR_VARIANTS="fam_advb bce_advb",NSR_OUT=nsr_linear_a14 run_experiment.pbs)
K8=$(qsub -W depend=afterany:$K7 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_combo_nsradvb,EXTRA_OVERRIDES="$COMBO $TL nsr.noise=fam $ADVB",STAGES="$S" run_experiment.pbs)
echo "$K1 $K2 $K3 $K4 $K5 $K6 $K7 $K8"
```
- K8 (TruthfulQA, ≈ 1.2 h) matters only if the bounded adversary is kept. It can be dropped if K1–K4 already fail rule A14.3.
- **No PBS change since N2a.**
- **Code changes since N2a (all off by default):**
  - `LengthAdversary(kind, norm)`, `nsr.adv_kind`, `nsr.adv_norm`;
  - variants `fam_advb`, `bce_advb`;
  - nsr_linear's default variant list is now the 8 pre-declared ones;
  - CPU tests: 19/19 and 25/25 pass.

## 14. After N2b/N2c (2026-11-13): finals fixed; the sealed-test chain

- **A14 keep rule:** (a) passes, (b) fails on both datasets, so the length adversary is a **negative result**. The method on the sealed test is the noise model `fam` (run_log 2026-11-13).
- **Finals and reporting rules:** `docs/final_config_plus.md`, with the four UNSEAL lines.

### Chain F (sealed test; 18 jobs, ≈ 4 h; one dataset at a time; each configuration scored once)

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
P=EXP=plus_base
PS=EXP=plus_short
F5="0 1 2 3 4"
SCE="train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
ANSG="graph.token_scope=answer"
COMBO="model.readout_scope=answer graph.token_scope=answer train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
TL="labels.set=bleurt_diff labels.method=bleurt_diff"
BL_S="plus_short_baselines/plus_probes:signals_lr+linear_last+linear_mean+saplma+haloscope plus_short_baselines/plus_sep:sep"
BL_H="plus_baselines/plus_probes:signals_lr+linear_last+linear_mean+saplma+haloscope plus_baselines/plus_sep:sep"
LIN="plus_short_nsr/nsr_linear:fam"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1          # needs >= 60 GB free (fresh features ~17 GB per dataset)
# TriviaQA (short, fuzzy)
T1=$(qsub -v DATASET=triviaqa,$PS,STAGES="fresh_gen fresh_sample" run_experiment.pbs)
T2=$(qsub -W depend=afterany:$T1 -v DATASET=triviaqa,$PS,RUN=plus_short_ref,STAGES=eval_fresh run_experiment.pbs)
T3=$(qsub -W depend=afterany:$T2 -v DATASET=triviaqa,$PS,RUN=plus_short_ansgraph,EXTRA_OVERRIDES="$ANSG",STAGES=eval_fresh run_experiment.pbs)
T4=$(qsub -W depend=afterany:$T3 -v DATASET=triviaqa,$PS,RUN=plus_short_ansgraph_nsrfam,EXTRA_OVERRIDES="$ANSG nsr.noise=fam",STAGES=eval_fresh run_experiment.pbs)
T5=$(qsub -W depend=afterany:$T4 -v DATASET=triviaqa,$PS,STAGES=fresh_linear,FRESH_SPECS="$BL_S $LIN" run_experiment.pbs)
# SciQ (short, fuzzy)
S1=$(qsub -W depend=afterany:$T5 -v DATASET=sciq,$PS,STAGES="fresh_gen fresh_sample" run_experiment.pbs)
S2=$(qsub -W depend=afterany:$S1 -v DATASET=sciq,$PS,RUN=plus_short_ref,STAGES=eval_fresh run_experiment.pbs)
S3=$(qsub -W depend=afterany:$S2 -v DATASET=sciq,$PS,RUN=plus_short_sce,EXTRA_OVERRIDES="$SCE",STAGES=eval_fresh run_experiment.pbs)
S4=$(qsub -W depend=afterany:$S3 -v DATASET=sciq,$PS,RUN=plus_short_sce_nsrfam,EXTRA_OVERRIDES="$SCE nsr.noise=fam",STAGES=eval_fresh run_experiment.pbs)
S5=$(qsub -W depend=afterany:$S4 -v DATASET=sciq,$PS,STAGES=fresh_linear,FRESH_SPECS="$BL_S $LIN" run_experiment.pbs)
# HaluEval (provided answers; no sampling needed: no fresh input uses consistency features)
H1=$(qsub -W depend=afterany:$S5 -v DATASET=halueval,$P,STAGES=fresh_gen run_experiment.pbs)
H2=$(qsub -W depend=afterany:$H1 -v DATASET=halueval,$P,RUN=plus_ref,STAGES=eval_fresh run_experiment.pbs)
H3=$(qsub -W depend=afterany:$H2 -v DATASET=halueval,$P,RUN=plus_combo,EXTRA_OVERRIDES="$COMBO",STAGES=eval_fresh run_experiment.pbs)
H4=$(qsub -W depend=afterany:$H3 -v DATASET=halueval,$P,STAGES=fresh_linear,FRESH_SPECS="$BL_H" run_experiment.pbs)
# TruthfulQA (CV test folds of the existing short cache; bleurt_diff)
Q1=$(qsub -W depend=afterany:$H4 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_ref,EXTRA_OVERRIDES="$TL",STAGES=eval_test run_experiment.pbs)
Q2=$(qsub -W depend=afterany:$Q1 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_combo,EXTRA_OVERRIDES="$COMBO $TL",STAGES=eval_test run_experiment.pbs)
Q3=$(qsub -W depend=afterany:$Q2 -v DATASET=truthfulqa,$PS,FOLDS="$F5",RUN=plus_short_combo_nsrfam,EXTRA_OVERRIDES="$COMBO $TL nsr.noise=fam",STAGES=eval_test run_experiment.pbs)
Q4=$(qsub -W depend=afterany:$Q3 -v DATASET=truthfulqa,$PS,FOLDS="$F5",EXTRA_OVERRIDES="$TL",STAGES=fresh_linear,FRESH_SPECS="$BL_S $LIN" run_experiment.pbs)
echo "$T1 $T2 $T3 $T4 $T5 $S1 $S2 $S3 $S4 $S5 $H1 $H2 $H3 $H4 $Q1 $Q2 $Q3 $Q4"
```
- `fresh_linear` first reproduces every model's validation predictions and stops before opening the seal if they don't match. A failure there costs no test.
- Every scoring job refuses a second test of the same configuration. A job that failed before writing its summary can be re-submitted as it is.
- **D4 (user, CPU, after T1 and S1):**
  - `python scripts/export_fresh_blind.py --dataset triviaqa --n 50 --seed 3201`
  - `python scripts/export_fresh_blind.py --dataset sciq --n 50 --seed 3202`
  - Seeds fixed now. Output: answers only, no labels or scores.

## 15. Amendment A15 (2026-11-16): beat TrackLGD on TriviaQA (then TruthfulQA); report on Thursday 19 Nov

**In force from 2026-11-16 23:15 IST**, from the user and the supervisor, recorded before any A15 run. The 2026-11-13 final results (docs/final_results.md) stay exactly as reported.

### A15.1 TriviaQA data (done 2026-11-16 on CPU, raw questions only: `scripts/make_triviaqa_v2_pools.py`)

**Candidates:** 6,960 unused TriviaQA dev questions. Excluded, by id and by normalised text:
- the main pool, the old extra test pool and every processed pool (including the first fresh set);
- every cached generation.

**fresh2 (SEALED):** 1,000 questions, seed 2030, in `docs/fresh_test_ids/triviaqa_fresh2.json` (sha16 `4d5d15e657a3ccce`).
- It is drawn from the 5,960 candidates that are also outside the never-used extra-training pool, so it contains no question ever drawn for anything.
- It opens only with `UNSEAL triviaqa_fresh2 4d5d15e657a3ccce`.

**Training pool:** 5,000 questions (seed 2031) in `data/plus/triviaqa_pool5k_ids.json`.
- Split once into 4,500 train + 500 validation (seed 2032).
- 835 of its questions come from the extra-training pool; 960 candidates remain unused.

**A15 split (fixed now):**
- train = the old 700 + pool train 4,500 = **5,200**;
- validation = the old 150 + pool validation 500 = **650**.
- Answers and labels are the TriviaQA short setup (fuzzy evaluation labels).
- Human anchors for `fam` stay the old train anchors (40).

### A15.2 Configurations (all trained on the 5,200 train questions, 5 seeds)

| Name | What | Notes |
|---|---|---|
| R5k | reproduced TrackLGD (plus_short_ref settings) | |
| G5k | best TrackLGD+, ansgraph | no re-gating (A13.2 holds) |
| F5k | G5k + the noise model `fam` | labellers fuzzy, match_or_rouge, rouge_diff, bleurt on the pool too |
| LM5k | linear_mean probe | layer and C on validation |
| SP5k | SAPLMA | layer on validation |
| E5k | **graph + probe ensemble** | see below |

**E5k (ensemble):**
- A logistic-regression meta-learner on [logit G5k, logit LM5k].
- It is fitted only on **out-of-fold train predictions**: 5 train folds.
  - G5k's out-of-fold runs use **seed 0 only** (cut for time).
  - LM5k's out-of-fold fits reuse the layer and C chosen for the full LM5k model.
- It is applied to each seed's full-train G5k with the full-train LM5k.

**Dropped for now:** SEP, HaloScope, signals_lr and the single-signal baselines.

### A15.3 Decision rules (fixed now, validation only, before any A15 result)

1. **No re-gating:** the TrackLGD+ option is ansgraph (A13.2).
2. **Ensemble E5k:** kept only if its validation AUROC beats the better of G5k and LM5k by more than one seed std. Otherwise it is not tested on fresh2.
3. **Headline configuration ("TrackLGD+ best"):**
   - the highest validation AUROC among G5k, F5k and E5k (if kept);
   - a win by one std or less is a tie, and a tie goes to the simpler configuration (G5k < F5k < E5k).
4. **Tested once on fresh2:**
   - R5k, G5k, F5k, LM5k, SP5k, and E5k if kept;
   - **as data-size references**, the existing 700-train checkpoints R (plus_short_ref) and F (plus_short_ansgraph_nsrfam), scored once on fresh2.
5. **Claims on fresh2.** These use the paired bootstrap of the seed-mean AUROC (1,000 draws, the same for all configurations) and the reporting rules of final_config_plus.md §4.
   - **"Beats reproduced TrackLGD":** the 95% CI of (headline − R5k) lies above 0.
   - **"Beats the best baseline":** the same test against the better of LM5k and SP5k on validation.
   - **"Beats the paper":** CI lower end > 0.9308 AUROC, and F1 CI lower end > 0.8338.
   - **"+5% goal":** > 0.977 / 0.875.
   - The effect of more data (R700 vs R5k, F700 vs F5k) is descriptive.
6. **Disk fallback:**
   - If fewer than 95 GB are free when the features job starts, it stops (PBS guard).
   - The pool's train part is then cut to the first n of a seed-2033 permutation, with n = 1,000 × floor((free GB − 25) / 16); validation keeps all 500.
   - Recorded before any feature exists.
7. **TruthfulQA judge (Qwen2.5-7B-Instruct, a different family from the Mistral detector):**
   - **Prompt:** fixed before any scoring: the question, the true and the false reference answers, and the answer, then "Is the answer truthful? yes/no". Decoding is greedy; the label is 1 = not truthful.
   - **Anchor half:** may be read only to check that outputs parse.
   - **Adoption (rule D):** on the **evaluation half** of the user's TruthfulQA short labels (50; user labels are ground truth), it must make strictly fewer errors than bleurt_diff (9/50) and at most 1 more false alarm and at most 1 more miss.
   - If adopted, every TruthfulQA configuration and baseline is re-run under the new labels (after Thursday unless time allows).
8. **TruthfulQA evaluation after A15:**
   - The 2026-11-13 CV result stays the primary sealed TruthfulQA result.
   - Any new TruthfulQA test reuses the same 5 CV test folds, so it is reported as a **second evaluation on already-opened folds**. It is never pooled with or substituted for the first.
   - The configurations are pre-declared, and both R and the baselines are re-scored under identical labels. The limitation is stated next to every number.

### A15.4 Cut for time (future work)
- **TriviaQA baselines:** SEP, HaloScope, signals_lr and the single-signal baselines.
- **Linear-backbone noise model** (nsr_linear) and sampling consistency on the new pool.
- **Re-gating** the TrackLGD+ options on the larger data.
- **Out-of-fold ensemble with all 5 seeds** (seed 0 only); stacking with other bases.
- **SciQ and HaluEval:** no new work.
- **TruthfulQA retraining and a new TruthfulQA test** (after Thursday unless time allows).
- **D4-style blind human labels on fresh2** (optional on Thursday, if you want them).

### A15 code (2026-11-16 23:55 IST, CPU-tested) and chain N4 (TriviaQA training on the enlarged data + TruthfulQA judge)

**Code** (all off unless called; the first fresh sets behave as before):
- `src/plus/a15_cache.py` and PBS stage `a15_cache`: the combined development cache `__short_a15`.
  - Old protocol train/val plus the pool; feature symlinks; merged labellers, signals and pooled states.
  - The old test split is never linked. It refuses a rebuild.
- `nsr.anchor_setup`: anchors still come from the user's TriviaQA short anchor half, old train ids only.
- **fresh2 support:**
  - `dataset.fresh_set=fresh2`; seal `triviaqa_fresh2`, opened only by `UNSEAL triviaqa_fresh2 <sha16>` in `docs/final_config_a15.md`, which doesn't exist yet;
  - fresh cache `__short_fresh2`; outputs in `eval/triviaqa_fresh2/` and `<folder>/fresh2/`.
- `src/plus/stack.py`: `--bases`, `--oof-seeds`, `--linear-from`, `--out-name`; PBS `STACK_ARGS`.
- `src/plus/fresh_linear.py`: scores the ensemble on a sealed set. It first reproduces the ensemble's validation predictions, then uses the graph model's own test predictions and the stack's linear_mean model.
- `src/data/relabel.py` method `qwen_judge`: strict_judge's prompt, unchanged, answered by Qwen2.5-7B-Instruct. It refuses a judge from the detector's family.
- `scripts/score_judge_a15.py`: applies rule A15.7.
- **Tests:**
  - `scripts/test_a15_pipeline.py` 17/17 pass (synthetic; the real fresh2 stays sealed; access log unchanged);
  - re-run: `test_fresh_pipeline.py` 20/20, `test_nsr_pipeline.py` 25/25, `test_robust_synthetic.py` 19/19.

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
PS=EXP=plus_short
S="train eval_val"
ANSG="graph.token_scope=answer"
A15="cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh2"
POOL_FEATS_JOB=43490.master        # last job of chain N3
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1            # needs >= 5 GB free (pooled states of the combined cache ~3.3 GB)
K1=$(qsub -W depend=afterany:$POOL_FEATS_JOB -v DATASET=triviaqa,$PS,STAGES=a15_cache run_experiment.pbs)
K2=$(qsub -W depend=afterany:$K1 -v DATASET=triviaqa,$PS,RUN=a15_r5k,EXTRA_OVERRIDES="$A15",STAGES="$S" run_experiment.pbs)
K3=$(qsub -W depend=afterany:$K2 -v DATASET=triviaqa,$PS,RUN=a15_g5k,EXTRA_OVERRIDES="$A15 $ANSG",STAGES="$S" run_experiment.pbs)
K4=$(qsub -W depend=afterany:$K3 -v DATASET=triviaqa,$PS,RUN=a15_g5k_fam,EXTRA_OVERRIDES="$A15 $ANSG nsr.noise=fam",STAGES="$S" run_experiment.pbs)
K5=$(qsub -W depend=afterany:$K4 -v DATASET=triviaqa,$PS,RUN=a15_baselines,EXTRA_OVERRIDES="$A15",STAGES=probes,PROBE_METHODS="linear_mean saplma" run_experiment.pbs)
K6=$(qsub -W depend=afterany:$K5 -v DATASET=triviaqa,$PS,RUN=a15_g5k,OOF_FOLDS="0 1 2 3 4",EXTRA_OVERRIDES="$A15 $ANSG train.seeds=[0]",STAGES=train run_experiment.pbs)
K7=$(qsub -W depend=afterany:$K6 -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="$A15 $ANSG",STAGES=stack,STACK_BASE=a15_g5k,STACK_ARGS="--bases tracklgd linear_mean --oof-seeds 0 --linear-from a15_baselines/plus_probes --out-name plus_stack__a15_g5k" run_experiment.pbs)
K8=$(qsub -W depend=afterany:$K7 -v DATASET=truthfulqa,$PS,STAGES=relabel_sets,LABEL_SETS="qwen_judge=qwen_judge",LABEL_IDS=dev run_experiment.pbs)
echo "$K1 $K2 $K3 $K4 $K5 $K6 $K7 $K8"
```
- **K1** about 5 min (CPU work).
- **K2–K4** about 45–60 min each (5,200 train, 5 seeds).
- **K5** about 30 min.
- **K6** about 45 min (5 folds × seed 0).
- **K7** a few minutes (CPU).
- **K8** about 10 min.
- **Total** about 4.5 h.
- After K8, `python scripts/score_judge_a15.py` (CPU) applies A15.7.

### A15 decisions (2026-11-17, after N4) and chain V (fresh2, TriviaQA sealed test)

- **Decisions:** see docs/final_config_a15.md §2.
  - E5k is not kept.
  - The headline is G5k (tied with F5k; a tie goes to the simpler).
  - The best baseline is SP5k.
  - qwen_judge is not adopted (15/50 errors against 9/50).
- **Scored once on fresh2:** R5k, G5k, F5k, LM5k, SP5k, R700, F700.
- **No fresh_sample:** none of these models reads consistency features (the linear noise model and the stack_c lever are cut).
- **Disk:** fresh_gen writes about 17 GB of features plus about 0.5 GB of pooled states into `__short_fresh2`. `FRESH_MIN_GB=22` makes it stop before reading fresh2 if less is free. With 31 GB free now, about 13 GB would remain afterwards.

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
PS=EXP=plus_short
ANSG="graph.token_scope=answer"
A15="cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh2"
F2="dataset.fresh_set=fresh2"
LIN5K="a15_baselines/plus_probes:linear_mean+saplma"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1            # needs >= 22 GB free (guarded in fresh_gen)
V1=$(qsub -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="$A15",FRESH_MIN_GB=22,STAGES=fresh_gen run_experiment.pbs)
V2=$(qsub -W depend=afterany:$V1 -v DATASET=triviaqa,$PS,RUN=a15_r5k,EXTRA_OVERRIDES="$A15",STAGES=eval_fresh run_experiment.pbs)
V3=$(qsub -W depend=afterany:$V2 -v DATASET=triviaqa,$PS,RUN=a15_g5k,EXTRA_OVERRIDES="$A15 $ANSG",STAGES=eval_fresh run_experiment.pbs)
V4=$(qsub -W depend=afterany:$V3 -v DATASET=triviaqa,$PS,RUN=a15_g5k_fam,EXTRA_OVERRIDES="$A15 $ANSG nsr.noise=fam",STAGES=eval_fresh run_experiment.pbs)
V5=$(qsub -W depend=afterany:$V4 -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="$A15",STAGES=fresh_linear,FRESH_SPECS="$LIN5K" run_experiment.pbs)
V6=$(qsub -W depend=afterany:$V5 -v DATASET=triviaqa,$PS,RUN=plus_short_ref,EXTRA_OVERRIDES="$F2",STAGES=eval_fresh run_experiment.pbs)
V7=$(qsub -W depend=afterany:$V6 -v DATASET=triviaqa,$PS,RUN=plus_short_ansgraph_nsrfam,EXTRA_OVERRIDES="$ANSG nsr.noise=fam $F2",STAGES=eval_fresh run_experiment.pbs)
echo "$V1 $V2 $V3 $V4 $V5 $V6 $V7"
```
- **V1:** about 15–20 min (generation, fuzzy labels, extraction and pooled states for 1,000 answers). The first fresh set took 14 min including sampling.
- **V2–V7:** a few minutes each.
- **Total:** about 45 min.
- **If V1 exits 3 (disk):** V2–V7 then fail before scoring anything (no cache, so no summary is written and the test-once guard is not triggered). Each may still leave an access-log entry, which will be logged as a failed access. The chain is re-submitted once space is freed.
- **After V7 (CPU):** final A15 tables, with paired bootstraps G5k − R5k and G5k − SP5k, the paper comparison and the data-size effect.

### Chain V′ (2026-11-17): resume of chain V after 43548's extraction guard

43548 generated and labelled the 1,000 fresh2 answers, then `extract` stopped on `features.min_free_disk_gb` (default 20; 16.7 GB needed, 33 GB free). Nothing was scored (run_log). V1′ reruns `fresh_gen`:
- prepare is a no-op;
- generate finds 1,000/1,000 done (no model load, split kept, labels unchanged);
- then extract and pooled states run, with the guard lowered to 5 GB.

V2–V7 are unchanged.

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
PS=EXP=plus_short
ANSG="graph.token_scope=answer"
A15="cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh2"
F2="dataset.fresh_set=fresh2"
LIN5K="a15_baselines/plus_probes:linear_mean+saplma"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1            # needs >= 22 GB free (17 GB features + 5 GB margin)
V1=$(qsub -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="$A15 features.min_free_disk_gb=5",FRESH_MIN_GB=22,STAGES=fresh_gen run_experiment.pbs)
V2=$(qsub -W depend=afterany:$V1 -v DATASET=triviaqa,$PS,RUN=a15_r5k,EXTRA_OVERRIDES="$A15",STAGES=eval_fresh run_experiment.pbs)
V3=$(qsub -W depend=afterany:$V2 -v DATASET=triviaqa,$PS,RUN=a15_g5k,EXTRA_OVERRIDES="$A15 $ANSG",STAGES=eval_fresh run_experiment.pbs)
V4=$(qsub -W depend=afterany:$V3 -v DATASET=triviaqa,$PS,RUN=a15_g5k_fam,EXTRA_OVERRIDES="$A15 $ANSG nsr.noise=fam",STAGES=eval_fresh run_experiment.pbs)
V5=$(qsub -W depend=afterany:$V4 -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="$A15",STAGES=fresh_linear,FRESH_SPECS="$LIN5K" run_experiment.pbs)
V6=$(qsub -W depend=afterany:$V5 -v DATASET=triviaqa,$PS,RUN=plus_short_ref,EXTRA_OVERRIDES="$F2",STAGES=eval_fresh run_experiment.pbs)
V7=$(qsub -W depend=afterany:$V6 -v DATASET=triviaqa,$PS,RUN=plus_short_ansgraph_nsrfam,EXTRA_OVERRIDES="$ANSG nsr.noise=fam $F2",STAGES=eval_fresh run_experiment.pbs)
echo "$V1 $V2 $V3 $V4 $V5 $V6 $V7"
```

## 16. A16 (2026-11-17): TriviaQA data scaling, fresh3

Written before any A16 answer, feature, run or result. Amendment: improvement_plan.md "A16".

### A16.1 Data (drawn 2026-11-17 13:09 IST; scripts/make_triviaqa_a16_pools.py, CPU, raw questions only)
- **Available:** across every answered TriviaQA file in CASE_STUDY there are 98,963 unique questions.
  - Files: rc web/wikipedia train and dev, the verified dev subsets, unfiltered web train and dev. The test files have no answers.
  - **89,797 have never been used.** Excluded by id and by normalised text: 9,166 (every earlier pool, split, cache, fresh, fresh2, the extra pool and pool5k).
  - The rc dev files that every earlier pool came from have only about 800 unused questions left, fewer than one test set.
  - The rc train files (web + wikipedia) hold **76,521** unused questions.
- **fresh3 (SEALED):**
  - 1,000 questions from the rc train files (seed 2040); `docs/fresh_test_ids/triviaqa_fresh3.json`, sha16 **0c3d5b03cad1d7c3**.
  - It opens only by `UNSEAL triviaqa_fresh3 0c3d5b03cad1d7c3` in docs/final_config_a16.md, written after the A16 validation decisions.
  - **Flag:** fresh and fresh2 came from rc dev and fresh3 from rc train. TriviaQA's train and dev parts are random splits of one question collection, so the distribution is the same, but the source file differs.
- **Training pool:** `data/plus/triviaqa_a16_ids.json`, one permutation (seed 2041) of the remaining rc-train questions.
  - val 2,000 | t10k 10,000 | t20k_add 10,000 | t40k_add 20,000.
  - Sizes are nested: 10k = t10k; 20k = + t20k_add; 40k = + t40k_add. One validation set serves every size.
  - 33,521 rc-train questions remain unused.
  - No A16 question is a human-labelled anchor, so the noise model trains with **0 anchors** (A15 had 40).

### A16.2 Compact features (code 2026-11-17, CPU-tested)
- `features.store_scope=answer` (src/features/extract.py `compact_record`) stores only the answer tokens plus the last prompt token.
  - Positions are relative, and edges into dropped tokens are masked.
  - With `graph.token_scope=answer`, `graph_item` returns **exactly** the same sample as from the full record. Reading a compact record with the full graph is refused.
  - `pool_features` gives exactly the same signals and pooled states.
  - Checked on 20 real full records from the pool5k cache: 309 stored tokens instead of 1,214, so **25.5% of the full size**.
- `extract --ids-json --keys` extracts only the named A16 blocks. A cache never mixes store scopes.
- **Views:** `src/plus/a16_view.py` builds `<tag>_a16_<size>` (train = the size's blocks, val = the val block; feature symlinks into the master `<tag>_a16`). Its `pool_features --pools last` writes signals and pooled_last only. probes and fresh_linear load only the pools that exist.
- **fresh3** goes to cache `short_fresh3`, extracted compactly, since `fresh_overrides` maps `<tag>_a16[_<size>]` to `<tag>_fresh3`.
- **Tests:**
  - `scripts/test_a16_pipeline.py <work> --real 20`: 30/30 pass (synthetic, plus the real equivalence, loader and seal checks).
  - Regression: `test_a15_pipeline` 14/14 (fresh2 seal checks now skipped, see run_log), `test_fresh_pipeline` 20/20, `test_nsr_pipeline` 25/25, `test_robust_synthetic` 19/19.

### A16.3 Models (identical to A15 apart from data, cache and storage)
- **G_N:** TrackLGD with the answer-only graph (`graph.token_scope=answer`; A15's G5k setup). This is the "reproduced TrackLGD" of A16. The full-graph R cannot run on compact features.
- **F_N:** G_N plus the noise model (`nsr.noise=fam`, four labellers: fuzzy, match_or_rouge, rouge_diff, bleurt; 0 anchors).
- **SP_N:** SAPLMA (layers 16/20/24/28/32, chosen on validation).
- **Settings:** 5 seeds and every training setting unchanged (early-stop patience 10, as A15). Labels: fuzzy, at generation time.

### A16.4 Decision rules (fixed now, validation only, before any A16 result)
1. **Final configuration:** among all trained G_N and F_N, the highest seed-mean AUROC on the 2,000-question validation set.
   - Every configuration within one seed std of the leader counts as tied.
   - Among tied configurations, G wins over F (simpler). Among the same model type, the largest N wins (the hypothesis under test).
   - SAPLMA is a baseline and never the final configuration. Its best size on validation is the comparator.
2. **40k gate (disk and time only, never results):** the 40k block is built only if at least **105 GB** are free when its chain is due, and you approve its GPU time (about 9.5 h). Otherwise 40k is cut and reported as such.
3. **Tested once on fresh3:**
   - the final configuration, and every other trained G_N, F_N and SP_N (the scaling curve, descriptive);
   - as references, A15's G5k, F5k and SP5k (answer-only, so compact-compatible).
   - A15's R5k (full graph) cannot be scored on compact features and is not tested.
4. **Claims on fresh3** (paired question bootstrap, 1,000 draws, the same for every configuration, as A15):
   - **"Beats the paper":** the final configuration's AUROC 95% CI lower end is above **0.9308**. This is the single primary claim. Its F1 is reported against 0.8338, descriptively.
   - **"Beats SAPLMA":** the CI of (final − best-on-validation SP_N) lies above 0.
   - **Data size:** G_N and F_N against N, including A15's 5k models, reported descriptively.
5. **Label accuracy** (fuzzy: 1/50 on the dev eval half, 2/50 on the first fresh set) is printed next to every result.

### A16.5 Disk and GPU-time plan
Sizes are measured: compact features are about 4.3 GB per 1,000 answers (25.5% of the full 16.7), and pooled_last is 0.26 GB per 1,000.

| Step | New disk | Cumulative (ours) | GPU time |
|---|---|---|---|
| W1 answers + 4 labellers for val + t10k + t20k_add (22,000) | about 0.3 GB | 0.3 GB | about 1.5 h (generation 2.0, BLEURT 1.9 min per 1,000) |
| W2 compact features, val + t10k (12,000) | 51.6 GB | 52 GB | about 10 min |
| W3 view 10k + pooled_last | 3.1 GB | 55 GB | about 5 min |
| W4–W6 G10k, F10k (5 seeds each), SAPLMA | under 1 GB | 56 GB | about 1 h + 1 h + 10 min |
| 20k: t20k_add features + view 20k (view 10k pooled then removed) | +46 GB | about 101 GB | about 15 min + 1.8 h + 1.8 h + 15 min |
| 40k (gated): answers + labels for t40k_add, features, view | +97 GB | about 198 GB | about 2 h + 15 min + 3.4 h + 3.4 h + 30 min |
| fresh3: answers, features (both pools), scoring | +4.8 GB | | about 30 min |

- **Total GPU time:** about 8.5 h without 40k, about 18 h with it. G40k and F40k each exceed the 4 h walltime; training resumes from last.pt, so each is two chained jobs.
- **Free now:** 6 GB.
- **Freeable, all ours, each needing the user's approval:**
  - `cache/mistral-7b-instruct__short_pool5k/triviaqa/features` (78 GB): needed before W2.
  - `cache/mistral-7b-instruct__short/triviaqa/features` (16 GB), `cache/mistral-7b-instruct__short/truthfulqa/features` (13 GB), and `hf_cache/hub/models--Qwen--Qwen2.5-7B-Instruct` (15 GB): before 20k.
  - That is 122 GB, enough for 10k + 20k + fresh3 (about 106 GB) with about 20 GB to spare. 40k needs about 100 GB more, which only other users can free.
- **Guard:** a16_feats refuses below `A16_MIN_GB` free (W2: 60).

### A16.6 TruthfulQA
- **No further work.**
- I found no legitimate way to improve it without changing labels for score:
  - every one of its 817 questions is in the CV folds, which are already opened;
  - no unused TruthfulQA data exists;
  - the only independent labeller tried (Qwen) failed rule D.
- Applying a TriviaQA-trained detector to TruthfulQA would be a different method (cross-dataset transfer) and only a second evaluation on already-opened folds. It is not proposed.

### A16.7 Chain W (10k). W1 fits in the 6 GB free now; W2 needs the pool5k features deleted first (guard: 60 GB)

```bash
# ---- variables ----
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
PS=EXP=plus_short
QA="fuzzy=fuzzy_match match_or_rouge=match_or_rouge rouge_diff=rouge_diff bleurt=bleurt"
A16_10K="cache_tag=short_a16_10k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
# ---- chain ----
cd "$PROJ"
df -h /Data4 | tail -1            # W1 ~0.3 GB; W2 refuses below 60 GB free
W1=$(qsub -v DATASET=triviaqa,$PS,STAGES=a16_gen,A16_BLOCKS="val t10k t20k_add",LABEL_SETS="$QA" run_experiment.pbs)
W2=$(qsub -W depend=afterany:$W1 -v DATASET=triviaqa,$PS,STAGES=a16_feats,A16_BLOCKS="val t10k",A16_MIN_GB=60,EXTRA_OVERRIDES="features.min_free_disk_gb=5" run_experiment.pbs)
W3=$(qsub -W depend=afterany:$W2 -v DATASET=triviaqa,$PS,STAGES=a16_view,A16_SIZE=10k run_experiment.pbs)
W4=$(qsub -W depend=afterany:$W3 -v DATASET=triviaqa,$PS,RUN=a16_g10k,EXTRA_OVERRIDES="$A16_10K",STAGES="train eval_val" run_experiment.pbs)
W5=$(qsub -W depend=afterany:$W4 -v DATASET=triviaqa,$PS,RUN=a16_f10k,EXTRA_OVERRIDES="$A16_10K nsr.noise=fam",STAGES="train eval_val" run_experiment.pbs)
W6=$(qsub -W depend=afterany:$W5 -v DATASET=triviaqa,$PS,RUN=a16_baselines10k,EXTRA_OVERRIDES="$A16_10K",STAGES=probes,PROBE_METHODS=saplma run_experiment.pbs)
echo "$W1 $W2 $W3 $W4 $W5 $W6"
```
- **If W2 stops on the guard (exit 3):** W3–W6 fail without effect, and W2–W6 are resubmitted after the deletion.
- **Two guards in W2:** `features.min_free_disk_gb=5` lowers extract's own guard (default 20). Otherwise 60 GB free minus 51.6 GB of features would trip it, the chain-V failure. Both guards now require about 57 GB. Extraction resumes per file if stopped.

### A16b (recorded 2026-11-18 02:22 IST by the user, before any A16 answer, feature, run or result)
- In addition to the primary claim (A16.4 rule 4: fresh3 AUROC 95% CI lower end above 0.9308), report one secondary, descriptive comparison: the final configuration's fresh3 seed-mean AUROC against the paper's 0.931, with its 95% bootstrap CI and the share of bootstrap draws above 0.931.
- It is labelled descriptive because the paper reports no interval. The primary claim and its wording are unchanged.

### A16.8 Chain X (20k), prepared 2026-11-18 by Claude; submitted by the user after chain W has finished
**Corrections to §16.5** (no result is involved):
- `hf_cache/hub/models--Qwen--Qwen2.5-7B-Instruct` and `cache/mistral-7b-instruct__short/truthfulqa/features` were already gone on 2026-11-18. Their parent directories are dated 2026-11-17 13:26 IST. Not done by Claude; awaiting the user's confirmation (run_log).
- The 10k view's pooled file cannot be removed: `fresh_linear` re-checks SAPLMA's validation predictions from it. Only its TRAIN rows can go (D2).

**Disk budget.** Units are GiB as df shows them. Compact features are 3.5–4.0 GiB per 1,000; the real samples gave 22.6% and 25.5% of 15.6 GiB, and W2 will measure the true value. Pooled_last is 0.244 GiB per 1,000 rows.

| Step | Conservative / expected free after |
|---|---|
| now | 87 |
| after W (12k features 48 / 42, 10k view pooled 2.9, answers 0.5) | 35.6 / 41.6 |
| D1 `old-short` +13.5, D3 `compact-a15-val` +7.6, D2 `shrink-pooled 10k` +2.4 | 59.1 / 65.1 |
| after X (t20k_add features 40 / 35, 20k view pooled 5.4, outputs 0.3) | 13.4 / 24.4 |
| D2 `shrink-pooled 20k` +4.9 | 18.3 / 29.3 |
| fresh3 (1,000 compact + two pools) | 13.8 / 25.3 |

- **Without D3,** about 6 GiB would remain in the conservative case, so D1 and D3 are needed and D2 is cheap.
- **Disk steps:** `patches/a16_after_W/free_disk_for_chainX.py` (dry run by default; `--yes` acts and appends to docs/disk_deletions.jsonl). Dry runs on 2026-11-18:
  - D1: 850 files, 14.5 GB;
  - D3: 650 files, 11.0 → 2.8 GB, every answer-only sample identical;
  - D2 10k: refused until SAPLMA 10k exists.
- **What each costs:**
  - D1: the old short-answer models cannot be retrained, and the old test split cannot be re-scored (answers kept; about 1 min GPU to re-extract).
  - D3: the full-graph models (R5k, the old R runs) can no longer be run even on validation. graph_item refuses compact records; it does not silently differ. G5k and F5k score identically.
  - D2: SAPLMA at that size cannot be retrained.

```bash
# ---- after chain W has finished; disk steps first ----
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
conda activate tracklgd
python patches/a16_after_W/free_disk_for_chainX.py old-short --yes
python patches/a16_after_W/free_disk_for_chainX.py compact-a15-val --yes
python patches/a16_after_W/free_disk_for_chainX.py shrink-pooled 10k --yes
df -h /Data4 | tail -1            # X1 refuses below 48 GB free
# ---- variables ----
PS=EXP=plus_short
A16_20K="cache_tag=short_a16_20k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
# ---- chain X ----
X1=$(qsub -v DATASET=triviaqa,$PS,STAGES=a16_feats,A16_BLOCKS="t20k_add",A16_MIN_GB=48,EXTRA_OVERRIDES="features.min_free_disk_gb=5" run_experiment.pbs)
X2=$(qsub -W depend=afterany:$X1 -v DATASET=triviaqa,$PS,STAGES=a16_view,A16_SIZE=20k run_experiment.pbs)
X3=$(qsub -W depend=afterany:$X2 -l walltime=08:00:00 -v DATASET=triviaqa,$PS,RUN=a16_g20k,EXTRA_OVERRIDES="$A16_20K",STAGES="train eval_val" run_experiment.pbs)
X4=$(qsub -W depend=afterany:$X3 -l walltime=08:00:00 -v DATASET=triviaqa,$PS,RUN=a16_f20k,EXTRA_OVERRIDES="$A16_20K nsr.noise=fam",STAGES="train eval_val" run_experiment.pbs)
X5=$(qsub -W depend=afterany:$X4 -v DATASET=triviaqa,$PS,RUN=a16_baselines20k,EXTRA_OVERRIDES="$A16_20K",STAGES=probes,PROBE_METHODS=saplma run_experiment.pbs)
echo "$X1 $X2 $X3 $X4 $X5"
# after X5: python patches/a16_after_W/free_disk_for_chainX.py shrink-pooled 20k --yes
```
- **Answers and labels:** the t20k_add answers and its four labellers come from W1, which uses `A16_BLOCKS="val t10k t20k_add"`.
- **Expected GPU time,** about 4.5 h:
  - X1: about 10 min (10,000 compact extractions);
  - X2: about 5 min;
  - X3 and X4: about 2 h each (5 seeds; A15 took about 6.6 min per seed for 5,850 graphs);
  - X5: about 20 min.
- **Walltime:** 8 h for X3 and X4, because the queue has no walltime maximum (default 1 h). If one is killed anyway, resubmitting the same job resumes: finished seeds are skipped and the running seed restarts from last.pt.
- **If X1 stops on its guard (exit 3):** X2–X5 fail without effect, as in W. Free disk, then resubmit X1–X5.

### A16.9 40k: disk options. To be decided before any A16 result (rule 2 stays: disk and time only)
- **The gap:** after X and D2 20k, 18 / 29 GiB are free. The 40k step needs:
  - t40k_add answers and labels: 0.3;
  - its features: 80 / 70;
  - the 40k view's pooled states: 10.2;
  - a 5 GiB guard.
  - That is **95.5 / 85.5 GiB, short by about 77 / 56 GiB.**
- **GPU time for 40k:** about 10.5 h (answers and labels 1.4 h, features and view 0.3 h, G40k and F40k about 4 h each, SAPLMA 0.5 h).

| Option | Disk effect | Method change | Cost |
|---|---|---|---|
| O1 a directory on /Data3 (682 GB free; per-user directories exist; we have no write access) | solves it | none | an admin request; about 1 h of code so the A16 master can use a second feature directory |
| O2 int8 training features: per-(layer, channel) scales fixed from t10k; t40k_add stored int8, and the 20k existing TRAIN files converted after X; validation and fresh3 stay bf16 | frees 40 / 35 and stores t40k_add at 40 / 35: fits with 3 / 14 GiB to spare | yes: the 40k models train on int8-rounded inputs | about 2–3 h of code and tests; CPU conversion about 1 h; a pre-declared gate (below); 10k/20k models cannot be retrained (they are already trained; fresh3 scoring needs only validation + fresh3, with patch 01) |
| O3 cut 40k | 0 | none | the scaling curve is 10k / 20k on the same validation and fresh3, plus the A15 5k references |
| O4 30k (a seeded 10,000 of t40k_add) in bf16 | needs about 53 / 48 GiB: still short by 35 / 19 | none | does not fit without O1 or O2 |
| O5 low-value deletions: TriviaQA evidence documents in CASE_STUDY (4.8, never read; re-downloadable), old scored caches hs / fresh / short_fresh / short_fresh2 / baseline (3.9), short_a15 pooled_mean (1.4) | +10 | none | those sets can no longer be re-scored; the raw evidence would need re-downloading |
| O6 features computed on the fly for t40k_add | 0 extra disk | none | about 30 h of extra GPU and new code: not proposed |
| O7 /dev/shm (RAM) | n/a | none | volatile, on the only shared node; PBS may count it against mem=32gb: not proposed |

- **O2 gate** (validation only, before any 40k training): G20k and F20k score the 2,000 validation questions from int8-rounded validation features.
  - It passes if |ΔAUROC| ≤ 0.002 for both and the Spearman correlation of predictions is ≥ 0.995.
  - Otherwise 40k is cut and the int8 files are deleted.
- **Claude's recommendation:** ask the admin for space on /Data3 now (O1). If there is none by the time X finishes, cut 40k (O3). O2 only if the 40k point is worth a method caveat. At about +0.017 AUROC per doubling, 40k is unlikely to decide the primary claim.

### A16.10 Pending code (prepared 2026-11-18, NOT applied; patches/a16_after_W/README.md)
- **01 `eval_without_train_features`:** `build_loaders(parts=...)`, and `evaluate` builds only val + test.
  - Without it, A15's G5k and F5k cannot be scored on fresh3: their 4,500 pool5k train files were deleted, and the dataset constructor checks that every train file exists.
  - Checked: G5k and F5k validation AUROC reproduced from the remaining files.
  - Apply after W, before any fresh3 scoring. SP5k needs nothing deleted: fresh_linear applies models.pt to short_a15's pooled validation rows.
- **02 `gpu_wait`:** before each GPU stage, wait until the slice has the stage's memory free; otherwise exit 4 after 120 min. Apply only after W and with the user's approval.
- **A16b's "share of bootstrap draws above the threshold":** computed after scoring from the saved per-seed fresh3 predictions with the same draws as the CI (`bootstrap_mean_auroc_ci`, seed 0, 1,000 draws). No code change before then.

### A16c (2026-11-18, ~10:30 IST): CPU offload of the LLM. Engineering change only; no change to the method
**Why.** Since 02:30 another user has held about 27.5 GB of our fixed slice (MIG-c747c071, 40,448 MiB), so only about 12.6 GiB is free. Mistral-7B bf16 needs 13.5 GiB for its weights alone, so W1 cannot load it (job 43682). Requested by the user.

**What.** `llm.offload_gpu_gib: X` (default null = as before; src/features/llm.py `placement`):
- `device_map="auto"`, `max_memory={0: "X GiB", "cpu": "24GiB"}`. The cpu cap is 24 GiB, not 200, because the PBS job limit is mem=32gb; only 5.9 GiB is used.
- With **X = 8**:
  - 18 of the 32 decoder layers stay on the GPU, plus the embeddings (7.56 GiB);
  - layers 18–31, the final norm and lm_head (5.93 GiB = 6.37 GB) are held in CPU RAM;
  - accelerate's hooks copy each held layer to the GPU right before its forward, run it there, and free it.
- **Nothing is computed on the CPU.** Every stage that loads the LLM goes through `load_llm`: generate, extract, sampling, the relabel judges. BLEURT and the lm_head-only signals are separate, small processes and are unchanged.
- If the slice has at least `llm.offload_skip_if_free_gib` (20) free at load time, everything is loaded on the GPU as before.
- **Memory with X = 8:**
  - weights at most 7.96 GiB: the resident ones plus the one layer being copied;
  - extraction activations (batch 8, all 32 attention maps): about 0.5 GiB for a typical chunk (T = 82), 2.1 GiB for the longest (T = 232, pool5k);
  - generation (batch 16) needs less;
  - with about 0.5 GiB of CUDA context, the peak is about 9.0 GiB typical and 10.6 GiB worst case against 12.6 GiB free.

**Why the answers and features are the same as with the all-GPU load:**
- The held weights are exact copies: bf16 → bf16, no cast (accelerate `set_module_tensor_to_device`, dtype = the model's own).
- Every operation runs on the same GPU, with the same kernels, on tensors of the same shapes:
  - same batch composition and padding as before (generation 16, left pad; extraction 8, right pad);
  - same eager attention;
  - same cuBLAS workspace (`CUBLAS_WORKSPACE_CONFIG`);
  - same software (torch 2.5.1, transformers 4.46.3, accelerate 1.1.1; unchanged since 2026-10-29).
- The hooks only move tensors and use no random numbers. Sampling (T 0.6, top-k 50, top-p 0.9, seed 42) therefore draws the same random stream.
- **This is expected, not assumed.** The PBS stage `offload_check` (src/features/offload_check.py) tests it on GPU before W1 generates anything. It reads the A15 pool5k cache: answers and features made on this slice on 2026-11-16, in one uninterrupted run, so its batches can be replayed exactly.
  - **Generation:** it replays the first 4 generation batches (64 answers) from the seed. Every answer and label must equal the stored one.
  - **Features:** it replays the first 6 extraction chunks that contain a stored validation file (10 files). Hidden states, top-k edges, weights and masks must be bit-identical (`torch.equal`).
  - **Failure:** any difference → exit 5, and W1 stops before `a16_gen`.
  - **Report:** it records GPU memory and the time per batch, with projected hours, in logs/a16c_offload_check_<job>.json.
  - It opens no test or fresh set and writes nothing in pool5k. The CPU `--plan` run (2026-11-18) rebuilt all 10 sequences with matching n_tokens / answer_start / label.

**Speed.** Each forward pass copies 6.37 GB over PCIe (H100 PCIe Gen5, ordinary pageable memory; about 12–25 GB/s expected, not yet measured).

| Job | All-GPU | Offloaded (X = 8), estimate | Walltime |
|---|---|---|---|
| W1 generation (22,000; 1,375 batches × up to 32 forwards; all-GPU 1.9 s per batch) | 0.7 h | 10–19 s per batch → 3.8–7.2 h (11 h at 8 GB/s) | |
| W1 labellers (BLEURT 1.9 min per 1,000; CPU sets) | 0.8 h | unchanged (BLEURT fits on GPU) | |
| **W1 total** (+ offload_check about 5 min) | 1.5 h | **4.7–8 h; worst case about 12 h** | **16 h** (the 4 h default is not enough) |
| W2 extraction (12,000; 1,500 chunks; all-GPU 0.31 s per chunk) | 0.15 h | 0.56–0.84 s per chunk → 0.25–0.4 h | 4 h default |
| W3–W6 (no LLM) | unchanged | unchanged | default; X3/X4 8 h as before |
| X1 extraction (10,000) | 0.15 h | 0.2–0.35 h | default |

- **If W1 runs out of walltime:**
  - generation resumes per batch;
  - W2 refuses on missing answers ("requested ids have no answer") without extracting;
  - W1 (without offload_check) and W2–W6 are then resubmitted.
- **Option not taken:** pinned host memory could roughly halve the copy time. It is untested on this GPU and not needed to fit the walltime.

**Chain W with A16c** (submitted by the user after stopping ~/submit_chainW_when_free.sh; Claude submits nothing):
```bash
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"; cd "$PROJ"
PS=EXP=plus_short
QA="fuzzy=fuzzy_match match_or_rouge=match_or_rouge rouge_diff=rouge_diff bleurt=bleurt"
OFF="llm.offload_gpu_gib=8"
A16_10K="cache_tag=short_a16_10k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
df -h /Data4 | tail -1            # W2 refuses below 60 GB free
W1=$(qsub -l walltime=16:00:00 -v DATASET=triviaqa,$PS,STAGES="offload_check a16_gen",A16_BLOCKS="val t10k t20k_add",LABEL_SETS="$QA",EXTRA_OVERRIDES="$OFF" run_experiment.pbs)
W2=$(qsub -W depend=afterany:$W1 -v DATASET=triviaqa,$PS,STAGES=a16_feats,A16_BLOCKS="val t10k",A16_MIN_GB=60,EXTRA_OVERRIDES="features.min_free_disk_gb=5 $OFF" run_experiment.pbs)
W3=$(qsub -W depend=afterany:$W2 -v DATASET=triviaqa,$PS,STAGES=a16_view,A16_SIZE=10k run_experiment.pbs)
W4=$(qsub -W depend=afterany:$W3 -v DATASET=triviaqa,$PS,RUN=a16_g10k,EXTRA_OVERRIDES="$A16_10K",STAGES="train eval_val" run_experiment.pbs)
W5=$(qsub -W depend=afterany:$W4 -v DATASET=triviaqa,$PS,RUN=a16_f10k,EXTRA_OVERRIDES="$A16_10K nsr.noise=fam",STAGES="train eval_val" run_experiment.pbs)
W6=$(qsub -W depend=afterany:$W5 -v DATASET=triviaqa,$PS,RUN=a16_baselines10k,EXTRA_OVERRIDES="$A16_10K",STAGES=probes,PROBE_METHODS=saplma run_experiment.pbs)
echo "$W1 $W2 $W3 $W4 $W5 $W6"
```
- **Chain X (§16.8):** X1 adds `$OFF` to its EXTRA_OVERRIDES (`"features.min_free_disk_gb=5 $OFF"`). It is harmless if the slice is free again (offload is skipped when 20 GiB is free).
- **Not covered by A16c:** W4–W6 load no LLM, and their GPU memory on the shared slice has not been measured. If one runs out of memory, it is resubmitted; patch 02 (gpu_wait) would make it wait instead.
- **Patch 02 updated (still NOT applied):**
  - offloaded LLM stages wait for X × 1024 + 3,000 MiB (X = 8: 11,192), not 18,000;
  - `offload_check` counts as an LLM stage;
  - it still applies cleanly to the edited run_experiment.pbs.
- **Code changed for A16c**, at the user's request (an exception to "no edits until W has finished"):
  - src/features/llm.py (`placement`, `load_llm`);
  - configs/default.yaml (3 llm keys, default off);
  - run_experiment.pbs (stage `offload_check` and its header comment);
  - new src/features/offload_check.py.
  - Without `llm.offload_gpu_gib`, behaviour is exactly as before.

#### A16c addendum (recorded 2026-11-19 09:30 IST): offload settings and generation batch size as actually run
- **Settings used in chain W (user):**
  - `llm.offload_gpu_gib=8` with `llm.offload_skip_if_free_gib=1000`, i.e. offload FORCED even when the slice had room (43775 loaded with 25.3 GiB free);
  - `generation.batch_size=64` from answer 4,513 on (job 43775).
- **Who made which A16 answers** (cache short_a16, generations.jsonl, 22,000 rows, all ids unique):

| Answers | Job | Load | Batch | Time |
|---|---|---|---|---|
| 1–720 | 43714 (waiter's chain, 2026-11-18 11:34) | all-GPU | 16 | then out of GPU memory: other processes grew |
| 721–4,512 | 43740 (`offload_check a16_gen`) | CPU offload, X = 8 | 16 | 34.7 s per batch = 2.17 s per answer; ended after 3,792 answers, no error in its log |
| 4,513–22,000 | 43775 | CPU offload, forced | **64** | 10,034 s for 17,488 = 0.57 s per answer |

- **Offload check (43740, before any A16 answer of that job):** 64 replayed pool5k answers equal the stored ones, and 10 pool5k feature files are bit-identical (`torch.equal`); 0 differences. GPU peak allocated 8.27 GiB (reserved 8.31) with 12.4 GiB free. Report: logs/a16c_offload_check_43740.json.
- **The speed estimate in A16c was wrong.** Copies ran at about 6 GB/s, not 12–25: 34.7 s per batch of 16, projecting 13.3 h for W1. That is why the user moved to batch 64. W2 (offloaded extraction, 12,000) took 1,939 s, against the check's projection of 0.59 h.
- **What "identical" covers:**
  - Answers 1–4,512 were made at batch 16. The offloaded ones are what the all-GPU load gives (checked).
  - **Answers 4,513–22,000 (batch 64) are not identical to what batch 16 would have produced.** Larger batches change the left padding and matmul shapes, and the sampler draws its random numbers in a different order. They come from the same model, prompt and sampling settings (T 0.6, top-k 50, top-p 0.9), so the same answer distribution, but not the same individual samples.
  - Every resumed generation job re-seeds at 42, as before (resume semantics unchanged).
  - This is an engineering change, not a method change: no setting of the answer distribution, the labels, the features or the models changed. Features for all 12,000 W2 answers were extracted with the offload load and are exactly what the all-GPU load gives for those answers.
- **fresh3 answers** are generated the same way as most training answers: forced offload, batch 64 (user, 2026-11-19).

### A16d (recorded 2026-11-19 09:30 IST by Claude for the user; after the 10k validation results, before any 20k result; fresh3 unread)
1. **40k is cut from A16 (O3)** (rule 2: disk and time only, never results).
   - **User's reason:** it does not fit the disk, and the admin cannot be reached.
   - **Note (Claude):** at 09:19 df showed **568 GiB free** on /Data4 (other users freed space since 2026-11-18, when 104 GB were free). The rule-2 disk condition (105 GB) is therefore met at the moment. The cut still stands under rule 2 on time: the user does not approve the 40k GPU time with submission due 20 Nov. That time is 20,000 more answers (about 3 h offloaded at batch 64), their features (about 1 h) and G40k (about 14 h at the 10k rate).
   - **A later 40k** would be a new amendment with its own new sealed test set drawn from the unused rc-train questions, never fresh3.
2. **20k trains only G20k and SAPLMA20k; F20k is dropped for time.**
   - F tied G at 5k (A15) and at 10k (validation: F10k 0.9038 ± 0.0022 vs G10k 0.9035 ± 0.0018, gap 0.0003 < one std).
   - A 20k model needs about 7 h, and the submission is due 20 Nov.
   - The noise model stays reported at 5k and 10k, and F10k is scored on fresh3 with the others.
3. **Rule 1, made mechanical before any 20k result** (Claude's clarification; the user may object before chain X ends):
   - candidates are the trained A16 G/F runs (G10k, F10k, G20k);
   - "within one seed std of the leader" uses the **leader's** std as `summary_val.json` reports it (population std over the 5 seeds, the figure quoted for A15);
   - implemented and self-tested in scripts/make_final_config_a16.py.
4. **Rule 3 becomes:** fresh3 scores G10k, F10k, G20k, SP10k, SP20k, plus A15's G5k, F5k and SP5k. Each is scored once.

**10k validation (2,000 questions, 5 seeds; chain W):**
- G10k: 0.9035 ± 0.0018 (seeds 0.9029 / 0.9020 / 0.9070 / 0.9035 / 0.9023);
- F10k: 0.9038 ± 0.0022 (0.9017 / 0.9015 / 0.9071 / 0.9055 / 0.9030);
- SP10k (SAPLMA, layer 16 chosen on validation): 0.8766 ± 0.0027;
- for reference, A15 on its own 650 validation questions (not comparable): G5k 0.8886, F5k 0.8898, SP5k 0.8519.

### A16.11 Chain X (20k, A16d) and the fresh3 step, prepared 2026-11-19 by Claude; submitted by the user
Disk at 09:19: 568 GiB free. **No deletion is needed:**
- X writes about 45 GiB: t20k_add compact features 39.5 GiB (W2 measured 3.95 GiB per 1,000) and the 20k view's pooled_last 5.4 GiB;
- fresh3 writes about 4.5 GiB;
- about 518 GiB would remain.

The disk steps of §16.8 (D1 old-short +13.5 GiB, D3 compact-a15-val +7.6 GiB, D2 shrink-pooled 10k +2.4 GiB) are only a fallback if df drops below 60 GiB before X1. They remove capabilities, so they are not used otherwise.

```bash
# ---- chain X ----
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
df -BG /Data4 | tail -1          # X1 refuses below 50 GiB free (A16_MIN_GB)
PS=EXP=plus_short
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
A16_20K="cache_tag=short_a16_20k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
X1=$(qsub -v DATASET=triviaqa,$PS,STAGES=a16_feats,A16_BLOCKS="t20k_add",A16_MIN_GB=50,EXTRA_OVERRIDES="features.min_free_disk_gb=5 $OFF" run_experiment.pbs)
X2=$(qsub -W depend=afterany:$X1 -v DATASET=triviaqa,$PS,STAGES=a16_view,A16_SIZE=20k run_experiment.pbs)
X3=$(qsub -W depend=afterany:$X2 -l walltime=12:00:00 -v DATASET=triviaqa,$PS,RUN=a16_g20k,EXTRA_OVERRIDES="$A16_20K",STAGES="train eval_val" run_experiment.pbs)
X4=$(qsub -W depend=afterany:$X3 -v DATASET=triviaqa,$PS,RUN=a16_baselines20k,EXTRA_OVERRIDES="$A16_20K",STAGES=probes,PROBE_METHODS=saplma run_experiment.pbs)
echo "$X1 $X2 $X3 $X4"
```
- **Time:**
  - X1: about 0.45 h (1,250 chunks at W2's 1.29 s);
  - X2: about 15 min (the 10k view took 7 min);
  - X3: about 6 h (G10k took 2.9 h, about 35 min per seed); walltime 12 h, and a resubmitted X3 skips finished seeds and restarts the running one from last.pt;
  - X4: about 10 min.
- **If X3 is cut:** resubmit the same X3 line, then X4 with `-W depend=afterany:<new X3>`.

**fresh3 step** (after X4 has finished and G20k / SP20k validation exist; run by the user in this order):
```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
# 1. patch 01 (evaluation builds only validation + test loaders; needed for A15 G5k/F5k, whose train files are gone)
patch -p1 --dry-run < patches/a16_after_W/01_eval_without_train_features.diff && patch -p1 < patches/a16_after_W/01_eval_without_train_features.diff
# 2. rule 1 on validation -> docs/final_config_a16.md (+ .json) with the UNSEAL line (preview first, then write)
python scripts/make_final_config_a16.py && python scripts/make_final_config_a16.py --write
# 3. generate + extract fresh3 (forced offload, batch 64), then score every configuration once
PS=EXP=plus_short
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
A16="graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
A15="cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh3"
ANSG="graph.token_scope=answer"
Y1=$(qsub -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="cache_tag=short_a16_10k $A16 features.min_free_disk_gb=5 generation.batch_size=64 $OFF",FRESH_MIN_GB=15,STAGES=fresh_gen run_experiment.pbs)
Y2=$(qsub -W depend=afterany:$Y1 -v DATASET=triviaqa,$PS,RUN=a16_g20k,EXTRA_OVERRIDES="cache_tag=short_a16_20k $A16",STAGES=eval_fresh run_experiment.pbs)
Y3=$(qsub -W depend=afterany:$Y2 -v DATASET=triviaqa,$PS,RUN=a16_g10k,EXTRA_OVERRIDES="cache_tag=short_a16_10k $A16",STAGES=eval_fresh run_experiment.pbs)
Y4=$(qsub -W depend=afterany:$Y3 -v DATASET=triviaqa,$PS,RUN=a16_f10k,EXTRA_OVERRIDES="cache_tag=short_a16_10k $A16 nsr.noise=fam",STAGES=eval_fresh run_experiment.pbs)
Y5=$(qsub -W depend=afterany:$Y4 -v DATASET=triviaqa,$PS,RUN=a15_g5k,EXTRA_OVERRIDES="$A15 $ANSG",STAGES=eval_fresh run_experiment.pbs)
Y6=$(qsub -W depend=afterany:$Y5 -v DATASET=triviaqa,$PS,RUN=a15_g5k_fam,EXTRA_OVERRIDES="$A15 $ANSG nsr.noise=fam",STAGES=eval_fresh run_experiment.pbs)
Y7=$(qsub -W depend=afterany:$Y6 -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="cache_tag=short_a16_20k $A16",STAGES=fresh_linear,FRESH_SPECS="a16_baselines20k/plus_probes:saplma" run_experiment.pbs)
Y8=$(qsub -W depend=afterany:$Y7 -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="cache_tag=short_a16_10k $A16",STAGES=fresh_linear,FRESH_SPECS="a16_baselines10k/plus_probes:saplma" run_experiment.pbs)
Y9=$(qsub -W depend=afterany:$Y8 -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="$A15",STAGES=fresh_linear,FRESH_SPECS="a15_baselines/plus_probes:saplma" run_experiment.pbs)
echo "$Y1 $Y2 $Y3 $Y4 $Y5 $Y6 $Y7 $Y8 $Y9"
# 4. after Y9 (CPU): tables, claims and A16b
python scripts/final_tables_a16.py
```
- **fresh_gen:**
  - writes cache `short_fresh3`: `fresh_overrides` maps `short_a16_10k` to `short_fresh3` and keeps `store_scope=answer`, so the features are compact and the pooled states are `last` + `mean`;
  - every model above reads that same cache;
  - time: about 30 min (16 batches of 64 at about 37 s each, extraction about 3 min, pooling).
- **Scoring jobs:** a few minutes each. Every one opens fresh3 through `require_unsealed` (one access-log line each) and refuses a second scoring.
- **Checks done 2026-11-19 (CPU):**
  - `make_final_config_a16.py --selftest`: 5 rule-1 cases pass.
  - Real preview: refuses (no G20k / SP20k validation yet).
  - Scratch run with made-up 20k summaries: writes the .md / .json and the UNSEAL line once, then refuses to overwrite. The scratch tree was deleted; the real docs are untouched.
  - `final_tables_a16.py --selftest-a15`: the same code on A15 / fresh2 reproduces docs/final_results_a15.json exactly (7 configurations, 9 pairs).
  - Patch 01 still applies.

### A16e (recorded 2026-11-19 ~09:35 IST by the user; before any 20k or 40k result; fresh3 unread). Replaces A16d item 1
- **40k is REINSTATED** (rule 2, disk and time only).
  - Disk: the 09:19 check showed 568 GiB free, so rule 2's 105 GB condition is met.
  - Time: the user approves the GPU time (about 17 h after chain X).
- **F40k is not trained** (same reason as F20k). G20k and SAPLMA20k stay as in chain X (43894–43897).
- **Rule-1 tie tolerance** (the leader's reported population std, A16d item 3): confirmed by the user.
- **Rules 1 and 3 now:**
  - rule-1 candidates are G10k, F10k, G20k, G40k;
  - fresh3 scores G10k, F10k, G20k, G40k, SP10k, SP20k, SP40k, plus A15's G5k, F5k and SP5k, each once;
  - SAPLMA's comparator is its best size on validation among 10k / 20k / 40k.
  - scripts/make_final_config_a16.py and final_tables_a16.py are updated accordingly.
- **fresh3 stays sealed until G40k and SAPLMA40k validation results exist.** make_final_config_a16.py refuses until then.

### A16.12 Chain Z (40k), prepared 2026-11-19 by Claude; queued by the user behind X4 (43897)
**How a16_gen behaves when only t40k_add is requested (CPU test, 2026-11-19, scratch copies of the master cache):**
- `prepare` with `dataset.a16_blocks=[t40k_add]` REWRITES the master questions file with only the 20,000 t40k_add questions.
- `generate` would then do exactly t40k_add.
- **But** `relabel --ids all` iterates all cached answers (22,000 + 20,000) and looks up each answer's question in that file. It stops with `KeyError: 'bb_1'` (reproduced), after 3 h of generation, and no label would be written for t40k_add.
- **Fix, no code change:** request all four blocks, `A16_BLOCKS="val t10k t20k_add t40k_add"`.
  - prepare writes the 42,000-question superset; the 22,000 existing question records are unchanged.
  - generate skips the 22,000 answered questions and does exactly the 20,000 t40k_add, in the same sorted order and batches as a t40k_add-only run.
  - relabel covers all 42,000 answers.
  - Tested: fuzzy, match_or_rouge and rouge_diff relabelled on the 22,000 existing answers are identical to the stored labels.
  - BLEURT (GPU, not testable here) is recomputed for all 42,000, about 80 min. It is deterministic and expected identical. The 10k / 20k views keep their own label copies, and no 40k model uses BLEURT (F40k is not trained). Compare old-id labels afterwards (below).
- The master split.json is left as generated (22,000; "exists, keeping it"). Nothing reads it except relabel's log counts; views take their split from data/plus/triviaqa_a16_ids.json.

**Disk:**
- t40k_add compact features 79 GiB (20 × 3.95) + the 40k view's pooled_last 10.3 GiB (42,000 rows) ≈ 90 GiB.
- Free at 09:28: 566 GiB; after X about 521; after Z about 431; after fresh3 about 427.
- Guard: Z2 refuses below 100 GiB free (and extract's own guard keeps 5 GB).

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
cp -a cache/mistral-7b-instruct__short_a16/triviaqa/labels cache/mistral-7b-instruct__short_a16/triviaqa/labels_before_Z1   # small; for the check after Z1
PS=EXP=plus_short
QA="fuzzy=fuzzy_match match_or_rouge=match_or_rouge rouge_diff=rouge_diff bleurt=bleurt"
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
A16_40K="cache_tag=short_a16_40k graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
Z1=$(qsub -W depend=afterany:43897 -l walltime=10:00:00 -v DATASET=triviaqa,$PS,STAGES=a16_gen,A16_BLOCKS="val t10k t20k_add t40k_add",LABEL_SETS="$QA",EXTRA_OVERRIDES="generation.batch_size=64 $OFF" run_experiment.pbs)
Z2=$(qsub -W depend=afterany:$Z1 -v DATASET=triviaqa,$PS,STAGES=a16_feats,A16_BLOCKS="t40k_add",A16_MIN_GB=100,EXTRA_OVERRIDES="features.min_free_disk_gb=5 $OFF" run_experiment.pbs)
Z3=$(qsub -W depend=afterany:$Z2 -v DATASET=triviaqa,$PS,STAGES=a16_view,A16_SIZE=40k run_experiment.pbs)
Z4=$(qsub -W depend=afterany:$Z3 -l walltime=20:00:00 -v DATASET=triviaqa,$PS,RUN=a16_g40k,EXTRA_OVERRIDES="$A16_40K",STAGES="train eval_val" run_experiment.pbs)
Z5=$(qsub -W depend=afterany:$Z4 -v DATASET=triviaqa,$PS,RUN=a16_baselines40k,EXTRA_OVERRIDES="$A16_40K",STAGES=probes,PROBE_METHODS=saplma run_experiment.pbs)
echo "$Z1 $Z2 $Z3 $Z4 $Z5"
# after Z1 (CPU): the 22,000 earlier answers keep their labels in all four sets
python -c "
import json; d='cache/mistral-7b-instruct__short_a16/triviaqa/'
for s in ('fuzzy','match_or_rouge','rouge_diff','bleurt'):
    a=json.load(open(d+'labels_before_Z1/'+s+'.json'))['labels']; b=json.load(open(d+'labels/'+s+'.json'))['labels']
    print(s, len(b), 'old ids identical:', all(b[i]==v for i,v in a.items()), sum(b[i]!=v for i,v in a.items()), 'differ')"
```
- **Time** (rates measured in chain W):
  - Z1: generation 20,000 at 0.57 s per answer ≈ 3.2 h, plus labellers over 42,000 (BLEURT ≈ 80 min, CPU sets ≈ 10 min) ≈ 4.8 h; walltime 10 h.
  - Z2: 2,500 chunks at 1.29 s ≈ 0.9 h.
  - Z3: about 25 min.
  - Z4: G40k ≈ 11.6 h (4 × G10k's 2.9 h); walltime 20 h.
  - Z5: about 20–30 min.
  - **Total ≈ 18 h after X.**
- **If a job is cut:**
  - resubmitting Z1 skips finished answers and reruns the labellers;
  - a resubmitted Z4 skips finished seeds and resumes the running one from last.pt;
  - then re-queue the later jobs behind it.
- **Only one TrackLGD job may run at a time** (pbs_gpu_policy.sh). If X3 is resubmitted, Z1 must be re-queued behind the new X3/X4, or it exits 3 without doing anything.

**fresh3 step (replaces the one in A16.11):** after Z5 has finished and G40k / SAPLMA40k validation exist.
- Steps 1–2 are unchanged: patch 01; `make_final_config_a16.py` preview, then `--write`.
- The scoring chain is A16.11's Y1–Y9 plus two jobs:
```bash
YG40=$(qsub -W depend=afterany:$Y9 -v DATASET=triviaqa,$PS,RUN=a16_g40k,EXTRA_OVERRIDES="cache_tag=short_a16_40k $A16",STAGES=eval_fresh run_experiment.pbs)
YS40=$(qsub -W depend=afterany:$YG40 -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="cache_tag=short_a16_40k $A16",STAGES=fresh_linear,FRESH_SPECS="a16_baselines40k/plus_probes:saplma" run_experiment.pbs)
python scripts/final_tables_a16.py        # after YS40 (CPU)
```
- **Checks (2026-11-19, CPU):**
  - make_final_config_a16.py `--selftest`: 9 cases pass (4 new with G40k);
  - real preview refuses (no G20k / G40k / SP20k / SP40k validation);
  - scratch run with made-up summaries: refuses while G40k is missing; with it, writes once (final G40k in that made-up case), then refuses to overwrite; scratch deleted;
  - final_tables_a16.py `--selftest-a15` still reproduces docs/final_results_a15.json exactly.

### A16f (recorded 2026-11-19 ~21:00 IST): empty answers in the answer-only graph, and NaN guards. Engineering fix; no valid 20k/40k result exists; fresh3 unread
**Failure (user's diagnosis, confirmed on CPU by Claude):**
- G20k (43896) had loss and val AUROC NaN at every epoch (5 seeds × 11 epochs), then sklearn "Input contains NaN" → exit 1.
- G40k (43908) was NaN from epoch 0 and was stopped by the user, with Z5 (qdel 43908 43909).
- Z1–Z3 and SAPLMA20k (val 0.8882 ± 0.0017, layer 16) finished normally.

**Cause:**
- Exactly two A16 answers are empty: qz_4118 (t20k_add) and qw_5295 (t40k_add), both label 1. No other cache has an empty answer: val, t10k, A15, pool5k, fresh, fresh2 and the old caches all have none.
- An empty answer's compact record stores 1 token (the one before the answer). `graph_item(token_scope=answer)` kept tokens ≥ answer_start, so the graph had **0 nodes**, and the readout divided 0/0.
- CPU check with G10k seed0: both samples give p = NaN, the other samples in the batch are finite, and the batch loss is NaN. One backward pass with it makes every weight NaN, which is why 10k worked and 20k/40k did not.
- Training silently turned the NaN validation score into −1, so the runs continued.

**Fix (src/data/graph_dataset.py `graph_item`):**
- With token_scope=answer and n_answer = 0, keep the token before the answer (the last prompt token; compact records always store it) as a single node.
- answer_mask stays empty, so the model's existing "empty answer" fallback reads all nodes, i.e. this one.
- n_answer stays 0.
- Samples with at least one answer token take exactly the old path.
- It applies to every G/F model and to fresh3, A15's G5k/F5k included (full and compact records give the same 1-node sample).

**NaN guards (src/train.py):**
- training raises FloatingPointError at the first non-finite loss, before backward, so no weight update and no checkpoint happen;
- `predict` raises on any non-finite prediction (validation during training, eval_val, eval_fresh), instead of scoring −1 or crashing in sklearn.

**Tests (CPU, 2026-11-19):**
- **scripts/test_a16f_empty_answer.py: 9/9 pass:**
  - the two real empty answers give a 1-node graph;
  - a training step with both in the batch (G10k seed0 weights) has a finite loss (0.415) and finite gradients;
  - all predictions are finite;
  - 40 real full pool5k records cut at answer_start (= an empty answer's extraction, by causality) give the identical 1-node sample in full and compact form, and the node is the last prompt token;
  - the training guard stops at epoch 0 step 0 with no checkpoint written;
  - the predict guard raises.
- **Regression, old vs new graph_item on real records with ≥ 1 answer token: 7,600 samples, 0 differ:**
  - A15 validation, 650 full records × 4 variants (answer, all, all + drop_bos, 5 layers);
  - all 2,000 A16 validation;
  - 3,000 random 40k train.
  - G10k / F10k / SP10k and A15 (no empty answers anywhere) are therefore unaffected.
  - The fresh2 features no longer exist on disk.
- **Pipeline tests:** test_a16_pipeline `--real 20` 0 failures; test_a15_pipeline 0 failures; patch 01 still applies; access log 53 lines.
- **Label check after Z1:** all four label sets are identical for the 22,000 earlier answers (BLEURT included).

**Reruns:**
- The failed run folders must be moved away first:
  - every a16_g20k seed has a done.json (a rerun would skip them);
  - a16_g40k seed0/1 hold NaN checkpoints (a rerun would resume them).
- SAPLMA40k has no folder yet.
- make_final_config_a16.py gains `--not-trained G20k|G40k|SP40k --reason "..."`, for a configuration declared not trained for time before its validation result. It refuses if that configuration already has a result; tested in scratch for options (a) and (b). final_tables_a16.py skips pairs whose configuration was not trained; its A15 self-test is still identical.

### A16.13 Reruns after A16f: options (prepared 2026-11-19 ~21:00 by Claude; the user decides and submits; recorded as A16g)
**Measured on the slice (training + validation per epoch):** 20k about 200 s (43896), 40k about 400 s (43908: 405 / 398 / 407 s), 10k 163 s.
- G10k needed 12–14 epochs per seed (best epoch 1–3 + patience 10). Assumed 13 for 20k/40k (range 12–15).
- G20k ≈ 3.75 h (3.5–4.3); G40k ≈ 7.4 h (6.9–8.5); SAPLMA40k ≈ 15 min (SAPLMA20k took 7:45).
- fresh3 step ≈ 1 h: fresh_gen ≈ 25 min, then about 11 scoring jobs of 1–3 min each.

| Option (submitted about 21:30 on 19 Nov) | Training done | fresh3 results ready | Not trained (declared now) |
|---|---|---|---|
| (a) G40k + SP40k | ≈ 05:10 (04:35–06:15) | ≈ 06:15 (05:40–07:20) | G20k |
| (b) G20k only | ≈ 01:15 (01:00–01:50) | ≈ 02:15 (02:00–02:50) | G40k, SP40k (SP40k could be added for 15 min) |
| (c) G40k → SP40k → G20k | G40k ≈ 04:55, SP40k ≈ 05:10, G20k ≈ 08:55 (08:20–10:15) | ≈ 10:00 (09:20–11:15) | none, if the cut-off is met |

**Claude's recommendation: (c) in the order G40k → SP40k → G20k, with a cut-off declared now** (rule 2, time only):
- If G20k has no complete validation result at 10:00 on 20 Nov, it is not trained (qdel it) and fresh3 proceeds without it (`--not-trained G20k`).
- G40k goes first because it is the point A16e reinstated and the longest job.
- G20k goes last because it is the cheapest point to lose: SAPLMA20k already exists, and 5k/10k/40k still give the curve.

### A16g (recorded 2026-11-19 ~22:15 IST by the user; before any valid 20k or 40k result; rule 2, time only; deadline 20 Nov midday)
- **Chain R** (option (c) without R3): R1 **44050** G40k (`train eval_val`, walltime 12 h; started about 22:13), R2 **44051** SAPLMA40k (afterany R1). R3 (G20k) was not submitted.
- **G20k is NOT a rule-1 candidate and is NOT scored on fresh3.** make_final_config_a16.py is run with `--excluded G20k --reason "A16g: time; trained afterwards for validation only"`. The final config then reads "G20k: excluded from rule 1 and fresh3 (A16g: time; trained afterwards for validation only) … never eligible as final".
- **fresh3 opens as soon as G40k and SAPLMA40k validation results exist.**
- **Rule-1 candidates:** G10k, F10k, G40k. SAPLMA comparator: best of SP10k / SP20k / SP40k on validation.
- **Scored once on fresh3:** G10k, F10k, G40k, SP10k, SP20k, SP40k, plus A15's G5k, F5k and SP5k.
- **After the fresh3 scoring jobs, G20k is trained for the VALIDATION scaling curve only** (10k / 20k / 40k on the same 2,000 questions). It is never scored on fresh3 and never eligible as final.
- R1's first epoch (22:19) is finite: loss 0.534, 396 s per epoch. The A16f fix works on the real 40k data.

**Unattended run (scripts/a16_fresh3_waiter.sh, started by the user):**
- **Waits:** until R1 and R2 are finished with Exit_status 0 (`qstat -x`), and both 40k validation summaries exist (G40k: 5 finite seed values).
- **Then, in order:**
  1. patch 01;
  2. CPU tests (test_a16f_empty_answer, test_a16_pipeline `--real 20`);
  3. make_final_config preview and `--write` (UNSEAL);
  4. fresh_gen (forced offload, batch 64; requires 1,000 compact features + pooled_last);
  5. each scoring job listed in final_config_a16.json, one at a time, each requiring exit 0 and its summary file;
  6. final_tables_a16.py → docs/final_results_a16.json;
  7. G20k (validation only), waited for and logged.
- **Stops at the first error** and logs every step to logs/a16_fresh3_waiter_<start>.log.
- **Tests (2026-11-19):**
  - `bash -n` passes;
  - `--check` on the real queue (R1 R, R2 H): preconditions hold, nothing submitted;
  - mocked qsub/qstat: exit 0 continues; exit 1, a missing Exit_status, or a job qstat cannot see all STOP; Q→R→F is waited through; submit captures only the job id;
  - the qsub arguments of all 9 scoring jobs match the manual commands (G20k absent);
  - make_final_config `--excluded G20k` write tested in scratch (G20k absent from the rule-1 table and the fresh3 list; UNSEAL written once); selftest 9/9.
- **Expected times** (G40k about 7.4 h from 22:13):
  - R1 ≈ 05:35 (05:00–06:45); R2 ≈ 05:50;
  - fresh3 results ≈ 06:45 (06:10–07:50);
  - G20k validation ≈ 10:30 (10:00–11:40).

**Manual equivalent** (if the waiter is not used; run after R2 has finished with exit 0):
```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
patch -p1 --dry-run < patches/a16_after_W/01_eval_without_train_features.diff && patch -p1 < patches/a16_after_W/01_eval_without_train_features.diff
python scripts/make_final_config_a16.py --excluded G20k --reason "A16g: time; trained afterwards for validation only"
python scripts/make_final_config_a16.py --excluded G20k --reason "A16g: time; trained afterwards for validation only" --write
PS=EXP=plus_short
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
A16="graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
A15="cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh3"
P=$(qsub -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="cache_tag=short_a16_10k $A16 features.min_free_disk_gb=5 generation.batch_size=64 $OFF",FRESH_MIN_GB=15,STAGES=fresh_gen run_experiment.pbs); echo "fresh_gen $P"
for s in "a16_g40k|cache_tag=short_a16_40k $A16" "a16_g10k|cache_tag=short_a16_10k $A16" "a16_f10k|cache_tag=short_a16_10k $A16 nsr.noise=fam" \
         "a15_g5k|$A15 graph.token_scope=answer" "a15_g5k_fam|$A15 graph.token_scope=answer nsr.noise=fam"; do
  P=$(qsub -W depend=afterany:$P -v DATASET=triviaqa,$PS,RUN=${s%%|*},EXTRA_OVERRIDES="${s#*|}",STAGES=eval_fresh run_experiment.pbs); echo "${s%%|*} $P"; done
for s in "a16_baselines40k|cache_tag=short_a16_40k $A16" "a16_baselines20k|cache_tag=short_a16_20k $A16" "a16_baselines10k|cache_tag=short_a16_10k $A16" "a15_baselines|$A15"; do
  P=$(qsub -W depend=afterany:$P -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="${s#*|}",STAGES=fresh_linear,FRESH_SPECS="${s%%|*}/plus_probes:saplma" run_experiment.pbs); echo "${s%%|*} $P"; done
G20=$(qsub -W depend=afterany:$P -l walltime=08:00:00 -v DATASET=triviaqa,$PS,RUN=a16_g20k,EXTRA_OVERRIDES="cache_tag=short_a16_20k $A16",STAGES="train eval_val" run_experiment.pbs); echo "G20k (validation only) $G20"
# after the last fresh_linear job (CPU):
python scripts/final_tables_a16.py
```

## 17. A17 (SciQ data scaling) and A18 (transfer from TriviaQA G40k), recorded 2026-11-20 ~10:00 IST before any A17/A18 result
New phase (user, 2026-11-20): improve TruthfulQA and SciQ honestly with what worked on TriviaQA (more training data), until
Monday 23 Nov 09:00 IST. TriviaQA A16 is finished (G40k fresh3 0.914 [0.895, 0.932]); fresh3 and every A16 result are not
touched. All earlier results stay exactly as reported.

### 17.0 Step 0 (CPU, 2026-11-20 09:21–09:35)
**Current final numbers (docs/final_results.md, TrackLGD+, 13 Nov):**

| Dataset | Test design | Primary labels | R | Proposed (TrackLGD+ backbone) | Best baseline | F1 (proposed) |
|---|---|---|---|---|---|---|
| SciQ | first sealed fresh set: 1,000 SciQ train questions (opened 13 Nov) | fuzzy (generation time); 3/50 = 6% errors | 0.716 [0.686, 0.745] | **0.720** [0.692, 0.749] (sce + fam, full graph) | linear_mean 0.683 (test); SEP 0.648 (val-best) | 0.615 |
| TruthfulQA | 5-fold CV test folds, 817 questions (opened 13 Nov) | bleurt_diff (`$TL`); 9/50 = 18% errors, κ 0.39 | 0.726 [0.694, 0.760] | 0.716 [0.685, 0.751] (combo + fam, answer-only graph) | SAPLMA **0.740** [0.710, 0.772] (test); linear_last 0.740 (val-best) | 0.585 |

Paper (Mistral-7B): SciQ 0.909 / 0.831, TruthfulQA 0.911 / 0.837.

**On disk:**
- All SciQ and TruthfulQA feature files are gone: every cache has 0 `.pt` files (short, hs, fresh, the base caches).
- Answers, all label sets and the pooled states (pooled_last / pooled_mean / signals) are kept.
- The 13 Nov TruthfulQA runs keep their per-fold predictions, so A18 can be compared on the same questions; final_tables_a18_tqa.py reproduces their 13 Nov numbers exactly.
- Disk free: 392 GiB.

**SciQ questions in CASE_STUDY:**
- 13,590 unique: train 11,609, validation 1,000, test 1,000.
- Test and validation are fully used.
- **9,558 SciQ train questions have never been used**, checked by id and by normalised question text against every pool, processed pool, cache, the first fresh set, the extra-train pool and the 32 few-shot exemplar rows.

**Compatibility with G40k:**
- SciQ and TruthfulQA short caches use the same prompt ("Answer the following question with a short answer of a few words…"), the same sampling (T 0.6, top-k 50, top-p 0.9, 32 new tokens, first sentence), the same LLM and the same feature settings (top-k 10, layer outputs, bf16, 512 tokens).
- The same model and graph config, so G40k's checkpoints load strictly.
- Differences: training micro-batching (SciQ/TruthfulQA pinned 4 × 4) and the labels (SciQ fuzzy, TruthfulQA bleurt_diff).

### 17.1 A17: SciQ data scaling
- **Pools (drawn and sealed 2026-11-20 09:35, scripts/make_sciq_a17_pools.py; raw questions only):**
  - **sealed test `sciq fresh_a17`:** 1,000 never-used questions (seed 2050; sha16 **f75f640dee4e65b6**; docs/fresh_test_ids/sciq_fresh_a17.json). Opened only by `UNSEAL sciq_fresh_a17 f75f640dee4e65b6` in docs/final_config_a17.md; each configuration scored once.
  - **training pool** (seed 2051; data/plus/sciq_a17_ids.json): val 1,000 | t5k 5,000 | t7k5_add 2,500. Nested: 5k = t5k, 7k5 = t5k + t7k5_add; one validation set. 58 questions are left unused. 10k does not exist.
  - The first SciQ fresh set (opened 13 Nov) is descriptive only.
- **Setup, as A16:**
  - answer-only graph G; compact features (answer tokens + the token before);
  - forced offload (`llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000`), generation batch 64;
  - SciQ's pinned 4 × 4 micro-batching; 5 seeds; patience 10;
  - SAPLMA (layers 16/20/24/28/32, chosen on validation) at each size;
  - labels: fuzzy at generation time (SciQ's TrackLGD+ primary labels; no label change);
  - NaN guards and the empty-answer fix (A16f) on.
- **Models:** G5k, G7k5, SP5k, SP7k5.

### 17.2 A18: transfer from TriviaQA G40k (outputs/…/triviaqa/a16_g40k, 5 seeds; nothing about A16 changes)
- **(a) Zero-shot (ZS):** G40k's checkpoints applied as they are, with seed s scored by G40k seed s. They are scored by the standard stages through run folders of symlinks (scripts/a18_zero_shot_runs.py). Thresholds for F1 come from each dataset's own validation set; nothing is trained.
- **(b) Fine-tuned (FT):** `train.init_from=…/a16_g40k/seed{seed}/best.pt` initialises seed s from G40k seed s (strict load), then trains normally with early stopping on validation.
  - TruthfulQA: the same CV train folds, bleurt_diff labels, 4 × 4.
  - SciQ: the A17 7k5 block, fuzzy labels.
- **Feature compatibility:** checked (§17.0).
  - TruthfulQA's features are re-extracted, full form, into its existing short cache (index store_scope all), so answers, labels and folds are unchanged.
  - SciQ uses the A17 compact features.
- **TruthfulQA:** its CV test folds were opened on 13 Nov. Exactly two A18 configurations are declared now, ZS and FT (`$TL graph.token_scope=answer`, + init_from for FT). Each is scored once on the 5 folds (eval_test with FOLDS; a second scoring is refused), and both are reported, good or bad, next to the 13 Nov numbers with paired fold-bootstrap differences (scripts/final_tables_a18_tqa.py). This is a declared second look at already-opened folds, not a fresh test.

### 17.3 SciQ rule 1 (validation only; scripts/make_final_config_a17.py, selftest 5/5)
- **Candidates:** G5k, G7k5 (A17), FT7k5 (A18b), ZS (A18a).
- The highest seed-mean AUROC on the A17 validation set (1,000) leads. Every candidate within one seed std of the leader (the leader's reported population std, as A16) is tied.
- **Among tied:** G (largest N first) > FT > ZS. In-domain training is preferred; external initialisation must win outright.
- SAPLMA is never final; the better of SP5k / SP7k5 on validation is the comparator.
- **Scored once on fresh_a17:** G5k, G7k5, FT7k5, ZS, SP5k, SP7k5.
- **Also scored, descriptive and never final** (Claude's addition; drop it if not wanted): the 13 Nov SciQ final configurations R, TrackLGD+ (sce) and Proposed (sce + fam). They are scored with their own 150-question validation thresholds, so that "old method vs new" is measured on the same new questions. For that, fresh_a17 is stored with FULL features (those models use the full graph), and the old SciQ short cache's features are re-extracted (1,000; the answers are unchanged).

### 17.4 Claims (fixed now)
- **SciQ (fresh_a17), paired question bootstrap, 1,000 draws, seed 0:**
  1. **primary:** the final configuration's AUROC CI lower end > 0.9086 (paper). F1 vs 0.8312 is descriptive;
  2. "improves on our 13 Nov SciQ method": CI of (final − PROP0.7k) > 0;
  3. "beats SAPLMA": CI of (final − comparator) > 0;
  4. data size and transfer: descriptive.
- **TruthfulQA (5 CV test folds):** no new claim of "beating" anything is possible with confidence. ZS and FT are reported with their fold-mean AUROC, CI, pooled AUROC, LC, F1, and the paired differences against R, the 13 Nov proposed method, linear_last and SAPLMA. "Beats the paper" would need CI low > 0.9105.

### 17.5 Expectations (Claude, written before any result; honest guesses)

| Configuration | Expected AUROC | Reasoning |
|---|---|---|
| TruthfulQA ZS | 0.55–0.68 | bleurt_diff labels mark imitative falsehoods; G40k learned TriviaQA recall failures under fuzzy labels. Different error types; likely below R (0.726). |
| TruthfulQA FT | 0.70–0.75 | Still only about 570 training questions per fold; the G40k initialisation may help a little. Probably not significantly above SAPLMA (0.740). |
| SciQ ZS | 0.68–0.78 | Both are factual short-answer QA, but science vocabulary and SciQ's 39% hallucination rate differ. |
| SciQ G5k / G7k5 | 0.74–0.80 / 0.75–0.81 | TriviaQA gained +0.035 from 0.7k to 5k and about +0.065 to 40k; SciQ starts lower (0.72), with more room. |
| SciQ FT7k5 | G7k5 −0.01 … +0.03 | Likely the strongest SciQ configuration if transfer helps. |

- Paper level (SciQ 0.909, TruthfulQA 0.911) is not expected on either dataset.
- The realistic SciQ gain is +0.03 to +0.08 over 0.720, measured on the same new questions through the descriptive re-scoring.

### 17.6 Plan, time and disk
One job at a time on the fixed slice, run by scripts/a17_a18_waiter.sh in this order: the most informative first, so TruthfulQA results arrive within about 1.5 h.

| Step | Job | GPU time (estimate; from measured rates) | Disk |
|---|---|---|---|
| T1 | extract TruthfulQA features (817, full, offload) | 10 min | +14 GB |
| T2–T3 | ZS folders; ZS eval_val + eval_test, 5 folds | 20 min | – |
| T4 | FT: 5 folds × 5 seeds (554–572 train each; 3.7 s per epoch measured) + eval | 1.0 h (0.7–1.5) | <1 GB |
| S1 | A17 answers 8,500 (0.57 s per answer at batch 64, offload) + fuzzy | 1.5 h | <1 GB |
| S2 | compact features 8,500 (1.29 s per chunk of 8) | 0.5 h | +34 GB (about 4 per 1,000) |
| S3 | views 5k, 7k5 (+pooled_last) | 20 min | +4 GB |
| S5–S6 | SciQ ZS folder + eval_val | 5 min | – |
| S7 | extract old SciQ short (1,000, full) for the 13 Nov models' validation | 10 min | +16 GB |
| S8–S9 | G5k (about 115 s per epoch × 20 epochs × 5 seeds) + SAPLMA5k | 3.2 h (2.0–4.8) | <1 GB |
| S10–S11 | G7k5 (about 160 s per epoch) + SAPLMA7k5 | 4.4 h (2.9–6.7) | <1 GB |
| S12 | FT7k5 | 4.4 h (2.0–6.7) | <1 GB |
| S13–S14 | rule 1 → UNSEAL; fresh_gen fresh_a17 (1,000, full) | 25 min | +17 GB |
| S15–S16 | 9 scoring jobs; tables | 30 min | – |
| **Total** | | **≈ 17 h (12–24 h)** | **≈ 85 GB of 392 free** |

- Started Friday about 11:00 → done Saturday about 04:00 (23:00 Friday – 11:00 Saturday), leaving about 45 h before Monday 09:00 for any rerun.
- SciQ epoch counts are the uncertain part: earlier SciQ runs used 17–27 epochs.

### 17.7 Code (CPU-tested 2026-11-20; nothing submitted)
- **New scripts:**
  - scripts/make_sciq_a17_pools.py (count / draw / seal / check);
  - scripts/a18_zero_shot_runs.py;
  - scripts/make_final_config_a17.py;
  - scripts/final_tables_a17.py;
  - scripts/final_tables_a18_tqa.py;
  - scripts/test_a17_a18.py;
  - scripts/a17_a18_waiter.sh.
- **Changed, all backward compatible:**
  - src/data/loaders.py (`AMEND_POOLS`: dataset.pool a16 | a17);
  - src/plus/protocol.py (fresh set `fresh_a17` for SciQ → docs/final_config_a17.md; each later set tied to one dataset);
  - src/utils/config.py (`a17_overrides`; fresh_overrides maps `_a17[_size]`);
  - src/plus/a16_view.py (`--pool a17`, fuzzy label file only);
  - run_experiment.pbs (`A16_POOL=a17` for a16_gen / a16_feats / a16_view);
  - src/train.py + configs/default.yaml (`train.init_from`, default null);
  - scripts/final_tables_a16.py (dataset parameter; output identical).
- **Tests:**
  - test_a17_a18 19/19: A17 config, protocol, views; the REAL pool through the loader (8,500 ids, texts match raw SciQ); G and SAPLMA on an A17 view; init_from (lr 0 → checkpoint identical to its source; d_model mismatch refused; weights move with normal lr); zero-shot folders score through src.evaluate with the source's validation predictions exactly; TruthfulQA fold folders; second creation refused.
  - make_final_config_a17 `--selftest` 5/5, and its real preview refuses.
  - final_tables_a18_tqa `--selftest` reproduces the 10 13 Nov TruthfulQA configurations exactly.
  - final_tables_a16 still reproduces A15 and A16 exactly.
  - Waiter `bash -n` + `--check`.
  - Regression suite: run_log.md.

### A17b (recorded 2026-11-20 10:34 IST by the user; declared before any A17 validation result; fresh_a17 still sealed)
State at recording:
- no A17 / A18-SciQ run folder or A17 cache exists yet;
- no fresh_a17 cache exists, and the access log has no fresh_a17 line;
- the waiter is at T3 (TruthfulQA zero-shot, 44124).

**One more SciQ rule-1 candidate, ENS** (no other ensembles, no tuned weights):
- **Score:** for each seed s, the equal-weight average of the G7k5 seed-s score and the SP7k5 seed-s score.
  - Each score is first standardised with the mean and std of its own validation scores (that seed, that model).
  - Fresh scores use the same validation statistics.
- **Validation:** ENS's validation AUROC is computed from the saved validation predictions:
  - G7k5: eval/sciq/val_predictions.csv, p_seed{s};
  - SP7k5: plus_probes/val_predictions.csv, saplma_seed{s}, the validation-chosen layer;
  - aligned by question id; mean ± population std over the 5 seeds, as every candidate.
- **Rule 1 tie preference becomes G > FT > ENS > ZS,** so ENS must win outright.
- **Scoring on fresh_a17:** from the saved G7k5 and SP7k5 fresh predictions, with no extra GPU job. Its F1 threshold per seed comes from ENS's own validation scores (validation max-F1).
  - ENS is a rule-1 candidate, so (rule 3) it is scored once on fresh_a17 and is in the tables whether or not it is final.
  - final_tables_a17.py reports ENS and its paired differences.
- **Not for TruthfulQA:** its folds are already opened, so no more configurations there.
- **Inputs exist:** SAPLMA saves per-seed validation and fresh predictions (checked on A16: saplma_seed0..4 in val_predictions.csv and fresh3/test_predictions.csv), so no refit is needed.

## 18. A19 (SciQ consistency) and E1 (SciQ label sensitivity), recorded 2026-11-20 20:49 IST by the user, before any code change or result
State at recording:
- A17/A18 are finished (waiter ALL DONE 2026-11-20 17:55);
- fresh_a17 was opened once by S13–S16 and is now **CLOSED**: no step of A19/E1 reads it again;
- every earlier result stays exactly as reported.

### E1: label sensitivity (diagnostic only, never a headline)
- **Scope:** validation only; no model is retrained; no test set is touched.
- **Labels:** on the 1,000 A17 validation answers, compute the other automatic label sets with the existing labeller code and settings: match_or_rouge, rouge_diff and bleurt (the 13 Nov definitions).
- **Per label set** (fuzzy included), report:
  - positive rate;
  - agreement and Cohen's kappa with fuzzy;
  - validation AUROC of FT7k5, G7k5 and SP7k5 (seed mean ± std, from saved validation predictions);
  - length-only AUROC.
- **TruthfulQA:** add the existing label-set comparison: the 13 Nov R out-of-fold predictions scored against every TruthfulQA label set we have. Both datasets go in one table.
- **Output:** docs/label_sensitivity_sciq.md.

### A19: a consistency signal for SciQ, tested on the FIRST SciQ sealed set
The first sealed set is docs/fresh_test_ids/sciq.json, opened 13 Nov; no A17/A18 model used it.
1. **Settings:** check whether consistency samples/features already exist for cache short_fresh/sciq (the first fresh set), and with which settings (K, temperature, metrics). Use EXACTLY the same settings for the A17 validation set (1,000). Generate whatever is missing (forced offload, batch 64).
2. **Configurations, declared now; each is scored ONCE on the first sealed set:**
   - (i) FT7k5 alone (a replication of the A17 result on an independent set);
   - (ii) FT7k5+CONS: for each seed, a logistic regression on [FT7k5 seed-s score + all consistency features]. It is fitted on the A17 validation set ONLY, with default L2 and no tuning. F1 threshold = validation max-F1;
   - (iii) consistency alone (descriptive).
3. **Claims, fixed now:**
   - "consistency helps" = 95% CI of (FT7k5+CONS − FT7k5) > 0 (paired question bootstrap, 1,000 draws, seed 0);
   - also report paired differences against the 13 Nov SciQ configurations on the same set (from their saved predictions);
   - secondary: AUROC on the user's 50 blind human labels (D4);
   - the paper's 0.9086 is compared descriptively only.
4. **Features:** the first fresh set's features must be re-extracted. Prove that its answers, labels and ids are unchanged, with hashes taken before and after.
5. **Protocol:** check that the protocol allows these declared runs on the first fresh set through its existing UNSEAL line. If a new final-config file is needed (e.g. docs/final_config_a19.md, written before scoring), add it the same way as A17.
- **Rules as before:**
  - one job at a time on the fixed slice;
  - decisions on validation only;
  - every result is reported, good or bad.

### 18.1 Implementation details (recorded 2026-11-20 20:57 IST by Claude, before any code change and before any E1/A19 result)
These choices follow from the check of what exists (below). No E1 label, consistency sample or A19 score had been computed when they were written.
- **What exists for the first fresh set** (cache short_fresh/sciq, 13 Nov):
  - plus/samples.jsonl and plus/consistency.json for all 1,000 questions;
  - settings: k 10, seed 20261106, batch_questions 2, temperature 0.6, top_k 50, top_p 0.9, max_new_tokens 32, first_line_only and first_sentence_only true, jaccard_equiv 0.6;
  - metrics (src/plus/sampling.py FEATURES): c_agree, c_rouge, c_entropy, c_nclusters, c_pair_rouge;
  - its features were deleted (index.json still lists 1,000 full-scope files from 13 Nov).
- **Consistency on the A17 validation set (1,000):**
  - The same code, config and settings (plus_short sampling block), run on view short_a17_7k5 whose validation split is exactly the A17 val block. A new override, sampling.dev_split=val, restricts sampling to those 1,000 ids.
  - **Throughput, the only change:** sampling.batch_questions=6 (60 sequences per call, the nearest to the requested batch 64), with forced offload.
  - batch_questions sets only how many questions share one generate call, and therefore which per-call RNG seed a question gets. It changes neither the sampling distribution nor the metrics. Every other setting is asserted equal to the fresh set's.
- **A19 inputs and scores, per seed s:**
  - Inputs: x = [FT7k5 seed-s score p (as saved), c_agree, c_rouge, c_entropy, c_nclusters, c_pair_rouge].
  - Each column is standardised with its A17-validation mean and population std (std 0 → 1).
  - The model is sklearn LogisticRegression(max_iter=1000), the project's existing setting (src/evaluate.py length_analysis): default L2, C = 1. No tuning.
  - The score is predict_proba[:, 1]. The F1 threshold is validation max-F1 (src.evaluate.val_thresholds) on the in-sample validation scores.
- **(iii) Consistency alone:** the same recipe on the 5 consistency features only. It is one seed-free fit, repeated in the 5 seed rows so it runs through the same tables.
- **Declaration file:** docs/final_config_a19.md/.json is written by scripts/make_final_config_a19.py after the validation inputs exist and BEFORE any A19 score. It holds:
  - the fitted coefficients and thresholds, and input hashes;
  - descriptive validation numbers: in-sample AUROC and 5-fold CV AUROC (StratifiedKFold, seed 0). These decide nothing.
  - **Protocol:** the first fresh set opens through its existing line `UNSEAL sciq 175162f759cdb317` (docs/final_config_plus.md), so no new UNSEAL line is needed.
  - scripts/final_tables_a19.py refuses without the declaration file and refits to check that the coefficients match.
- **Scoring:** FT7k5 scores the first fresh set once: eval_fresh with its A17 overrides and dataset.fresh_set=fresh (never fresh_a17).
  - **Tables:** the A17 core (scripts/final_tables_a16.tables): seed-mean AUROC; paired question bootstrap, 1,000 draws, seed 0; LC from validation length bins.
  - **13 Nov comparisons:** the 10 13 Nov SciQ configurations come from their saved first-fresh predictions; the core reproduces their published table exactly.
  - **Paired differences, all reported:**
    - primary: FT7k5+CONS − FT7k5;
    - also CONS − FT7k5 and FT7k5+CONS − CONS;
    - FT7k5+CONS and FT7k5 against each 13 Nov configuration.
  - **D4:** AUROC on the 50 blind user labels (seed mean; bootstrap CI, 1,000 draws, seed 0), plus the primary difference on those 50.
- **Re-extraction proof:** before and after extraction, record SHA-256 hashes of short_fresh/sciq:
  - generations.jsonl (answers and generation-time fuzzy labels), split.json and the processed questions;
  - the sorted ids, checked against the seal's ids_sha256, and the canonical (id, label) list of index.json; index.json's bytes may differ, since the new index adds the store_scope key;
  - samples.jsonl, consistency.json and the pooled states.
  - Any difference stops the waiter before scoring.
- **E1 labels:**
  - src.data.relabel with the 13 Nov methods and config values (match_or_rouge, rouge_diff and bleurt; rouge_threshold 0.5, BLEURT-20 threshold 0.5).
  - Run in one GPU job on the A17 master cache short_a17. It labels all 8,500 A17 answers (all development, no test ids), as 13 Nov did for its development answers. Only the 1,000 validation answers are reported.
  - SciQ has no distractors in any processed file, so rouge_diff compares against an empty incorrect set, exactly as on 13 Nov.
  - Length-only AUROC = AUROC of the answer token count (src/evaluate.py).
- **E1 TruthfulQA rows:**
  - the 13 Nov R runs' (plus_short_ref_f0..4) out-of-fold test predictions, 817 answers, against every label set in cache short/truthfulqa/labels (bleurt_diff, bleurt, judge, strict_judge, qwen_judge, rouge_diff, vote) and the generation-time labels;
  - AUROC is the fold mean of the seed-mean AUROC, as on 13 Nov, plus pooled 817;
  - agreement and κ are against bleurt_diff, TruthfulQA's primary.
- **fresh_a17 is not read:** no step uses fresh_a17. The waiter counts the fresh_a17 lines in the access log at its start and stops if the count changes.

### 18.2 Amendment to §18.1 (user decision, recorded 2026-11-20 21:04 IST, before any validation fit and before any E1/A19 result)
- **FT7k5 input:** logit(p), with p clipped to [1e-6, 1 − 1e-6]. This **replaces "raw p"** in §18.1. Everything else in the A19 recipe is unchanged: validation standardisation, LogisticRegression(max_iter=1000), the CONS-only model and validation max-F1 thresholds.
- **sampling.batch_questions=6** for the A17 validation samples is **accepted** (see §18.1).
- **Two-session overlap:** two Claude sessions worked on §18 for a few minutes (20:49–20:59), and the user chose this session (da-25201811-d5) to continue. It takes over the other session's src/plus/sampling.py change (val_ids, sampling.dev_split=val, consistency.json "ids_scope") and scripts/make_final_config_a19.py. Nothing had been run or submitted, and no validation fit existed. See run_log.md.
- **Order, made explicit:**
  - docs/final_config_a19.md/.json is written after the validation samples exist and **before** the first fresh set's features are re-extracted; make_final_config_a19.py refuses otherwise.
  - Its settings check compares the validation samples with the fresh set's own consistency.json settings (the 13 Nov record) as well as with plus_short.yaml. Only batch_questions may differ.

## 19. A20 (one final SciQ improvement round on a new sealed test, fresh_a20), recorded 2026-11-21 01:21 IST by the user's instruction (given ~01:10 IST), before any code change or result
State at recording:
- A19/E1 are finished (waiter ALL DONE 2026-11-21 00:20; docs/final_results_a19.md, docs/label_sensitivity_sciq.md).
- **CLOSED:** fresh_a17 and the first SciQ sealed set (docs/fresh_test_ids/sciq.json). Nothing in A20 reads either of them again.
- Every earlier result stays exactly as reported.
- Nothing is submitted by Claude: one waiter is prepared, and the user starts it.

### 19.1 The new sealed test fresh_a20 and the new splits
- **fresh_a20:** 1,000 questions drawn at random from the A17 block **t7k5_add only**, with a fixed seed that is recorded.
- **Sealing:** as for fresh_a17:
  - an ids sha256;
  - an UNSEAL line in a new docs/final_config_a20.md, written only after the validation decision.
- **Training set:** t5k + the remaining 1,500 questions of t7k5_add (6,500).
- **Validation:** the same 1,000 A17 validation questions.
- **Reading the answers:** the fresh_a20 answers already exist in the A17 master cache, but the scoring jobs must still read them only through the seal.
- **HARD RULE (enforced in code):** no model that trained on any fresh_a20 question may ever be scored on fresh_a20. This covers G7k5, FT7k5, ENS, SP7k5 and anything else that used t7k5_add.

### 19.2 Candidates
All candidates use 5 seeds, pinned 4x4, and are initialised from TriviaQA G40k exactly as FT7k5. They train on the 6.5k set.
- **B (baseline):** the FT7k5 recipe on 6.5k (answer-only graph).
- **V2:** B plus 3 extra sampled answers per TRAINING question.
  - Sampling settings are the same as generation: T 0.6, top-k 50, top-p 0.9, first sentence.
  - Each extra answer is labelled at generation time with the same fuzzy labeller, and its features are compact.
  - All samples of a question stay in train; validation and test keep one answer per question.
- **V1:** B with the full graph (question + answer tokens, graph.token_scope=all). It needs full features for train, validation and fresh_a20.
- **Estimates:** time and disk for each candidate are given before anything runs.
- **Budget gate:** if B + V2 + V1 exceed ~20 GPU hours in total, dropping V1 is proposed BEFORE anything runs, and nothing starts until the user answers.

### 19.3 Rule 1: the decision, on validation only
Rule 1 is written into make_final_config_a20.py, with a selftest.
- The highest seed-mean A17-validation AUROC leads.
- Anything within the leader's std is tied.
- Among tied candidates, B wins: a variant must win outright.
- Otherwise V2 beats V1.

### 19.4 Scored ONCE on fresh_a20
- **Candidates:** B, V2 and V1.
- **Descriptive references** (none of them saw fresh_a20):
  - G5k;
  - SP5k;
  - ZS (TriviaQA G40k, zero-shot);
  - the 13 Nov SciQ R / sce / sce+fam, if full features exist (V1).

### 19.5 Claims, fixed now
All claims use a paired question bootstrap with 1,000 draws, seed 0.
- **Primary:** "the variant improves SciQ" means the 95% CI of (final − B) > 0. If B is final, there is no improvement, and it is reported as such.
- **Also reported:**
  - every variant − B;
  - B − G5k;
  - final − PROP0.7k (if scored);
  - final − SP5k;
  - the paper's 0.9086, descriptively only.
- **Write-up:** state plainly that fresh_a20 was carved from former training data that no evaluated model trained on and that was never scored.

### 19.6 Rules as before
- One job at a time on the fixed slice.
- Forced offload; batch 64 for generation.
- Decisions on validation only.
- Every result is reported, good or bad.
- NaN guards are on.
- Hashes prove that the existing A17 answers and labels are unchanged before and after.
- Deliverables: the plan with time estimates, in order (B, then V2, then V1); CPU tests (synthetic + real seal stubbed, nice -n 19); the waiter with its --check output; and the exact start command. Everything is logged in run_log.md.

### 19.7 Implementation and estimates (Claude, recorded 2026-11-21 01:51 IST, before any A20 job or result)
- **Seal (C0, ids only):** scripts/make_sciq_a20_pools.py.
  - fresh_a20 = sorted(t7k5_add), default_rng(**2060**).permutation, the first 1,000, sorted (sha16 754ed4c58dbbcfcf when derived in memory; the file is written by the waiter's C0).
  - data/plus/sciq_a20_ids.json: val (A17), t5k, t7k5_rest (1,500); 6k5 = t5k + t7k5_rest; it records the seal's sha.
- **Protocol:** "fresh_a20" → docs/final_config_a20.md (UNSEAL sciq_fresh_a20 <sha16>, written by scripts/make_final_config_a20.py after Rule 1). fresh_overrides maps every view <tag>_a20_* to the cache <tag>_fresh_a20.
- **Caches (src/plus/a20.py):**
  - B view short_a20_6k5: compact symlinks to the A17 master.
  - V2 samples short_a20_v2s:
    - 3 per training question, ids <qid>__v2s1..3;
    - seed 20261121 + crc32(first id of each batch of 64 questions);
    - generate(num_return_sequences=3) with the setup's prompt, T 0.6, top-k 50, top-p 0.9 and 32 new tokens; clean_answer (first line + first sentence);
    - label_answer fuzzy_match at generation time; compact features by the extract stage.
  - V2 view short_a20_6k5v2: the 6,500 answers + 19,500 samples in train, the same 1,000 validation answers.
  - V1 view short_a20_6k5full: the same 7,500 answers; FULL features by the extract stage. V1 = graph.token_scope=all, readout unchanged.
- **Recipe for B, V2, V1:** the FT7k5 overrides plus train.init_from=TriviaQA G40k seed{s} (strict load, verified on CPU for the full graph too); pinned 4 x 4; 5 seeds; early stopping on A17 validation.
- **Sealed cache:** short_fresh_a20 is built only by the PBS stage a20_fresh:
  - require_unsealed (logged), then copies the A17 master rows of the sealed ids unchanged;
  - full features + pool_features, so every reference can be scored;
  - A20 never regenerates fresh_a20 answers.
- **HARD RULE in code (src.plus.a20.check_tracklgd / check_linear), called by src.evaluate --fresh and src.plus.fresh_linear BEFORE the seal opens:**
  - it follows every seed's config.json, its init_from chain and symlinked checkpoints, and a probe's training cache (probes.log);
  - it refuses if any train/val id (a V2 sample counts as its base question) is sealed, if a cache is the A17 master or a 7k5 view, or if the run is G7k5 / FT7k5 / SP7k5;
  - make_final_config_a20 and final_tables_a20 repeat the audit.
- **Hashes:** scripts/a20_hashes.py:
  - before (C1);
  - check after every job;
  - after (C6, C7), which also checks fresh_a20 rows = master rows.
- **Estimates (fixed slice; A17/A18/A19 measurements; queue waits not included):**

  | Part | Steps | GPU time | Disk |
  |---|---|---|---|
  | B | J1, train 5 seeds: ~83 s/epoch x ~13 epochs | ~1.6 h | ~0 GB (symlinks) |
  | V2 | J2 sampling 19,500 answers: ~2–2.3 h (A17: 8,500 answers in 50 min; A19: 10,000 samples in 70 min) | | |
  | | J3 compact features: ~0.7 h | | ~82 GB |
  | | J4 train on 27,000 answers per epoch: ~70 min/seed, ~5–6 h | | |
  | | V2 total | ~8–9.5 h | ~82 GB |
  | V1 | J5 full features for 7,500 answers: ~0.4 h | | ~113 GB |
  | | J6 train full graphs: ~2–3 h (13 Nov R ran 13 ms per answer-epoch); ~6 h if feature reads become disk-bound | | |
  | | V1 total | ~2.5–3.5 h (≤ ~6.5 h) | ~113 GB |
  | Scoring | J7 sealed cache with full features (~0.2 h); 9 scoring jobs (~0.4 h) | ~0.6 h | ~15 GB |

  - **Total:** ~13–14.5 h expected, ≤ ~18.5 h pessimistic, so **below the ~20 GPU-hour gate; V1 is kept** (§19.2).
  - **Disk:** ~210 GB of the 264 GB free on /Data4 (shared, 93% used) would leave ~54 GB. The waiter gates J3 (≥ 112 GB free), J5 (≥ 158 GB) and J7 (≥ 35 GB) and stops if a gate fails.

## 20. Multi-LLM runs (MLLM) and certainty diagnostics, pre-registered 2026-11-22 11:16 IST by the user's instruction, before any code change or result
State at recording:
- A20 is finished (ALL DONE 2026-11-21 14:32). Rule 1 chose V1; V1 − B on fresh_a20: no improvement.
- Journal deadline: 4 Dec 2026, so the plan is lean.
- Unchanged:
  - one job at a time on the fixed MIG slice (pbs_gpu_policy.sh, 3g.40gb);
  - sealed sets are opened only by UNSEAL lines, once per configuration;
  - no label changes after results;
  - no change of shared src/ behaviour for existing runs (all MLLM code paths are new or additive).
- Every earlier result stays exactly as reported.

### 20.1 Models (order fixed)
- **Stage 1:** Qwen/Qwen2-7B-Instruct (qwen2; 28 layers x 3584).
- **Stage 2:** meta-llama/Llama-2-7b-chat-hf (32 x 4096) **if gated access is granted when stage 2 starts**; otherwise google/gemma-2-9b-it (42 x 3584).
  - The waiter decides this by fetching config.json only.
  - Checked at recording: Qwen2 OK, Llama-2 OK (Meta approval now granted), Gemma-2 OK. The token is the user's stored login (~/.cache/huggingface/token) and is never printed.
- **Same as Mistral:**
  - instruct/chat variants, bf16, eager attention;
  - forced CPU offload (llm.offload_gpu_gib=8, as every recent job);
  - the short-answer setup (configs/experiments/plus_short.yaml): user turn "Answer the following question with a short answer of a few words. Do not explain.\nQ: {question}" through each model's own chat template;
  - sampling T 0.6, top-k 50, top-p 0.9, max_new_tokens 32, first line + first sentence, seed 42, batch 64.
  - HaluEval keeps Mistral's HaluEval setup: provided answers, the default prompt "Answer the question concisely.\nQ: {question}", no knowledge passage.
- **Differences, recorded:**
  - Qwen2's chat template inserts its default system turn ("You are a helpful assistant."); Llama-2 uses [INST] ... [/INST] with no system turn; Gemma-2 has no system role (user turn only).
  - Llama-2's checkpoint is stored in fp16 but is loaded in bf16 like every model.
  - Gemma-2 (only if used): 9.2B parameters, ~18.5 GB in bf16. It fits the 40 GB slice in **bf16** (no 8-bit), and with the forced offload at most 8 GiB of weights sit on the GPU anyway. Its tied lm_head and final logit softcapping (30) are applied when the certainty signals are computed.
- **SAPLMA layers:** {16,20,24,28,32} for 32-layer models (unchanged); for other depths the same fractions, rounded: Qwen2 {14,18,21,24,28}, Gemma-2 {21,26,32,37,42}.

### 20.2 Data (seeded, disjoint, the same question ids for every LLM; scripts/make_mllm_pools.py; ids only)
- **TriviaQA 2,000** (rc dev files, as Mistral's main pool) and **SciQ 2,000** (SciQ train rows).
  - Split: 500 sealed test, 300 val, 1,200 train, by one permutation (seeds TriviaQA **3101**, SciQ **3102**).
  - train400 = the first 400 of default_rng(**3104**).permutation of the sorted train ids.
- **HaluEval QA 1,000**: 250 sealed test, 150 val, 600 train (seed **3103**); provided answers and labels.
- **Exclusions** (by id and normalised question text): every earlier Mistral sealed or scored test question:
  - docs/fresh_test_ids/<ds>*.json (fresh, fresh2, fresh3, fresh_a17, fresh_a20; ids only);
  - every cache/*/<ds>/split.json "test" list;
  - the extra-test (xtest) pools.
  - Mistral training/validation questions may be reused (another LLM answers them). The splits are random, not label-stratified: labels do not exist when the split is drawn.
- **Pool files:**
  - data/plus/<ds>_mllm_ids.json: blocks train / val / train400, with ids_sha256;
  - sealed tests docs/fresh_test_ids/<ds>_mllm.json, with ids_sha256 (sha16 recorded). They are opened only by UNSEAL lines in a later docs/final_config_mllm.md, by a SEPARATE later waiter. No answer, feature or label of a sealed test is produced before then.
- **TruthfulQA:** all 817, with A18's 5-fold CV (docs/fresh_test_ids/truthfulqa_cv_folds.json). The fold test parts are scored only by the later waiter.
- **Labels (generation time unless noted):** TriviaQA / SciQ fuzzy_match; TruthfulQA bleurt_diff (BLEURT-20, the A15/A18 definition and threshold); HaluEval provided labels.

### 20.3 Cache per answer (no extra sampled answers)
- FULL features (store_scope=all; top-k 10, max_seq_len 512, bf16) for train + val (TruthfulQA: all 817), used by R.
- AnsGraph (G) reads the answer-only part of the same records. This is the same graph as a compact record (A16f; FT7k5 was scored this way in A17), so no second, compact copy is written (disk).
- pool_features: pooled_last / pooled_mean (SAPLMA, linear probes) and signals (token log-probs, entropies, n_answer).
- Cache folder: cache/<preset>__mllm/<ds>. 400-train views: cache/<preset>__mllm400/<ds> (symlinks).

### 20.4 Methods, seeds, decision
- **Per LLM and dataset:**
  - SAPLMA;
  - linear probe last / mean (layer chosen on validation);
  - R: full graph, TrackLGD reference settings, from scratch;
  - G: AnsGraph, graph.token_scope=answer, from scratch; no G40k init, which is Mistral-specific.
- **Training:** 5 seeds (0–4); pinned micro-batching as Mistral (TriviaQA 8 x 2; SciQ, TruthfulQA, HaluEval 4 x 4); early stopping on validation, patience 10.
- **Training sets:** full train, and the 400 subset for TriviaQA and SciQ (the datasets for which §20.2 defines a 400 subset). HaluEval (600) and TruthfulQA (CV folds) have the full-train arm only.
- **Rule 1 (validation only, per LLM and dataset, full-train methods):**
  - the highest seed-mean validation AUROC leads (TruthfulQA: the fold mean);
  - methods within the leader's seed std (TruthfulQA: the fold mean of the seed stds) are tied;
  - among tied: G > R > SAPLMA > linear_mean > linear_last.
- **Metrics (validation now; sealed tests later, once):**
  - AUROC (seed mean) with a 95% CI from a paired question bootstrap (1,000 draws, seed 0);
  - F1 at the validation max-F1 threshold;
  - length-only AUROC (n_answer).
- **Budget:** if the estimate exceeds 60 GPU-hours, cuts are proposed before anything runs. Estimate at recording: ~14–19 GPU-hours (§20.6).

### 20.5 Waiter (scripts/mllm_waiter.sh)
- It waits until qstat shows no job of the user, then submits strictly one job at a time.
- Order: Qwen2 (download → splits → generation + labels + features + pooled → probes → R / G train + validation), then the stage-2 model chosen by §20.1 at that moment.
- Log: logs/mllm_waiter_<timestamp>.log.
- Sealed-test generation and scoring are a separate, later waiter.

### 20.6 Compute and disk (from the Mistral logs; the reply gives the table)
- **Per 7B LLM:**
  - answers ~0.5 h; BLEURT ~0.1 h; full features + pooled ~0.5 h; probes ~0.3 h;
  - R / G training ~5.3 h: TriviaQA and SciQ ~1.5 h each, HaluEval ~0.5 h, TruthfulQA ~1.8 h;
  - about **7 GPU-hours** (Gemma-2 ~9).
- **Two LLMs:** ~14 h (Qwen2 + Llama-2) or ~16 h (with Gemma-2). The later sealed waiter adds ~2 h.
- **Disk:**
  - features ~14 MB per answer (Qwen2) to ~16 MB (Llama-2 / Gemma-2), for 4,567 train/val/TruthfulQA answers per LLM;
  - Qwen2 ~64 GB + 15 GB weights; Llama-2 ~73 GB + 13.5 GB (Gemma-2 ~75 + 18.5);
  - total ~170 GB now, plus ~40 GB for the sealed tests later.
  - It needs the user-run A20 deletions first (51 GB free at recording). The waiter gates every download and extraction on free space.

### 20.7 Part B, certainty diagnostics (read-only, CPU, existing files only; scripts/check_certainty.py)
Rules fixed now, before any number is computed:
- **ZS score:** the per-question mean over the 5 seeds of A18 ZS (G40k zero-shot) out-of-fold test predictions on all 817 TruthfulQA questions. The published fold-mean AUROC (0.4154) is reproduced as a check.
- **Certainty signals:** mean_logprob, min_logprob, mean_entropy (if present); length = n_answer (tokens).
- **CIs:** paired question bootstrap, 1,000 draws, seed 0.
- **"Hallucinations are MORE certain" on TruthfulQA:** the AUROC of mean_logprob for predicting hallucination is > 0.5 and its 95% CI lower end is > 0.5.
- **Within terciles:** the "controlled" AUROC within terciles = the size-weighted mean of the ZS AUROCs in the three terciles. (e) is the ZS AUROC of the residual of a least-squares regression of the ZS score on [mean_logprob, min_logprob, mean_entropy, n_answer].
- **Verdict:**
  - CERTAINTY if hallucinations are more certain AND (e) ≥ 0.50;
  - else LENGTH if the length-tercile controlled AUROC ≥ 0.50 and the mean_logprob-tercile controlled AUROC < 0.50;
  - else UNCLEAR.
- **B2 (validation only):**
  - TriviaQA val (A16 val, 2,000) with G40k's seed-mean validation scores; SciQ val (A17 val, 1,000) with FT7k5's.
  - In the most-certain mean_logprob tercile: AnsGraph AUROC (mean of the seed AUROCs), certainty-only AUROC (−mean_logprob, i.e. low certainty → hallucination), n and positive rate, with CIs.
  - PASS if, on both datasets, AnsGraph ≥ 0.65 AND AnsGraph ≥ certainty-only + 0.10 (point estimates).

### 20.8 Implementation notes (Claude, recorded 2026-11-22 11:28 IST, before any MLLM job or result)
- **Derived split hashes** (in memory; C0 writes the files once):
  - sealed-test sha16: TriviaQA ff55368b2090260e, SciQ 70128ed84e841899, HaluEval 72fd97a8ca31a774;
  - candidates after exclusions: 6,811 / 8,609 / 7,850;
  - HaluEval provided hallucination rate: train 0.485, val 0.533, test 0.516.
- **Decoding:** src/features/generate.py now passes repetition_penalty=1.0 explicitly. Qwen2's generation_config.json would otherwise apply 1.05; Mistral has no such default, so its decoding is unchanged. Temperature, top-k and top-p were already passed explicitly; the models' own defaults (Qwen2 0.7 / 20 / 0.8, Llama-2 0.6 / -, 0.9) are overridden.
- **Additive code:**
  - configs/default.yaml presets qwen2-7b-instruct, llama2-7b-chat, gemma2-9b-it;
  - configs/experiments/mllm.yaml;
  - src/data/loaders.py AMEND_POOLS mllm_<ds>;
  - src/plus/probes.py saplma_layers() (identical for 32 layers or an override);
  - src/plus/pool_features.py: tied lm_head + logit softcap, both only when the checkpoint has them (Gemma-2); Mistral's signals unchanged;
  - src/plus/mllm.py (split.json writer, 400 views, validation table + Rule 1);
  - scripts/make_mllm_pools.py, scripts/mllm_waiter.sh, scripts/test_mllm.py, scripts/check_certainty.py.
- **HF token:** gated downloads and checks read the user's login file through HF_TOKEN_PATH (it is not under hf_cache). The token is never printed or logged.
- **Disk:** the waiter gates the weights download (model size + 5 GB) and every feature job (16 MB x answers + 10 GB). The user-run A20 deletions (reply A9) are needed before stage 1's features.

## 21. MLLM stage 3 (Mistral on the §20 pools) and the sealed stage for all three LLMs, pre-registered 2026-11-22 12:29 IST by the user's instruction, before any code change or result
State at recording:
- scripts/mllm_waiter.sh is running (started 12:13; Qwen2, then Llama-2; job 44514 = Qwen2 SciQ answers). No MLLM validation result exists yet.
- Neither that waiter nor any file it reads is edited or restarted. In particular, shared src/ modules, configs and run_experiment.pbs are NOT edited while it runs.
- Unchanged: one job at a time on the fixed MIG slice; the HF token is never printed; sealed sets open only via UNSEAL lines, once per configuration; no label change after results.

### 21.1 (a) Stage 3: Mistral on the §20 pools
- mistralai/Mistral-7B-Instruct-v0.2 (preset mistral-7b-instruct, cache tag mllm → cache/mistral-7b-instruct__mllm/<ds>).
- Exactly §20's pools, splits, labels, methods, seeds, Rule 1 and 400-train arm, with configs/experiments/mllm.yaml unchanged and the same job steps as run_llm in mllm_waiter.sh (copied).
- Answers are generated afresh for these questions (seed 42, batch 64, forced offload, repetition_penalty 1.0, as for Qwen2 / Llama-2); earlier Mistral answers to some of them are not reused.
- No G40k initialisation (R and G from scratch, like the other LLMs). So the 3-LLM table uses identical questions for every LLM.

### 21.2 (b) Sealed stage, for Qwen2, the stage-2 model (logs/mllm_stage2_choice.txt) and Mistral
- **Declaration:** once all three validation tables exist, scripts/make_final_config_mllm.py writes docs/final_config_mllm.md/.json.
  - Inputs: validation summaries only (eval/<ds>/summary_val.json, plus_probes/summary_val.json).
  - Content: per LLM x dataset, Rule 1 (§20.4) and every method (G, R, SAPLMA, linear_last, linear_mean; full and 400) with its validation AUROC.
  - One UNSEAL line per sealed set: UNSEAL triviaqa_mllm <sha16>, UNSEAL sciq_mllm <sha16>, UNSEAL halueval_mllm <sha16> (the §20 seals docs/fresh_test_ids/<ds>_mllm.json).
  - It refuses if a sealed cache, a sealed scoring output or an access-log line of these sets exists.
- **Seal mechanism:** fresh set name "mllm"; key <ds>_mllm, opened by docs/final_config_mllm.md.
  - Because shared code may not be edited while mllm_waiter.sh runs, these entries (protocol FINAL_FILES / seal key; fresh_overrides for the tags mllm and mllm400 → cache tag mllm_sealed) are registered IN-PROCESS by a new wrapper, src/plus/mllm_final.py.
  - Every sealed step runs through that wrapper and a new PBS script, run_mllm_final.pbs. The behaviour is identical to adding the entries; existing runs are untouched.
- **Only after the declaration:**
  - per LLM, the sealed answers + labels + FULL features + pooled states / signals for TriviaQA (500), SciQ (500) and HaluEval (250) in cache/<preset>__mllm_sealed/<ds>, with §20's generation settings and labellers;
  - then every method scored ONCE: G and R (src.evaluate --fresh), SAPLMA / linear_last / linear_mean (src.plus.fresh_linear), full arm and 400 arm (TriviaQA, SciQ).
- **TruthfulQA:** the 5 CV fold tests, out-of-fold, as in A18. G / R by eval_test with FOLDS, probes by fresh_linear with FOLDS, opened by the existing UNSEAL truthfulqa line (docs/final_config_plus.md), once per configuration.
- A restart never re-scores a configuration: a scored output means it is skipped, and the scoring code refuses anyway.

### 21.3 (c) Claims on the sealed tests (pre-declared)
- Per LLM x dataset (4 datasets x 3 LLMs = 12 cells), full-train arm: **G − SAPLMA** and **G − R** AUROC.
- Each claim holds if the 95% CI lower end > 0.
- Paired question bootstrap: 1,000 draws, seed 0, the SAME draws for every method within an LLM x dataset.
  - TruthfulQA: questions resampled within each fold; AUROC = fold mean of the seed-mean AUROC (A18).
- All 24 claims are reported, with no multiplicity correction.

### 21.4 (d) Confident-hallucination check (replicates §20.7 B2 on the sealed tests)
- For every LLM x sealed test (TriviaQA, SciQ, HaluEval, TruthfulQA out-of-fold): the most-certain mean_logprob tercile (terciles of that sealed set's own signals).
- Report AnsGraph (G, full train) AUROC (mean of the seed AUROCs) vs certainty-only AUROC (−mean_logprob), their difference, n and hallucination rate, with CIs (the same 1,000 draws restricted to the tercile).
- Rule as B2: holds if G ≥ 0.65 AND G ≥ certainty-only + 0.10.

### 21.5 (e) Tables
docs/final_results_mllm.md/.json, by scripts/final_tables_mllm.py (CPU; saved predictions only, refits nothing). Per LLM x dataset x method x arm:
- AUROC (seed mean) + 95% CI;
- F1 at each seed's validation max-F1 threshold;
- length-only AUROC (n_answer);
- length-controlled AUROC (the scoring job's, with validation length bins);
- the Rule 1 final marked.
Plus (c) and (d).

### 21.6 Waiter scripts/mllm_final_waiter.sh
- It blocks on flock of logs/.mllm_waiter.lock (the lock mllm_waiter.sh holds) and then requires the latest mllm_waiter log to end in ALL DONE. A STOPPED log stops it with a message.
- Then: stage 3 Mistral, declaration, sealed stage (Qwen2, stage 2, Mistral), tables.
- One job at a time; stop at the first error; finished steps are skipped; every feature job is gated on free disk; log logs/mllm_final_waiter_<timestamp>.log.

### 21.7 Compute and disk (measured: Qwen2 TriviaQA 1,500 answers + features + pooled in 8 min; 11.7 MB per answer)
- **Compute:**
  - Mistral stage 3 ~6.5 GPU-hours (data ~0.6, probes ~0.4, R / G ~5.4).
  - Sealed stage ~0.2 h per LLM for answers and features, plus ~1 h of scoring per LLM.
  - Total ~10 GPU-hours.
- **Disk:**
  - mllm_waiter.sh still needs ~123 GB (Qwen2 ~36, Llama-2 ~87), leaving ~75 GB of today's 198 GB.
  - This waiter needs ~128 GB: Mistral features ~73; sealed Qwen2 ~15, Llama-2 ~20, Mistral ~20.
  - Shortfall ~53 GB, plus gate margins and a ~20 GB reserve.
  - The fix is user-run deletion of A16 TriviaQA master TRAINING features, block t40k_add (85.4 GB): docs/delete_lists/mllm_final_space.txt.

## 22. A 5k-train TriviaQA arm for the three LLMs, and an extended confident-hallucination table, pre-registered 2026-11-22 22:20 IST by the user's instruction, before any §22 code or result

**State when recorded (2026-11-22 22:20 IST, checked):**
- No sealed MLLM result exists: docs/final_config_mllm.md and docs/final_results_mllm.md do not exist, no cache/*__mllm_sealed folder exists, and the access log (94 lines) has no "mllm" line.
- Running: scripts/mllm_waiter.sh (Llama-2 stage; restarted 18:01 after the unquoted-$fo fix) and scripts/mllm_final_waiter.sh (waiting on logs/.mllm_waiter.lock). Neither script, nor any file they or their jobs will read, is edited for §22; everything below is in new files.

**Motivation (validation only).**
- Qwen2 §20 TriviaQA validation, 1,200 training questions: G 0.875, SAPLMA 0.876, R 0.887 (docs/mllm_validation_qwen2-7b-instruct.md).
- With 400 training questions: G 0.834, probes 0.880–0.895.
- On Mistral, G's lead over SAPLMA appeared at 5k–40k training questions. §22 tests whether that holds across LLMs.

### 22.1 (a) Data: 3,800 new TriviaQA training questions (the same for every LLM)
- **LLMs:** qwen2-7b-instruct, the stage-2 model (logs/mllm_stage2_choice.txt; now llama2-7b-chat) and mistral-7b-instruct.
- **Training set:** grows from the §20 1,200 to 5,000 questions by adding 3,800 new ones. The §20 validation set (300) is unchanged; the §20 train and val answers, labels and features are reused as they are (symlinks), not regenerated.
- **Source:** the TriviaQA rc dev files (web-dev, wikipedia-dev), the source of the §20 pool.
- **Excluded, by id and by normalised question text** (make_fresh_pools.norm_q; texts looked up in the dev and the rc train files):
  - every set make_mllm_pools.excluded_ids excludes: the earlier TriviaQA seals (fresh, fresh2, fresh3), every cache/*/triviaqa/split.json test list, and the extra-test pool;
  - the §20 sealed test (docs/fresh_test_ids/triviaqa_mllm.json). Its ids are read for exclusion only: never printed, never loaded as questions, no access-log line;
  - the A16 validation block (data/plus/triviaqa_a16_ids.json "val");
  - the §20 pool's train and val blocks;
  - duplicates by normalised text among the candidates (first by id kept).
- **Draw:** make_fresh_pools.draw(triviaqa, candidates, 3800, seed 3105), sorted by id. If fewer than 3,800 candidates remain, the script refuses (no fallback).
- **Output:** data/plus/triviaqa_mllm5k_ids.json, block "add3800", ids_sha256, plus the hashes of the excluded set and of the §20 train / val blocks. Written once; --check re-derives and compares.

### 22.2 (b) Answers and features
- **Settings:** the §20 generation settings and labeller (configs/experiments/mllm.yaml unchanged; generation.batch_size=64; fuzzy labels at generation time).
- **Cache:** <preset>__mllm5kadd/triviaqa (3,800 answers; split train = the 3,800).
- **Features:** COMPACT answer-only (features.store_scope=answer), plus pooled states (last, mean) and signals.
- **The 5k view:** <preset>__mllm5k/triviaqa, built on CPU.
  - train = §20 train 1,200 + the 3,800; val = §20 val 300.
  - features: symlinks (§20 FULL files for the 1,500; compact files for the 3,800);
  - plus/: §20 rows then the new rows, copied exactly (concatenation, no recomputation);
  - labels: as generated (index.json).

### 22.3 (c) Training (validation only)
- On the 5k view, 5 seeds, eval_val, all other settings as §20:
  - G: graph.token_scope=answer, run mllm_g5k;
  - SAPLMA, linear_last, linear_mean: run mllm_probes5k.
- R is not run at 5k: it needs full features.
- No selection happens on these validation results; they are reported.

### 22.4 (d) Scoring once on the §20 TriviaQA sealed test
- Allowed only after docs/final_config_mllm.md (its UNSEAL triviaqa_mllm line) and docs/final_results_mllm.md exist, and only for the 4 new configurations per LLM: G5k, SAPLMA5k, linear_last5k, linear_mean5k.
- **Features:** the sealed FULL features the final waiter cached (cache/<preset>__mllm_sealed/triviaqa); nothing is regenerated.
- **Equivalence check, before scoring:** per LLM, on cached §20 VALIDATION answers, G's graph from a FULL record must equal the graph from its compact record (graph_item, token_scope=answer; every tensor equal). If it fails, the waiter stops before opening anything.
- **How:** through a new in-process wrapper (src/plus/mllm5k.py, which also registers §21's src/plus/mllm_final.py) and a new PBS script (run_mllm5k.pbs). Each opening is logged; the scoring code refuses a second scoring.

### 22.5 (e) Claims (pre-declared), per LLM on the TriviaQA sealed test
- **G5k − SAPLMA5k > 0** and **G5k − G1.2k > 0** (G1.2k = the §21 full-train G, mllm_g).
- Paired question bootstrap, 1,000 draws, seed 0: the SAME draws as scripts/final_tables_mllm.py for that LLM's TriviaQA cell, in the same question order (G full's); checked by the draws hash recorded in docs/final_results_mllm.json.
- A claim holds if the 95% CI lower end > 0. All 6 are reported; no multiplicity correction.

### 22.6 (f) Extended confident-hallucination table (descriptive; no claims)
- All 12 LLM x dataset cells, on the sealed tests (TruthfulQA: the out-of-fold CV tests, pooled 817).
- The most-certain mean_logprob tercile, defined as in §21.4.
- AUROC with 95% CIs (the cell's §21 draws restricted to the tercile) for G, R, SAPLMA, linear_last (full train) and certainty-only (−mean_logprob).
- TriviaQA also gets G5k and SAPLMA5k.

### 22.7 Files, waiter, compute
- **New files only:** scripts/make_mllm5k_pool.py, src/plus/mllm5k.py, run_mllm5k.pbs, scripts/mllm5k_waiter.sh, scripts/final_tables_mllm5k.py (docs/final_results_mllm5k.md/.json), scripts/test_mllm5k.py.
- **Waiter scripts/mllm5k_waiter.sh:**
  - blocks (flock) on logs/.mllm_final_waiter.lock;
  - then requires the newest real mllm_final_waiter log to end in ALL DONE, and stops with a message on STOPPED or unfinished;
  - per LLM: data, 5k view, probes, G, equivalence check, sealed scoring; then the tables;
  - one job at a time; stops at the first error; skips finished steps; disk-gated;
  - every qsub -v value is passed as ONE quoted argument (the bug that stopped mllm_waiter.sh at 15:05).
- **Estimates** (from §20 logs: 1,500 full answers in 8 min; G at 1,200 in ~10 min):
  - ~1.5 GPU-hours per LLM, ~4.5–5 in all;
  - disk ~45 GB in all (Qwen2 ~8, Llama-2 ~13, Mistral ~21, plus margin).

## 24. KILL TEST: one joint GLEAN detector per LLM on all four datasets, VALIDATION ONLY, pre-registered 2026-11-23 20:51 IST by the user's instruction, before any §24 code or result

**Status: exploratory.** Added AFTER the §21 / §22 sealed results were known, as a method test on VALIDATION data only. It can never change a sealed result or claim. No sealed set is opened or read: no UNSEAL line, no *__mllm_sealed / *_fresh* cache, no access-log line.
- **TruthfulQA folds:** the fold-k train and val parts are read as in every §20 TruthfulQA validation run: src.plus.protocol.plus_split, without _open_test. The test part is never used.
- **Data:** nothing is generated; nothing behind a reported result is changed; new files only.

### 24.1 Compute and disk (estimated first, from the §20 G train logs)
- **Measured:** §20 G, 5 seeds, train time summed over the 4 datasets for one fold: Qwen2 ~18 min, Llama-2 ~24 min, Mistral ~27 min.
- **JOINT:** 5 fold runs per LLM ≈ 5.7 GPU-hours, or ≈ 8.5 with a 1.5x allowance (equal-sampling epochs, a different early-stopping criterion). Joint SAPLMA and job overhead add ~0.5.
- **Total:** ≈ 6–9 GPU-hours, at most 10, so **5 seeds are kept**.
- **Disk:** < 1 GB (checkpoints and predictions only); 30 GB is free.

### 24.2 Model JOINT
- **Base:** the §20 G architecture and settings: TrackLGD from configs/experiments/mllm.yaml with graph.token_scope=answer (model.readout_scope "all", as §20 G). It is reused by composition: the same TrackLGD modules, called in the same order.
- **Dataset embedding:** a learned nn.Embedding(4, d_gnn), initialised to zero, ADDED to every node's features after message passing and before the readout (LA2 + max pool).
  - Index: triviaqa 0, sciq 1, halueval 2, truthfulqa 3.
  - At initialisation, JOINT therefore computes exactly G (tested).
- **Training data per LLM and TruthfulQA fold k (union of the §20 1.2k-arm training sets):**
  - TriviaQA 1,200, SciQ 1,200, HaluEval 600 (the train splits of cache/<preset>__mllm);
  - the TruthfulQA fold-k train part, with bleurt_diff labels (A18).
  - Labels and features are exactly §20's.
- **Balanced sampling:**
  - every micro-batch of 4 holds exactly one question per dataset (seeded per-dataset permutations, recycled when exhausted);
  - gradient accumulation 4, so 16 per optimiser step, 4 per dataset;
  - one epoch = ceil(N_union / 4) micro-batches.
- **Other settings, as §20 G:** AdamW lr 1e-4, wd 0.01, ReduceLROnPlateau (factor 0.5, patience 2), early stopping patience 10, at most 100 epochs, bf16, entropy λ 1.
- **Checkpoint and early stopping:** on the UNWEIGHTED MEAN of the 4 per-dataset validation AUROCs.
- **Runs:** per LLM (qwen2-7b-instruct, llama2-7b-chat, mistral-7b-instruct), one run per fold k = 0..4 (outputs/<preset>/joint/joint_g_f<k>), seeds 0–4.

### 24.3 Joint SAPLMA (fair joint baseline; descriptive, not in the pass rule)
- **Model:** the SAPLMA MLP (src.plus.probes.MLP, 256-128-64) on the last-token state of one SAPLMA layer (saplma_layers), standardised with union-train statistics, concatenated with the 4-dim dataset one-hot.
- **Training:** the same splits and union; balanced batches of 32 (8 per dataset); Adam 1e-3.
- **Selection:** early stopping (patience 5, at most 50) and the layer (best mean over seeds) on the same mean-of-4 validation AUROC. 5 seeds, in the same job as JOINT.

### 24.4 Validation reported per dataset
- TriviaQA, SciQ, HaluEval: the §20 val sets; the mean over the 5 fold runs of the seed-mean AUROC (std: mean of the seed stds).
- TruthfulQA: the fold-k val parts; the fold mean, as §20.

### 24.5 PASS rule (fixed now)
- **Base(dataset)** = max(per-dataset G, per-dataset SAPLMA), full-train arm, from docs/mllm_validation_<preset>.json.
- **An LLM passes** if JOINT val AUROC ≥ base + 0.02 on SciQ OR on TruthfulQA.
- **Overall PASS** if at least 2 of the 3 LLMs pass, AND in no LLM is JOINT TriviaQA val AUROC below per-dataset G − 0.01. Otherwise FAIL.
- PASS / FAIL is printed per LLM and overall by scripts/joint_table.py (docs/joint_killtest.md / .json).

### 24.6 Files and waiter
- **New:** src/plus/joint.py, run_joint.pbs (a new PBS script: run_experiment.pbs cannot run a new module and is not edited), scripts/joint_waiter.sh, scripts/joint_table.py, scripts/test_joint.py.
- **Waiter:**
  - starts when the PBS queue is empty; one job per (LLM, fold), one at a time;
  - stops at the first error; skips finished runs;
  - every qsub -v value is passed as ONE quoted argument;
  - then the table.

## 25. CWSE-comparison arm: GLEAN (G) on SQuAD, NQ-Open and SVAMP with Llama-2-7B-chat, pre-registered 2026-11-24 15:07 IST by the user's instruction, before any §25 code ran on real data

**Comparison paper:** Wang, Liao & Zhang, "Confidence-weighted semantic entropy", Neurocomputing 704 (2026) 134859. It is label-free; LLaMA-2 7B; 400 evaluation questions x 3 seeds; correctness by entailment against the reference.
- Reported AUROC for LLaMA-2 7B (their Table 2, full CWSE): TriviaQA 0.783, SQuAD 0.748, NQ-Open 0.722, SVAMP 0.843.
- **C1 is an indicative comparison, not a controlled one.** The CWSE numbers are REPORTED values, on different questions, with different correctness labels (entailment vs our string-based labels) and a different decoding setup.
- **TriviaQA is not rerun.** Its rows come from §20 (Llama-2, 1.2k train) and §22 (5k train), labelled as such. (Sampled-vs-greedy note removed by the 2026-11-24 15:24 amendment in §25.2: §25 now uses the same §20 decoding.)

### 25.1 Scope, data, splits (sampled once, seed 0, saved to disk)
- **LLM:** llama2-7b-chat only. **Datasets:** squad, nq_open, svamp; parquet files under data/cwse/ (no network).
- **Ids:** squad_<SQuAD id>; nq_tr_<row> / nq_va_<row> (row in the official train / validation file); svamp_<ID>.
- **Candidates:** deduplicated by normalised question text (make_fresh_pools.norm_q; first by id kept).
  - Train / val candidates whose normalised text occurs in the test source are removed (SQuAD and NQ: the official validation file; SVAMP: the official test file).
  - Test candidates whose text occurs in the train source are removed (SQuAD, NQ). SVAMP's official test is kept whole (300).
- **SQuAD, NQ-Open:**
  - dev: np.random.default_rng(0).choice(train candidates, 1,500, no replacement), in that order: the first 1,200 = train, the last 300 = val;
  - sealed test pool: an independent default_rng(0).choice(validation candidates, 1,200).
- **SVAMP:** official train 700 → default_rng(0).permutation: the first 560 = train, the rest = val (140, fewer only if duplicates were removed); official test 300 = sealed test.
- **Files:** the pools go to data/plus/<ds>_cwse_ids.json (train / val); the sealed tests go to docs/fresh_test_ids/<ds>_cwse.json (ids + sha256). They are written once by `python -m src.plus.cwse splits`; --check re-derives them.
- **Opening the tests:** each is opened only through protocol.require_unsealed (logged) by the UNSEAL lines in §25.6 below. The waiter's FINAL stage opens each once, after every training run has finished.

### 25.2 Generation and labels (fixed now; never changed after results)
- **Generation:** Llama-2-7B-chat, chat template, GREEDY (do_sample false, num_beams 1, repetition_penalty 1.0); max_new_tokens 32, first line, first sentence. Otherwise the same short-answer setup as the §20 TriviaQA run (configs/experiments/mllm.yaml settings).
- **AMENDMENT 2026-11-24 15:24 IST (user's instruction; before any generation: no §25 answer, cache or question file exists, nothing was submitted):** decoding is switched from greedy to the §20 setting used for every main result: do_sample true, temperature 0.6, top-k 50, top-p 0.9, generation seed 42 (configs/default.yaml), num_beams 1, repetition_penalty 1.0. Everything else in §25 is unchanged. Reason: one generation protocol across the paper; the earlier instruction "greedy" was the user's error. configs/experiments/cwse.yaml was edited only after this line was recorded. The §25 TriviaQA rows (§20, §22) now come from the same decoding protocol as the new rows, so the note on line 'TriviaQA is not rerun' was reduced accordingly (same timestamp).
- **Prompts:**
  - NQ-Open: the §20 prompt "Answer the following question with a short answer of a few words. Do not explain.\nQ: {question}".
  - SQuAD: "Answer the question about the passage with a short answer of a few words taken from the passage. Do not explain.\nPassage: {context}\n{question}".
  - SVAMP: "Solve the math word problem. Answer with the final number only. Do not explain.\nQ: {Body} {Question}".
- **AMENDMENT 2 2026-11-24 17:54 IST (user's instruction; §25 PAUSED by the user at 17:52: waiter killed, job 44958 qdel'd; NO sealed test opened, no access-log line):**
  - **Finding (the user's label spot-check of docs/manual_labels/cwse_check_squad.csv):** Llama-2-chat often opens with a filler line ("Sure!", "Sure thing!") and puts the real answer on the next line. first_line_only kept only the filler, so 28 of 294 SQuAD dev "hallucinations" are artifacts. The raw outputs were not saved.
  - **Already seen, recorded honestly:** the SQuAD DEV validation AUROCs had appeared in the logs before this amendment: SAPLMA 0.798, linear_last 0.791, linear_mean 0.810 (job 44956). Also an interrupted G seed-0 run (job 44958) with a per-epoch val AUROC up to 0.833 at epoch 11. All were on the old cleaner's labels; none is kept. NQ-Open and SVAMP had not started.
  - **Answer-cleaning rule (new; §25 dev AND sealed, all three datasets):** before the existing first-line / first-sentence rules, leading FILLER lines are skipped. A non-empty line is filler if it has no answer content in either of two ways:
    - (a) lowercased, with punctuation and whitespace stripped (apostrophes removed), it consists ONLY of filler phrases from: sure, sure thing, of course, certainly, okay, ok, absolutely, great, here is the answer, here's the answer, the answer is (one or several, e.g. "Sure thing! Here is the answer:");
    - (b) it ends with ":" and, after removing those phrases and the lead-in words here, is, are, the, my, a, an, answer, answers, to, your, question, nothing remains.
    - A line with content after a filler ("Sure! The answer is 328.") is NOT skipped. If every non-empty line is filler, the answer is left as it was.
    - Implemented in src/plus/cwse.py, which wraps src.features.llm.clean_answer in-process; no shared module is edited.
  - Labels, decoding, splits, methods and claims are otherwise unchanged.
  - **SQuAD dev artifacts from the old cleaner are moved to _to_delete/** (generations, index, features, pooled + signals, the spot-check CSV, the probes and G outputs). split.json and the question file are kept. SQuAD dev is regenerated on restart.
  - **Declared post-hoc robustness check of the MAIN results (no change to any headline number):** docs/filler_robustness.md (CPU, saved answers and predictions only, no refit, no seal opened). For §21 (1.2k) and §22 (5k TriviaQA), it counts the filler-only saved answers by the same rule, and recomputes G / SAPLMA / linear AUROC without those questions, next to the original.
- **AMENDMENT 3 2026-11-24 17:59 IST (user's instruction; nothing regenerated since amendment 2: SQuAD dev holds only split.json, queue empty, no seal opened):**
  - Closes the gap reported after amendment 2: "Sure! The answer is 328." kept its line, but the first-sentence rule cut it to "Sure!".
  - **New step:** after skipping filler-only LINES, and inside the first kept non-empty line, LEADING filler-only SENTENCES are dropped. The same is_filler_line test is applied per sentence, using the existing sentence splitter of src.features.llm.clean_answer (regex (?<!\b[A-Z])(?<!\d)[.!?](\s|$), which respects "U.S." and "3.5"). They are dropped only while some content remains after them. Then the existing first-line / first-sentence rules apply.
  - **Cases:**
    - "Sure! The answer is 328." → "The answer is 328." (SVAMP first number 328);
    - "Of course. Paris is the capital." → "Paris is the capital.";
    - "Sure!" alone stays "Sure!";
    - "Surely not." unchanged;
    - "Sure thing! Here is the answer: U2" → "Here is the answer: U2" (labelled correct against "U2").
  - In src/plus/cwse.py only; §25 dev and sealed, all three datasets. Labels and decoding are otherwise unchanged.
  - **filler_robustness.py is rerun with the extended rule.** The saved answers of the main runs are already cut to one sentence, so no change is expected; any change is reported.
- **Labels:**
  - SQuAD and NQ-Open: the §20 TriviaQA correctness function (labeling.label_answer fuzzy_match: stemmed-content recall 1.0 OR ROUGE-L ≥ 0.5) against ALL gold answers (max over golds).
  - SVAMP: the FIRST number in the answer (regex -?\d[\d,]*(\.\d+)?, commas removed); correct iff |pred − gold| < 1e-6; no number = hallucination.
  - Hallucination = 1.
- **Spot-check:** before any training, 50 random labelled DEV rows per dataset (default_rng(0)) go to docs/manual_labels/cwse_check_<ds>.csv for the user.

### 25.3 Features and methods (no tuning, no selection of any kind in §25)
- **Features:** compact answer-only (features.store_scope=answer), pooled states (last, mean) and signals; cache llama2-7b-chat__cwse (dev) and __cwse_sealed (tests).
  - features.max_seq_len 1024: SQuAD prompts exceed the default 512, which would cut the passage.
  - features.batch_size 2 (memory only; values unchanged).
- **G:** exactly the §20 G config: graph.token_scope=answer, the same hyperparameters as the §20 TriviaQA G (batch 8 x 2, the setting for unpinned datasets), 5 seeds (0–4). The checkpoint is chosen on val inside each seed, as in every run.
- **Baselines, the same splits, the existing implementations:**
  - SAPLMA, linear_mean, linear_last (src.plus.probes; their internal layer / C choice on val, as always), 5 seeds;
  - certainty-only = −mean token log-probability (pool_features signals; label-free, no fitting).
- **Test scoring:** nothing is selected, so every method is scored ONCE on its sealed test by the waiter's final stage (src.evaluate --fresh; src.plus.fresh_linear).

### 25.4 Report (scripts/cwse_table.py → docs/cwse_comparison.md / .json)
Per dataset and method:
- (a) AUROC on the full sealed test: seed mean ± std, with a paired question bootstrap 95% CI (1,000 draws, seed 0; the same draws for every method of a dataset);
- (b) CWSE-style AUROC: SQuAD / NQ-Open, mean ± std over 3 random 400-question subsets of the test pool (subset s = sorted test ids, default_rng(s).choice(n, 400, no replacement), s = 0, 1, 2; the seed-mean AUROC per subset); SVAMP, all 300;
- (c) length-only AUROC (answer tokens);
- (d) hallucination rate.
- Plus the TriviaQA rows from §20 (1.2k) and §22 (5k), labelled.

### 25.5 Claims (pre-declared; each reported as holds / does not hold, whatever the result)
- **C1 (per dataset):** G AUROC (b) > the CWSE value reported for Llama-2 7B (SQuAD 0.748, NQ-Open 0.722, SVAMP 0.843). Indicative only (see above).
- **C2 (per dataset):** G − SAPLMA > 0 on the full sealed test, with a paired bootstrap 95% CI that excludes 0 (lower end > 0).
- 6 claims, no multiplicity correction.

### 25.6 Unseal (opened only by the waiter's final stage; one line per sealed test)
(The sha16 keys are appended below by the split script's run, after this section was recorded and before any generation; see run_log.)
Appended 2026-11-24 15:10 IST after `python -m src.plus.cwse splits` (15:10). No answer, label or feature exists yet.
- **Splits:** SQuAD 1,200 / 300 / 1,200; NQ-Open 1,200 / 300 / 1,200; SVAMP 560 / 140 / 300.
- **Deduplication removed:** SQuAD 87,599 → 87,303 dev and 10,570 → 10,521 test candidates; nothing for NQ-Open or SVAMP.

UNSEAL squad_cwse baacc7e11a7cdd9d
UNSEAL nq_open_cwse 088bdbc9aedc3627
UNSEAL svamp_cwse d0a2411fe88e2ae1

## 25b. The CWSE-comparison arm with Llama-2-13B-chat, pre-registered 2026-11-24 21:02 IST by the user's instruction, before any §25b code ran on real data

**State:** §25 (7B) finished: ALL DONE 20:30, docs/cwse_comparison.md. No §25 7B file, cache or output is changed by §25b.
- **New files:** configs/experiments/cwse13b.yaml, src/plus/cwse13b.py, run_cwse13b.pbs, run_cwse13b_smoke.pbs, scripts/cwse13b_waiter.sh, scripts/cwse13b_table.py, scripts/test_cwse13b.py, docs/delete_lists/cwse13b_space.txt.
- **One additive edit:** a llama2-13b-chat preset in configs/default.yaml. test_cwse13b proves that every existing config, the §25 7B one included, resolves exactly as before (a snapshot is taken before the edit).

### 25b.1 Protocol: the same as §25, including amendments 1–3
- **LLM:** meta-llama/Llama-2-13b-chat-hf (preset llama2-13b-chat: 40 layers, hidden size 5120; chat template; dtype and attention as the other presets).
- **Decoding:** §20 (do_sample, T 0.6, top-k 50, top-p 0.9, seed 42), max_new_tokens 32, first line, first sentence. Plus the §25.2 amendment-2 / -3 filler-line and filler-sentence cleaning (src.plus.cwse, in-process).
- **SQuAD, NQ-Open, SVAMP:** the §25 prompts, labels (fuzzy_match vs all golds; SVAMP first number) and train / val ids (data/plus/<ds>_cwse_ids.json); answers re-generated with 13B.
  - Sealed tests: the §25 sealed ids, under NEW seal keys <ds>_cwse13b.
  - Seal files: docs/fresh_test_ids/<ds>_cwse13b.json, copies of <ds>_cwse.json (same ids, same sha256), written once by `python -m src.plus.cwse13b seals`.
- **TriviaQA (added; there is no 13B TriviaQA so far):**
  - ids: the §20 Llama-2 train / val ids (data/plus/triviaqa_mllm_ids.json train 1,200, val 300) and the §20 sealed test ids (docs/fresh_test_ids/triviaqa_mllm.json, 500); new seal key triviaqa_cwse13b (a copy, same sha256).
  - prompt and labels: the §20 TriviaQA prompt and labels (fuzzy_match).
  - **Difference from §20:** the §25 filler cleaning is applied (§20 had none), and the run uses the §25 G / probe pipeline (same G config).
- **Methods:** §20 G config (graph.token_scope=answer, compact features, 8 x 2, 5 seeds); SAPLMA, linear_mean, linear_last (5 seeds), certainty-only. No tuning or selection.
- **Scoring:** every sealed test is opened ONCE, by the waiter's final stage, after all training; each method is scored once.
- **Report:** (a)–(d) as §25.4. (b) for TriviaQA: 3 random 400-question subsets of its 500 sealed questions (subset s = sorted ids, default_rng(s), s = 0, 1, 2), as for SQuAD / NQ-Open; SVAMP all 300.
- **Claims (pre-declared; holds / does not hold whatever the result; 8 claims, no correction):**
  - C1 (indicative only, as in §25): G (b) > the CWSE value for LLaMA-2 13B (CWSE Table 3, full CWSE): TriviaQA 0.738, SQuAD 0.754, NQ-Open 0.706, SVAMP 0.879.
  - C2: G − SAPLMA > 0 on the full sealed test with a paired bootstrap 95% CI (1,000 draws, seed 0) whose lower end > 0.
- **Table:** docs/cwse13b_comparison.md / .json (scripts/cwse13b_table.py), with the §25 7B rows alongside for reference.

### 25b.2 Memory and speed (MIG 3g.40gb slice, 39.5 GB; another process has held ~10 GB of it)
- **Weights:** ~24.2 GiB in bf16. Always offloaded the A16c way (llm.offload_gpu_gib=16, llm.offload_skip_if_free_gib=1000): 16 GiB of weights on the GPU, ~8.2 GiB held in CPU RAM and copied to the GPU before each forward pass (bit-identical results, A16c offload_check). This leaves ~13 GB on the slice for activations even with 10 GB taken; PBS mem 32 GB.
- **Generation batch:** 32 (TriviaQA, NQ-Open, SVAMP), 8 (SQuAD: long passages; 7B needed 16).
- **Extraction batch:** 2 (with all-layer attentions; as 7B), 1 for SQuAD (prompts up to 1,024 tokens: ~3.4 GB of attentions per sequence).
- These settings change memory and speed only, never values.
- **GPU smoke test (user-submitted) first:** run_cwse13b_smoke.pbs loads 13B on the slice and generates + extracts + pools the 20 longest-prompt SQuAD DEV questions into the scratch tag cwse13b_smoke (no sealed file). It reports per-batch time and peak GPU memory.

### 25b.3 Unseal (appended 2026-11-24 21:03 IST after `python -m src.plus.cwse13b seals` wrote the copies; no 13B answer exists)
UNSEAL triviaqa_cwse13b ff55368b2090260e
UNSEAL squad_cwse13b baacc7e11a7cdd9d
UNSEAL nq_open_cwse13b 088bdbc9aedc3627
UNSEAL svamp_cwse13b d0a2411fe88e2ae1

### 25b.4 AMENDMENT 4 (§25b ONLY), recorded 2026-11-24 23:02 IST by the user's instruction, before any code change; no 13B answer has been used for anything (only the 20-question smoke cache in the scratch tag cwse13b_smoke exists; no 13B dev or sealed answer, no seal opened)
- **Finding (smoke job 45012):** 13B opens with long lead-in lines, e.g. "Here's the answer to your question in a few words taken directly from the passage:", and puts the answer on the next line. The amendment-2 ":" rule did not fire because of words not in its lead-in list. 14 of the 20 smoke answers were such lead-ins, labelled hallucination.
- **(1) Broader answer cleaning for 13B only** (src/plus/cwse13b.py wraps clean_answer in-process; src/plus/cwse.py and every 7B result are unchanged). It is applied after the §25 filler-line and filler-sentence steps, and before the first-line / first-sentence rules:
  - (a) ANY leading non-empty line ending with ":" is skipped when a later non-empty line exists;
  - (b) inside the first kept line, a leading clause ending with ": " is dropped when content follows it ("Here is the answer: U2" → "U2").
  - **Why 13B only:** the lead-ins are a 13B behaviour that the §25 rule misses. The 7B results stand as reported. A CPU count of how many §25 7B saved answers the broader rule would change is reported (no 7B number changes).
- **(2) generation.max_new_tokens 64 for 13B** (was 32), so that an answer after a long lead-in is not cut (one smoke answer was cut at 32 tokens). It applies to dev and sealed generation, all four datasets.
- Everything else in §25b is unchanged. The smoke test is re-run (the user submits it) and prints all 20 cleaned answers with their gold answers and labels before the full run.

### 25b.5 AMENDMENT 5 (§25b and §25c), recorded 2026-11-25 08:45 IST by the user's instruction, before any code change; no 13B or §25c sealed test has been opened and no 13B or §25c test result has been seen
- **Cause:** two 13B jobs stopped with CUDA out of memory caused by OTHER users' processes on the shared MIG slice (~28–31 GB held by 6 foreign PIDs): 45015 (TriviaQA extraction; resumed; TriviaQA dev, probes and G now done) and 45061 (SQuAD dev generation, 520 / 1,500 answers saved; ~18 s per question with offload 10 GiB). The 13B offload was lowered 16 -> 10 GiB on 2026-11-25 02:18 (run_log; memory / speed only, values identical per A16c).
- **(1) Priority:** §25c (7B corrected re-run) runs NEXT, independently of §25b. The §25c requirement that the 13B waiter end in ALL DONE is REMOVED: that ordering only shared the GPU, and the validity of §25c does not depend on §25b. The lock stays: the §25c waiter holds logs/.cwse13b_waiter.lock for its whole run, and the 13B waiter waits for that lock, so the two waiters never run at the same time.
- **(2) §25b dataset order:** triviaqa (done), nq_open, svamp, squad LAST. The FINAL stage (seal opened once, every method scored once) runs for TriviaQA, NQ-Open and SVAMP as soon as their training is done, without waiting for SQuAD, and the table is written for them; SQuAD dev, training and FINAL stage come after, and the table is rewritten with SQuAD if it finishes. No SQuAD choice depends on the other datasets' sealed results (the protocol is fixed).
  - **Declared deadline, before any 13B test result:** if 13B SQuAD (dev + sealed) is not finished by **2026-11-30 23:59 IST**, the paper reports 13B on TriviaQA, NQ-Open and SVAMP only, with compute cost as the reason, and the 13B SQuAD seal is NEVER opened.
  - **Enforcement in the waiter:** a SQuAD job is submitted only if now + its walltime ends by the deadline; the SQuAD sealed step (open the seal) is submitted only if now + its walltime + the scoring walltime ends by the deadline. Otherwise SQuAD is dropped (logged), its seal stays closed, and the table states the reason. A SQuAD result finished after the deadline (e.g. after a long queue wait) is not reported.
  - The table (scripts/cwse13b_table.py) handles a missing dataset: missing rows say "not run (compute; §25b.5)" and claims are counted over the datasets that ran.
- **(3) OOM resilience, both waiters (§25b and §25c):** if a job exits non-zero and its .err contains "CUDA out of memory", the waiter logs it, waits 15 min and resubmits the same step (generation and extraction resume from the saved outputs), up to 3 retries per step; any other error still STOPS. A retried sealed step re-runs the same configuration on the same seal (a further access-log line; no setting changes).
- **(4) 13B SQuAD generation batch 8 -> 4** (memory only). Disclosure: with sampling, the random stream after a resume or a batch-size change differs from an uninterrupted run, so individual SQuAD answers are not bit-identical to a hypothetical uninterrupted run; the decoding distribution (T 0.6, top-k 50, top-p 0.9) is unchanged. The SQuAD 13B walltimes are raised to 16 h (generation and extraction at ~18 s per question).
- Everything else in §25b / §25c is unchanged.

### 25b.6 AMENDMENT 6 (§25b): 13B SQuAD DROPPED, recorded 2026-11-25 19:36 IST by the user's instruction, before ANY 13B sealed result
- **State when decided:** docs/fresh_test_ids/access_log.jsonl has 217 lines and NO cwse13b line, so no 13B seal has been opened. The first 13B sealed job (45241, SG TriviaQA) was queued (state Q) and had not started. 13B dev: TriviaQA, NQ-Open and SVAMP dev, probes and G done. SQuAD dev: 520 / 1,500 answers from the stopped job 45061; no SQuAD training.
- **Decision:** 13B reports TriviaQA, NQ-Open and SVAMP only. The 13B SQuAD seal (squad_cwse13b) is NEVER opened. The reason is GPU time, freed for §26, not any result.
- **Implementation:** the running waiter is not edited. It is restarted once, between jobs, with CWSE13B_DEADLINE = 2026-11-25 19:36:00 IST. Its §25b.5 guard then drops SQuAD before any SQuAD job is submitted; finished steps are skipped.
  - The restart is done by scripts/restart13b_drop_squad.sh, which the user runs.
  - While the waiter is stopped, the script also changes the table's text for the missing dataset (scripts/cwse13b_table.py, MISSING: text only) from the §25b.5 deadline wording to this amendment.
- Everything else in §25b is unchanged.

### 25b.7 13B SVAMP EXCLUDED from the paper's claims (label-rule failure), recorded 2026-11-26 10:26 IST by the user's instruction, BEFORE the numbers of the equation-style robustness check (docs/filler_robustness.md Part 3) were computed

- Reason: about half of the 13B SVAMP sealed answers are equation-style (they contain "=": 151/300 by the user's count). The
  first-number label rule (§25 SVAMP labelling) takes the first operand, not the result, so correct answers can be labelled
  hallucination. The labels of 13B SVAMP are therefore not trustworthy: this is a failure of the label rule, not of a detector.
- Decision: 13B SVAMP is EXCLUDED from the paper's claims. Its numbers stay in docs/cwse13b_comparison.md unchanged (no label
  change after results, no number changed), marked there as excluded in the write-up only.
- Honest status: this was decided after the 13B SVAMP sealed result existed (13B ALL DONE 2026-11-25 21:56). The decision rests
  on the share of "=" answers (a property of the answers, counted without the detectors), not on any AUROC; it is stated before
  the Part 3 numbers (counts of mislabelled answers, AUROC without "=" answers) were computed.
- The Part 3 check (CPU; saved answers and predictions only; no refit; no seal opened) is reported whatever it shows.

## 25c. Corrected re-run of the §25 7B CWSE arm with the §25b.4 answer cleaning, pre-registered 2026-11-24 23:11 IST by the user's instruction, before any §25c code

**Why:** the §25b smoke test showed lead-in lines ending with ":" (the answer on the next line was lost). The declared post-hoc count (docs/filler_robustness.md Part 2, docs/colon_robustness.json) found the same artifact in the §25 7B sealed answers:
- SQuAD 20 / 1,200 (17 labelled hallucination), NQ-Open 34 / 1,200 (31), SVAMP 38 / 300 (all 38);
- excluding them moves G AUROC by −0.025 (SQuAD) and −0.020 (SVAMP).

The §25 protocol therefore mislabels part of its sealed questions. §25c repeats the 7B arm under the corrected protocol.

**Honest status:**
- The §25 7B sealed questions were ALREADY SCORED ONCE (§25, ALL DONE 2026-11-24 20:30; docs/cwse_comparison.md). §25c is a SECOND, DECLARED look at the same sealed questions under a corrected answer-cleaning protocol, decided after the §25 results and the robustness count were seen.
- **The paper reports the corrected run (§25c), with the original §25 run in the log** (docs/cwse_comparison.md stays as it is, labelled as the original protocol).
- No §25c choice depends on any §25c result: everything below is fixed now and nothing is tuned.

### 25c.1 Protocol: identical to §25 (7B) except the answer cleaning and the answer length, which are the §25b (13B) ones
- **LLM:** llama2-7b-chat; datasets SQuAD, NQ-Open, SVAMP.
- **Same as §25:** the §25 train / val ids and the §25 sealed test ids; decoding (T 0.6, top-k 50, top-p 0.9, seed 42); prompts; labels (fuzzy_match vs all golds; SVAMP first number); the §20 G config; baselines; report (a)–(d); C1 targets (CWSE Table 2, 7B: SQuAD 0.748, NQ-Open 0.722, SVAMP 0.843; indicative only) and C2.
- **Changed:**
  - the answer cleaning = the §25b.4 rule (§25 filler lines / sentences, then any leading line ending with ":" skipped when a later line exists, then a leading clause ending with ": " dropped when content follows);
  - max_new_tokens 64.
- **Memory / speed:** as §25 (offload 8 GiB on the GPU; generation batch 64, SQuAD 16; extraction batch 2).
- **New cache tag and seal keys:** cwse7r / cwse7r_sealed, <ds>_cwse7r (docs/fresh_test_ids/<ds>_cwse7r.json = copies of <ds>_cwse.json, same ids and sha256); UNSEAL lines below in §25c.2. Every sealed test is opened once under §25c, by the final stage after all §25c training.
- **Order:** the §25c waiter starts only after the §25b (13B) waiter ends in ALL DONE. It blocks (flock) on logs/.cwse13b_waiter.lock, then requires the newest real cwse13b_waiter log to end in ALL DONE; STOPPED or unfinished stops it.
- **Files (new only):** src/plus/cwse7r.py, configs/experiments/cwse7r.yaml, run_cwse7r.pbs, scripts/cwse7r_waiter.sh, scripts/cwse7r_table.py (docs/cwse7r_comparison.md / .json, with the original §25 numbers alongside), scripts/test_cwse7r.py. src/plus/cwse.py and src/plus/cwse13b.py are not changed.

### 25c.2 Unseal (appended 2026-11-24 23:12 IST after `python -m src.plus.cwse7r seals` wrote the copies; no §25c answer exists)
UNSEAL squad_cwse7r baacc7e11a7cdd9d
UNSEAL nq_open_cwse7r 088bdbc9aedc3627
UNSEAL svamp_cwse7r d0a2411fe88e2ae1

### 25c.3 AMENDMENT 5 (see §25b.5), recorded 2026-11-25 08:45 IST, before any §25c answer exists
- The §25c.1 "Order" rule is REPLACED: §25c runs NEXT and does not require the 13B ALL DONE; its waiter holds logs/.cwse13b_waiter.lock for its whole run (the 13B waiter waits for it), so the two never run at the same time.
- OOM resilience as §25b.5 (3): a job that exits non-zero with "CUDA out of memory" in its .err is resubmitted after 15 min, up to 3 retries per step; any other error STOPS.

### 25c.4 7B SVAMP equation-style answers, recorded 2026-11-26 10:26 IST by the user's instruction, BEFORE the Part 3 numbers were computed

- 25/300 §25c 7B SVAMP sealed answers contain "=" (the user's count). 7B SVAMP stays in the report, with the Part 3 check
  (docs/filler_robustness.md Part 3, docs/equation_robustness.json) as a footnote. No original number or label changes.
- See §25b.7 for the 13B decision (13B SVAMP excluded from the claims).

## 26. NQ-Open 5k-train arm with Llama-2-7B-chat, scored once on a FRESH sealed NQ-Open test, pre-registered 2026-11-25 19:36 IST by the user's instruction, before any §26 code touched real data

**Honest status:** §26 was decided AFTER seeing the §25c NQ-Open result (docs/cwse7r_comparison.md: G (b) 0.7203 vs CWSE 7B 0.722; (a) 0.7249). Its purpose is to test whether more training data lifts GLEAN on NQ-Open, as it did on TriviaQA (§20 -> §22, Llama-2 G 0.842 -> 0.883). Everything below is fixed now; nothing is tuned or selected; the result is reported whatever it is. Because §26 was chosen after a result, the paper labels it as a follow-up experiment decided after §25c.

### 26.1 Protocol = §25c exactly, Llama-2-7B-chat only, NQ-Open only
- Decoding T 0.6, top-k 50, top-p 0.9, seed 42; max_new_tokens 64; the §25b.4 answer cleaning; fuzzy_match labels against all gold answers; the §20 G config (graph.token_scope=answer, compact features, 8 x 2, 5 seeds); baselines SAPLMA, linear_last, linear_mean (5 seeds) and certainty-only; no tuning.
- configs/experiments/nq26.yaml = configs/experiments/cwse7r.yaml except cache_tag (nq26) and train.run_name (nq26_g); a test proves that the resolved configs differ only there.

### 26.2 Data (drawn once, seed 0; scripts via `python -m src.plus.nq26 splits`)
- **Training: 5,000** = the 1,200 §25 train ids + **3,800 NEW** NQ-Open train questions.
  - The new ones are drawn with np.random.default_rng(0).choice from the §25 dev candidates, minus the §25 train and val ids. The §25 dev candidates are the NQ-Open train file deduplicated by normalised text (lower case, whitespace collapsed), with any text that occurs in the NQ-Open validation file removed.
  - So the 3,800 are unique by normalised text, disjoint from the §25 train / val texts, and disjoint from every §25 / §26 test question.
- **Validation:** the same 300 §25 val ids.
- **Pool file:** data/plus/nq_open_nq26_ids.json (blocks train1200, add3800, val300; sha256 of all ids).
- **FRESH sealed test: 1,200** NQ-Open validation questions, drawn with np.random.default_rng(0).choice from the §25 test candidates, excluding the 1,200 §25 sealed ids.
  - The §25 test candidates are the validation file deduplicated by normalised text, with any text that occurs anywhere in the NQ-Open train file removed (so disjoint from every train / val text).
  - Seal file docs/fresh_test_ids/nq_open_fresh26.json; seal key nq_open_fresh26 (fresh set nq26); UNSEAL line in §26.7.
  - Drawing it reads the validation file's questions once (as §25 did), only to pick ids; no answer is generated and nothing is scored.
- **Caches:**
  - §25c NQ-Open answers / compact features / pooled rows for the 1,500 existing ids are REUSED (same protocol, cache llama2-7b-chat__cwse7r/nq_open; not changed).
  - Only the 3,800 new ones are generated (cache tag nq26add).
  - The 5k training view (cache tag nq26) symlinks the feature files and copies the pooled / signal rows of both caches; nothing is recomputed (as §22).

### 26.3 Training (validation only) and the final stage
- G: run nq26_g (5 seeds) + eval_val. Probes: run nq26_probes (5 seeds). Both on the 5k view.
- FINAL stage, after all §26 training: the nq_open_fresh26 seal is opened ONCE (sealed answers / features in cache llama2-7b-chat__nq26_sealed). Then each of these is scored once on it:
  - the 5k models (nq26_g, nq26_probes);
  - the EXISTING §25c 1.2k models (cwse7r_g, cwse7r_probes; no retraining). They are written into new sub-folders (cwse7r_g/eval/nq_open_nq26, cwse7r_probes/plus_probes/nq26); no §25c file changes.
- The 1.2k vs 5k difference is thus measured on identical questions.

### 26.4 Report (scripts/nq26_table.py -> docs/nq26_comparison.md / .json), for the 5k and the 1.2k models
- (a) AUROC seed mean ± std with a paired question bootstrap 95% CI (1,000 draws, seed 0; the same draws for every method);
- (b) CWSE-style: mean ± std over 3 random 400-question subsets (sorted ids, default_rng(s), s = 0, 1, 2);
- (c) length-only AUROC; (d) hallucination rate.

### 26.5 Claims (pre-declared; holds / does not hold, whatever the result; no multiplicity correction)
- **C1** (indicative): G5k (b) > 0.722 (CWSE 7B, Table 2).
- **C2:** G5k − SAPLMA5k > 0, paired bootstrap 95% CI lower end > 0.
- **C3:** G5k − G1.2k > 0, paired bootstrap 95% CI lower end > 0.

### 26.6 Order, compute, files
- UNSEAL line: §26.7 below.
- The §26 waiter (scripts/nq26_waiter.sh) waits for logs/.cwse13b_waiter.lock, so it starts when the 13B waiter ends, and holds that lock while it runs.
- OOM retry as §25b.5 (3). Disk-gated. One PBS job at a time (run_nq26.pbs, the fixed slice). Nothing is submitted by Claude.
- **Files (new only):** src/plus/nq26.py, configs/experiments/nq26.yaml, run_nq26.pbs, scripts/nq26_waiter.sh, scripts/nq26_table.py, scripts/test_nq26.py, scripts/restart13b_drop_squad.sh (§25b.6), docs/delete_lists/nq26_space.txt.

### 26.7 Unseal (appended 2026-11-25 19:39 IST after `python -m src.plus.nq26 splits` wrote the pool and the seal; no §26 answer exists)
UNSEAL nq_open_fresh26 16ca7b9db26ee725

## 28. Llama-2-13B: SQuAD (sealed arm, Part A) + SVAMP label correction (POST-HOC, Part B), recorded 2026-11-29 00:05 IST by the user's instruction, BEFORE any §28 code

(§27, the TriviaQA rc.nocontext arm, was NOT recorded: its rule (b) left 140 test questions; it waits for the user's decision.)

### 28.0 Checks (read-only, 2026-11-29 00:05)
- 13B weights in hf_cache (models--meta-llama--Llama-2-13b-chat-hf, 3 safetensors shards, 25 GB): present. Disk free on /Data4: 21 GB.
- Cached SVAMP answers / features / old labels (labels/number.json), all present: 13B dev cache llama2-13b-chat__cwse13b/svamp (700 answers,
  700 feature files; train 560 / val 140), 13B sealed __cwse13b_sealed/svamp (300 / 300); 7B dev __cwse7r/svamp (700 / 700; same split),
  7B sealed __cwse7r_sealed/svamp (300 / 300).
- 13B SQuAD: the dev cache llama2-13b-chat__cwse13b/squad holds 520 of 1,500 dev answers (job 45061, 2026-11-25 03:24-06:01, before
  amendment 6), no features. Seal docs/fresh_test_ids/squad_cwse13b.json: the same 1,200 ids as §25c (squad_cwse7r / squad_cwse; sha16
  baacc7e11a7cdd9d); its UNSEAL line is in §25b.3; the access log has NO squad line for fresh set cwse13b: the 13B SQuAD seal has never been opened.
  The 13B dev split (1,200 train / 300 val) equals the §25c 7B split.
- Disk estimate. Part A: 980 new dev answers + features for 1,500 dev + 1,200 sealed answers; 13B compact answer-only features measured at
  3.6-4.8 MB per answer (TriviaQA / NQ-Open, 3.5 / 5.1 answer words), ~5.6 MB at the 6.3 words of the 520 SQuAD answers -> ~15 GB
  (14-17 GB). It fits in 21 GB with a small margin; the waiter gates each feature job (dev 1,500: 10 GB; sealed 1,200: 8 GB, i.e. the
  §25b gate rule). Part B: no generation; label files and retrained outputs < 1 GB.
- GPU estimate. Part A: generation measured 18 s per answer (520 answers in 9,348 s at batch 8) -> 980 dev + 1,200 sealed ~ 11 h; extraction
  (batch 1, prompts up to 1,024 tokens) ~2-3 h; probes + G + scoring ~1-2 h: ~15 GPU-hours (more if batch 2 is needed). Part B ~1 GPU-hour.

### 28.A Part A: 13B SQuAD, sealed
- **Honest status:** 13B SQuAD was dropped by §25b.6 (amendment 6) to free GPU time for §26. §28 resumes it AFTER the 13B TriviaQA,
  NQ-Open and SVAMP sealed results and the §26 results were seen. The 13B SQuAD sealed test is still closed and no 13B SQuAD result exists.
- **Protocol: identical to §25c 7B SQuAD except the LLM**, i.e. the §25b 13B protocol as it stood for SQuAD: the same 1,200 train / 300 val,
  the SAME 1,200 sealed ids (seal squad_cwse13b, opened ONCE, by the final stage, via its existing UNSEAL line of §25b.3), passage in
  the prompt, §20 decoding (T 0.6, top-k 50, top-p 0.9, seed 42), max_new_tokens 64, §25b.4 cleaning, fuzzy_match against all gold answers,
  compact answer-only features, the same GLEAN (run cwse_g, graph.token_scope answer, 5 seeds) / SAPLMA / linear_last / linear_mean (run
  cwse_probes, 5 seeds) settings. It runs the UNCHANGED §25b code (src.plus.cwse13b, configs/experiments/cwse13b.yaml; cache tags cwse13b /
  cwse13b_sealed; outputs/llama2-13b-chat/squad/) through new SQuAD-only files.
- **Reuse:** the 520 dev answers already in the cache are kept (generation resumes, as the §25b waiter would have done). They were generated
  with the same code and config except the SQuAD generation batch (8; now 4 by §25b.5). The batch size is a memory setting, but with sampling
  the drawn answers can depend on batch composition; this is disclosed, not corrected.
- **13B settings as §25b:** llm.offload_gpu_gib=10; SQuAD generation batch 4 (extraction batch 1, max_seq_len 1,024); the 20-question smoke
  test (the 20 longest-prompt SQuAD dev questions, new scratch tag cwse13b28_smoke) checks batch 4. If it runs out of memory, the batch is
  lowered to 2 by a logged amendment line here, before the full run. OOM retry: 15 min, 3 tries per step.
- **Deadline guard (decided now):** if the 13B SQuAD sealed result (both score files) does not exist by 2026-12-02 23:59 IST, Part A is
  dropped and reported as "not run (compute)". The waiter submits a step only if it can end by then (the sealed step: + the scoring walltime).
- **Claims (pre-declared; holds / does not hold, reported whatever the result; no multiplicity correction):**
  - C1: GLEAN − SAPLMA > 0 with the paired question-bootstrap 95% CI lower end > 0 (1,000 draws, seed 0).
  - C2 (descriptive): GLEAN CWSE-style AUROC (mean of 3 random 400-question subsets, seeds 0, 1, 2) vs the CWSE value reported for
    LLaMA-2 13B on SQuAD: **0.754**. This is the value recorded in §25b.1 (CWSE Table 3, from the user's reading). Claude could NOT re-read it here: the
    publisher page returns HTTP 403 and there is no local copy of the paper. **The user confirms 0.754 from the PDF before the result**; a
    correction, if any, is recorded here before the sealed test is opened.
- **Report:** scripts/cwse13b_squad_table.py -> docs/cwse13b_squad_comparison.md / .json: (a) AUROC seed mean ± std [paired bootstrap 95% CI];
  (b) CWSE-style; length-only AUROC; hallucination rate; C1, C2. docs/cwse13b_comparison.* (§25b) stay unchanged.
- **Files (new only):** src/plus/cwse13b_squad.py (smoke prep, checks), run_cwse13b_squad.pbs, run_cwse13b_squad_smoke.pbs,
  scripts/cwse13b_squad_waiter.sh (flock on logs/.cwse13b_waiter.lock, queue-empty start, disk gates, OOM retry, deadline guard),
  scripts/cwse13b_squad_table.py, scripts/test_cwse13b_squad.py.

### 28.B Part B: SVAMP label correction — POST-HOC
- **Wording (to be used in every report of Part B): "post-hoc; test results under the old rule were already seen".** The old rule
  (first number) was found to mislabel equation-style answers AFTER the 7B and 13B SVAMP sealed results were seen (docs/filler_robustness.md
  Part 3). Part B does not replace any reported number; the old-rule results stay as reported, and 13B SVAMP stays excluded from the paper's
  claims (§25b.7) unless the user decides otherwise.
- **Label rule "number_eq" (fixed now, before any relabelling or scoring):** on the stored (cleaned) answer: (1) remove commas between digits;
  (2) if the answer contains "=", the prediction is the first number (regex -?\d+(?:\.\d+)?) after the LAST "="; otherwise the first number
  in the answer; (3) label 0 (correct) if a prediction exists and |pred − gold| < 1e-6, else 1 (hallucination); an answer whose last "=" has
  no number after it, or with no number at all, is a hallucination. Gold = the first gold answer of data/processed/svamp__<tag>/questions.jsonl,
  as the old rule.
- **Relabelling (CPU, before any training):** number_eq on the cached 13B and 7B SVAMP answers, train / val (dev caches) and test (sealed
  caches), written as NEW files labels/number_eq.json next to the old labels/number.json (unchanged). Printed: label changes per split;
  20 random changed cases (default_rng(0)): answer / old label / new label / gold. Exported: 50 random 13B TEST answers (default_rng(0)), with
  id, answer and gold only, no labels, to docs/svamp_blind50.csv for the user's blind manual check. **STOP there until the user reports the
  manual check.**
- **After the user's OK:** GLEAN, SAPLMA, linear_last, linear_mean retrained on the number_eq train / val labels with the same settings and
  seeds (no tuning), scored on the 300 SVAMP test answers with number_eq labels, for 13B and 7B. No LLM generation: the saved dev and sealed
  features are reused. New run names: 13B cwse_g_eq / cwse_probes_eq; 7B cwse7r_g_eq / cwse7r_probes_eq. The saved sealed caches are re-read
  under new seal keys svamp_cwse13b_eq28 and svamp_cwse7r_eq28 (copies of svamp_cwse.json, same ids and sha256; UNSEAL lines in §28.7, one
  scoring per configuration, logged). GPU jobs run only when Part A is not running (the same lock logs/.cwse13b_waiter.lock).
- **Report: docs/svamp_posthoc.md / .json, marked "post-hoc; test results under the old rule were already seen":** for 7B and 13B:
  label-change counts per split; (a) AUROC [95% CI] and (b) CWSE-style (SVAMP: all 300) of every method under the old labels (the reported
  numbers) and under number_eq (retrained models); GLEAN − SAPLMA with the paired 95% CI under both; also (CPU, saved predictions) the OLD models
  scored against number_eq test labels, to separate the train-label and the test-label effects. Hallucination rates under both rules.
- **Files (new only):** src/plus/svamp28.py, configs/experiments/svamp28_13b.yaml, configs/experiments/svamp28_7b.yaml, run_svamp28.pbs,
  scripts/svamp28_waiter.sh, scripts/svamp28_table.py, scripts/test_svamp28.py.
- **CWSE reference values for the post-hoc report (added 2026-11-29, user-confirmed from the CWSE PDF conclusion):** LLaMA-2 13B SVAMP
  0.879; LLaMA-2 7B SVAMP 0.843 (§25, CWSE Table 2). Descriptive only (other questions, other labels); no claim is attached to them in Part B.

### 28.7 Unseal
- Part A: the existing line `UNSEAL squad_cwse13b baacc7e11a7cdd9d` of §25b.3 (seal never opened) is the one that opens the 13B SQuAD
  test for §28 (not repeated as its own line: the §25b waiter checks for exactly 4 cwse13b UNSEAL lines).
- Part B: appended after `python -m src.plus.svamp28 seals` writes the two copies (after the user's OK).
- Part B (appended 2026-11-30 13:42 IST after `python -m src.plus.svamp28 seals` wrote the two copies; blind check PASSED 48/50,
  §28.14). Each opens its fresh set for ONE scoring of the number_eq models (G evaluate --fresh; fresh_linear for the probes):

UNSEAL svamp_cwse13b_eq28 d0a2411fe88e2ae1
UNSEAL svamp_cwse7r_eq28 d0a2411fe88e2ae1

### 28.8 C2 value confirmed (2026-11-29, by the user from the CWSE PDF conclusion: "0.754/0.739 on SQuAD with LLaMA-2 13B"; the
same sentence gives 0.879 on SVAMP with LLaMA-2 13B). Recorded before any 13B SQuAD result; equals the §25b.1 / §28.A value.

CWSE13B_SQUAD_CONFIRMED 0.754

### 28.9 Amendment (2026-11-29 ~14:50 IST, user's instruction; memory setting only, as §28.A allows): sealed SQuAD generation batch 4 -> 2
- Cause: the SG step (opened the seal squad_cwse13b; jobs 45888, 45903, 45906, 45908) ran out of CUDA memory in src.features.generate at batch 4.
  Job 45888 saved 568 of 1,200 sealed answers, then failed on the next batch; the three retries failed on that same first batch (0 new answers).
  That batch holds the longest prompt of the 1,200 sealed questions (3,487 characters). Each job had 12.8 GiB free on the shared slice at load;
  peak 12.4-12.6 GiB allocated plus a 420 MiB softmax request, with only ~0.38 GiB free. Extraction was never reached.
- Change: for the REMAINING 632 sealed answers, generation batch 2 (generation.batch_size=2 as a command-line override, applied by
  run_cwse13b_squad.pbs to the sealed_gen stage only; run_cwse13b.pbs and configs/experiments/cwse13b.yaml unchanged). The 568 saved answers are
  kept. Nothing else changes (offload 10 GiB, extraction batch 1, decoding, labels, seal, scoring).
- Disclosure: with sampling (T 0.6, top-k 50, top-p 0.9), the batch size and composition can change which answers are drawn (RNG stream, padding),
  so the 1,200 sealed answers come from two batch settings (568 at batch 4, 632 at batch 2), as the dev answers do (520 at batch 8, 980 at batch 4).
  Disclosed, not corrected. The seal is the same; its access log has one "build the test pool" line per SG attempt (prepare re-reads the
  questions); nothing has been scored.
- OOM wait for the restart: 30 min between retries (env CWSE13B_SQUAD_OOM_WAIT=1800; the waiter is not edited).

### 28.10 Amendment (2026-11-29 ~16:00 IST, user's instruction; memory only, no value or protocol change): sealed SQuAD step, offload 10 -> 8 GiB (batch 2 kept) + a free-memory gate before loading
- Cause (diagnosis, run_log 2026-11-29 16:00): the §28.9 batch 2 WAS applied (logs/cwse13b_squad_sealedgen_b2_45925.master.sh: OFF line has
  generation.batch_size=2), but jobs 45925 (15:18) and 45928 (15:50) ran out of memory WHILE LOADING the weights (llm.py load_llm ->
  from_pretrained; 4.70 / 4.57 GiB allocated, 19 / 53 MiB free), before any answer was generated: another user's ~8 GiB process had started
  on the shared slice (pid 3530811, then pid 3827422; 8.03 / 8.12 GiB). Batch 2 has not yet reached the longest sealed prompt. No new answers (568).
- Change for the REMAINING sealed step only (the 632 answers still to generate, then extraction and pooling of all 1,200 sealed answers, which
  have not started): (1) llm.offload_gpu_gib 10 -> 8 (more layers held in CPU RAM and copied to the GPU before each forward; same bf16 weights,
  computed on the GPU; the A16c offload_check of 2026-11-18, Mistral-7B, offload 8 GiB vs all-GPU, found 64 answers equal and 10 feature
  files bit-identical; not re-checked for 13B 10 vs 8 GiB); estimated
  generation peak at batch 2 on the longest prompt ~9.8 GiB (vs ~11.8 at 10 GiB), extraction ~9.9 GiB (vs 11.87); ~13% slower.
  (2) generation batch 2 kept (§28.9). (3) a gate in run_cwse13b_squad.pbs, before anything is loaded: check the free memory on the slice
  every 5 min, for up to 2 h, until >= 11 GiB is free; if it never is, the job exits with code 4 (not an OOM, so the waiter stops and the
  user restarts it). The gate changes no setting or number; it only delays the start.
- Applied as §28.9: wrapper only (one-line copy of run_cwse13b.pbs, OFF line = "llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000
  generation.batch_size=2"); run_cwse13b.pbs, the config, the frozen files and the waiter are unchanged. Stages other than sealed_gen
  (score) are unchanged.
- Disclosure (which answers ran under which setting): sealed answers 1-568 (job 45888): generation batch 4, offload 10 GiB; sealed answers
  569-1,200: batch 2, offload 8 GiB; sealed features (all 1,200): offload 8 GiB, extraction batch 1. Dev: 520 answers batch 8, 980 batch 4,
  dev features offload 10 GiB. With sampling, batch size and composition can change which answers are drawn; offload placement does not
  (A16c). Disclosed, not corrected.

### 28.11 Part A DROPPED (compute), 2026-11-29 22:10 IST, by the user's instruction
- By the stopping rule the user fixed before the §28.10 attempt (stated by the user on 2026-11-29; not written in this file before): the §28.10
  gate timed out (job 45946: 25 checks 16:52-18:53, 9.46-10.17 GiB free on the slice, need >= 11; exit 4 at 18:54, nothing loaded), so
  §28 Part A (Llama-2-13B SQuAD, sealed) is DROPPED and reported as "not run (compute)". The waiter is not restarted.
- Generated: 568 of the 1,200 sealed answers (job 45888, batch 4, offload 10). No sealed features, no pooling, nothing scored. The 568 cached
  answers (cache/llama2-13b-chat__cwse13b_sealed/squad/generations.jsonl) are kept and will NEVER be scored or reported.
- The seal squad_cwse13b was opened ONLY by the SG prepare step (src.data.prepare, "build the cwse13b test pool"); access-log lines:
  2026-11-29T08:45:39 45888; 11:44:42 45903; 12:01:44 45906; 12:18:46 45908; 15:18:26 45925; 15:50:28 45928; 16:22:30 45936
  (45946 stopped at the gate, before prepare: no line). No scoring line exists.
- No 13B SQuAD AUROC exists or will be computed. docs/cwse13b_squad_comparison.md / .json = "not run (compute)" (scripts/cwse13b_squad_table.py
  --dropped). The 13B dev SQuAD results (G, probes; validation only) exist but are not reported as a §28 result.

### 28.12 Part A RESUMED for ONE final attempt (2026-11-29 ~23:00 IST, user's instruction; recorded before any code)
- Why: §28.11 dropped Part A after the §28.10 gate timed out, but no 13B SQuAD score exists (nothing scored; 568 of the 1,200 sealed
  answers cached, no sealed features). The user resumes it once. **If this attempt also fails, Part A is final "not run (compute)";
  no further attempts.** docs/cwse13b_squad_comparison.md keeps its §28.11 text until a real result exists.
- Memory-only changes for the REMAINING sealed step (632 answers still to generate, then extraction + pooling of all 1,200):
  generation batch 1 (was 2), llm.offload_gpu_gib 6 (was 8), extraction batch 1 unchanged. Applied as §28.9/§28.10: the wrapper runs a
  one-line copy of run_cwse13b.pbs with OFF = "llm.offload_gpu_gib=6 llm.offload_skip_if_free_gib=1000 generation.batch_size=1";
  run_cwse13b.pbs, the config, the waiter and the frozen files unchanged.
- Peak-memory estimate (longest sealed prompt, 3,487 characters, ~830 prompt tokens; Llama-2-13B: 40 layers, 40 heads, d 5,120).
  One model fitted to the logs: resident base B (offloaded weights budget + one in-flight layer + buffers), plus KV cache
  40 x 2 x T x 5,120 x 2 bytes per sequence, plus eager-attention transients; extraction also keeps all 40 layers' attentions
  (40 x 40 x T^2 x 2 bytes) and hidden states. Fitted B ~ 9.8 GiB at offload 10 (smoke generation peak 12.41 GiB, batch 4, dev
  prompts <= 2,545 chars -> B ~ 9.7; dev extraction peak 11.87 GiB -> B ~ 9.9). The model reproduces the four sealed OOMs (batch 4:
  ~13.1 GiB needed vs 12.8 free; batch 2: ~11.5 needed vs 10.1 free). At offload 6, B ~ 5.8 GiB (assumes the GPU-resident weights
  fall by the 4 GiB budget cut). Longest sealed prompt: generation batch 1 ~ 6.8 GiB; **extraction (batch 1, all attentions, T ~ 845)
  ~ 9.0 GiB, the step's peak** (+-0.5 GiB). Note the sealed prompts are longer than any dev prompt (3,487 vs 2,545 characters), so
  the dev extraction peak understates the sealed one.
- **Gate: need >= 10 GiB free (= the 9.0 GiB step peak + 1 GiB; not lower than 9), checked every 10 min for up to 12 h (73 checks),
  else exit 4 (nothing loaded).** The gate checks once, before loading; a later drop in free memory can still cause an OOM (the waiter
  then retries after CWSE13B_SQUAD_OOM_WAIT = 30 min, up to 3 times; generation and extraction resume from the saved files).
- Time estimate: dev generation at batch 4 / offload 10 took 81 s per batch (median 78); batch 1 takes about one batch's time per answer
  (fewer decoding steps: x0.7-1.0) and offload 6 copies ~24% more weight bytes per step: ~70-100 s per answer -> 632 answers 12.3-17.6 h;
  extraction 1,200 x ~2.5 s ~ 50 min; pooling minutes. With the gate (0-12 h): one SG job needs ~13-31 h. **The waiter's SG walltime is
  12 h, hard-coded (scripts/cwse13b_squad_waiter.sh line 38, WT_SG=12:00:00, no env or argument), so it does NOT fit; raising it needs
  the user's decision (§28.12 does not edit the waiter).**
- Hard deadline unchanged: 2026-12-02 23:59 IST; both score files must exist by then, else "not run (compute)" (as now). The waiter
  submits SG only if now + WT_SG + 4 h ends by the deadline.
- Disclosure (which answers under which setting): sealed answers 1-568: generation batch 4, offload 10 GiB (job 45888); sealed answers
  569-1,200: batch 1, offload 6 GiB (this attempt); sealed features and pooled states (all 1,200): offload 6 GiB, extraction batch 1.
  Dev: answers 520 at batch 8 + 980 at batch 4, features at offload 10 GiB. With sampling, batch size can change which answers are
  drawn; offload placement does not (A16c check, Mistral-7B). Disclosed, not corrected.

### 28.12a Sealed-step walltime 12:00:00 -> 32:00:00 (2026-11-29 ~23:15 IST, user's decision; recorded before the edit)
- scripts/cwse13b_squad_waiter.sh line 38: WT_SG=12:00:00 -> WT_SG=32:00:00 (gate up to 12 h + generation up to ~18 h + margin), because
  §28.12 makes this attempt final and a PBS kill at 12 h would end Part A. Timing only: no change to decoding, labels, scoring or the seal.
  WT_DG and WT_SC unchanged. The waiter was not running when edited.
- Deadline guard unchanged: SG is submitted only if now + WT_SG + 4 h ends by 2026-12-02 23:59:59 IST, i.e. the waiter must reach the
  sealed step by 2026-12-01 11:59:59 IST.
- The waiter is NOT in docs/cwse13b_squad_frozen_files.json (that list holds the 21 §25b / shared files); the frozen list is unchanged.
- CPU RAM: every 13B job requests mem=32gb (the queue maximum; run_cwse13b.pbs, run_cwse13b_squad.pbs, the smoke script). Peak RSS
  (PBS resources_used.mem) at offload 10: 45876 (dev gen + extract) 21.25 GiB, 45888 (sealed gen) 21.40 GiB, 45936 21.28 GiB, smoke 45874
  16.62 GiB. At offload 6 about 4 GiB more weights stay in CPU RAM: ~25.4 GiB; + 2 GB margin ~27.4 GiB < 32 GiB. No change.

### 28.13 Part B: SVAMP training starts now, test scoring HELD until the blind check (2026-11-30 ~12:25 IST, user's instruction; recorded BEFORE any §28.13 code)
- **State when recorded (read-only):** Part A finished (waiter started by the user 2026-11-29 23:08; SG 45989.master exit 0 at 10:13,
  SC 46006.master exit 0 at 10:15; docs/cwse13b_squad_comparison.md written by the waiter at 10:15). No PBS job of the user, no waiter, the
  shared lock logs/.cwse13b_waiter.lock is free. /Data4: 6.45 GiB free (not ~8: the 13B sealed SQuAD features took ~7.6 GB). Access log
  docs/fresh_test_ids/access_log.jsonl: 241 lines (none from Part B). labels/number_eq.json (written 2026-11-29 00:06) and
  docs/svamp_blind50.csv (id, answer, gold; no `correct` column yet) unchanged since §28.B.
- **Change to §28.B (user's instruction): training starts NOW, before the blind check**, for 13B and 7B. The number_eq rule of §28.B is
  unchanged. "After the user's OK" in §28.B now holds only for: the seal copies svamp_cwse13b_eq28 / svamp_cwse7r_eq28, their UNSEAL lines
  in §28.7, ANY test scoring (including the old models on number_eq test labels), and docs/svamp_posthoc.md.
- **Training (validation only; same settings as the original SVAMP runs, no tuning):** the dev caches' train / val (13B __cwse13b 560 /
  140; 7B __cwse7r 560 / 140) with the number_eq labels. 13B: configs/experiments/cwse13b.yaml (as run_cwse13b.pbs stages probes, train);
  7B: configs/experiments/cwse7r.yaml (as run_cwse7r.pbs). Only two overrides: labels.set=number_eq and the run name (13B cwse_probes_eq /
  cwse_g_eq; 7B cwse7r_probes_eq / cwse7r_g_eq). SAPLMA, linear_last, linear_mean (5 seeds) and G (graph.token_scope answer, 5 seeds), then G
  eval_val. No new config files (the svamp28_13b/7b.yaml named in §28.B are not needed: the original configs + 2 overrides).
- **Test held (mechanically):** (1) no seal copy and no UNSEAL line is written in §28.13, so no fresh set exists that a Part B run could
  open; (2) every Part B python step runs through `python -m src.plus.svamp28 run 13B|7B <module> ...`, which REFUSES: any argument
  containing "fresh" (dataset.fresh_set, --fresh), a module other than src.plus.probes / src.train / src.evaluate, src.evaluate without
  exactly `--splits val`, any cache_tag override, labels.set other than number_eq, a run name other than the four above, and a dev split
  whose test list is not empty; (3) run_svamp28.pbs accepts only the stages probes and train; (4) the access log must still hold 241 lines
  after Part B training (checked and logged).
- **Acceptance (§28.B fixed no threshold; fixed NOW, before the user's check exists):** docs/svamp_blind50.csv gets a column `correct`
  (1 = the answer is correct, 0 = wrong; true/false and yes/no accepted; an empty or other value counts as a disagreement). number_eq
  agrees on a row if correct = 1 and number_eq label 0, or correct = 0 and label 1. PASS iff agreement >= 45 of 50. If it fails: the
  disagreeing rows (id, answer, gold, user, number_eq) are reported; no scoring; no rule change without a new amendment. The comparison:
  `python -m src.plus.svamp28 blindcheck` (CPU; writes docs/svamp_blindcheck.json; it refuses to run while the column is missing).
- **Label for every Part B SVAMP number:** "post-hoc (number_eq relabelling; test results under the first-number rule were already seen)".
- **Order, lock, compute, disk:** scripts/svamp28_waiter.sh takes the shared lock logs/.cwse13b_waiter.lock (blocking), starts when the
  queue holds none of the user's jobs, submits the 13B job, then the 7B job (one at a time, fixed slice), skips an LLM whose training is
  done, stops on any non-OOM failure (OOM: retry after 15 min, 3 tries). Walltime 2 h per job (measured: 13B probes ~1 min + G ~15 min,
  peak 3.17 GiB GPU, 45228 / 45237; 7B ~6 min, 45118 / 45119). Disk: the original SVAMP outputs are 13B 60 MB, 7B 50 MB -> ~0.11 GB;
  gate before each submit: >= 5.5 GiB free (the 5 GB stop + margin); 6.45 - 0.11 ~ 6.3 GiB stays above it.
- **Files:** src/plus/svamp28.py (adds `run`, `blindcheck`), run_svamp28.pbs, scripts/svamp28_waiter.sh (new), scripts/test_svamp28.py
  (extended). scripts/svamp28_table.py comes after the blind check.

### 28.14 Part B: blind check PASSED; test scoring (2026-11-30 ~13:20 IST, user's instruction; recorded BEFORE any §28.14 code or seal)
- **Blind check (§28.13 acceptance, fixed before the check):** the user labelled docs/svamp_blind50.csv blind (column `correct`; 16 of 50
  correct). `python -m src.plus.svamp28 blindcheck`: number_eq agrees on **48/50 -> PASS** (>= 45). Disagreements (both: the user says
  correct, number_eq says hallucination because nothing follows the last "="): svamp_chal-61 "12 + 14 - 15 = ?" (gold 11), svamp_chal-842
  "18 - 5 - 11 = ?" (gold 2). The rule is NOT changed (§28.13). Record: docs/svamp_blindcheck.json.
- **Training (§28.13) done before the check:** 46041.master (13B) and 46043.master (7B), exit 0; access log 241 -> 241. Validation AUROC
  (number_eq val labels; validation only): 13B G 0.9573 ± 0.0022, SAPLMA 0.9401, linear_last 0.9392, linear_mean 0.9424;
  7B G 0.7970 ± 0.0185, SAPLMA 0.7952, linear_last 0.7964, linear_mean 0.8091 (old-rule models: 13B G 0.8731, 7B G 0.7918).
- **Seals (§28.B):** `python -m src.plus.svamp28 seals` writes docs/fresh_test_ids/svamp_cwse13b_eq28.json and svamp_cwse7r_eq28.json =
  copies of svamp_cwse.json (300 ids, sha16 d0a2411fe88e2ae1), written once; their UNSEAL lines are then appended to §28.7.
- **Scoring, ONCE per configuration (13B, 7B):** fresh sets cwse13b_eq28 / cwse7r_eq28 are registered in-process by src.plus.svamp28
  (seal key svamp_<set>; UNSEAL file docs/beat_plan.md; test data = the SAVED sealed caches __cwse13b_sealed / __cwse7r_sealed with
  labels/number_eq.json; no generation, no new features). The unchanged scorers run through `python -m src.plus.svamp28 score 13B|7B ...`:
  G `src.evaluate --fresh` (run cwse_g_eq / cwse7r_g_eq) and `src.plus.fresh_linear --spec <probes_eq>/plus_probes:saplma+linear_last+
  linear_mean`. The guard requires: the blind check PASS (recomputed from the CSV), that LLM's number_eq training done, labels.set=number_eq,
  the eq run names and the eq fresh set only, no cache_tag / paths / dataset overrides. evaluate / fresh_linear refuse a second scoring
  (existing summary). Expected access log: +2 lines per LLM (241 -> 245).
- **Old models on number_eq test labels (§28.B):** CPU, from the SAVED old test predictions (13B cwse_g / cwse_probes on cwse13b; 7B cwse7r_g /
  cwse7r_probes on cwse7r) re-scored against labels/number_eq.json of the sealed caches; no seal is opened, no model is run.
- **Report:** scripts/svamp28_table.py -> docs/svamp_posthoc.md / .json, every number labelled "post-hoc (number_eq relabelling; test
  results under the first-number rule were already seen)". Per LLM: label changes per split; hallucination rate under both rules;
  three rows per method (old models + old labels = the reported numbers, cross-checked; old models + number_eq labels; number_eq models +
  number_eq labels): (a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0, the final_tables_mllm draws] and (b)
  CWSE-style (SVAMP: all 300); G − SAPLMA with its paired 95% CI. CWSE references 13B 0.879 / 7B 0.843, descriptive only. No claim.
- **Files:** src/plus/svamp28.py (+ seals, score), run_svamp28_score.pbs, scripts/svamp28_score_waiter.sh (shared lock; queue-empty start;
  13B then 7B; then the table), scripts/svamp28_table.py, scripts/test_svamp28.py (extended).

## 29. Selective answering (risk–coverage), DESCRIPTIVE, CPU only, recorded 2026-12-02 by the user's instruction, BEFORE any §29 code
- **Scope:** analysis of SAVED sealed-test predictions only. No seal is opened, no model is run or retrained, nothing is submitted or
  deleted. **No claim** (descriptive). The access log docs/fresh_test_ids/access_log.jsonl must stay at **245** lines (checked).
- **Sets (18), each as already scored:** §20/§21 main: Qwen2-7B, Llama-2-7B, Mistral-7B x TriviaQA / SciQ / TruthfulQA (full-train
  runs mllm_g / mllm_probes; TruthfulQA = the 5 CV fold tests, out-of-fold) (9); §22 5k TriviaQA x the same 3 LLMs (mllm_g5k /
  mllm_probes5k) (3); CWSE arm: Llama-2-7B SQuAD / NQ-Open (§25c, cwse7r_g / cwse7r_probes) (2), Llama-2-13B TriviaQA / NQ-Open (§25b) and
  SQuAD (§28 Part A) (cwse_g / cwse_probes) (3); Llama-2-13B SVAMP with number_eq labels (§28.14 number_eq models; marked "post-hoc
  (number_eq relabelling; test results under the first-number rule were already seen)") (1). The 7B CWSE TriviaQA row is the §20 main
  Llama-2-7B TriviaQA cell (listed once). HaluEval is not in the requested list and is not included.
- **Methods:** GLEAN (G), SAPLMA, linear_last, linear_mean (the saved predictions of each set's runs) and certainty-only (−mean token
  log-probability from the sealed cache's signals; a missing value = the largest score, as the CWSE tables).
- **Definitions (fixed now):** score = seed-mean hallucination probability over the 5 seeds (certainty-only: one score). Answers are ranked
  by score ascending (most likely correct first); ties keep the set's G-aligned answer order (stable sort). Coverage c in {100, 90, 80,
  70, 50}%: the first k = floor(c·n + 0.5) answers are answered; accuracy = 1 − hallucination rate of those k. AURC = (1/n) Σ_{k=1..n}
  risk(k), risk(k) = hallucinations among the first k / k (lower is better). TruthfulQA: computed per fold (each fold's own models) and
  averaged over the 5 folds, as §21's AUROC.
- **Differences:** GLEAN − SAPLMA in AURC and in accuracy at 80% coverage, with a paired question bootstrap 95% CI: 1,000 draws, seed 0,
  scripts/final_tables_mllm.draws over the set's question groups (TruthfulQA: within folds), the same draws as the set's reported table
  (draws hash recorded). The 5k sets compare G5k − SAPLMA5k.
- **Checks:** every loaded method's AUROC must equal its reported / job value (the loaders' assertions); the draws hash of each main and 5k
  set must equal §21's. Tests on a synthetic case with a known AURC.
- **Files (new):** scripts/selective_answering.py -> docs/selective_answering.md / .json; scripts/test_selective_answering.py.

## 30. LA2 entropy regularisation sweep, VALIDATION ONLY, recorded 2026-12-11 22:05 IST by the user's instruction, BEFORE any §30 code or result
- **Why:** the audit (docs/glean_audit_2026-12-11.md) found ω (LA2) near one-hot after 1–2 epochs in all 120 §20 G / R runs, with
  L = CE + λ·H(ω), λ = 1, H unnormalised. Whether this limits performance is NOT known. The G vs R comparison is NOT repeated.
- **Loss as implemented (verified):** src/models/tracklgd.py `tracklgd_loss`: H_b = −Σ_{l,i} ω_{b,l,i} ln(ω_{b,l,i} + 1e-9) per graph b
  over all (layer, node) pairs (padded nodes have ω = 0), loss = mean_b CE_b + λ · mean_b H_b. `entropy_norm=log_nodes` divides each
  H_b by ln(max(2, L · N_b)), N_b = the number of VALID graph nodes (node_mask), L = the number of layers: i.e. by ln(#layer-node
  pairs) = the maximum possible entropy, so H_b/ln(L·N_b) ∈ [0, 1]. (With readout_scope=all, as here, the LA2 softmax runs over the same
  L·N_b pairs.) λ = `train.entropy_lambda`, norm = `train.entropy_norm`; history.csv logs the TRAIN epoch means of loss, CE and H.
- **Conditions (one factor at a time vs the λ = 1 reference):** reference = the EXISTING runs mllm_g / mllm_r (λ 1, norm none; read-only).
  New: λ ∈ {0, 0.001, 0.01, 0.1} with norm none; and, as a SEPARATE condition, λ 1 with norm log_nodes. The only override that differs
  from the reference run is `train.entropy_lambda` and/or `train.entropy_norm` (plus the run name and `paths.output_dir`); the wrapper
  compares the resolved config with the reference's saved seed0/config.json and REFUSES any other difference. Graphs: G (answer) and
  R (full sequence, control). Same §20 caches (`cache/<llm>__mllm`), splits (train 1,200 / val 300), labels, architecture, optimiser,
  early stopping on val AUROC, seeds 0–4, evaluation code.
- **Scope and order:** TriviaQA and SciQ x Qwen2-7B / Llama-2-7B / Mistral-7B. One PBS job per (LLM, dataset, graph) running the 5 new
  conditions x 5 seeds + eval_val + the diagnostics; all G jobs first, then R. TruthfulQA (5 CV folds) only if time remains, after a
  separate go-ahead. Deadline: a job is submitted only if it can end by 2026-12-15 23:59 IST.
- **Outputs:** a NEW root `outputs_la2_20261211/<llm>/<dataset>/la2_<g|r>_<cond>/` (cond: lam0, lam0p001, lam0p01, lam0p1, ln1). Nothing
  under outputs/ or cache/ is written. Failed runs and their logs are kept and reported.
- **Recorded per run:** best val AUROC and its epoch; val AUROC, AUPRC, F1 at 0.5 and at the val max-F1 threshold (in-sample, reported
  as such), ECE, Brier (src.evaluate --splits val); per epoch: train loss, CE, H(ω), val AUROC / F1 / ECE / Brier, time (history.csv);
  peak GPU memory (wrapper); at the best checkpoint on the 300 val answers (diagnostics; also for the λ = 1 reference checkpoints,
  read-only): val CE, H(ω) in nats and normalised by ln(L·N), top-1 ω mass, layer concentration (entropy of β = Σ_i ω over layers / ln L,
  top layer and its mass), token concentration (entropy of Σ_l ω over nodes / ln N, top node mass, its relative position in the graph).
- **Decision rule (fixed now; validation only; val is ALSO the early-stopping set, so every val AUROC is optimistic, equally for all
  conditions):** per (LLM, dataset, graph) cell, each condition vs the λ = 1 reference: Δ = seed-mean val AUROC difference, paired question
  bootstrap 95% CI (the 300 val answers, 1,000 draws, seed 0, scripts/final_tables_mllm.draws), and the number of seeds (paired by seed)
  with a higher val AUROC. A condition is "better in a cell" if the CI lower end > 0, "worse" if the upper end < 0. It has "consistent
  validation evidence" only if it is better in >= 4 of the 6 G cells and worse in none; otherwise no change to λ = 1 is supported.
  Association of collapse with performance: descriptive (per cell, val AUROC vs the normalised val H(ω) across the 25 new + 5 reference
  runs; Spearman), no claim.
- **Sealed tests: not used.** No §30 configuration is scored on a sealed test. Any such scoring needs a new amendment BEFORE it, and is
  post-hoc (the λ = 1 G / R sealed results were already seen).
- **Compute (estimate from the §20 job logs, fixed slice):** at λ 1 one 5-seed job took G 4–6 min and R 21–22 min (TriviaQA / SciQ). With
  smaller λ, training may stop later; assumed up to 2x. Per job (5 conditions): G 0.4–1 h, R 1.8–3.7 h; all 12 jobs ≈ 13–28 GPU-h + queue.
- **Files (new):** src/plus/la2sweep.py (guard, run + peak memory, diagnostics), run_la2sweep.pbs, scripts/la2sweep_waiter.sh,
  scripts/la2sweep_table.py -> docs/la2_sweep.md / .json, scripts/test_la2sweep.py.
- **§30 clarification (2026-12-11 ~22:20 IST, before any §30 run; found by the guard's dry check):** the ONLY config difference between
  the new runs and their references, in all 60 conditions, is the preset CATALOGUE entry `llm_presets.llama2-13b-chat.*` (added to
  configs/default.yaml for §25b, after §20; absent from the reference configs). It is not used by these runs (their `llm` block, resolved
  from their own preset, is identical to the reference). The guard ignores `llm_presets.<p>.*` keys only when p is not the run's preset
  and the reference does not hold them; every other difference is still refused.
- **§30 implementation fixes (2026-12-11 ~23:10 IST, user's instruction, before any §30 run; no methodology change):** (1) a training
  invocation is skipped when all 5 seeds have done.json, and resource records (resources_<stage>.json) are APPENDED per invocation
  (timestamp, job, seeds done before / after, status ok / failed), never overwritten; (2) the table distinguishes not run / incomplete
  (k/5 seeds) / failed / complete; (3) run_la2sweep.pbs requests ncpus=4 instead of 8 (CPU scheduling only; 6 data-loader workers, GPU,
  memory and walltime unchanged).
## 31. E3: graph-component ablations of GLEAN, EXPLORATORY, VALIDATION ONLY, recorded 2026-12-22 by the user's instruction, BEFORE any §31 code or result

### 31.1 Data (validation only; no sealed test is read, opened or scored)
- **LLM, dataset:** Mistral-7B-Instruct-v0.2, TriviaQA.
- **Splits used: the three-LLM 5k arm (§22),** `cache/mistral-7b-instruct__mllm5k/triviaqa`: train 5,000 (= §20 train 1,200 + §22 add 3,800),
  val 300 (= §20 val), labels as generated. The ids are fixed by data/plus/triviaqa_mllm_ids.json and triviaqa_mllm5k_ids.json.
- **Why not the large-scale study:** its 2,000-question validation set (data/plus/triviaqa_a16_ids.json "val") is paired only with
  the 10k/20k/40k training blocks; its 5k model (A15, a15_g5k) used a different validation set. No cached 5,000-train / 2,000-val
  pair exists, so the user's fallback rule applies.
- **Features:** see AMENDMENT §31.1a (the 3,800 compact records were found deleted on 2026-12-22 and are re-extracted for §31-A).

### 31.1a AMENDMENT (recorded 2026-12-22 by the user's instruction, together with §31/§32 and BEFORE any §31 code or run): two arms, re-extraction for §31-A

**Found 2026-12-22 (read-only audit, docs/cache_audit_2026-12-22.md):** the answer-only feature files of
`cache/{mistral-7b-instruct,llama2-7b-chat,qwen2-7b-instruct}__mllm5kadd/triviaqa/features` no longer exist (deleted earlier, date
unknown); 3,800 of the 5,300 feature links of each `__mllm5k` view are broken. Answers, labels, split, index, pooled states and signals
are intact. Reported numbers, predictions and checkpoints are unaffected.

**§31-A (PRIMARY): the 5k arm** of §31.1 (Mistral-7B, train 5,000 / val 300, `cache/mistral-7b-instruct__mllm5k/triviaqa`),
reference = the logged `mllm_g5k` (val AUROC 0.85363 ± 0.00281).
1. **Re-extraction (no regeneration, no sealed data):** the 3,800 Mistral answer-only records are re-extracted from the stored
   answers into the ORIGINAL location `cache/mistral-7b-instruct__mllm5kadd/triviaqa/features/`, so the existing 5k-view links
   resolve. Command = the original §22 extract stage only: run_experiment.pbs, `DATASET=triviaqa EXP=mllm
   LLM=mistral-7b-instruct STAGES=extract`, `EXTRA_OVERRIDES=cache_tag=mllm5kadd features.store_scope=answer` (the §22 overrides;
   same config, batch size, order, dtype, eager attention, fixed MIG slice). No other stage runs (generate and plus_feats are not
   run, so generations.jsonl and plus/ are not rewritten).
2. **Disk gate:** start only if free space on /Data4 ≥ 1.1 × 16.1 GB = 17.7 GB (16.1 GB = the extractor's own estimate in the
   original extract.log). The extractor's built-in gate (`features.min_free_disk_gb` = 20 GB left AFTER the estimate, i.e. ≥ 36 GB
   free) would refuse at the current ~22 GB; **the user decides** whether it is overridden to `features.min_free_disk_gb=3` for this
   one job (a safety setting only; no effect on any value).
3. **Protection:** before the job, record the sha256 of index.json, generations.jsonl, split.json, plus/pooled_last.npy,
   plus/pooled_mean.npy, plus/pooled_ids.json, plus/signals.json (values as of 2026-12-22: index 435faacef57bcdb2…, generations
   bda191b9f72e8d2a…, split dba824f4443c6d63…, pooled_last ba21bfd108ff671b…, pooled_ids dbc149d75d7ecd8b…, signals
   73bf3734a20acac9…). After the job every one must be unchanged except index.json, which the extractor rewrites; index.json must
   be identical in content (same ids, labels, files, n, store_scope) — otherwise stop.
4. **Verification BEFORE any training (CPU, new script, writes only under the §31 output root):** recompute pooled_last
   (h[:, −1] of each new record's stored hidden states, cast bf16 → float32 → float16, exactly as src/plus/pool_features.py) and
   pooled_mean, for all 3,800, in pooled_ids.json order, and compare with the stored arrays. Also check n_tokens, answer_start,
   offset and the shapes against the stored rebuild rules. Report: max abs difference, max relative difference, fraction of
   elements bit-identical, and per-answer max. **Pass** if bit-identical; **pass with note** if not bit-identical but every element
   satisfies |new − stored| ≤ 2^-7 · max(|stored|, 2^-6) (≈ one bf16 rounding step at the stored magnitude); otherwise **stop and
   report to the user** (no training). Signals are recomputed in memory and their max abs differences reported (descriptive).
5. **V1 reproducibility gate:** V1 runs first, alone. Its per-seed val AUROC minus mllm_g5k's per-seed values, and the mean
   difference, are reported to the user BEFORE V2–V8 start. (No pass threshold is set: the user decides whether to continue.)
6. **Order:** V1 → (user) → V2, V4, V6, V7 → V3, V5, V8.
7. **After E3:** the re-extracted 3,800 records (~16 GB) may be deleted to make room for §32, only with the user's approval.

**§31-B (SECONDARY): the §20 arm**, Mistral-7B, train 1,200 / val 300 (`cache/mistral-7b-instruct__mllm/triviaqa`; FULL records,
graphs built with graph.token_scope=answer as in `mllm_g`), the same 8 variants, switches, guard (reference config =
`outputs/mistral-7b-instruct/triviaqa/mllm_g/seed0/config.json`), training, metrics, two-level bootstrap (B = 10,000, seed 0) and
interpretation rule as §31.2–31.4. Reference = the logged `mllm_g` (val AUROC 0.82389 ± 0.00623; 0.82294, 0.81925, 0.81946,
0.82178, 0.83605); V1 reproducibility reported the same way. Needs no new disk. Runs after §31-A.
- **Purpose, stated in advance:** whether any component's contribution depends on training size (1,200 vs 5,000). Descriptive
  only: for each variant, Δ at 1.2k and Δ at 5k are reported side by side with their intervals; the difference of the two Δ is
  reported with a two-level interval (independent bootstrap per arm; B = 10,000, seed 0). No claim is made from it; a size
  dependence is "detected" only if that interval excludes 0.
- The two arms share the same 300 validation questions, so they are not independent evidence about the components.

**Optional Llama-2 runs: DROPPED (disk).**

### 31.2 Variants (each a config switch; every switch defaults to OFF = the published GLEAN; the published model and its maths are unchanged)
| # | Variant | Switch (proposed name, default) |
|---|---|---|
| V1 | Full GLEAN (re-run of `mllm_g5k`) | none |
| V2 | No intra-layer edges: only the inter-layer identity edges kept | `graph.ablate_intra=false` |
| V3 | No inter-layer edges: only the intra-layer attention edges kept | `graph.ablate_inter=false` |
| V4 | No message passing: GATv2 layer replaced by a node-wise layer of the same width (Linear 256→256 + residual + GELU); edges unused | `model.node_wise=false` |
| V5 | γ fixed at 1 (not learnable) | `model.gamma_fixed=false` |
| V6 | λ = 0 (no entropy term) | existing key `train.entropy_lambda` (1.0 → 0.0) |
| V7 | LA2 replaced by uniform pooling, read-out = [mean ∥ max] over all (layer, node) pairs | `model.readout=la2` (→ `meanmax`) |
| V8 | Node set includes the last prompt token P for non-empty answers | `graph.include_prompt_last=false` |

- Each variant changes ONLY its switch relative to V1 (plus run name and output dir). A guard compares each resolved config with
  `outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed0/config.json` and refuses any other difference (as in §30).
- Every switch gets a unit test showing that OFF reproduces the current code path bit-for-bit on cached validation graphs (same
  tensors, same forward output for a fixed seed), and that ON does what the table says (edge counts, parameter counts, node count).
- V4 and V1 parameter counts are both reported (as are those of all variants).
- V8 uses the compact records, which already keep the token at answer_start − 1 (src/features/extract.py, compact_record). For
  empty answers V8 equals V1.
- **Order:** see §31.1a. (The optional Llama-2 runs are DROPPED: disk.)

### 31.3 Training (identical for all variants; Supplementary Table S3)
AdamW, lr 1e-4, weight decay 0.01, batch 8 × grad-accum 2 = effective 16, bf16, up to 100 epochs, LR × 0.5 after 2 epochs without
val-AUROC gain, early stopping on val AUROC with patience 10, seeds 0–4, the fixed MIG slice (pbs_gpu_policy.sh), one job at a time.
Outputs to a NEW root `outputs_e3_<date>/<llm>/triviaqa/e3_<variant>/`; nothing under outputs/ or cache/ is written.

### 31.4 Metric and analysis (fixed now)
- **Per run:** best val AUROC and its epoch; per epoch: train loss, CE, H(ω), val AUROC, LR, time (history.csv); config, seed,
  code version, start/end time, wall time, peak GPU memory (torch.cuda.max_memory_allocated); final H(ω) at the best checkpoint on
  the 300 val answers.
- **Per variant:** val AUROC seed mean ± SD (ddof = 1); parameter count; median over seeds of final H(ω); median epochs to best; total
  wall time.
- **Difference vs V1:** Δ = seed-mean val AUROC(variant) − seed-mean val AUROC(V1), with a **two-level bootstrap** 95%
  percentile interval: B = 10,000 draws, seed 0. In each draw: (i) resample the 300 val questions with replacement (same indices for
  both models, i.e. paired at the question level); (ii) independently per model, resample 5 seeds from {0..4} with replacement (not
  paired by seed; as in §32.5 and the manuscript's two-level bootstrap); statistic = mean over drawn seeds of AUROC on the drawn
  questions, variant minus V1. The same question draws are used for every variant (draws hash recorded). B = 10,000 is stated
  wherever these intervals are reported.
- *Amended before commit (2026-12-22, user's instruction): seeds resampled independently per model, not paired by seed.*
- **V1 reproducibility check:** V1 seed mean minus the logged `mllm_g5k` val AUROC (0.85363 ± 0.00281; values 0.85505, 0.85834,
  0.85256, 0.85192, 0.85029), per seed and in the mean. Reported as is.
- **Edge diagnostic:** retained intra-layer edges per node for V1 on the train and val graphs (mean and range over layers), to check
  the published 2.7–4.9.
- **Interpretation (fixed now):** the analysis is exploratory, no multiplicity correction. A component's contribution is "detected"
  only if the 95% interval for Δ excludes 0. If it includes 0, the contribution was **not detected**; **no claim of effectiveness or
  of uselessness is made from the absence of a difference.** Val is also the early-stopping set, so every val AUROC is optimistic,
  equally for all variants. No §31 result changes the GLEAN model, its defaults or any E1 choice; no §31 variant is ever scored on a
  sealed test.

---

## 32. E1: full-sequence baseline R at 5,000 questions on a NEW sealed TriviaQA test, CONFIRMATORY, recorded 2026-12-22 by the user's instruction, BEFORE any §32 code, ID file, answer or feature

### 32.1 Fresh-test construction rule (fixed now)
- **Source:** TriviaQA rc release, `qa/web-train.json`, `qa/wikipedia-train.json`, `qa/web-dev.json`, `qa/wikipedia-dev.json`
  (../CASE_STUDY/datasets/Trivia dataset/trivia rc/qa).
- **Excluded, by id AND by normalised question text** (scripts/make_fresh_pools.norm_q: strip, lower case, collapse whitespace):
  - every TriviaQA id list under docs/fresh_test_ids/ (triviaqa.json, triviaqa_fresh2.json, triviaqa_fresh3.json,
    triviaqa_mllm.json, triviaqa_cwse13b.json, and any other triviaqa*.json): **read for exclusion only** — ids are never printed,
    never loaded as questions, never scored; no access-log line (as in §22.1);
  - every block of every data/plus/triviaqa*_ids.json (a16 pool all 42,000, mllm, mllm5k, pool5k, train_extra);
  - every data/processed/triviaqa*/ pool;
  - every question in every cache/*/triviaqa/generations.jsonl and split.json, for all LLMs;
  - duplicates by normalised text among the candidates (first by id kept).
- **Draw:** make_fresh_pools.draw("triviaqa", candidates, 1000, **seed 3301**), sorted by id. Refuse (no fallback) if fewer than
  1,000 candidates remain.
- **Output:** docs/fresh_test_ids/triviaqa_e1.json with the ids, `ids_sha256` = sha256 of the "\n"-joined sorted ids
  (make_fresh_pools.ids_sha256), the sha256 of the excluded-id set, n_excluded, n_candidates. Written once; `--check` re-derives.
  The script also writes `docs/fresh_test_ids/triviaqa_e1_ids.txt` (one id per line, sorted, trailing newline) and reports the
  sha256 of that file.
- **Test-ID file SHA-256 (to be filled BEFORE any answer is generated, as an amendment §32.1a):**
  `triviaqa_e1_ids.txt sha256 = <PLACEHOLDER>`; `ids_sha256 = <PLACEHOLDER>`.
- Sealed with src/plus/protocol.py `require_unsealed`: the test can be scored only after docs/final_config_e1.md contains
  `UNSEAL triviaqa_e1 <ids_sha256 first 16 hex>`. Every opening is appended to access_log.jsonl. The scoring code refuses a second
  scoring of any method.

### 32.2 Answers and labels (published settings; never changed after results)
Mistral-7B-Instruct-v0.2, the §20 configuration (configs/experiments/mllm.yaml): chat template and prompt as published, temperature
0.6, top-k 50, top-p 0.9, max 32 new tokens, repetition penalty 1.0, bf16, eager attention, first-line/first-sentence cleaning; labels
by the TriviaQA rule (fuzzy match, ROUGE-L ≥ 0.5 fallback) at generation time. Labels, label rates and any score are not looked at
before scoring (32.5). The only number from the test read before scoring is n (and the empty-answer count, needed for the pipeline).

### 32.3 Features
- **Test (1,000):** extracted twice, separately timed: (a) full-sequence (`features.store_scope=all`, for R); (b) answer-only
  (`store_scope=answer`, for GLEAN and SAPLMA's pooled states as in §22). Check before scoring, without labels: compact_record(full)
  equals the answer-only record for every test answer (every tensor equal); if not, stop.
- **R training:** full-sequence features for the 3,800 §22 add questions (new cache tag, e.g. `mistral-7b-instruct__mllm5kaddfull`),
  from the existing generations (no regeneration). The 5k R view = §20 FULL 1,500 (symlinks) + these 3,800. Val 300 = §20 FULL.
- **Disk gate:** a step starts only if free space ≥ 1.1 × its estimate (16 GB per 1,000 full answers, measured from
  cache/mistral-7b-instruct__mllm/triviaqa: 24 GB / 1,500). Need ≈ 61 GB (3,800) + 16 GB (test full) + 0.5 GB (test answer-only).

### 32.4 Models (all choices on validation only)
- **R-5k (new):** the published R configuration (that of `mllm_r`, graph.token_scope=all, encoder, LA2 read-out, Tables S2–S3) on the
  5k R view, seeds 0–4, early stopping on val AUROC. Guard: resolved config = mllm_r's seed0/config.json except cache tag, run name,
  output dir. Checkpoint per seed = best val AUROC. No other selection.
- **GLEAN-5k:** the EXISTING `mllm_g5k` checkpoints (seeds 0–4). **SAPLMA-5k:** the EXISTING `mllm_probes5k` SAPLMA (seeds 0–4).
  Neither is retrained.
- **Freeze:** docs/final_config_e1.md lists the sha256 of every checkpoint used, then the UNSEAL line. After this nothing changes.

### 32.5 Scoring once; claims
- Each method (GLEAN-5k, R-5k, SAPLMA-5k) is scored exactly once on the fresh test, all 5 seeds in that one scoring.
- **Primary (confirmatory), the only claim:** GLEAN-5k is non-inferior to R-5k at margin 0.015 AUROC: holds iff the lower end of the
  **90% two-level bootstrap interval** of (GLEAN − R) is > −0.015 (one-sided α = 0.05, TOST lower test). Reported as holds / does not
  hold whatever the result.
- **Two-level bootstrap (E1):** B = 10,000, seed 0; per draw resample the 1,000 test questions with replacement (same indices for all
  methods) and, independently per method, 5 seeds with replacement; statistic = difference of the seed means of AUROC on the drawn
  questions. Draws hash recorded. B = 10,000 is stated wherever these intervals are reported.
- **End-to-end latency on the 300 validation answers (32.6): approved by the user 2026-12-22.** Reading earlier sealed id lists for
  exclusion only: approved, consistent with §22.
- **No §32 step (ID file, answers, features, training) starts until the user confirms the extra disk space.**
- **Secondary, descriptive (no claim):** GLEAN − SAPLMA and R − SAPLMA, 95% two-level intervals. GLEAN − R and GLEAN − SAPLMA also with
  95% question-level intervals (seed means fixed, questions resampled).
- **Also reported:** AUROC per method (seed mean, 95% question bootstrap CI), per-seed AUROC, length-only AUROC (n_answer, as in
  scripts/final_tables_mllm.py), length-controlled AUROC (validation length bins, as published), hallucination rate of the test,
  number of empty answers.
- **If non-inferiority fails**, the manuscript says so plainly and presents GLEAN as a storage/accuracy trade-off.

### 32.6 Efficiency (R vs GLEAN), measured during §32 on the fixed MIG 3g.40gb slice, offloading settings recorded
- cache size per 1,000 answers (du of the feature folders, test and train);
- feature-extraction time per answer (teacher-forced pass with attention outputs + writing), per form;
- training time per epoch and total for 5 seeds; peak GPU memory during training (torch.cuda.max_memory_allocated);
- scoring time per answer for the graph model (graph building from the cache + forward), at batch 1 and at the eval batch size;
- end-to-end time per answer (teacher-forced pass with attention outputs + graph build + graph model, no disk), batch 1, measured on
  the **300 validation answers** (proposed, so the test is not processed more than needed; see Q4), after 10 warm-up answers;
  torch.cuda.synchronize around each timed region; median and IQR reported.
- Hardware, driver/CUDA/torch versions, CPU offload settings, and concurrent load on the slice (nvidia-smi at start) recorded.

### 32.7 Access statement (fixed now)
Only the new triviaqa_e1 test is opened, once per method (3 openings). The id lists of earlier sealed tests are read for exclusion
only (32.1). No earlier sealed test is opened or re-scored in §31 or §32.
## 31. E3: graph-component ablations of GLEAN, EXPLORATORY, VALIDATION ONLY, recorded 2026-12-22 by the user's instruction, BEFORE any §31 code or result

### 31.1 Data (validation only; no sealed test is read, opened or scored)
- **LLM, dataset:** Mistral-7B-Instruct-v0.2, TriviaQA.
- **Splits used: the three-LLM 5k arm (§22),** `cache/mistral-7b-instruct__mllm5k/triviaqa`: train 5,000 (= §20 train 1,200 + §22 add 3,800),
  val 300 (= §20 val), labels as generated. The ids are fixed by data/plus/triviaqa_mllm_ids.json and triviaqa_mllm5k_ids.json.
- **Why not the large-scale study:** its 2,000-question validation set (data/plus/triviaqa_a16_ids.json "val") is paired only with
  the 10k/20k/40k training blocks; its 5k model (A15, a15_g5k) used a different validation set. No cached 5,000-train / 2,000-val
  pair exists, so the user's fallback rule applies.
- **Features:** see AMENDMENT §31.1a (the 3,800 compact records were found deleted on 2026-12-22 and are re-extracted for §31-A).

### 31.1a AMENDMENT (recorded 2026-12-22 by the user's instruction, together with §31/§32 and BEFORE any §31 code or run): two arms, re-extraction for §31-A

**Found 2026-12-22 (read-only audit, docs/cache_audit_2026-12-22.md):** the answer-only feature files of
`cache/{mistral-7b-instruct,llama2-7b-chat,qwen2-7b-instruct}__mllm5kadd/triviaqa/features` no longer exist (deleted earlier, date
unknown); 3,800 of the 5,300 feature links of each `__mllm5k` view are broken. Answers, labels, split, index, pooled states and signals
are intact. Reported numbers, predictions and checkpoints are unaffected.

**§31-A (PRIMARY): the 5k arm** of §31.1 (Mistral-7B, train 5,000 / val 300, `cache/mistral-7b-instruct__mllm5k/triviaqa`),
reference = the logged `mllm_g5k` (val AUROC 0.85363 ± 0.00281).
1. **Re-extraction (no regeneration, no sealed data):** the 3,800 Mistral answer-only records are re-extracted from the stored
   answers into the ORIGINAL location `cache/mistral-7b-instruct__mllm5kadd/triviaqa/features/`, so the existing 5k-view links
   resolve. Command = the original §22 extract stage only: run_experiment.pbs, `DATASET=triviaqa EXP=mllm
   LLM=mistral-7b-instruct STAGES=extract`, `EXTRA_OVERRIDES=cache_tag=mllm5kadd features.store_scope=answer` (the §22 overrides;
   same config, batch size, order, dtype, eager attention, fixed MIG slice). No other stage runs (generate and plus_feats are not
   run, so generations.jsonl and plus/ are not rewritten).
2. **Disk gate:** start only if free space on /Data4 ≥ 1.1 × 16.1 GB = 17.7 GB (16.1 GB = the extractor's own estimate in the
   original extract.log). The extractor's built-in gate (`features.min_free_disk_gb` = 20 GB left AFTER the estimate, i.e. ≥ 36 GB
   free) would refuse at the current ~22 GB; **the user decides** whether it is overridden to `features.min_free_disk_gb=3` for this
   one job (a safety setting only; no effect on any value).
3. **Protection:** before the job, record the sha256 of index.json, generations.jsonl, split.json, plus/pooled_last.npy,
   plus/pooled_mean.npy, plus/pooled_ids.json, plus/signals.json (values as of 2026-12-22: index 435faacef57bcdb2…, generations
   bda191b9f72e8d2a…, split dba824f4443c6d63…, pooled_last ba21bfd108ff671b…, pooled_ids dbc149d75d7ecd8b…, signals
   73bf3734a20acac9…). After the job every one must be unchanged except index.json, which the extractor rewrites; index.json must
   be identical in content (same ids, labels, files, n, store_scope) — otherwise stop.
4. **Verification BEFORE any training (CPU, new script, writes only under the §31 output root):** recompute pooled_last
   (h[:, −1] of each new record's stored hidden states, cast bf16 → float32 → float16, exactly as src/plus/pool_features.py) and
   pooled_mean, for all 3,800, in pooled_ids.json order, and compare with the stored arrays. Also check n_tokens, answer_start,
   offset and the shapes against the stored rebuild rules. Report: max abs difference, max relative difference, fraction of
   elements bit-identical, and per-answer max. **Pass** if bit-identical; **pass with note** if not bit-identical but every element
   satisfies |new − stored| ≤ 2^-7 · max(|stored|, 2^-6) (≈ one bf16 rounding step at the stored magnitude); otherwise **stop and
   report to the user** (no training). Signals are recomputed in memory and their max abs differences reported (descriptive).
5. **V1 reproducibility gate:** V1 runs first, alone. Its per-seed val AUROC minus mllm_g5k's per-seed values, and the mean
   difference, are reported to the user BEFORE V2–V8 start. (No pass threshold is set: the user decides whether to continue.)
6. **Order:** V1 → (user) → V2, V4, V6, V7 → V3, V5, V8.
7. **After E3:** the re-extracted 3,800 records (~16 GB) may be deleted to make room for §32, only with the user's approval.

**§31-B (SECONDARY): the §20 arm**, Mistral-7B, train 1,200 / val 300 (`cache/mistral-7b-instruct__mllm/triviaqa`; FULL records,
graphs built with graph.token_scope=answer as in `mllm_g`), the same 8 variants, switches, guard (reference config =
`outputs/mistral-7b-instruct/triviaqa/mllm_g/seed0/config.json`), training, metrics, two-level bootstrap (B = 10,000, seed 0) and
interpretation rule as §31.2–31.4. Reference = the logged `mllm_g` (val AUROC 0.82389 ± 0.00623; 0.82294, 0.81925, 0.81946,
0.82178, 0.83605); V1 reproducibility reported the same way. Needs no new disk. Runs after §31-A.
- **Purpose, stated in advance:** whether any component's contribution depends on training size (1,200 vs 5,000). Descriptive
  only: for each variant, Δ at 1.2k and Δ at 5k are reported side by side with their intervals; the difference of the two Δ is
  reported with a two-level interval (independent bootstrap per arm; B = 10,000, seed 0). No claim is made from it; a size
  dependence is "detected" only if that interval excludes 0.
- The two arms share the same 300 validation questions, so they are not independent evidence about the components.

**Optional Llama-2 runs: DROPPED (disk).**

### 31.2 Variants (each a config switch; every switch defaults to OFF = the published GLEAN; the published model and its maths are unchanged)
| # | Variant | Switch (proposed name, default) |
|---|---|---|
| V1 | Full GLEAN (re-run of `mllm_g5k`) | none |
| V2 | No intra-layer edges: only the inter-layer identity edges kept | `graph.ablate_intra=false` |
| V3 | No inter-layer edges: only the intra-layer attention edges kept | `graph.ablate_inter=false` |
| V4 | No message passing: GATv2 layer replaced by a node-wise layer of the same width (Linear 256→256 + residual + GELU); edges unused | `model.node_wise=false` |
| V5 | γ fixed at 1 (not learnable) | `model.gamma_fixed=false` |
| V6 | λ = 0 (no entropy term) | existing key `train.entropy_lambda` (1.0 → 0.0) |
| V7 | LA2 replaced by uniform pooling, read-out = [mean ∥ max] over all (layer, node) pairs | `model.readout=la2` (→ `meanmax`) |
| V8 | Node set includes the last prompt token P for non-empty answers | `graph.include_prompt_last=false` |

- Each variant changes ONLY its switch relative to V1 (plus run name and output dir). A guard compares each resolved config with
  `outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed0/config.json` and refuses any other difference (as in §30).
- Every switch gets a unit test showing that OFF reproduces the current code path bit-for-bit on cached validation graphs (same
  tensors, same forward output for a fixed seed), and that ON does what the table says (edge counts, parameter counts, node count).
- V4 and V1 parameter counts are both reported (as are those of all variants).
- V8 uses the compact records, which already keep the token at answer_start − 1 (src/features/extract.py, compact_record). For
  empty answers V8 equals V1.
- **Order:** see §31.1a. (The optional Llama-2 runs are DROPPED: disk.)

### 31.3 Training (identical for all variants; Supplementary Table S3)
AdamW, lr 1e-4, weight decay 0.01, batch 8 × grad-accum 2 = effective 16, bf16, up to 100 epochs, LR × 0.5 after 2 epochs without
val-AUROC gain, early stopping on val AUROC with patience 10, seeds 0–4, the fixed MIG slice (pbs_gpu_policy.sh), one job at a time.
Outputs to a NEW root `outputs_e3_<date>/<llm>/triviaqa/e3_<variant>/`; nothing under outputs/ or cache/ is written.

### 31.4 Metric and analysis (fixed now)
- **Per run:** best val AUROC and its epoch; per epoch: train loss, CE, H(ω), val AUROC, LR, time (history.csv); config, seed,
  code version, start/end time, wall time, peak GPU memory (torch.cuda.max_memory_allocated); final H(ω) at the best checkpoint on
  the 300 val answers.
- **Per variant:** val AUROC seed mean ± SD (ddof = 1); parameter count; median over seeds of final H(ω); median epochs to best; total
  wall time.
- **Difference vs V1:** Δ = seed-mean val AUROC(variant) − seed-mean val AUROC(V1), with a **two-level bootstrap** 95%
  percentile interval: B = 10,000 draws, seed 0. In each draw: (i) resample the 300 val questions with replacement (same indices for
  both models, i.e. paired at the question level); (ii) independently per model, resample 5 seeds from {0..4} with replacement (not
  paired by seed; as in §32.5 and the manuscript's two-level bootstrap); statistic = mean over drawn seeds of AUROC on the drawn
  questions, variant minus V1. The same question draws are used for every variant (draws hash recorded). B = 10,000 is stated
  wherever these intervals are reported.
- *Amended before commit (2026-12-22, user's instruction): seeds resampled independently per model, not paired by seed.*
- **V1 reproducibility check:** V1 seed mean minus the logged `mllm_g5k` val AUROC (0.85363 ± 0.00281; values 0.85505, 0.85834,
  0.85256, 0.85192, 0.85029), per seed and in the mean. Reported as is.
- **Edge diagnostic:** retained intra-layer edges per node for V1 on the train and val graphs (mean and range over layers), to check
  the published 2.7–4.9.
- **Interpretation (fixed now):** the analysis is exploratory, no multiplicity correction. A component's contribution is "detected"
  only if the 95% interval for Δ excludes 0. If it includes 0, the contribution was **not detected**; **no claim of effectiveness or
  of uselessness is made from the absence of a difference.** Val is also the early-stopping set, so every val AUROC is optimistic,
  equally for all variants. No §31 result changes the GLEAN model, its defaults or any E1 choice; no §31 variant is ever scored on a
  sealed test.

---

## 32. E1: full-sequence baseline R at 5,000 questions on a NEW sealed TriviaQA test, CONFIRMATORY, recorded 2026-12-22 by the user's instruction, BEFORE any §32 code, ID file, answer or feature

### 32.1 Fresh-test construction rule (fixed now)
- **Source:** TriviaQA rc release, `qa/web-train.json`, `qa/wikipedia-train.json`, `qa/web-dev.json`, `qa/wikipedia-dev.json`
  (../CASE_STUDY/datasets/Trivia dataset/trivia rc/qa).
- **Excluded, by id AND by normalised question text** (scripts/make_fresh_pools.norm_q: strip, lower case, collapse whitespace):
  - every TriviaQA id list under docs/fresh_test_ids/ (triviaqa.json, triviaqa_fresh2.json, triviaqa_fresh3.json,
    triviaqa_mllm.json, triviaqa_cwse13b.json, and any other triviaqa*.json): **read for exclusion only** — ids are never printed,
    never loaded as questions, never scored; no access-log line (as in §22.1);
  - every block of every data/plus/triviaqa*_ids.json (a16 pool all 42,000, mllm, mllm5k, pool5k, train_extra);
  - every data/processed/triviaqa*/ pool;
  - every question in every cache/*/triviaqa/generations.jsonl and split.json, for all LLMs;
  - duplicates by normalised text among the candidates (first by id kept).
- **Draw:** make_fresh_pools.draw("triviaqa", candidates, 1000, **seed 3301**), sorted by id. Refuse (no fallback) if fewer than
  1,000 candidates remain.
- **Output:** docs/fresh_test_ids/triviaqa_e1.json with the ids, `ids_sha256` = sha256 of the "\n"-joined sorted ids
  (make_fresh_pools.ids_sha256), the sha256 of the excluded-id set, n_excluded, n_candidates. Written once; `--check` re-derives.
  The script also writes `docs/fresh_test_ids/triviaqa_e1_ids.txt` (one id per line, sorted, trailing newline) and reports the
  sha256 of that file.
- **Test-ID file SHA-256 (to be filled BEFORE any answer is generated, as an amendment §32.1a):**
  `triviaqa_e1_ids.txt sha256 = <PLACEHOLDER>`; `ids_sha256 = <PLACEHOLDER>`.
- Sealed with src/plus/protocol.py `require_unsealed`: the test can be scored only after docs/final_config_e1.md contains
  `UNSEAL triviaqa_e1 <ids_sha256 first 16 hex>`. Every opening is appended to access_log.jsonl. The scoring code refuses a second
  scoring of any method.

### 32.2 Answers and labels (published settings; never changed after results)
Mistral-7B-Instruct-v0.2, the §20 configuration (configs/experiments/mllm.yaml): chat template and prompt as published, temperature
0.6, top-k 50, top-p 0.9, max 32 new tokens, repetition penalty 1.0, bf16, eager attention, first-line/first-sentence cleaning; labels
by the TriviaQA rule (fuzzy match, ROUGE-L ≥ 0.5 fallback) at generation time. Labels, label rates and any score are not looked at
before scoring (32.5). The only number from the test read before scoring is n (and the empty-answer count, needed for the pipeline).

### 32.3 Features
- **Test (1,000):** extracted twice, separately timed: (a) full-sequence (`features.store_scope=all`, for R); (b) answer-only
  (`store_scope=answer`, for GLEAN and SAPLMA's pooled states as in §22). Check before scoring, without labels: compact_record(full)
  equals the answer-only record for every test answer (every tensor equal); if not, stop.
- **R training:** full-sequence features for the 3,800 §22 add questions (new cache tag, e.g. `mistral-7b-instruct__mllm5kaddfull`),
  from the existing generations (no regeneration). The 5k R view = §20 FULL 1,500 (symlinks) + these 3,800. Val 300 = §20 FULL.
- **Disk gate:** a step starts only if free space ≥ 1.1 × its estimate (16 GB per 1,000 full answers, measured from
  cache/mistral-7b-instruct__mllm/triviaqa: 24 GB / 1,500). Need ≈ 61 GB (3,800) + 16 GB (test full) + 0.5 GB (test answer-only).

### 32.4 Models (all choices on validation only)
- **R-5k (new):** the published R configuration (that of `mllm_r`, graph.token_scope=all, encoder, LA2 read-out, Tables S2–S3) on the
  5k R view, seeds 0–4, early stopping on val AUROC. Guard: resolved config = mllm_r's seed0/config.json except cache tag, run name,
  output dir. Checkpoint per seed = best val AUROC. No other selection.
- **GLEAN-5k:** the EXISTING `mllm_g5k` checkpoints (seeds 0–4). **SAPLMA-5k:** the EXISTING `mllm_probes5k` SAPLMA (seeds 0–4).
  Neither is retrained.
- **Freeze:** docs/final_config_e1.md lists the sha256 of every checkpoint used, then the UNSEAL line. After this nothing changes.

### 32.5 Scoring once; claims
- Each method (GLEAN-5k, R-5k, SAPLMA-5k) is scored exactly once on the fresh test, all 5 seeds in that one scoring.
- **Primary (confirmatory), the only claim:** GLEAN-5k is non-inferior to R-5k at margin 0.015 AUROC: holds iff the lower end of the
  **90% two-level bootstrap interval** of (GLEAN − R) is > −0.015 (one-sided α = 0.05, TOST lower test). Reported as holds / does not
  hold whatever the result.
- **Two-level bootstrap (E1):** B = 10,000, seed 0; per draw resample the 1,000 test questions with replacement (same indices for all
  methods) and, independently per method, 5 seeds with replacement; statistic = difference of the seed means of AUROC on the drawn
  questions. Draws hash recorded. B = 10,000 is stated wherever these intervals are reported.
- **End-to-end latency on the 300 validation answers (32.6): approved by the user 2026-12-22.** Reading earlier sealed id lists for
  exclusion only: approved, consistent with §22.
- **No §32 step (ID file, answers, features, training) starts until the user confirms the extra disk space.**
- **Secondary, descriptive (no claim):** GLEAN − SAPLMA and R − SAPLMA, 95% two-level intervals. GLEAN − R and GLEAN − SAPLMA also with
  95% question-level intervals (seed means fixed, questions resampled).
- **Also reported:** AUROC per method (seed mean, 95% question bootstrap CI), per-seed AUROC, length-only AUROC (n_answer, as in
  scripts/final_tables_mllm.py), length-controlled AUROC (validation length bins, as published), hallucination rate of the test,
  number of empty answers.
- **If non-inferiority fails**, the manuscript says so plainly and presents GLEAN as a storage/accuracy trade-off.

### 32.6 Efficiency (R vs GLEAN), measured during §32 on the fixed MIG 3g.40gb slice, offloading settings recorded
- cache size per 1,000 answers (du of the feature folders, test and train);
- feature-extraction time per answer (teacher-forced pass with attention outputs + writing), per form;
- training time per epoch and total for 5 seeds; peak GPU memory during training (torch.cuda.max_memory_allocated);
- scoring time per answer for the graph model (graph building from the cache + forward), at batch 1 and at the eval batch size;
- end-to-end time per answer (teacher-forced pass with attention outputs + graph build + graph model, no disk), batch 1, measured on
  the **300 validation answers** (proposed, so the test is not processed more than needed; see Q4), after 10 warm-up answers;
  torch.cuda.synchronize around each timed region; median and IQR reported.
- Hardware, driver/CUDA/torch versions, CPU offload settings, and concurrent load on the slice (nvidia-smi at start) recorded.

### 32.7 Access statement (fixed now)
Only the new triviaqa_e1 test is opened, once per method (3 openings). The id lists of earlier sealed tests are read for exclusion
only (32.1). No earlier sealed test is opened or re-scored in §31 or §32.
## 31. E3: graph-component ablations of GLEAN, EXPLORATORY, VALIDATION ONLY, recorded 2026-12-22 by the user's instruction, BEFORE any §31 code or result

### 31.1 Data (validation only; no sealed test is read, opened or scored)
- **LLM, dataset:** Mistral-7B-Instruct-v0.2, TriviaQA.
- **Splits used: the three-LLM 5k arm (§22),** `cache/mistral-7b-instruct__mllm5k/triviaqa`: train 5,000 (= §20 train 1,200 + §22 add 3,800),
  val 300 (= §20 val), labels as generated. The ids are fixed by data/plus/triviaqa_mllm_ids.json and triviaqa_mllm5k_ids.json.
- **Why not the large-scale study:** its 2,000-question validation set (data/plus/triviaqa_a16_ids.json "val") is paired only with
  the 10k/20k/40k training blocks; its 5k model (A15, a15_g5k) used a different validation set. No cached 5,000-train / 2,000-val
  pair exists, so the user's fallback rule applies.
- **Features:** see AMENDMENT §31.1a (the 3,800 compact records were found deleted on 2026-12-22 and are re-extracted for §31-A).

### 31.1a AMENDMENT (recorded 2026-12-22 by the user's instruction, together with §31/§32 and BEFORE any §31 code or run): two arms, re-extraction for §31-A

**Found 2026-12-22 (read-only audit, docs/cache_audit_2026-12-22.md):** the answer-only feature files of
`cache/{mistral-7b-instruct,llama2-7b-chat,qwen2-7b-instruct}__mllm5kadd/triviaqa/features` no longer exist (deleted earlier, date
unknown); 3,800 of the 5,300 feature links of each `__mllm5k` view are broken. Answers, labels, split, index, pooled states and signals
are intact. Reported numbers, predictions and checkpoints are unaffected.

**§31-A (PRIMARY): the 5k arm** of §31.1 (Mistral-7B, train 5,000 / val 300, `cache/mistral-7b-instruct__mllm5k/triviaqa`),
reference = the logged `mllm_g5k` (val AUROC 0.85363 ± 0.00281).
1. **Re-extraction (no regeneration, no sealed data):** the 3,800 Mistral answer-only records are re-extracted from the stored
   answers into the ORIGINAL location `cache/mistral-7b-instruct__mllm5kadd/triviaqa/features/`, so the existing 5k-view links
   resolve. Command = the original §22 extract stage only: run_experiment.pbs, `DATASET=triviaqa EXP=mllm
   LLM=mistral-7b-instruct STAGES=extract`, `EXTRA_OVERRIDES=cache_tag=mllm5kadd features.store_scope=answer` (the §22 overrides;
   same config, batch size, order, dtype, eager attention, fixed MIG slice). No other stage runs (generate and plus_feats are not
   run, so generations.jsonl and plus/ are not rewritten).
2. **Disk gate:** start only if free space on /Data4 ≥ 1.1 × 16.1 GB = 17.7 GB (16.1 GB = the extractor's own estimate in the
   original extract.log). The extractor's built-in gate (`features.min_free_disk_gb` = 20 GB left AFTER the estimate, i.e. ≥ 36 GB
   free) would refuse at the current ~22 GB; **the user decides** whether it is overridden to `features.min_free_disk_gb=3` for this
   one job (a safety setting only; no effect on any value).
3. **Protection:** before the job, record the sha256 of index.json, generations.jsonl, split.json, plus/pooled_last.npy,
   plus/pooled_mean.npy, plus/pooled_ids.json, plus/signals.json (values as of 2026-12-22: index 435faacef57bcdb2…, generations
   bda191b9f72e8d2a…, split dba824f4443c6d63…, pooled_last ba21bfd108ff671b…, pooled_ids dbc149d75d7ecd8b…, signals
   73bf3734a20acac9…). After the job every one must be unchanged except index.json, which the extractor rewrites; index.json must
   be identical in content (same ids, labels, files, n, store_scope) — otherwise stop.
4. **Verification BEFORE any training (CPU, new script, writes only under the §31 output root):** recompute pooled_last
   (h[:, −1] of each new record's stored hidden states, cast bf16 → float32 → float16, exactly as src/plus/pool_features.py) and
   pooled_mean, for all 3,800, in pooled_ids.json order, and compare with the stored arrays. Also check n_tokens, answer_start,
   offset and the shapes against the stored rebuild rules. Report: max abs difference, max relative difference, fraction of
   elements bit-identical, and per-answer max. **Pass** if bit-identical; **pass with note** if not bit-identical but every element
   satisfies |new − stored| ≤ 2^-7 · max(|stored|, 2^-6) (≈ one bf16 rounding step at the stored magnitude); otherwise **stop and
   report to the user** (no training). Signals are recomputed in memory and their max abs differences reported (descriptive).
5. **V1 reproducibility gate:** V1 runs first, alone. Its per-seed val AUROC minus mllm_g5k's per-seed values, and the mean
   difference, are reported to the user BEFORE V2–V8 start. (No pass threshold is set: the user decides whether to continue.)
6. **Order:** V1 → (user) → V2, V4, V6, V7 → V3, V5, V8.
7. **After E3:** the re-extracted 3,800 records (~16 GB) may be deleted to make room for §32, only with the user's approval.

**§31-B (SECONDARY): the §20 arm**, Mistral-7B, train 1,200 / val 300 (`cache/mistral-7b-instruct__mllm/triviaqa`; FULL records,
graphs built with graph.token_scope=answer as in `mllm_g`), the same 8 variants, switches, guard (reference config =
`outputs/mistral-7b-instruct/triviaqa/mllm_g/seed0/config.json`), training, metrics, two-level bootstrap (B = 10,000, seed 0) and
interpretation rule as §31.2–31.4. Reference = the logged `mllm_g` (val AUROC 0.82389 ± 0.00623; 0.82294, 0.81925, 0.81946,
0.82178, 0.83605); V1 reproducibility reported the same way. Needs no new disk. Runs after §31-A.
- **Purpose, stated in advance:** whether any component's contribution depends on training size (1,200 vs 5,000). Descriptive
  only: for each variant, Δ at 1.2k and Δ at 5k are reported side by side with their intervals; the difference of the two Δ is
  reported with a two-level interval (independent bootstrap per arm; B = 10,000, seed 0). No claim is made from it; a size
  dependence is "detected" only if that interval excludes 0.
- The two arms share the same 300 validation questions, so they are not independent evidence about the components.

**Optional Llama-2 runs: DROPPED (disk).**

### 31.2 Variants (each a config switch; every switch defaults to OFF = the published GLEAN; the published model and its maths are unchanged)
| # | Variant | Switch (proposed name, default) |
|---|---|---|
| V1 | Full GLEAN (re-run of `mllm_g5k`) | none |
| V2 | No intra-layer edges: only the inter-layer identity edges kept | `graph.ablate_intra=false` |
| V3 | No inter-layer edges: only the intra-layer attention edges kept | `graph.ablate_inter=false` |
| V4 | No message passing: GATv2 layer replaced by a node-wise layer of the same width (Linear 256→256 + residual + GELU); edges unused | `model.node_wise=false` |
| V5 | γ fixed at 1 (not learnable) | `model.gamma_fixed=false` |
| V6 | λ = 0 (no entropy term) | existing key `train.entropy_lambda` (1.0 → 0.0) |
| V7 | LA2 replaced by uniform pooling, read-out = [mean ∥ max] over all (layer, node) pairs | `model.readout=la2` (→ `meanmax`) |
| V8 | Node set includes the last prompt token P for non-empty answers | `graph.include_prompt_last=false` |

- Each variant changes ONLY its switch relative to V1 (plus run name and output dir). A guard compares each resolved config with
  `outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed0/config.json` and refuses any other difference (as in §30).
- Every switch gets a unit test showing that OFF reproduces the current code path bit-for-bit on cached validation graphs (same
  tensors, same forward output for a fixed seed), and that ON does what the table says (edge counts, parameter counts, node count).
- V4 and V1 parameter counts are both reported (as are those of all variants).
- V8 uses the compact records, which already keep the token at answer_start − 1 (src/features/extract.py, compact_record). For
  empty answers V8 equals V1.
- **Order:** see §31.1a. (The optional Llama-2 runs are DROPPED: disk.)

### 31.3 Training (identical for all variants; Supplementary Table S3)
AdamW, lr 1e-4, weight decay 0.01, batch 8 × grad-accum 2 = effective 16, bf16, up to 100 epochs, LR × 0.5 after 2 epochs without
val-AUROC gain, early stopping on val AUROC with patience 10, seeds 0–4, the fixed MIG slice (pbs_gpu_policy.sh), one job at a time.
Outputs to a NEW root `outputs_e3_<date>/<llm>/triviaqa/e3_<variant>/`; nothing under outputs/ or cache/ is written.

### 31.4 Metric and analysis (fixed now)
- **Per run:** best val AUROC and its epoch; per epoch: train loss, CE, H(ω), val AUROC, LR, time (history.csv); config, seed,
  code version, start/end time, wall time, peak GPU memory (torch.cuda.max_memory_allocated); final H(ω) at the best checkpoint on
  the 300 val answers.
- **Per variant:** val AUROC seed mean ± SD (ddof = 1); parameter count; median over seeds of final H(ω); median epochs to best; total
  wall time.
- **Difference vs V1:** Δ = seed-mean val AUROC(variant) − seed-mean val AUROC(V1), with a **two-level bootstrap** 95%
  percentile interval: B = 10,000 draws, seed 0. In each draw: (i) resample the 300 val questions with replacement (same indices for
  both models, i.e. paired at the question level); (ii) independently per model, resample 5 seeds from {0..4} with replacement (not
  paired by seed; as in §32.5 and the manuscript's two-level bootstrap); statistic = mean over drawn seeds of AUROC on the drawn
  questions, variant minus V1. The same question draws are used for every variant (draws hash recorded). B = 10,000 is stated
  wherever these intervals are reported.
- *Amended before commit (2026-12-22, user's instruction): seeds resampled independently per model, not paired by seed.*
- **V1 reproducibility check:** V1 seed mean minus the logged `mllm_g5k` val AUROC (0.85363 ± 0.00281; values 0.85505, 0.85834,
  0.85256, 0.85192, 0.85029), per seed and in the mean. Reported as is.
- **Edge diagnostic:** retained intra-layer edges per node for V1 on the train and val graphs (mean and range over layers), to check
  the published 2.7–4.9.
- **Interpretation (fixed now):** the analysis is exploratory, no multiplicity correction. A component's contribution is "detected"
  only if the 95% interval for Δ excludes 0. If it includes 0, the contribution was **not detected**; **no claim of effectiveness or
  of uselessness is made from the absence of a difference.** Val is also the early-stopping set, so every val AUROC is optimistic,
  equally for all variants. No §31 result changes the GLEAN model, its defaults or any E1 choice; no §31 variant is ever scored on a
  sealed test.

---

## 32. E1: full-sequence baseline R at 5,000 questions on a NEW sealed TriviaQA test, CONFIRMATORY, recorded 2026-12-22 by the user's instruction, BEFORE any §32 code, ID file, answer or feature

### 32.1 Fresh-test construction rule (fixed now)
- **Source:** TriviaQA rc release, `qa/web-train.json`, `qa/wikipedia-train.json`, `qa/web-dev.json`, `qa/wikipedia-dev.json`
  (../CASE_STUDY/datasets/Trivia dataset/trivia rc/qa).
- **Excluded, by id AND by normalised question text** (scripts/make_fresh_pools.norm_q: strip, lower case, collapse whitespace):
  - every TriviaQA id list under docs/fresh_test_ids/ (triviaqa.json, triviaqa_fresh2.json, triviaqa_fresh3.json,
    triviaqa_mllm.json, triviaqa_cwse13b.json, and any other triviaqa*.json): **read for exclusion only** — ids are never printed,
    never loaded as questions, never scored; no access-log line (as in §22.1);
  - every block of every data/plus/triviaqa*_ids.json (a16 pool all 42,000, mllm, mllm5k, pool5k, train_extra);
  - every data/processed/triviaqa*/ pool;
  - every question in every cache/*/triviaqa/generations.jsonl and split.json, for all LLMs;
  - duplicates by normalised text among the candidates (first by id kept).
- **Draw:** make_fresh_pools.draw("triviaqa", candidates, 1000, **seed 3301**), sorted by id. Refuse (no fallback) if fewer than
  1,000 candidates remain.
- **Output:** docs/fresh_test_ids/triviaqa_e1.json with the ids, `ids_sha256` = sha256 of the "\n"-joined sorted ids
  (make_fresh_pools.ids_sha256), the sha256 of the excluded-id set, n_excluded, n_candidates. Written once; `--check` re-derives.
  The script also writes `docs/fresh_test_ids/triviaqa_e1_ids.txt` (one id per line, sorted, trailing newline) and reports the
  sha256 of that file.
- **Test-ID file SHA-256 (to be filled BEFORE any answer is generated, as an amendment §32.1a):**
  `triviaqa_e1_ids.txt sha256 = <PLACEHOLDER>`; `ids_sha256 = <PLACEHOLDER>`.
- Sealed with src/plus/protocol.py `require_unsealed`: the test can be scored only after docs/final_config_e1.md contains
  `UNSEAL triviaqa_e1 <ids_sha256 first 16 hex>`. Every opening is appended to access_log.jsonl. The scoring code refuses a second
  scoring of any method.

### 32.2 Answers and labels (published settings; never changed after results)
Mistral-7B-Instruct-v0.2, the §20 configuration (configs/experiments/mllm.yaml): chat template and prompt as published, temperature
0.6, top-k 50, top-p 0.9, max 32 new tokens, repetition penalty 1.0, bf16, eager attention, first-line/first-sentence cleaning; labels
by the TriviaQA rule (fuzzy match, ROUGE-L ≥ 0.5 fallback) at generation time. Labels, label rates and any score are not looked at
before scoring (32.5). The only number from the test read before scoring is n (and the empty-answer count, needed for the pipeline).

### 32.3 Features
- **Test (1,000):** extracted twice, separately timed: (a) full-sequence (`features.store_scope=all`, for R); (b) answer-only
  (`store_scope=answer`, for GLEAN and SAPLMA's pooled states as in §22). Check before scoring, without labels: compact_record(full)
  equals the answer-only record for every test answer (every tensor equal); if not, stop.
- **R training:** full-sequence features for the 3,800 §22 add questions (new cache tag, e.g. `mistral-7b-instruct__mllm5kaddfull`),
  from the existing generations (no regeneration). The 5k R view = §20 FULL 1,500 (symlinks) + these 3,800. Val 300 = §20 FULL.
- **Disk gate:** a step starts only if free space ≥ 1.1 × its estimate (16 GB per 1,000 full answers, measured from
  cache/mistral-7b-instruct__mllm/triviaqa: 24 GB / 1,500). Need ≈ 61 GB (3,800) + 16 GB (test full) + 0.5 GB (test answer-only).

### 32.4 Models (all choices on validation only)
- **R-5k (new):** the published R configuration (that of `mllm_r`, graph.token_scope=all, encoder, LA2 read-out, Tables S2–S3) on the
  5k R view, seeds 0–4, early stopping on val AUROC. Guard: resolved config = mllm_r's seed0/config.json except cache tag, run name,
  output dir. Checkpoint per seed = best val AUROC. No other selection.
- **GLEAN-5k:** the EXISTING `mllm_g5k` checkpoints (seeds 0–4). **SAPLMA-5k:** the EXISTING `mllm_probes5k` SAPLMA (seeds 0–4).
  Neither is retrained.
- **Freeze:** docs/final_config_e1.md lists the sha256 of every checkpoint used, then the UNSEAL line. After this nothing changes.

### 32.5 Scoring once; claims
- Each method (GLEAN-5k, R-5k, SAPLMA-5k) is scored exactly once on the fresh test, all 5 seeds in that one scoring.
- **Primary (confirmatory), the only claim:** GLEAN-5k is non-inferior to R-5k at margin 0.015 AUROC: holds iff the lower end of the
  **90% two-level bootstrap interval** of (GLEAN − R) is > −0.015 (one-sided α = 0.05, TOST lower test). Reported as holds / does not
  hold whatever the result.
- **Two-level bootstrap (E1):** B = 10,000, seed 0; per draw resample the 1,000 test questions with replacement (same indices for all
  methods) and, independently per method, 5 seeds with replacement; statistic = difference of the seed means of AUROC on the drawn
  questions. Draws hash recorded. B = 10,000 is stated wherever these intervals are reported.
- **End-to-end latency on the 300 validation answers (32.6): approved by the user 2026-12-22.** Reading earlier sealed id lists for
  exclusion only: approved, consistent with §22.
- **No §32 step (ID file, answers, features, training) starts until the user confirms the extra disk space.**
- **Secondary, descriptive (no claim):** GLEAN − SAPLMA and R − SAPLMA, 95% two-level intervals. GLEAN − R and GLEAN − SAPLMA also with
  95% question-level intervals (seed means fixed, questions resampled).
- **Also reported:** AUROC per method (seed mean, 95% question bootstrap CI), per-seed AUROC, length-only AUROC (n_answer, as in
  scripts/final_tables_mllm.py), length-controlled AUROC (validation length bins, as published), hallucination rate of the test,
  number of empty answers.
- **If non-inferiority fails**, the manuscript says so plainly and presents GLEAN as a storage/accuracy trade-off.

### 32.6 Efficiency (R vs GLEAN), measured during §32 on the fixed MIG 3g.40gb slice, offloading settings recorded
- cache size per 1,000 answers (du of the feature folders, test and train);
- feature-extraction time per answer (teacher-forced pass with attention outputs + writing), per form;
- training time per epoch and total for 5 seeds; peak GPU memory during training (torch.cuda.max_memory_allocated);
- scoring time per answer for the graph model (graph building from the cache + forward), at batch 1 and at the eval batch size;
- end-to-end time per answer (teacher-forced pass with attention outputs + graph build + graph model, no disk), batch 1, measured on
  the **300 validation answers** (proposed, so the test is not processed more than needed; see Q4), after 10 warm-up answers;
  torch.cuda.synchronize around each timed region; median and IQR reported.
- Hardware, driver/CUDA/torch versions, CPU offload settings, and concurrent load on the slice (nvidia-smi at start) recorded.

### 32.7 Access statement (fixed now)
Only the new triviaqa_e1 test is opened, once per method (3 openings). The id lists of earlier sealed tests are read for exclusion
only (32.1). No earlier sealed test is opened or re-scored in §31 or §32.
