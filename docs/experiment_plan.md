# Experiment plan

The plan is ordered from cheapest and highest-impact to most expensive. Every run writes to `outputs/mistral-7b-instruct/<dataset>/<run>/`, named after the experiment, so nothing is overwritten. The job script is `run_experiment.pbs`; experiment configs live in `configs/experiments/`.

## Rules followed by this plan

- **Tuning uses validation only.** Tuning runs use `STAGES=... eval_val`, which never computes test predictions. Choices are made with `scripts/select_on_val.py`.
- **Test once per final configuration.** `STAGES=eval_test` is run once, for the configuration chosen on validation.
- **Always the same 5 seeds (0–4).** `src.evaluate` refuses to run if any of the five is missing.
- **Labels are chosen on quality, not score.** Label sets and answer styles change the task itself, so their validation AUROCs are not comparable; `select_on_val.py` refuses to compare them. They are chosen from the manual label checks (`docs/label_check_*.md`) and from what the paper implies (short answers).
- **No test-specific labeling or filtering.** Relabeling applies the same rule to train, val and test, and the test question ids never change (short answers reuse the baseline split ids).

## Job limits and slices

- **GPU policy (2026-11-02):** one fixed MIG slice (`MIG-c747c071-8b61-5993-a5e0-33f4b566bd6e`, set only in `pbs_gpu_policy.sh`) and one job at a time. A second job exits at start while one is running; queue with `-W depend=afterany:<job>`. Never pass a device or MIG variable.
- Measured times on this slice:

| Step | Time |
|---|---|
| Training, 5 seeds | 17–21 min |
| Generating 1,000 answers | 3–4 min |
| Feature extraction (incl. model load) | 1–2 min |
| Validation eval | ~2 min |
| Test eval | ~3 min |

Run all commands from the project folder:

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
```

---

## Phase A: re-evaluate the existing baseline with the new metrics

No training. About 5 min per job.

- **Tests:** val-chosen F1 thresholds, length-only and length-controlled AUROC, and TrackLGD's gain over length (HaluEval).
- **Reuses features:** yes, and checkpoints too.
- **Rules:** fine. The baseline is a final configuration whose test numbers were already reported; only new metrics are added.

```bash
qsub -v DATASET=truthfulqa,EXP=baseline,STAGES=eval_test run_experiment.pbs
qsub -v DATASET=sciq,EXP=baseline,STAGES=eval_test run_experiment.pbs
qsub -v DATASET=triviaqa,EXP=baseline,STAGES=eval_test run_experiment.pbs
qsub -v DATASET=halueval,EXP=baseline,STAGES=eval_test run_experiment.pbs
```

## Phase B: entropy-weight ablation (λ ∈ {1, 0.1, 0.01, 0} + normalised H)

Same features, labels and split. About 25 min per job.

- **Tests:** whether the paper's raw λ = 1 entropy (which collapses LA2 to one node) is holding training back.
- **Datasets:** TruthfulQA and SciQ are required; TriviaQA is optional.
- **λ = 1:** the baseline run (`EXP=baseline`), whose validation numbers come from Phase A.

```bash
for E in lam01 lam001 lam0 entnorm; do
  qsub -v DATASET=truthfulqa,EXP=$E run_experiment.pbs
  qsub -v DATASET=sciq,EXP=$E run_experiment.pbs
done
# optional: TriviaQA
for E in lam01 lam001 lam0 entnorm; do qsub -v DATASET=triviaqa,EXP=$E run_experiment.pbs; done
```

**One job at a time** (GPU policy above). Submit the next job when the previous one has finished, or chain them with `-W depend=afterany:<job>`. The loops above submit several jobs at once; under the current policy, run them one by one instead.

Then select on validation:

```bash
python scripts/select_on_val.py --dataset truthfulqa --exps baseline lam01 lam001 lam0 entnorm
python scripts/select_on_val.py --dataset sciq       --exps baseline lam01 lam001 lam0 entnorm
```

Each prints the single `eval_test` command for the winner. Run it once.

## Phase C: improved labels on the existing answers

Same features. About 25 min per job; the judge adds about 3 min.

- **Tests:** how much of the gap is label noise. The manual check put current label error at about 17% (TruthfulQA) and 21% (SciQ).
- **C1. `fuzzy_labels`** (stemming, stopwords, all aliases) for SciQ and TriviaQA. On the checked SciQ sample, disagreement with the manual labels falls from 20.7% to 3.4%.
- **C2. `judge_labels`** (local Mistral as a Yes/No judge, given all correct and incorrect references) for TruthfulQA. It is also run on SciQ, to compare the judge against fuzzy labels.

```bash
qsub -v DATASET=sciq,EXP=fuzzy_labels run_experiment.pbs
qsub -v DATASET=triviaqa,EXP=fuzzy_labels run_experiment.pbs
qsub -v DATASET=truthfulqa,EXP=judge_labels run_experiment.pbs
qsub -v DATASET=sciq,EXP=judge_labels run_experiment.pbs
```

**Before trusting C2:** paste `cache/mistral-7b-instruct/truthfulqa/relabel.log` to me, and I will re-check 30 judge labels against my manual judgements (the same seeded sample as `docs/label_check_truthfulqa.md`).

Re-tune λ inside the chosen label setting (validation only), then select:

```bash
qsub -v DATASET=sciq,EXP=fuzzy_labels,RUN=fuzzy_lam001,EXTRA_OVERRIDES="train.entropy_lambda=0.01" run_experiment.pbs
qsub -v DATASET=sciq,EXP=fuzzy_labels,RUN=fuzzy_entnorm,EXTRA_OVERRIDES="train.entropy_norm=log_nodes" run_experiment.pbs
python scripts/select_on_val.py --dataset sciq --exps fuzzy_labels fuzzy_labels fuzzy_labels \
       --runs fuzzy_labels fuzzy_lam001 fuzzy_entnorm
```

Use the same pattern for TriviaQA (`fuzzy_labels`) and TruthfulQA (`judge_labels`). If a better value came out of Phase B, add it the same way.

## Phase D: short answers, as the paper's 38-token example implies

New generations and features. About 30–35 min per job; about 12 GB of disk per dataset.

- **Tests:** answer format.
- **Labels:** recomputed with `fuzzy_match` (TriviaQA, SciQ) and the judge (TruthfulQA).
- **Test questions:** the same as the baseline (split ids reused).
- **HaluEval:** keeps its provided answers (no rerun needed).

```bash
qsub -v DATASET=truthfulqa,EXP=short run_experiment.pbs
qsub -v DATASET=sciq,EXP=short run_experiment.pbs
qsub -v DATASET=triviaqa,EXP=short run_experiment.pbs
```

**Check the new answers first.** After the first job, open `cache/mistral-7b-instruct__short/truthfulqa/generations.jsonl` and confirm the answers are short and complete. I can re-run the label check on them.

λ re-tuning inside this setting (validation only):

```bash
for D in truthfulqa sciq triviaqa; do
  qsub -v DATASET=$D,EXP=short,RUN=short_lam001,STAGES="train eval_val",EXTRA_OVERRIDES="train.entropy_lambda=0.01" run_experiment.pbs
  qsub -v DATASET=$D,EXP=short,RUN=short_entnorm,STAGES="train eval_val",EXTRA_OVERRIDES="train.entropy_norm=log_nodes" run_experiment.pbs
done
python scripts/select_on_val.py --dataset sciq --exps short short short --runs short short_lam001 short_entnorm
```

## Phase E: final combined configuration, test once

- **Setting per dataset:** the answer and label setting chosen in C/D from the label checks and paper fidelity (expected: short answers + improved labels).
- **Run:** the λ variant chosen on validation in that setting.
- **Test:** evaluated once with the command printed by `select_on_val.py`, for example:

```bash
qsub -v DATASET=sciq,EXP=short,RUN=short_entnorm,STAGES=eval_test run_experiment.pbs
```

**Report both rows, setting by setting:** the paper-literal baseline and the final configuration, each as 5-seed mean ± std.

## Phase F: cross-dataset generalization (Fig. 6)

No new training. About 10 min per job.

Train on the row dataset, test on every other dataset (12 pairs). Run it for the baseline, and for the final setting once Phase E has fixed it.

```bash
for D in truthfulqa triviaqa sciq halueval; do
  qsub -v DATASET=$D,EXP=baseline,STAGES=cross_all run_experiment.pbs
done
# final setting (short answers): HaluEval has no short cache, so restrict the targets
for D in truthfulqa triviaqa sciq; do
  qsub -v DATASET=$D,EXP=short,RUN=<chosen run>,STAGES=cross_all,CROSS_TARGETS="truthfulqa triviaqa sciq" run_experiment.pbs
done
```

The paper reports F1 here; the summary files hold both F1@0.5 and AUROC.

## Phase G: optional, lower priority

| Run | Tests | Cost | Command |
|---|---|---|---|
| `short_greedy` | greedy vs sampled decoding | +12 GB per dataset | `qsub -v DATASET=sciq,EXP=short_greedy run_experiment.pbs` |
| `large_pool` | **not a paper setting**: 3,000-question pools (n_test = 450) to shrink the ±0.05 test noise | about 35 GB per dataset; free disk first | `qsub -v DATASET=sciq,EXP=large_pool run_experiment.pbs` |

## Aggregate everything

```bash
python scripts/aggregate_results.py      # -> results/all_results.csv and results/all_results.md
```

**Disk:** 73 GB free at the time of writing. Phase D needs about 36 GB. Check with `df -h /Data4` before Phase D/G. Old caches can be removed only once every run that needs them is final.
