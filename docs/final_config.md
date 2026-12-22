# Final configuration: decision rules, written before any new run (Step 6)

This file fixes **how** the new final configuration is chosen, before any of the new runs exist:

- **Answers and labels:** chosen from evidence (Steps 0–4).
- **Architecture:** chosen on validation only, within the final answer + label setting.
- **Test:** scored **once** for the chosen configuration. The ~150-question test split runs via `eval_test`; the extra 1,000-question pool runs via `eval_xtest` (TriviaQA, SciQ, HaluEval).

Each section below is completed only with validation results or manual checks you paste back. Every tried configuration also goes into docs/run_log.md.

## 1. Choices fixed by evidence (no score involved)

| Item | Choice | Evidence |
|---|---|---|
| Prompt, all datasets | **HaloScope plain prompt** `Answer the question concisely. Q: {question} A:`, no chat template (`EXP=hs_prompt`) | HaluGNN follows HaloScope; HaloScope's code is the lineage's only public code; one plain prompt also fits TrackLGD's base Gemma2-9B. related_work_protocols.md §2 |
| Decoding | T = 0.6, top-k 50, top-p 0.9, max 64 new tokens, first line kept | stated by HaluGNN and CausalGaze; 64 from HaloScope |
| Short-answer instruction (`short`) | **dropped** | its only support was the "38-token TriviaQA example", which turns out to be HaluGNN's Llama2 SAPLMA example (related_work_protocols.md §0) |
| SciQ format | open-ended, question only, zero-shot | sciq_format.md |
| TriviaQA / SciQ labels | fuzzy_match (manual error 3.4% on SciQ) | label_check_sciq.md |
| TruthfulQA labels | lowest error on the blind 40-example sample | truthfulqa_labels.md (rule fixed there) |
| HaluEval | provided answers, prompt unchanged (baseline run) | the length shortcut is reported, not "fixed" |
| Model | Mistral-7B-Instruct-v0.2 (v0.1 optional control) | model_version.md |
| Splits | 700 / 150 / rest of 1,000 (TruthfulQA 572 / 123 / 122), baseline split ids | paper Sec. 4.1 |
| Seeds | 0–4, mean ± std | paper Sec. 4.1 |

**Flags:**
- The hs prompt is the same for every dataset, so it doesn't contradict the paper's setup on any of them.
- `short` stays reported as the previous final. It isn't deleted, and its test numbers stay in the table.

## 2. Chosen on validation (within the hs setting only)

| Candidate | What | Allowed range |
|---|---|---|
| A | current architecture (366K after projection) | – |
| D | 86K-after-projection reading; **drops Eq. 5's W, so flag it if it wins** | architecture_reconstruction.md |
| G | ÷10 reading, 4 heads × 256, mean; **averages the heads where Eq. 5 concatenates, so flag it if it wins** (noted 2026-11-02, after Phase 3; the candidate list itself is unchanged) | architecture_reconstruction.md |

**Rule:** per dataset, the highest mean validation AUROC over seeds 0–4 wins. A win by less than one validation std counts as a tie, and ties go to A, the paper's equations as written. `scripts/select_on_val.py` prints the comparison and the one test command.

## 2b. Pre-declared sensitivity analysis: TruthfulQA vote labels (declared 2026-10-31)

Declared after the Phase 1 label scores, **before any hs answer, validation or test result exists**.

| Item | Setting |
|---|---|
| Primary | strict_judge labels, as pre-registered (truthfulqa_labels.md, Decision). Unchanged. |
| Sensitivity run | `RUN=hs_vote`: identical to the Phase 2 TruthfulQA run (hs answers and features, split ids, architecture A, seeds 0–4), except `labels.set=vote` |
| vote | majority of judge, strict_judge, bleurt_diff (`labels.vote_sets`), all recomputed on the **hs** answers |
| Why | strict_judge won the 40-sample rule but misses 7 of 9 hallucinations on the earlier 30-sample; vote ties it pooled over 70 (7 errors) with better recall (9/14). truthfulqa_labels.md, flags 1–3 |
| Output | `outputs/mistral-7b-instruct/truthfulqa/hs_vote/`; listed under `sensitivity` in `configs/final_runs.yaml` |
| Test | scored **once**, in Phase 4, together with the primary run, so no test number exists before §3 is fixed |
| Reporting | separate "SENSITIVITY ANALYSIS" table in `results/final_table.md`, next to the primary |
| What it may not do | choose the label set, the architecture, or anything else. No architecture search inside vote labels |

**Flag:** if Phase 3 picks D or G for the primary TruthfulQA run, the sensitivity run differs in architecture as well as labels. It stays on A, as declared here; the table must say so. **Resolved 2026-11-02:** Phase 3 kept A for TruthfulQA, so primary and sensitivity differ only in labels.

## 3. Final configuration per dataset (fill in before the test run)

| Dataset | Answers | Labels | Architecture | Run name | Val AUROC | Decided on |
|---|---|---|---|---|---|---|
| TruthfulQA | hs | **strict_judge** (Step 4 rule, 2026-10-31; see the flags in truthfulqa_labels.md) | **A** (D and G tie; §2 rule) | hs | 0.916 ± 0.013 | 2026-11-02, run log #17, #21, #22r |
| TriviaQA | hs | fuzzy | **A** (D ties, +0.0037 ≤ 0.0159; G lower) | hs | 0.7465 ± 0.0107 | 2026-11-02, run log #19, #25, #26 |
| SciQ | hs | fuzzy | **G** (+0.047 over A > one std 0.0246) — **flagged**, see below | hs_archG | 0.7324 ± 0.0246 | 2026-11-02, run log #18, #23, #24 |
| HaluEval | provided (baseline) | provided | A | tracklgd | 0.999 | fixed: no new training (in final_runs.yaml 2026-11-01) |

Selected with `scripts/select_on_val.py` (CPU only, 2026-11-02), validation only. No hs run had a test score at that point.

**Flags on SciQ = G** (user rule: a change that helps one dataset only is flagged, not adopted silently):
1. **One dataset only.** A wins or ties on TruthfulQA and TriviaQA; G wins only on SciQ, so the final setting uses two architectures. The paper gives one set of implementation details and one parameter count (Sec. 4.1, Table 7) and doesn't describe per-dataset choices.
2. **G departs from Eq. 5:** it averages its 4 heads; Eq. 5 concatenates them ("Concat_{m=1..M}"). This was missing from architecture_reconstruction.md's table before 2026-11-02 (now corrected there).
3. **Its evidence is weak:** the "÷10" and Table 6 memory readings, which architecture_reconstruction.md itself calls speculative.

**Kept anyway** because the per-dataset rule (§2) and the candidate list were fixed before any Phase 3 result; overriding them after seeing which dataset G wins on would be a post-hoc choice. The alternative (SciQ = A, `RUN=hs`, one architecture everywhere, val 0.685 ± 0.024) is legitimate only if decided **before** the SciQ test job runs, and then G is not tested. Either way only one SciQ configuration is tested, and the final table carries these flags.

When this table is filled, put the run names into `configs/final_runs.yaml` (`new_final`) **before** submitting the test jobs. Done 2026-11-02.

## 4. What each step costs and reuses

Times are on our 3g.40gb MIG slice. Disk is /Data4 (29 GB free on 2026-10-30).

| Step | New answers? | New features? | Reuses | Time | Disk |
|---|---|---|---|---|---|
| BLEURT install + download (login node) | – | – | – | ~5 min | 2.3 GB |
| TruthfulQA relabel sets (strict_judge, bleurt, bleurt_diff, vote) | no | no | short cache | ~10 min | ~0 |
| SciQ formats (support, mc, fewshot), answers only | yes | **no** | – | ~4 min each | ~0 |
| hs_prompt, per dataset (TQA, TriviaQA, SciQ) | **yes** | **yes** | split ids | ~30–35 min each | ~13–20 GB each |
| hs architecture D / G | no | no | hs features | ~20 min each | ~0 |
| eval_test (final, once) | no | no | hs features | ~3 min | ~0 |
| xtest_gen (1,000 extra questions) | yes (answers only) | **no** | – | ~5 min | ~0 |
| eval_xtest (once) | no | computed on the fly, not stored | val features | ~6–8 min | ~0 |
| v0.1 control (optional) | yes | yes | – | ~35 min + 14.5 GB download | ~15 GB per dataset |

**Disk (2026-11-01): 9 GB free, /Data4 at 100% (shared).** No remaining planned job extracts features:

| Remaining job | Writes | Needs on disk |
|---|---|---|
| Phase 3: 6 training runs (hs_archD / hs_archG × 3) | checkpoints + eval files | ~110 MB per run, ~0.7 GB total |
| Phase 4: eval_test (3 hs + hs_vote) | predictions, metrics | < 5 MB each |
| Phase 4: xtest_gen (TriviaQA, SciQ, HaluEval) | answers + labels for 1,000 questions | < 5 MB each |
| Phase 4: eval_xtest | predictions only; features computed in memory, never stored | < 5 MB each |
| Optional: v0.1 control | new features + model download | ~15 GB per dataset + 14.5 GB |
| Optional: cross_all (Fig. 6) for hs | predictions only (uses existing hs features) | < 5 MB |

What is on disk and whether it can go:

| Folder | Size | Needed by | Safe to delete? | Cost of deleting |
|---|---|---|---|---|
| `cache/mistral-7b-instruct__hs/{truthfulqa,triviaqa,sciq}/features` | 15 + 17 + 18 GB | Phase 3 training, Phase 4 eval_test, eval_xtest (val predictions) | **no** | Phases 3–4 impossible without re-extraction (~10 min and the same space) |
| `cache/mistral-7b-instruct/halueval/features` | 14 GB | HaluEval eval_xtest (val predictions for calibration and thresholds) | **no** | HaluEval extra test impossible |
| `hf_cache/hub/models--mistralai--Mistral-7B-Instruct-v0.2` | 14 GB | every GPU job (offline mode) | **no** | – |
| `hf_cache/hub/models--lucadiliello--BLEURT-20` | 2.2 GB | only a future BLEURT relabel | possible, not worth it | re-download on the login node |
| `cache/mistral-7b-instruct__short/truthfulqa/features` | 13 GB | nothing planned. The short TruthfulQA run is tested (0.828) and its predictions are saved; TruthfulQA has no extra test | **yes** | re-training / re-evaluating the short run or a Fig. 6 test with it needs re-extraction (~8 min GPU) |
| `cache/mistral-7b-instruct__short/triviaqa/features` | 16 GB | only if the short run were ever scored on the extra test pool (eval_xtest needs its val features) | **yes, once hs is fixed as final (Phase 4)** | the "previous final" could no longer get an extra-test row without re-extraction (~10 min) |
| `cache/mistral-7b-instruct__short/sciq/features` | 15 GB | same as TriviaQA | **yes, once hs is fixed as final** | same |
| old long-answer features (TruthfulQA, TriviaQA, SciQ) | – | – | already deleted | – |

Delete only the `features` sub-folders: answers, labels, splits and manual-check inputs (`generations.jsonl`, `labels/`, `split.json`) are a few MB and stay.

## 5. Ordered commands

Run them cheapest and highest-impact first, from the project folder.

**GPU policy (2026-11-02):** one fixed MIG slice (`MIG-c747c071-8b61-5993-a5e0-33f4b566bd6e`, set only in `pbs_gpu_policy.sh`) and one job at a time. Never pass a device or MIG variable. A job that starts while another TrackLGD job is running exits immediately (README, "GPU policy"). Submit the next job when the previous one has finished, or chain it with `-W depend=afterany:<previous job id>`.

Phases 0–2b below, and the first three Phase 3 jobs (40653, 40682, 40683), ran before this policy, some of them two at a time. They are kept as the record of what was run.

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
```

**Phase 0: login node, once (needs internet).**

```bash
conda activate tracklgd
pip install git+https://github.com/lucadiliello/bleurt-pytorch.git
python scripts/download_models.py --presets --extra bleurt
```

**Phase 1: labels and SciQ formats (done).** No features, ~10 min.

```bash
qsub -v DATASET=truthfulqa,EXP=short,STAGES=relabel_sets,LABEL_SETS="strict_judge=strict_judge bleurt=bleurt bleurt_diff=bleurt_diff vote=vote" run_experiment.pbs
qsub -v DATASET=sciq,EXP=sciq_support,STAGES="prepare generate" run_experiment.pbs
# then:
qsub -v DATASET=sciq,EXP=sciq_mc,STAGES="prepare generate" run_experiment.pbs
qsub -v DATASET=sciq,EXP=sciq_fewshot,STAGES="prepare generate" run_experiment.pbs
# then paste me the output of:
python scripts/score_labels.py --cache cache/mistral-7b-instruct__short/truthfulqa --manual docs/manual_labels/truthfulqa_short_40.json --sets generation judge strict_judge bleurt bleurt_diff vote
python scripts/class_balance.py --dataset sciq --tags "" short sciq_support sciq_mc sciq_fewshot
```

**Phase 2: hs answers + features + training (done)**, validation only, ~35 min per job.

Free the disk first (see §4), then submit. `TQA_LABELS` is the set chosen in Phase 1 (strict_judge):

```bash
# rm -rf cache/mistral-7b-instruct/truthfulqa/features cache/mistral-7b-instruct/triviaqa/features
df -h /Data4 | tail -1
TQA_LABELS="labels.set=strict_judge labels.method=strict_judge"    # chosen 2026-10-31 (truthfulqa_labels.md)
qsub -v DATASET=truthfulqa,EXP=hs_prompt,EXTRA_OVERRIDES="$TQA_LABELS" run_experiment.pbs
qsub -v DATASET=sciq,EXP=hs_prompt run_experiment.pbs
# then:
qsub -v DATASET=triviaqa,EXP=hs_prompt,EXTRA_OVERRIDES="features.min_free_disk_gb=5" run_experiment.pbs
```

**Gate:** after the TruthfulQA hs job, tell me. I'll run a blind manual check of 30 new hs answers against the chosen labels before anything is trained on them further.

**Gate result (2026-10-31): failed on recall.** strict_judge misses 7 of 9 hallucinations in a blind 30-answer hs sample (train + val only); val has 7 positives. Kept as the pre-registered primary and flagged; see truthfulqa_labels.md, "Gate".

**Phase 2b: vote sensitivity run (§2b) (done)**, after the gate, ~10 min relabel + ~20 min training. Validation only now; its test comes in Phase 4.

```bash
qsub -v DATASET=truthfulqa,EXP=hs_prompt,RUN=hs_vote,STAGES="relabel_sets train eval_val",LABEL_SETS="judge=llm_judge bleurt_diff=bleurt_diff vote=vote",EXTRA_OVERRIDES="labels.set=vote labels.method=vote" run_experiment.pbs
```

`relabel_sets` writes judge and bleurt_diff on the hs answers, then vote from those plus the strict_judge set the Phase 2 job wrote; the job fails loudly if strict_judge is missing.

**Phase 3: architecture inside the hs setting.** Training only, ~25–40 min per job for D, ~1–2 h for G (micro-batches), ~0.1 GB per job. **One job at a time**, in this order. TruthfulQA needs the label override, because `hs_prompt.yaml` defaults TruthfulQA to `judge`.

```bash
TQA_LABELS="labels.set=strict_judge labels.method=strict_judge"
ARCH_D="model.share_weights=true model.residual=identity model.la2_hidden=32 model.mlp_hidden=16"
ARCH_G="model.heads=4 model.head_dim=256 model.head_reduce=mean train.batch_size=4 train.grad_accum_steps=4"   # 4 x 4 = 16 per step: memory only, run_log.md row 22r
# done before the GPU policy: truthfulqa hs_archD (40653), truthfulqa hs_archG (40682), sciq hs_archD (40683)
# submitted 2026-11-02 as one chain under the policy (each waits for the previous one: -W depend=afterany):
qsub -v DATASET=sciq,EXP=hs_prompt,RUN=hs_archG,STAGES="train eval_val",EXTRA_OVERRIDES="$ARCH_G" run_experiment.pbs
qsub -v DATASET=triviaqa,EXP=hs_prompt,RUN=hs_archD,STAGES="train eval_val",EXTRA_OVERRIDES="$ARCH_D" run_experiment.pbs
qsub -v DATASET=triviaqa,EXP=hs_prompt,RUN=hs_archG,STAGES="train eval_val",EXTRA_OVERRIDES="$ARCH_G" run_experiment.pbs
# then (A = hs listed first: it is the tie reference)
for D in truthfulqa sciq triviaqa; do python scripts/select_on_val.py --dataset $D --exps hs_prompt hs_prompt hs_prompt --runs hs hs_archD hs_archG; done
```

`select_on_val.py` (fixed 2026-11-01) applies the §2 tie rule and prints each winner's test command with its architecture, label and micro-batch overrides, rebuilt from the run's saved config.

**Status (2026-11-02):**

| Dataset | A (hs) | D | G | Phase 3 outcome |
|---|---|---|---|---|
| TruthfulQA | 0.916 ± 0.013 | 0.923 ± 0.017 (40653) | 0.921 ± 0.012 (40682, 4 × 4) | **done: A kept** (best is D, +0.007 ≤ one std 0.017) |
| SciQ | 0.685 ± 0.024 | 0.709 ± 0.026 (40683) | 0.732 ± 0.025 (40940) | **done: G** (+0.047 > one std 0.0246); flagged, §3 |
| TriviaQA | 0.7465 ± 0.0107 | 0.750 ± 0.016 (40941) | 0.744 ± 0.010 (40967) | **done: A kept** (D +0.0037 ≤ 0.0159) |

Run log rows 21–26. The first G attempt (40654) failed with OOM at batch 16; the 4 × 4 rerun (40682) fit.

D won nowhere, so the Eq. 5 W flag on D doesn't apply. SciQ's D-vs-A near-tie no longer matters: G clears one std on its own.

**Flag:** TruthfulQA validation has 7 positives under strict_judge, so its architecture comparison is very noisy; the tie rule will usually keep A.

**Phase 4: test once (§3 filled 2026-11-02).** ~15 min per job, < 0.1 GB in total, no feature extraction (7.6 GB free on 2026-11-02 is enough).

**Each configuration's test split is scored once only.** Don't resubmit a test job that finished, whatever its numbers. A job that failed before writing its test predictions can be rerun, because no score was seen.

One chain, one job at a time, no device variables (the fixed slice comes from `pbs_gpu_policy.sh`). Commands are the ones `select_on_val.py` printed, plus the extra test pool (`xtest_gen eval_xtest`) for TriviaQA and SciQ. SciQ goes last, so the §3 flag can still be reversed before it runs.

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
J1=$(qsub -v DATASET=truthfulqa,EXP=hs_prompt,RUN=hs,EXTRA_OVERRIDES="labels.set=strict_judge labels.method=strict_judge",STAGES=eval_test run_experiment.pbs)
J2=$(qsub -W depend=afterany:$J1 -v DATASET=truthfulqa,EXP=hs_prompt,RUN=hs_vote,EXTRA_OVERRIDES="labels.set=vote labels.method=vote",STAGES=eval_test run_experiment.pbs)   # sensitivity (§2b), architecture A
J3=$(qsub -W depend=afterany:$J2 -v DATASET=triviaqa,EXP=hs_prompt,RUN=hs,STAGES="eval_test xtest_gen eval_xtest" run_experiment.pbs)
J4=$(qsub -W depend=afterany:$J3 -v DATASET=halueval,EXP=baseline,STAGES="xtest_gen eval_xtest" run_experiment.pbs)   # final = baseline (tested 0.977); only its extra pool is new
J5=$(qsub -W depend=afterany:$J4 -v DATASET=sciq,EXP=hs_prompt,RUN=hs_archG,EXTRA_OVERRIDES="model.head_dim=256 model.head_reduce=mean train.batch_size=4 train.grad_accum_steps=4",STAGES="eval_test xtest_gen eval_xtest" run_experiment.pbs)   # flagged, §3
echo "$J1 $J2 $J3 $J4 $J5"
# after J5 has finished (CPU only):
python scripts/aggregate_results.py      # -> results/final_table.md (+ SENSITIVITY table)
```

If SciQ = A is chosen instead (§3), replace J5 with `RUN=hs` and no `EXTRA_OVERRIDES`, and set `sciq.new_final: hs` in `configs/final_runs.yaml`, **before** J5 starts.

TruthfulQA has no extra test questions (all 817 are used), so its 95% CI comes from bootstrap only.

**Phase 5 (optional).**

```bash
# cross-dataset generalisation (Fig. 6) for the final setting:
qsub -v DATASET=sciq,EXP=hs_prompt,RUN=<RUN>,STAGES=cross_all,CROSS_TARGETS="truthfulqa triviaqa" run_experiment.pbs
# model-version control (docs/model_version.md):
python scripts/download_models.py --presets mistral-7b-instruct-v0.1
qsub -v DATASET=sciq,EXP=hs_prompt,LLM=mistral-7b-instruct-v0.1 run_experiment.pbs
```
