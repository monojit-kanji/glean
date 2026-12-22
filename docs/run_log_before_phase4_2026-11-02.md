# Run log: every configuration evaluated on validation

**Scope:** one row per configuration that reached `eval_val` or `eval_test`, including those that did worse or were rejected, so the number of tries is visible.

**Metric:** validation AUROC, mean ± std over seeds 0–4.

**Columns:**
- **Answers:** the answer cache.
- **Labels:** the label set.
- **Test?:** whether the test split was ever scored for this configuration.

**Rule:** validation AUROCs are comparable only within the same answers + labels. Across those, the choice is by evidence (docs/final_config.md).

## Tries so far (2026-10-29 / 30)

| # | Date | Dataset | Run | Answers | Labels | Change | Val AUROC | Test? | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 10-29 | TruthfulQA | tracklgd | long chat | generation (ROUGE diff) | paper-literal baseline | 0.717 ± 0.006 | yes: 0.641 ± 0.019 | baseline row |
| 2 | 10-29 | TriviaQA | tracklgd | long chat | generation | baseline | 0.785 ± 0.020 * | yes: 0.868 ± 0.030 | baseline row |
| 3 | 10-29 | SciQ | tracklgd | long chat | generation | baseline | 0.692 ± 0.034 | yes: 0.736 ± 0.014 | baseline row |
| 4 | 10-29 | HaluEval | tracklgd | provided | provided | baseline | 0.999 ± 0.000 | yes: 0.977 ± 0.003 | baseline = final row |
| 5 | 10-29 | TruthfulQA | lam001 | long chat | generation | entropy λ = 0.01 | 0.706 ± 0.003 | no | worse than #1, rejected |
| 6 | 10-29 | SciQ | lam001 | long chat | generation | entropy λ = 0.01 | 0.691 ± 0.004 | no | no gain over #3, rejected |
| 7 | 10-29 | TruthfulQA | judge_labels | long chat | judge | Mistral judge labels | 0.756 ± 0.010 | no | labels too lenient on the 30-sample, rejected (not comparable to #1) |
| 8 | 10-29 | SciQ | fuzzy_labels | long chat | fuzzy | fuzzy labels | 0.666 ± 0.039 | no | kept as the label rule (manual error 3.4%), not selected by score |
| 9 | 10-29 | TriviaQA | fuzzy_labels | long chat | fuzzy | fuzzy labels | 0.797 ± 0.011 | no | as #8 |
| 10 | 10-29 | SciQ | short | short chat | fuzzy (generate-time) | short answers | 0.706 ± 0.038 | yes: 0.743 ± 0.008 | previous final |
| 11 | 10-30 | TruthfulQA | short | short chat | judge | short answers | 0.774 ± 0.024 | yes: 0.828 ± 0.013 | previous final |
| 12 | 10-30 | TriviaQA | short | short chat | fuzzy (generate-time) | short answers | 0.777 ± 0.009 | yes: 0.904 ± 0.010 | previous final |

\* TriviaQA #2 was trained before validation-only evaluation existed. Its value is the mean of the five `done.json` best-epoch validation AUROCs (0.796, 0.794, 0.807, 0.777, 0.751).

**Failed attempts (no evaluation, not counted):** 40654 TruthfulQA hs_archG OOM (row 22); 40555 TruthfulQA relabel OOM on a shared slice (generation + features kept); 40556 SciQ stopped at the disk check after generation; 40568 SciQ extract OOM loading the LLM (slice MIG-569925cc shared by 5 other processes).

**Note on #17–19:** on all three datasets the evidence-chosen hs answers give lower validation AUROC than the earlier answer sets. By the rule above this does not reopen the choice (different answers define different tasks), but it means the hs setting is not expected to close the gap.

**Memory change for architecture G (2026-11-01).** This changes how a step is computed, not the model or the training settings.

- **Cause:** G has heads × head_dim = 4 × 256 = 1024 channels on every edge tensor [batch, 32 layers, tokens, 11 edges, heads, head_dim], 4× A and D's 256. With deterministic algorithms on (`src/utils/seed.py`), the backward pass of the neighbour `gather` sorts a full-size int64 index. That most likely explains the single 18.75 GiB allocation (~32 bytes per edge-channel element at ~110 tokens). A and D need a quarter of this.
- **Fix:** `train.batch_size=4 train.grad_accum_steps=4`. Memory scales with the micro-batch, so the peak drops from ~41 GB to about 11–18 GB (below).
- **Why the training is the same:**
  - **Same effective batch:** 16 graphs per optimizer step, the same 36 steps per epoch.
  - **Same graphs per step:** the loader draws the same shuffle order for batch 4 as for batch 16 (checked over 3 epochs with persistent workers), so each optimizer step sees the same 16 graphs.
  - **Same loss:** `src/train.py` now weights each micro-batch by its share of its group, so every step uses the plain mean over its graphs, including the last, smaller group (572 = 35 × 16 + 12; 700 = 43 × 16 + 12). Before, that group would have been scaled to 0.75×. With accumulation = 1 the weight is exactly 1, so A and D are unchanged.
  - **Checked:** in float64 on CPU, the accumulated gradients equal the batch-16 gradients to a relative 1e-7, including the 12-graph group.
  - **Unchanged:** lr, weight decay, scheduler, early stopping, epochs, bf16, seeds and λ.
- **What is not bitwise identical:** dropout masks (the random stream advances per micro-batch) and the summation order in bf16. This is run-to-run noise, not a change of method.
- **Not used:** gradient checkpointing. With one GNN layer, the checkpointed segment is the whole conv, so the backward still rebuilds the same activations and the same transient sort; the peak barely moves. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is already set in `run_experiment.pbs` (it was on during the failed job).

**GPU placement (HPC MIG-usage notice, 2026-11-01/02).**
- **Before:** every job up to 40683 ran on a hand-picked MIG slice. The last two, 40682 (MIG-110b5c2d, GPU 2 device 1) and 40683 (MIG-c747c071, GPU 2 device 0), overlapped from 13:51 to 14:25 on 2026-11-01. Their results (#22r, #23) are kept: the device doesn't change the computation beyond normal GPU nondeterminism. Jobs from #24 on run under the policy below. The PBS scripts overwrote `CUDA_VISIBLE_DEVICES` with a per-job `MIG_UUID`, and up to two jobs ran at once on different slices. That was the cause of the notice: processes on several MIG slices at once.
- **What the cluster does:** diagnostic job 40910 and `pbsnodes` show it is one node; PBS only counts `ngpus`, assigns no device, and leaves `CUDA_VISIBLE_DEVICES` unset.
- **Policy from 2026-11-02:** one fixed slice (`MIG-c747c071-8b61-5993-a5e0-33f4b566bd6e`, defined only in `pbs_gpu_policy.sh`), one TrackLGD job at a time. Enforced at job start by a qstat check and an exclusive lock. The short-lived 2026-11-01 version ("use the PBS-assigned GPU") would have refused every job here; no job ran under it.
- **Results:** unaffected. The device doesn't change the computation beyond normal GPU nondeterminism.

**Totals so far:**
- **22 configurations** evaluated on validation (2026-11-02): the 12 in the first table, plus #17, #18, #19, #20b, #21, #22r and #23–#26 in the second. Phase 3 is complete.
- **7 test evaluations:** 4 baseline + 3 previous final. Each configuration's test split was scored once (Phase A only added metrics to the same test predictions).
- **Planned but never run:** λ = 0.1, λ = 0, entnorm, short_greedy, large_pool, judge labels on SciQ.

## Planned next (docs/final_config.md)

Every one of these gets a row here when its result is pasted back:

| # | Dataset | Run | Answers | Labels | Change | Val AUROC | Test? | Outcome |
|---|---|---|---|---|---|---|---|---|
| 13 | TruthfulQA | (relabel only, job 40494) | short chat | strict_judge / bleurt / bleurt_diff / vote | labelers scored on the manual 40-sample, no training | – | no | **strict_judge chosen** (0/40 errors; flagged: misses 7/9 on the 30-sample) |
| 14 | SciQ | (answers only, job 40495) | support passage | fuzzy | class balance only | – | no | 10.5% hallucinations (test 18/132); not a candidate |
| 15 | SciQ | (answers only, job 40553) | multiple choice | mc_match | class balance only | – | no | 21.0% (test 33/117); not a candidate |
| 16 | SciQ | (answers only, job 40554) | 10-shot | fuzzy | class balance only | – | no | 34.9% (test 58/92), median 2 words; recorded, not adopted |
| 17 | TruthfulQA | hs (jobs 40555 gen+features, 40559 relabel+train) | HaloScope plain prompt | strict_judge | evidence-based prompt | 0.916 ± 0.013 (val: 7 positives / 123) | no | **gate failed on recall** (strict_judge misses 7/9 on the hs gate sample); kept as pre-registered primary, flagged |
| 18 | SciQ | hs (job 40580; generation in 40556) | HaloScope plain prompt | fuzzy (generate-time) | evidence-based prompt | 0.685 ± 0.024 (val 53/150 positives) | no | evidence-chosen answers; **below** short (#10, 0.706) and long (#3, 0.692), not comparable by rule (different answers) |
| 19 | TriviaQA | hs (job 40581) | HaloScope plain prompt | fuzzy (generate-time; manual check 2/30 errors) | evidence-based prompt | 0.747 ± 0.011 (val 45/150) | no | as #18; **below** short (#12, 0.777) and fuzzy long (#9, 0.797) |
| 20 | HaluEval | – | provided answers | provided | prompt irrelevant for provided answers | – | – | no hs run needed: final = baseline #4 (final_config.md §3) |
| 20b | TruthfulQA | hs_vote (job 40639) | HaloScope plain prompt | vote (on hs answers) | **pre-declared sensitivity** (§2b), architecture A | 0.776 ± 0.023 (val 18/123) | Phase 4, once | reported separately; not a candidate; not comparable to #17 |
| 21 | TruthfulQA | hs_archD (job 40653) | HaloScope plain prompt | strict_judge | 86K reading (shared W_src/W_dst, identity residual, LA2 32, MLP 16; **drops Eq. 5's W**) | 0.923 ± 0.017 (seeds 0.948 / 0.895 / 0.930 / 0.918 / 0.926) | no | +0.007 over A (#17), within one std (0.017): **tie, A kept** by the §2 rule |
| 22 | TruthfulQA | hs_archG (job 40654) | as #17 | strict_judge | ÷10 reading (4 heads × 256, mean) | – | no | **failed**: CUDA OOM in the first backward (batch 16 needs ~41 GB); rerun with micro-batches, see below |
| 22r | TruthfulQA | hs_archG (job 40682, 2026-11-01, before the GPU policy) | as #17 | strict_judge | as #22; **memory setting only:** batch 4 × 4 accumulation steps = 16 per optimizer step (confirmed in seed0/config.json); 1830.5K params | 0.921 ± 0.012 (seeds 0.914 / 0.922 / 0.938 / 0.929 / 0.902) | no | +0.005 over A (#17), within one std (0.013): **tie**. TruthfulQA complete: best is D (#21, +0.007 ≤ 0.017), so **A is kept** |
| 23 | SciQ | hs_archD (job 40683, 2026-11-01, before the GPU policy) | as #18 | fuzzy | as #21 | 0.709 ± 0.026 (seeds 0.750 / 0.679 / 0.727 / 0.687 / 0.705) | no | +0.0245 over A (#18, 0.685 ± 0.024), within one std (0.026): **tie so far, by a small margin**; pending G (#24) |
| 24 | SciQ | hs_archG (job 40940, fixed slice, chained) | as #18 | fuzzy | as #22r (4 × 4); 1830.5K params | 0.732 ± 0.025 | Phase 4, once | +0.047 over A (#18, 0.685 ± 0.024), more than one std (0.0246): **G wins on SciQ** (select_on_val, 2026-11-02). **Flagged:** only dataset where A loses; G averages heads where Eq. 5 concatenates (final_config.md §3) |
| 25 | TriviaQA | hs_archD (job 40941, fixed slice, chained) | as #19 | fuzzy | as #21 | 0.750 ± 0.016 | no | +0.0037 over A (#19, 0.7465 ± 0.0107), within one std (0.0159): tie |
| 26 | TriviaQA | hs_archG (job 40967, fixed slice, chained) | as #19 | fuzzy | as #22r (4 × 4) | 0.744 ± 0.010 | no | below A: **A kept** for TriviaQA |
