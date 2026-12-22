# DRAFT registry entries §31 (E3) and §32 (E1) — for the user to review and commit into docs/beat_plan.md

Drafted 2026-12-22 23:35 IST by the user's instruction. No §31/§32 code has been written and no §31/§32 run, answer, feature or
test-ID file exists. Nothing is trained or generated until the user confirms the commit hash of this entry.

**State when drafted (checked 2026-12-22 23:30 IST, read-only):**
- docs/fresh_test_ids/access_log.jsonl: 245 lines, the last on 2026-11-30 17:06 (svamp cwse7r_eq28). No TriviaQA line after §22.
- Free disk: /Data4 22 GB (100% used); /Data1 is not writable by this user; /Data2 11 GB; /Data3 6.5 GB.
- The project directory is not a git repository (`git rev-parse` fails). See open question Q1.

---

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
