### 32.1a AMENDMENT (recorded 2026-12-23 23:34 IST by the user's instruction, after the §32 code commit 971add4 and the id draw, BEFORE any test answer is generated)

1. **Test-ID file SHA-256 (the §32.1 placeholders):** `triviaqa_e1_ids.txt sha256 = 73191d1d6e01bf7d92b07197a10ac1a21faccd4543b6d823ab560edd8ae9d2f1`;
   `ids_sha256 = 796b46996f01c2395b3dac8ee551fbfbdddbd57cc2f91d785f337a33b92b5bd4`. Excluded-id set sha256 `4c7423c8e38ff06a018b701c88bf2c2ad54bf0a3535b3996f0d5aad772a5f129`, n_excluded 52,847 (84 sources), n_candidates 33,634, excluded ids without any text 0; triviaqa_e1.json sha256 `ccc12b1e5f8301d778cb74f5f6e91da67c7a30610e45628cf04eebef80c34b82`
   (docs/fresh_test_ids/triviaqa_e1.json; drawn by `python -m src.plus.e1 ids`, re-derived by `ids --check`). Every later
   §32 step refuses unless this amendment, with both hashes, and the two seal files are committed unchanged at HEAD.
   **Exclusion by normalised text as well as by id (§32.1).** A candidate is removed if its id is excluded, or if its
   normalised question text equals:
   - the text of any excluded id, looked up in the four rc files; or
   - any question text stored in a scanned pool or cache.

   So a question seen before under a different TriviaQA id cannot enter the test. On 2026-12-23 (scan only, no draw), all
   52,847 excluded ids had their text in the rc files (0 without any text); the scanned sources store 52,819 distinct texts.
   The ids_cmd record reports `n_excluded_ids_without_text`.

2. **Building the test without opening the seal (user's decision, 2026-12-23).**
   - `src.plus.e1 test_questions` reads the 1,000 question records by id from the four rc files of §32.1, without
     protocol.require_unsealed.
   - The steps that then process them are `test_gen`, `extract test_full`, `extract test_answer`, `test_pooled` and
     `check_compact`.
   - Each step appends one line to **docs/fresh_test_ids/e1_build_log.jsonl**: time, PBS job, step, commit, n, the
     empty-answer count, file sha256s, wall time and the disk check. Nothing is written to access_log.jsonl.
   - No step reads, prints or logs a label or a label rate of the test:
     - the generator's label-count lines are dropped from its log file and from the job log;
     - the empty-answer count reads only the answers;
     - the §32.3 compact check compares every tensor and position, but not the label field.
   - access_log.jsonl is touched only at the single scoring step (`src.plus.e1 score`), one line per method, so 245 → 248.
     Any other count stops the scoring before the next method.
   - The fresh set "e1" exists only inside the §32 module (`src.plus.e1.register`). Without it, every reader refuses before
     anything is opened or logged.

3. **Settings, made explicit (no change to §32.2–§32.4).**
   - **Generation and extraction:** the §20/§21/§22 overrides (generation.batch_size=64, llm.offload_gpu_gib=8,
     llm.offload_skip_if_free_gib=1000), with features.min_free_disk_gb=10 (§32.3a.2).
   - **Caches:**
     - test answer-only records and pooled states: cache/mistral-7b-instruct__mllm5k_e1;
     - test full-sequence records: __mllm5kfull_e1. These are the names config.fresh_overrides gives for the cache tags
       mllm5k and mllm5kfull;
     - full-sequence training records: __mllm5kaddfull (generations and split byte-copied from __mllm5kadd, no
       regeneration);
     - the 5k R view: __mllm5kfull (the split of __mllm5k; full-sequence records only).
   - **Runs:** the R-5k run is `mllm_r5k`. SAPLMA-5k is the method `saplma` of `mllm_probes5k/plus_probes` only.

4. **§32.6 timing on validation only (user's decision, 2026-12-23).** The scoring time per answer is measured on the 300
   validation answers, not the test, so the test is processed exactly once per method.
   - Batch sizes 1 and 8 (the eval batch size), seed-0 checkpoint of each run.
   - GLEAN-5k is timed on compact records of the 300, written by compact_record into a scratch folder that is removed
     afterwards. R-5k is timed on the §20 full-sequence records.
   - The end-to-end timing is also on the 300 validation answers (§32.5 approval). The LLM is offloaded only if the slice is
     short of memory, and the actual placement is recorded.
   - The end-to-end timing loads the LLM once in one job. GLEAN-5k and R-5k use the same placement, recorded once
     (`end_to_end_llm`) and re-checked after both are timed.
   - GLEAN-5k training time and peak memory come from the §31-A V1 run, an exact re-run of mllm_g5k (every seed equal).

5. **R-5k validation results (user's decision, 2026-12-23).** They affect no decision. A rerun is allowed only for a
   technical failure (crash, NaN, out of memory). The reason is logged in outputs_e1/steps.jsonl, in the seed's resources
   record and in docs/final_config_e1.md. This rule is logged in docs/run_log.md at STOP 4.

6. **Bootstrap generators (§32.5; B = 10,000, seed 0).**
   - Question draws: SeedSequence([0, 32, 0]).
   - Seed draws: SeedSequence([0, 32, k]), with k = 1 for GLEAN-5k, 2 for R-5k and 3 for SAPLMA-5k.
   - Both are implemented in scripts/e1_table.py, which is frozen in docs/final_config_e1.md.

7. **Order (§32.3a, with the user's change of 2026-12-23).** Step 5 (the full-sequence training records) is immediately
   preceded by the manifest and deletion of the hf_cache snapshots of Llama-2-13b-chat-hf and Qwen2-7B-Instruct
   (scripts/hf_manifest.py → docs/hf_manifest_<date>.json; every snapshot file and blob with path, bytes, sha256 and
   revision). Nothing else is deleted.

8. **Scoring rehearsal (user's decision, 2026-12-23), a step of its own after the freeze.**
   - **Command and timing:** `python -m src.plus.e1 score --rehearse` (GPU; qsub `STAGE=rehearse`). It runs after
     docs/final_config_e1.md is committed (step 8) and must PASS before STOP 6.
   - **What it runs:** the identical scoring code path, score_jobs with only the fresh-set name changed to `e1rehearse`, for
     all three methods, on the 300 validation answers. Those answers are built like the test caches:
     - `__mllm5k_e1rehearse`: compact_record of the §20 full-sequence records, and the 5k view's pooled-state rows and
       signals;
     - `__mllm5kfull_e1rehearse`: the same full-sequence records, symlinked.

     Each has split = all 'test', in the validation order.
   - **Its own seal:** a seal file, an UNSEAL line and an access log in outputs_e1/rehearsal/seal. In that process only,
     protocol.SEAL_DIR points there, and the rehearsal access log must get exactly one line per method.
   - **What it must not touch:** docs/fresh_test_ids/ (access_log.jsonl included), the e1 test caches and the e1 output
     folders are checked byte-for-byte unchanged before and after.
   - **Pass rule:** for every method and seed, the AUROC of the rehearsal predictions equals the stored validation AUROC
     (|Δ| ≤ 1e-4), and every probability agrees within 5e-4. The stored values are eval/triviaqa/val_predictions.csv of
     mllm_g5k and mllm_r5k, and plus_probes/val_predictions.csv of mllm_probes5k.
   - **Result:** recorded in outputs_e1/steps.jsonl with the sha256 of the frozen file. `score` refuses unless the last
     rehearsal PASSED on the same frozen file. A FAIL stops §32 before any test opening, and is reported to the user.
