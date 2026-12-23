# Disk audit of everything owned on /Data4 (2026-12-23, read-only; NOTHING deleted)

Measured with `du -sB1` (GB = 10^9 B) on 2026-12-23 ~22:45 IST. /Data4: 3.78 TB, 99% used, ≈ 62.1 GB free and falling (shared).
No file of yours exists on /Data4 outside /Data4/da_25201811 (`find /Data4 -maxdepth 2 -user da_25201811`).

**Classes.** *E1*: read or written by a §32 step. *Published*: a reported or frozen result was computed from it (re-scoring or
re-training would need it); cache rows follow docs/cache_audit_2026-12-22.md (inbound links, reader runs, results files) — to be
checked against the v3 manuscript once uploaded. *Re-creatable*: can be fetched or rebuilt exactly with no seal access and no
results file depends on it alone. *Scratch*: temporary or superseded.

**E1 caveat (§32.1):** the exclusion step reads `generations.jsonl` and `split.json` of EVERY `cache/*/triviaqa/` folder (30 folders,
marked T below). Deleting any of those metadata files before §32.1 runs would change the excluded set.

## Summary

| Class | Item | GB |
|---|---|---|
| E1 | cache: mistral __mllm, __mllm5k, __mllm5kadd | 80.85 |
| E1 | hf_cache Mistral-7B-Instruct-v0.2 @ 63a8b081895390a26e140280378bc85ec8bce07a | 14.49 |
| E1 | CASE_STUDY/datasets/Trivia dataset/trivia rc/qa (§32.1 source) | 0.60 |
| E1 | outputs/mistral-7b-instruct/triviaqa/{mllm_g5k, mllm_probes5k, mllm_r} (checkpoints, guard config) | 0.08 |
| E1 | ~/.conda/envs (tracklgd env) | 6.18 |
| E1 | TrackLGD data/, src/, configs/, scripts/, docs/, .git | 0.20 |
| published | cache: 45 other folders (7 sealed) | 413.91 |
| published | outputs/ (rest), outputs_la2_20261211, outputs_e3_20261223 | 11.14 |
| published | CASE_STUDY other datasets (HaluEval, SciQ, TruthfulQA, RAGTruth, generation) | 0.07 |
| re-creatable | hf_cache Llama-2-13B-chat, Llama-2-7B-chat, Qwen2-7B-Instruct, BLEURT-20 (pinned revisions verified on the Hub) | 57.06 |
| re-creatable | TriviaQA download parts not read by any code: trivia rc/evidence 5.10, triviaqa-rc.tar.gz 2.67, triviaqa-unfiltered 3.00 + .tar.gz 0.63 | 11.40 |
| re-creatable | ~/.vscode-server (reinstalled by the editor; in use now) | 5.46 |
| re-creatable | ~/.conda/pkgs, ~/.claude, ~/.codex, ~/.copilot, ~/.cache (tool state) | 0.30 |
| re-creatable | cache: 3 SciQ metadata-only folders | 0.00 |
| scratch | outputs/_failed_nan_A16f (failed A16f run, kept as a record) | 0.06 |
| scratch | home *.tgz snapshots (glean_project_1211 0.113, tracklgd_backup_1120, tracklgd_results_1124) and chain*/check*.sh/logs | 0.12 |
| scratch | TrackLGD root PBS .o logs, outputs_e3_20261223/_test_tmp, _tmp | 0.00 |
| not classified | M.Tech Project/NLP (data/archives, literature; not read by any code) | 0.68 |

**E1** 102.40 GB, **published** 425.12 GB, **re-creatable** 74.22 GB, **scratch** 0.18 GB, **not classified** 0.68 GB; **total** 602.59 GB (`du -sB1 /Data4/da_25201811`: 602.58 GB; rows are rounded).

## hf_cache models not used by E1

| Model | Snapshot revision (refs/main) | GB | Hub check 2026-12-23 | Needed for |
|---|---|---|---|---|
| meta-llama/Llama-2-13b-chat-hf | `a2cb7a712bb6e5e736ca7f8cd98167f81a0b5bd8` | 26.03 | revision resolves; gated (manual); saved token authorised | §25b/§25c CWSE-13B results |
| Qwen/Qwen2-7B-Instruct | `f2826a00ceef68f0f2b946d945ecc0477ce4450c` | 15.24 | revision resolves; not gated | §20 multi-LLM results |
| meta-llama/Llama-2-7b-chat-hf | `f5db02db724555f92da89c216ac04704f23d4590` | 13.48 | revision resolves; gated (manual); saved token authorised | §20 multi-LLM, CWSE-7B, NQ26 results |
| lucadiliello/BLEURT-20 | `e22b9eb071dcb939da9fff08b20a7e746c72a830` | 2.31 | revision resolves; not gated | BLEURT labels (TruthfulQA / HaloScope rule); not the TriviaQA rule |

Reachability (this node, `master`): DNS resolves; `HEAD https://huggingface.co` 200 in 0.10 s; `GET /api/models/<repo>/revision/<sha>`
200 for all four (1–19 KB each, the returned sha equals the cached one); `config.json` metadata (HEAD, no body) with the saved token:
authorised for both Llama-2 and Mistral; without a token 401 for Llama-2. Nothing was downloaded into hf_cache (a throw-away HF_HOME
was named and never created).

## cache/ per folder

| Class | Folder | GB | real features GB | T | Why | Re-creation |
|---|---|---|---|---|---|---|
| E1 | mistral-7b-instruct__mllm | 76.05 | 73.65 | T | R-5k view: the §20 FULL 1,500 (1,200 train + 300 val); val for every method; §32.6 latency on the 300 val | features re-extractable from stored answers (GPU) |
| published | llama2-7b-chat__mllm | 68.25 | 65.85 | T | results: final_config_mllm.json; inbound links: mllm5k (1,500); mllm400 (1,410) | features re-extractable from stored answers (GPU) |
| published | qwen2-7b-instruct__mllm | 56.71 | 54.88 | T | results: final_config_mllm.json; inbound links: mllm5k (1,500); mllm400 (1,410) | features re-extractable from stored answers (GPU) |
| published | mistral-7b-instruct__short | 47.58 | 46.10 | T | results: check_certainty.json, check_certainty.md, cwse13b_config_snapshot.json, final_config.md, final_config_a15.md, final_config_a16.json +11 more; inbound links: short_a15 (850) | features re-extractable from stored answers (GPU) |
| published | mistral-7b-instruct__short_a17 | 38.45 | 38.44 |  | results: a20_a17_hashes_after.json, a20_a17_hashes_before.json, label_sensitivity_sciq.json, label_sensitivity_sciq.md; inbound links: short_a17_7k5 (8,500); short_a20_6k5v2 (7,500); short_a20_6k5 (7,500); short_a17_5k (6,000) | features re-extractable from stored answers (GPU) |
| published | mistral-7b-instruct__mllm_sealed | 20.62 | 19.96 | T | SEALED; results: final_config_mllm.json, final_results_mllm5k.json | sealed: re-extraction = new seal access |
| published | llama2-7b-chat__mllm_sealed | 18.72 | 18.06 | T | SEALED; results: final_config_mllm.json, final_results_mllm5k.json | sealed: re-extraction = new seal access |
| published | mistral-7b-instruct__short_a20_6k5full | 16.13 | 16.13 |  | results: final_config_a20.json, final_config_a20.md | features re-extractable from stored answers (GPU) |
| published | llama2-13b-chat__cwse13b | 15.84 | 11.57 | T | results: cwse13b_comparison.json, cwse13b_squad_comparison.json, selective_answering.json, svamp_posthoc.json | features re-extractable from stored answers (GPU) |
| published | qwen2-7b-instruct__mllm_sealed | 15.56 | 15.06 | T | SEALED; results: final_config_mllm.json, final_results_mllm5k.json | sealed: re-extraction = new seal access |
| published | llama2-7b-chat__nq26add | 15.54 | 13.55 |  | ; inbound links: nq26 (3,800) | features re-extractable from stored answers (GPU) |
| published | llama2-7b-chat__cwse7r | 14.42 | 12.47 |  | results: nq26_comparison.json, nq26_frozen_files.json; inbound links: nq26 (1,500) | features re-extractable from stored answers (GPU) |
| published | mistral-7b-instruct__short_a16_40k | 11.21 | 0.17 | T | results: check_certainty.json, check_certainty.md, final_config_a16.json, final_config_a16.md, final_config_a19.json, final_config_a20.json +1 more | no real feature files |
| published | llama2-7b-chat__cwse7r_sealed | 11.12 | 9.70 |  | SEALED; results: nq26_comparison.json, nq26_frozen_files.json | sealed: re-extraction = new seal access |
| published | llama2-13b-chat__cwse13b_sealed | 11.01 | 8.39 | T | SEALED; results: cwse13b_comparison.json, cwse13b_squad_comparison.json, selective_answering.json, svamp_posthoc.json | sealed: re-extraction = new seal access |
| published | mistral-7b-instruct__short_a16 | 8.45 | 8.41 | T | ; inbound links: short_a16_40k (42,000); short_a16_20k (22,000); short_a16_10k (12,000) | features re-extractable from stored answers (GPU) |
| published | mistral-7b-instruct__short_a16_20k | 5.87 | 0.09 | T | results: final_config_a16.json, final_config_a16.md, final_config_a19.json | no real feature files |
| published | llama2-7b-chat__nq26_sealed | 5.09 | 4.46 |  | SEALED; results: nq26_comparison.json, nq26_frozen_files.json | sealed: re-extraction = new seal access |
| published | mistral-7b-instruct__short_a16_10k | 3.20 | 0.05 | T | results: final_config_a16.json, final_config_a16.md | no real feature files |
| published | mistral-7b-instruct__short_a15 | 3.10 | 0.02 | T | results: final_config_a15.md, final_config_a16.json, final_config_a16.md | no real feature files |
| E1 | mistral-7b-instruct__mllm5k | 2.80 | 0.02 | T | GLEAN-5k / SAPLMA-5k val view (val links into __mllm) and pooled states (plus/) | no real feature files |
| published | llama2-7b-chat__mllm5k | 2.80 | 0.02 | T | results: final_results_mllm5k.json | no real feature files |
| published | llama2-7b-chat__nq26 | 2.80 | 0.02 |  | results: nq26_comparison.json | no real feature files |
| published | mistral-7b-instruct__short_pool5k | 2.63 | 0.00 | T | ; inbound links: short_a15 (5,000) | no real feature files |
| published | mistral-7b-instruct__short_a17_7k5 | 2.27 | 0.04 |  | results: a20_a17_hashes_after.json, a20_a17_hashes_before.json, check_certainty.json, check_certainty.md, final_config_a17.json, final_config_a17.md +6 more | no real feature files |
| published | qwen2-7b-instruct__mllm5k | 2.15 | 0.02 | T | results: final_results_mllm5k.json | no real feature files |
| E1 | mistral-7b-instruct__mllm5kadd | 1.99 | 0.00 | T | generations.jsonl of the 3,800 = source of the new full-sequence training records (features already deleted) | no real feature files |
| published | llama2-7b-chat__mllm5kadd | 1.99 | 0.00 | T | ; inbound links: mllm5k (3,800) | no real feature files |
| published | llama2-7b-chat__cwse | 1.94 | 0.00 |  | §25 CWSE comparison runs (6 readers; docs/cwse_comparison.json); pooled states in plus/ | no real feature files |
| published | mistral-7b-instruct__short_a17_5k | 1.60 | 0.02 |  | results: a20_a17_hashes_after.json, a20_a17_hashes_before.json, final_config_a17.json, final_config_a17.md, final_config_a20.json, final_config_a20.md | no real feature files |
| published | qwen2-7b-instruct__mllm5kadd | 1.53 | 0.00 | T | ; inbound links: mllm5k (3,800) | no real feature files |
| published | mistral-7b-instruct__hs | 1.48 | 0.00 | T | results: final_config.md, final_config_plus.md, label_check_triviaqa_hs.md, results/all_results.csv, results/all_results.md | no real feature files |
| published | llama2-7b-chat__cwse_sealed | 1.42 | 0.00 |  | SEALED; §25 CWSE comparison sealed answers / pooled states | sealed: re-extraction = new seal access |
| published | mistral-7b-instruct__short_fresh | 1.05 | 0.00 | T | results: check_certainty.json, check_certainty.md, final_config_a15.md, final_config_a17.json, final_config_a17.md, final_config_a19.json +3 more | no real feature files |
| published | mistral-7b-instruct | 0.53 | 0.00 | T | results: check_certainty.json, check_certainty.md, colon_robustness.json, cwse13b_config_snapshot.json, filler_robustness.json, filler_robustness.md +22 more | no real feature files |
| published | mistral-7b-instruct__short_fresh_a20 | 0.53 | 0.00 |  | results: final_config_a15.md, final_config_a17.json, final_config_a17.md, final_config_a20.json, final_config_a20.md, final_config_plus.md | no real feature files |
| published | mistral-7b-instruct__short_fresh_a17 | 0.53 | 0.00 |  | results: check_certainty.json, check_certainty.md, final_config_a15.md, final_config_a17.json, final_config_a17.md, final_config_a19.json +3 more | no real feature files |
| published | mistral-7b-instruct__fresh | 0.52 | 0.00 |  | results: final_config_plus.md | no real feature files |
| published | mistral-7b-instruct__short_fresh2 | 0.52 | 0.00 | T | results: final_config_a15.md, final_config_a16.json, final_config_a16.md, final_config_a17.json, final_config_a17.md, final_config_a20.json +2 more | no real feature files |
| published | mistral-7b-instruct__short_fresh3 | 0.52 | 0.00 | T | results: check_certainty.json, check_certainty.md, final_config_a15.md, final_config_a16.json, final_config_a16.md, final_config_a20.json +1 more | no real feature files |
| published | mistral-7b-instruct__short_a20_6k5v2 | 0.12 | 0.11 |  | results: final_config_a20.json, final_config_a20.md | no real feature files |
| published | mistral-7b-instruct__short_a20_6k5 | 0.03 | 0.03 |  | results: final_config_a20.json, final_config_a20.md | no real feature files |
| published | mistral-7b-instruct__short_a20_v2s | 0.01 | 0.00 |  | ; inbound links: short_a20_6k5v2 (19,500) | no real feature files |
| published | mistral-7b-instruct__mllm400 | 0.01 | 0.01 | T | results: final_config_mllm.json | no real feature files |
| published | llama2-7b-chat__mllm400 | 0.01 | 0.01 | T | results: final_config_mllm.json | no real feature files |
| published | qwen2-7b-instruct__mllm400 | 0.01 | 0.01 | T | results: final_config_mllm.json | no real feature files |
| published | mistral-7b-instruct__hs_xtest | 0.00 | 0.00 | T | results: final_config.md, final_config_plus.md, label_check_triviaqa_hs.md, results/all_results.csv, results/all_results.md | no real feature files |
| re-creatable | mistral-7b-instruct__sciq_support | 0.00 | 0.00 |  | no results file, no reader run, no inbound link; metadata only (generations, labels, split) | no real feature files |
| re-creatable | mistral-7b-instruct__sciq_mc | 0.00 | 0.00 |  | no results file, no reader run, no inbound link; metadata only (generations, labels, split) | no real feature files |
| published | mistral-7b-instruct__xtest | 0.00 | 0.00 |  | results: final_config.md, results/all_results.csv, results/all_results.md | no real feature files |
| re-creatable | mistral-7b-instruct__sciq_fewshot | 0.00 | 0.00 |  | no results file, no reader run, no inbound link; metadata only (generations, labels, split) | no real feature files |
