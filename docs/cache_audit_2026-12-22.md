# Read-only audit of cache/ (2026-12-22, for the user's disk decision; NOTHING was deleted or moved)

Scanned: 156,340 symlinks under cache/, outputs/, outputs_la2_20261211/; every outputs*/**/config.json (cache_tag) and every outputs*/** .json/.log naming `cache/<folder>/` (readers, incl. sealed scoring); 77 results / frozen-config files (docs/*.json, docs/final_*, *comparison*, la2_sweep, selective_answering, check_certainty, *robustness*, svamp_posthoc, label_*, mllm_validation_*, results/*). Script: /tmp/claude-1230/s/819783739013/scratchpad/cache_audit.py; raw output docs/cache_audit_2026-12-22.json.

**Columns.** *features GiB*: real feature files only (symlinks are not counted). *gen/lab/split*: generations.jsonl / labels (labels/ or labels in index.json) / split.json per dataset; Y/Y/Y = the features can be re-extracted from the stored answers (GPU time; for a SEALED folder, re-extraction is a new seal access). *inbound*: symlinks from OTHER cache folders (count); *broken*: inbound links whose target file no longer exists (features deleted earlier). *readers*: runs that read it. *results*: results / frozen-config files that depend on it (folder named, or a reader run named with its LLM).

**Verdict key.** KEEP-links: deleting breaks symlinks of another cache folder. KEEP-results: a reported result was computed from it (numbers stay valid, but re-scoring/retraining would need re-extraction). DELETABLE: no inbound symlink and no results file. *none*: nothing to free (no real feature files).

| cache folder | total GiB | features GiB (real / links) | gen/lab/split | inbound from other cache folders | broken inbound | readers | results files | sealed | verdict |
|---|---|---|---|---|---|---|---|---|---|
| mistral-7b-instruct__mllm | 70.8 | 68.6 (4,567 / 0) | halueval Y/Y/Y; sciq Y/Y/Y; triviaqa Y/Y/Y; truthfulqa Y/Y/Y | mllm5k (1,500); mllm400 (1,410) | 0 | 44 | final_config_mllm.json | no | KEEP-links |
| llama2-7b-chat__mllm | 63.6 | 61.3 (4,567 / 0) | halueval Y/Y/Y; sciq Y/Y/Y; triviaqa Y/Y/Y; truthfulqa Y/Y/Y | mllm5k (1,500); mllm400 (1,410) | 0 | 44 | final_config_mllm.json | no | KEEP-links |
| qwen2-7b-instruct__mllm | 52.8 | 51.1 (4,567 / 0) | halueval Y/Y/Y; sciq Y/Y/Y; triviaqa Y/Y/Y; truthfulqa Y/Y/Y | mllm5k (1,500); mllm400 (1,410) | 0 | 44 | final_config_mllm.json | no | KEEP-links |
| mistral-7b-instruct__short | 44.3 | 42.9 (2,817 / 0) | sciq Y/Y/Y; triviaqa Y/Y/Y; truthfulqa Y/Y/Y | short_a15 (850) | 0 | 52 | check_certainty.json, check_certainty.md, cwse13b_config_snapshot.json, final_config.md, final_config_a15.md, final_config_a16.json +11 more | no | KEEP-links |
| mistral-7b-instruct__short_a17 | 35.8 | 35.8 (8,500 / 0) | sciq Y/Y/Y | short_a17_7k5 (8,500); short_a20_6k5v2 (7,500); short_a20_6k5 (7,500); short_a17_5k (6,000) | 0 | 0 | a20_a17_hashes_after.json, a20_a17_hashes_before.json, label_sensitivity_sciq.json, label_sensitivity_sciq.md | no | KEEP-links |
| mistral-7b-instruct__mllm_sealed | 19.2 | 18.6 (1,250 / 0) | halueval Y/Y/Y; sciq Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 17 | final_config_mllm.json, final_results_mllm5k.json | yes | KEEP-results; SEALED |
| llama2-7b-chat__mllm_sealed | 17.4 | 16.8 (1,250 / 0) | halueval Y/Y/Y; sciq Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 17 | final_config_mllm.json, final_results_mllm5k.json | yes | KEEP-results; SEALED |
| mistral-7b-instruct__short_a20_6k5full | 15.0 | 15.0 (1,000 / 0) | sciq Y/Y/Y | — | 0 | 1 | final_config_a20.json, final_config_a20.md | no | KEEP-results |
| llama2-13b-chat__cwse13b | 14.8 | 10.8 (2,200 / 0) | nq_open Y/Y/Y; squad Y/Y/Y; svamp Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 10 | cwse13b_comparison.json, cwse13b_squad_comparison.json, selective_answering.json, svamp_posthoc.json | no | KEEP-results |
| qwen2-7b-instruct__mllm_sealed | 14.5 | 14.0 (1,250 / 0) | halueval Y/Y/Y; sciq Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 17 | final_config_mllm.json, final_results_mllm5k.json | yes | KEEP-results; SEALED |
| llama2-7b-chat__nq26add | 14.5 | 12.6 (3,800 / 0) | nq_open Y/Y/Y | nq26 (3,800) | 0 | 0 | — | no | KEEP-links |
| llama2-7b-chat__cwse7r | 13.4 | 11.6 (3,700 / 0) | nq_open Y/Y/Y; squad Y/Y/Y; svamp Y/Y/Y | nq26 (1,500) | 0 | 8 | nq26_comparison.json, nq26_frozen_files.json | no | KEEP-links |
| mistral-7b-instruct__short_a16_40k | 10.4 | 0.2 (0 / 42,000) | triviaqa Y/Y/Y | — | 0 | 4 | check_certainty.json, check_certainty.md, final_config_a16.json, final_config_a16.md, final_config_a19.json, final_config_a20.json +1 more | no | none |
| llama2-7b-chat__cwse7r_sealed | 10.4 | 9.0 (2,700 / 0) | nq_open Y/Y/Y; squad Y/Y/Y; svamp Y/Y/Y | — | 0 | 8 | nq26_comparison.json, nq26_frozen_files.json | yes | KEEP-results; SEALED |
| llama2-13b-chat__cwse13b_sealed | 10.3 | 7.8 (1,500 / 0) | nq_open Y/Y/Y; squad Y/Y/Y; svamp Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 10 | cwse13b_comparison.json, cwse13b_squad_comparison.json, selective_answering.json, svamp_posthoc.json | yes | KEEP-results; SEALED |
| mistral-7b-instruct__short_a16 | 7.9 | 7.8 (2,000 / 0) | triviaqa Y/Y/Y | short_a16_40k (42,000); short_a16_20k (22,000); short_a16_10k (12,000) | 70,000 | 0 | — | no | KEEP-links; its features were ALREADY deleted (70,000 links broken) |
| mistral-7b-instruct__short_a16_20k | 5.5 | 0.1 (0 / 22,000) | triviaqa Y/Y/Y | — | 0 | 7 | final_config_a16.json, final_config_a16.md, final_config_a19.json | no | none |
| llama2-7b-chat__nq26_sealed | 4.7 | 4.2 (1,200 / 0) | nq_open Y/Y/Y | — | 0 | 4 | nq26_comparison.json, nq26_frozen_files.json | yes | KEEP-results; SEALED |
| mistral-7b-instruct__short_a16_10k | 3.0 | 0.0 (0 / 12,000) | triviaqa Y/Y/Y | — | 0 | 3 | final_config_a16.json, final_config_a16.md | no | none |
| mistral-7b-instruct__short_a15 | 2.9 | 0.0 (0 / 5,850) | triviaqa Y/Y/Y | — | 0 | 10 | final_config_a15.md, final_config_a16.json, final_config_a16.md | no | none |
| mistral-7b-instruct__mllm5k | 2.6 | 0.0 (0 / 5,300) | triviaqa Y/Y/Y | — | 0 | 2 | final_results_mllm5k.json | no | none |
| llama2-7b-chat__mllm5k | 2.6 | 0.0 (0 / 5,300) | triviaqa Y/Y/Y | — | 0 | 2 | final_results_mllm5k.json | no | none |
| llama2-7b-chat__nq26 | 2.6 | 0.0 (0 / 5,300) | nq_open Y/Y/Y | — | 0 | 2 | nq26_comparison.json | no | none |
| mistral-7b-instruct__short_pool5k | 2.4 | 0.0 (0 / 0) | triviaqa Y/Y/Y | short_a15 (5,000) | 5,000 | 0 | — | no | KEEP-links; its features were ALREADY deleted (5,000 links broken) |
| mistral-7b-instruct__short_a17_7k5 | 2.1 | 0.0 (0 / 8,500) | sciq Y/Y/Y | — | 0 | 3 | a20_a17_hashes_after.json, a20_a17_hashes_before.json, check_certainty.json, check_certainty.md, final_config_a17.json, final_config_a17.md +6 more | no | none |
| qwen2-7b-instruct__mllm5k | 2.0 | 0.0 (0 / 5,300) | triviaqa Y/Y/Y | — | 0 | 2 | final_results_mllm5k.json | no | none |
| mistral-7b-instruct__mllm5kadd | 1.9 | 0.0 (0 / 0) | triviaqa Y/Y/Y | mllm5k (3,800) | 3,800 | 0 | — | no | KEEP-links; its features were ALREADY deleted (3,800 links broken) |
| llama2-7b-chat__mllm5kadd | 1.9 | 0.0 (0 / 0) | triviaqa Y/Y/Y | mllm5k (3,800) | 3,800 | 0 | — | no | KEEP-links; its features were ALREADY deleted (3,800 links broken) |
| llama2-7b-chat__cwse | 1.8 | 0.0 (0 / 0) | nq_open Y/Y/Y; squad Y/Y/Y; svamp Y/Y/Y | — | 0 | 6 | — | no | none |
| mistral-7b-instruct__short_a17_5k | 1.5 | 0.0 (0 / 6,000) | sciq Y/Y/Y | — | 0 | 2 | a20_a17_hashes_after.json, a20_a17_hashes_before.json, final_config_a17.json, final_config_a17.md, final_config_a20.json, final_config_a20.md | no | none |
| qwen2-7b-instruct__mllm5kadd | 1.4 | 0.0 (0 / 0) | triviaqa Y/Y/Y | mllm5k (3,800) | 3,800 | 0 | — | no | KEEP-links; its features were ALREADY deleted (3,800 links broken) |
| mistral-7b-instruct__hs | 1.4 | 0.0 (0 / 0) | sciq Y/Y/Y; triviaqa Y/Y/Y; truthfulqa Y/Y/Y | — | 0 | 53 | final_config.md, final_config_plus.md, label_check_triviaqa_hs.md, results/all_results.csv, results/all_results.md | no | none |
| llama2-7b-chat__cwse_sealed | 1.3 | 0.0 (0 / 0) | nq_open Y/Y/Y; squad Y/Y/Y; svamp Y/Y/Y | — | 0 | 6 | — | yes | none |
| mistral-7b-instruct__short_fresh | 1.0 | 0.0 (0 / 0) | sciq Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 11 | check_certainty.json, check_certainty.md, final_config_a15.md, final_config_a17.json, final_config_a17.md, final_config_a19.json +3 more | no | none |
| mistral-7b-instruct | 0.5 | 0.0 (0 / 0) | halueval Y/Y/Y; sciq Y/Y/Y; triviaqa Y/Y/Y; truthfulqa Y/Y/Y | — | 0 | 21 | check_certainty.json, check_certainty.md, colon_robustness.json, cwse13b_config_snapshot.json, filler_robustness.json, filler_robustness.md +22 more | no | none |
| mistral-7b-instruct__short_fresh_a20 | 0.5 | 0.0 (0 / 0) | sciq Y/Y/Y | — | 0 | 9 | final_config_a15.md, final_config_a17.json, final_config_a17.md, final_config_a20.json, final_config_a20.md, final_config_plus.md | no | none |
| mistral-7b-instruct__short_fresh_a17 | 0.5 | 0.0 (0 / 0) | sciq Y/Y/Y | — | 0 | 9 | check_certainty.json, check_certainty.md, final_config_a15.md, final_config_a17.json, final_config_a17.md, final_config_a19.json +3 more | no | none |
| mistral-7b-instruct__fresh | 0.5 | 0.0 (0 / 0) | halueval Y/Y/Y | — | 0 | 3 | final_config_plus.md | no | none |
| mistral-7b-instruct__short_fresh2 | 0.5 | 0.0 (0 / 0) | triviaqa Y/Y/Y | — | 0 | 6 | final_config_a15.md, final_config_a16.json, final_config_a16.md, final_config_a17.json, final_config_a17.md, final_config_a20.json +2 more | no | none |
| mistral-7b-instruct__short_fresh3 | 0.5 | 0.0 (0 / 0) | triviaqa Y/Y/Y | — | 0 | 9 | check_certainty.json, check_certainty.md, final_config_a15.md, final_config_a16.json, final_config_a16.md, final_config_a20.json +1 more | no | none |
| llama2-13b-chat__cwse13b28_smoke | 0.2 | 0.1 (20 / 0) | squad Y/Y/Y | — | 0 | 0 | — | no | DELETABLE |
| mistral-7b-instruct__short_a20_6k5v2 | 0.1 | 0.1 (0 / 27,000) | sciq Y/Y/Y | — | 0 | 1 | final_config_a20.json, final_config_a20.md | no | none |
| mistral-7b-instruct__short_a20_6k5 | 0.0 | 0.0 (0 / 7,500) | sciq Y/Y/Y | — | 0 | 1 | final_config_a20.json, final_config_a20.md | no | none |
| mistral-7b-instruct__short_a20_v2s | 0.0 | 0.0 (0 / 0) | sciq Y/Y/Y | short_a20_6k5v2 (19,500) | 19,500 | 0 | — | no | KEEP-links; its features were ALREADY deleted (19,500 links broken) |
| mistral-7b-instruct__mllm400 | 0.0 | 0.0 (0 / 1,400) | sciq Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 6 | final_config_mllm.json | no | none |
| llama2-7b-chat__mllm400 | 0.0 | 0.0 (0 / 1,400) | sciq Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 6 | final_config_mllm.json | no | none |
| qwen2-7b-instruct__mllm400 | 0.0 | 0.0 (0 / 1,400) | sciq Y/Y/Y; triviaqa Y/Y/Y | — | 0 | 6 | final_config_mllm.json | no | none |
| mistral-7b-instruct__hs_xtest | 0.0 | 0.0 (0 / 0) | sciq Y/n/Y; triviaqa Y/n/Y | — | 0 | 2 | final_config.md, final_config_plus.md, label_check_triviaqa_hs.md, results/all_results.csv, results/all_results.md | no | none |
| mistral-7b-instruct__sciq_support | 0.0 | 0.0 (0 / 0) | sciq Y/n/Y | — | 0 | 0 | — | no | none |
| mistral-7b-instruct__sciq_mc | 0.0 | 0.0 (0 / 0) | sciq Y/n/Y | — | 0 | 0 | — | no | none |
| mistral-7b-instruct__xtest | 0.0 | 0.0 (0 / 0) | halueval Y/n/Y | — | 0 | 1 | final_config.md, results/all_results.csv, results/all_results.md | no | none |
| mistral-7b-instruct__sciq_fewshot | 0.0 | 0.0 (0 / 0) | sciq Y/n/Y | — | 0 | 0 | — | no | none |

**Deletable by the strict rule (no inbound symlink, no results file): 0.1 GiB in all.**
