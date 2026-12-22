# Pending A16 changes (prepared 2026-11-18, NOT applied)

A16c (CPU offload, `llm.offload_gpu_gib`) is NOT a patch here: it was applied on 2026-11-18 at the user's request (beat_plan.md §16 "A16c"); 01 and 02 still apply on top of it.

Chain W uses `src/train.py`, `src/evaluate.py` and `run_experiment.pbs`, so nothing here may be applied until chain W has
finished. Apply only with the user's approval (beat_plan.md §16.10).

| File | What | When |
|---|---|---|
| `01_eval_without_train_features.diff` | `build_loaders(parts=...)`; `evaluate` builds only val + test, so it never needs TRAINING feature files. Needed to score A15's G5k/F5k on fresh3: their 4,500 pool5k train files were deleted on 2026-11-18. | after W; before any fresh3 scoring |
| `02_gpu_wait.diff` | `run_experiment.pbs`: before each GPU stage, wait until the fixed slice has the stage's memory free (LLM stages 18,000 MiB, others 8,000), polling every 5 min for up to 120 min, then exit 4 without doing any work. Updated for A16c (2026-11-18): with `llm.offload_gpu_gib=X` in EXTRA_OVERRIDES an LLM stage needs X·1024 + 3,000 MiB (X = 8: 11,192); `offload_check` counts as an LLM stage. | after W, with the user's approval |
| `free_disk_for_chainX.py` | Disk steps D1 `old-short`, D3 `compact-a15-val`, D2 `shrink-pooled <size>`; dry run unless `--yes`; each `--yes` appends to docs/disk_deletions.jsonl | run by the user (D1 and D3 any time; D2 after the size's SAPLMA) |

Apply (from the project folder, after chain W):

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
patch -p1 --dry-run < patches/a16_after_W/01_eval_without_train_features.diff && patch -p1 < patches/a16_after_W/01_eval_without_train_features.diff
patch -p1 --dry-run < patches/a16_after_W/02_gpu_wait.diff && patch -p1 < patches/a16_after_W/02_gpu_wait.diff
bash -n run_experiment.pbs
```

Checks done on 2026-11-18 (CPU only; in a scratch copy of the code; outputs written to scratch, never to `outputs/`):
- **01, unpatched code:** `evaluate --splits val` on cache short_a15 stops with "4500 feature files missing".
- **01, patched code:** it reproduces the recorded validation AUROC from the 650 remaining validation files, CPU fp32 against GPU bf16:
  - G5k: 0.8886 against 0.8886 (per-seed |diff| ≤ 0.0001);
  - F5k: 0.8899 against 0.8898 (per-seed |diff| ≤ 0.0001).
- **02:** `bash -n` passes. The slice reader returned 12,920 MiB free, matching nvidia-smi (40,448 − 27,528). Wait logic with a mocked reader: enough memory starts; too little exits 4 with no work done; an unreadable reader starts anyway, as before the patch.
- After applying: run `scripts/test_a16_pipeline.py <work> --real 20` and `scripts/test_a15_pipeline.py <work>` again.
