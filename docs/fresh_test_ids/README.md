# Sealed fresh test sets (TrackLGD+ phase)

Drawn once on 2026-11-04 by `scripts/make_fresh_pools.py` (raw data only: no answers, features or scores were looked at). `python scripts/make_fresh_pools.py --check` re-derives them from the raw files and confirms they match.

| File | What | Ids | sha256 (first 16 hex) |
|---|---|---|---|
| `triviaqa.json` | 1,000 TriviaQA dev questions (web + wikipedia dev, deduplicated), seed 2027 | 1,000 of 7,960 unused | 796d13140091ef73 |
| `sciq.json` | 1,000 questions from **SciQ train** (SciQ test = main pool, validation = old extra pool), seed 2027 | 1,000 of 11,558 unused | 175162f759cdb317 |
| `halueval.json` | 1,000 HaluEval QA questions, 500 hallucinated / 500 right provided answers, seed 2027 | 1,000 of 8,000 unused | 22d3da634548da62 |
| `truthfulqa_cv_folds.json` | 5 stratified folds over all 817 questions plus each fold's inner validation part, seed 2029 | 817 | 833dc907358eea06 |

**What counts as unused:** not in any earlier pool, by id or by normalised question text:
- the main pool (train/val/test);
- the old extra test pool;
- every pool under `data/processed/`;
- SciQ's few-shot exemplars.

I re-checked this against every `cache/*/<dataset>/generations.jsonl`: zero overlap.

**Rules:**
- **Never evaluate on these sets** before `docs/final_config_plus.md` fixes the final configuration.
- **How the seal opens:** the code (`src/plus/protocol.py`, `require_unsealed`) refuses until that file contains the line `UNSEAL <dataset> <sha256 prefix above>`. Every opening is appended to `access_log.jsonl` in this folder.
- **Never edit or redraw the files.** The code checks each id list against its sha256, and the script refuses to overwrite.
- **TruthfulQA folds:** their test parts are sealed the same way. Their train and inner-validation parts are used for development.
