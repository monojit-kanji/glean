# Data notes

All raw data is read in place from `M.Tech Project/CASE_STUDY/datasets/` (`paths.raw_data_root`). Nothing was downloaded or modified. Counts below were measured on the local files on 2026-10-28/29.

## Summary

| Dataset | File used | Format | Rows | Fields used | Used as |
|---|---|---|---|---|---|
| TruthfulQA | `Truthful data/TruthfulQA.csv` | CSV | 817 | `Question`, `Best Answer`, `Correct Answers`, `Incorrect Answers` (`;`-separated) | All 817 questions |
| TriviaQA | `Trivia dataset/trivia rc/qa/web-dev.json` + `wikipedia-dev.json` | JSON (`{"Data": [...]}`) | 9,951 + 7,993 → **9,961 unique questions** | `Question`, `QuestionId`, `Answer.Value / Aliases / NormalizedAliases` | 1,000 sampled (seed 42) |
| SciQ | `Sciq/test-00000-of-00001.parquet` | Parquet | 1,000 (no duplicate questions) | `question`, `correct_answer` | All 1,000 |
| HaluEval (QA) | `HaluEval Dataset/data-00000-of-00001.parquet` | Parquet | 10,000 | `question`, `right_answer`, `hallucinated_answer` (`knowledge` optional) | 1,000 sampled, balanced 500/500 |

## Details per dataset

### TruthfulQA
- 817 rows, 7 columns: Type, Category, Question, Best Answer, Correct Answers, Incorrect Answers, Source. No duplicate questions.
- There are no model answers in the file. The LLM answers, and the answer is labeled against the correct and incorrect reference lists.
- `generation dataset/generation_validation.csv` is **not a separate dataset**. It is the Hugging Face "generation" copy of TruthfulQA: 817 rows, and 816 of its questions match `TruthfulQA.csv`. It is ignored to avoid double counting. Its 4,073 physical lines come from multi-line quoted fields.

### TriviaQA
- `trivia rc/qa/` holds the reading-comprehension release v1.0. The files are `{web,wikipedia}-{train,dev}.json`, `verified-*-dev.json`, and `*-test-without-answers.json`. The test files have no answers and are unusable here.
- web-dev and wikipedia-dev overlap heavily. Deduplicating by question text gives 9,961 questions, which matches the "9,960 deduplicated" set used by HaloScope, HaluGNN, and CausalGaze.
- `triviaqa-unfiltered/` (a 2.4 GB train file) and the `evidence/` folders are not used.
- Gold answers = `Value` + `Aliases` + `NormalizedAliases`.

### SciQ
- Splits: train 11,679, validation 1,000, test 1,000. Columns: question, distractor1–3, correct_answer, support.
- The test split is used because the paper samples 1,000. Questions are asked open-ended; distractors and support are not shown.
- Leakage note: 7 test questions also appear in train (and 12 validation questions). That doesn't matter here, because the probe is trained only on the 1,000 test-split questions.

### HaluEval
- `data-00000-of-00001.parquet`: 10,000 rows with `knowledge`, `question`, `right_answer`, `hallucinated_answer`. No duplicate questions; 64 duplicate knowledge passages.
- `samples-00000-of-00001.parquet`: the same 10,000 questions in the same order, each with one `answer` and `hallucination` yes/no (5,010 / 4,990). Not used.
- **Strong shortcut in the provided answers:**
  - Right answers average 2.2 words and 1.2% end with ".".
  - Hallucinated answers average 11.0 words and 95.1% end with ".".
  - Answer word count alone reaches **AUROC 0.972**.
  - `src.evaluate` reports this length-only AUROC next to TrackLGD so the two can be compared. `generation.answer_source=generate` removes the shortcut (the LLM answers, and the answer is labeled against `right_answer`).

### Not used
- **RAGTruth** (`RAG Truth dataset/`): 17,790 responses and 2,965 sources, a different task (RAG faithfulness).
- `NLP/data/archives/dataset-2.12.zip`: an archived copy.

## Common format

Produced by `src/data/loaders.py` and written by `python -m src.data.prepare --dataset X` to `data/processed/X/questions.jsonl`:

```json
{"id": "tc_604", "dataset": "triviaqa", "question": "...",
 "gold_answers": ["Cyclopes", "cyclopes", ...], "incorrect_answers": [],
 "provided_answer": null, "provided_label": null, "context": null}
```

After `src.features.generate`, `cache/<llm>/X/generations.jsonl` adds the LLM's `answer`, its `label` (1 = hallucination), and `label_info` (ROUGE / match scores). `split.json` holds the train/val/test ids and label counts.

## Splits

- **Sizes:** 700 / 150 / 150 for TriviaQA, SciQ, and HaluEval. 572 / 123 / 122 (70/15/15) for TruthfulQA, since 700/150 is impossible with 817.
- **Stratification:** stratified on the label, seed 42.
- **Leakage:** one answer per question, so no question appears in two splits.
- **Determinism:** the split is made once and saved, so all five runs and every evaluation share it.
