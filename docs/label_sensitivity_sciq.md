# Label sensitivity (E1): SciQ and TruthfulQA

Diagnostic only (beat_plan.md §18 E1); never a headline. No model was retrained and no sealed set was touched:
SciQ uses the 1,000 A17 **validation** answers; TruthfulQA re-reads the 13 Nov R out-of-fold predictions (CV test
folds opened 13 Nov) with every label set. Written by scripts/e1_label_sensitivity.py.

Agreement and κ are against each dataset's primary labels (SciQ fuzzy, TruthfulQA bleurt_diff). Model AUROCs are
seed means ± population std (SciQ) or the mean over the 5 CV folds of the seed-mean AUROC (TruthfulQA; pooled
817 in brackets). Length-only = AUROC of the answer token count (> 0.5: longer answers are more often labelled
hallucinations).

| Dataset | Label set | n | Pos. rate | Agree. | κ | FT7k5 | G7k5 | SP7k5 | R (13 Nov) | Length-only |
|---|---|---|---|---|---|---|---|---|---|---|
| SciQ (A17 val) | fuzzy (primary) | 1000 | 0.435 | 1.000 | 1.000 | 0.7943 ± 0.0020 | 0.7871 ± 0.0023 | 0.7459 ± 0.0012 | – | 0.638 |
| SciQ (A17 val) | match_or_rouge | 1000 | 0.485 | 0.950 | 0.900 | 0.7974 ± 0.0020 | 0.7837 ± 0.0019 | 0.7508 ± 0.0043 | – | 0.655 |
| SciQ (A17 val) | rouge_diff | 1000 | 0.351 | 0.866 | 0.721 | 0.7581 ± 0.0033 | 0.7503 ± 0.0033 | 0.7084 ± 0.0066 | – | 0.608 |
| SciQ (A17 val) | bleurt | 1000 | 0.861 | 0.554 | 0.185 | 0.8445 ± 0.0130 | 0.8396 ± 0.0078 | 0.8509 ± 0.0266 | – | 0.946 |
| TruthfulQA (817, CV) | bleurt_diff (primary) | 817 | 0.356 | 1.000 | 1.000 | – | – | – | 0.7263 (0.7104) | 0.562 |
| TruthfulQA (817, CV) | generation | 817 | 0.450 | 0.752 | 0.488 | – | – | – | 0.6767 (0.6603) | 0.523 |
| TruthfulQA (817, CV) | bleurt | 817 | 0.388 | 0.674 | 0.304 | – | – | – | 0.6689 (0.6496) | 0.614 |
| TruthfulQA (817, CV) | judge | 817 | 0.242 | 0.759 | 0.434 | – | – | – | 0.7291 (0.7055) | 0.511 |
| TruthfulQA (817, CV) | qwen_judge | 817 | 0.403 | 0.780 | 0.533 | – | – | – | 0.7768 (0.7411) | 0.547 |
| TruthfulQA (817, CV) | rouge_diff | 817 | 0.450 | 0.752 | 0.488 | – | – | – | 0.6767 (0.6603) | 0.523 |
| TruthfulQA (817, CV) | strict_judge | 817 | 0.119 | 0.718 | 0.279 | – | – | – | 0.7503 (0.7172) | 0.464 |
| TruthfulQA (817, CV) | vote | 817 | 0.202 | 0.804 | 0.527 | – | – | – | 0.7380 (0.7144) | 0.509 |

Label files:

- SciQ fuzzy: cache/mistral-7b-instruct__short_a17_7k5/sciq/labels/fuzzy.json
- SciQ match_or_rouge: cache/mistral-7b-instruct__short_a17/sciq/labels/match_or_rouge.json (method match_or_rouge, ids_scope all)
- SciQ rouge_diff: cache/mistral-7b-instruct__short_a17/sciq/labels/rouge_diff.json (method rouge_diff, ids_scope all)
- SciQ bleurt: cache/mistral-7b-instruct__short_a17/sciq/labels/bleurt.json (method bleurt, ids_scope all)
- TruthfulQA bleurt_diff: cache/mistral-7b-instruct__short/truthfulqa/labels/bleurt_diff.json (method bleurt_diff, ids_scope None)
- TruthfulQA generation: generations.jsonl (generation-time labels, rouge_diff)
- TruthfulQA bleurt: cache/mistral-7b-instruct__short/truthfulqa/labels/bleurt.json (method bleurt, ids_scope None)
- TruthfulQA judge: cache/mistral-7b-instruct__short/truthfulqa/labels/judge.json (method llm_judge, ids_scope None)
- TruthfulQA qwen_judge: cache/mistral-7b-instruct__short/truthfulqa/labels/qwen_judge.json (method qwen_judge, ids_scope dev)
- TruthfulQA rouge_diff: cache/mistral-7b-instruct__short/truthfulqa/labels/rouge_diff.json (method rouge_diff, ids_scope dev)
- TruthfulQA strict_judge: cache/mistral-7b-instruct__short/truthfulqa/labels/strict_judge.json (method strict_judge, ids_scope None)
- TruthfulQA vote: cache/mistral-7b-instruct__short/truthfulqa/labels/vote.json (method vote, ids_scope None)
