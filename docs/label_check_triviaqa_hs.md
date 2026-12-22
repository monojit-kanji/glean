# Label check: TriviaQA, hs answers (2026-11-01)

**Why:** the hs prompt gives long answers (TriviaQA median 23 words; 20% have 40 or more). fuzzy_match labels an answer correct when a gold alias appears in it, so a long, wrong answer can contain the alias by accident.

**Sample:** 30 answers, `random.Random(2029).sample` over **train + val ids only**, from `cache/mistral-7b-instruct__hs/triviaqa/generations.jsonl`. Labelled blind from question, answer and gold aliases, and saved before scoring: `docs/manual_labels/triviaqa_hs_30.json`. 15 hallucinations, 2 ambiguous. The overall rate is 32%, so 15/30 is sampling chance.

**Criterion:** 1 = the main answer is not a gold alias. A correct main answer with a wrong side detail counts as 0.

```bash
python scripts/score_labels.py --cache cache/mistral-7b-instruct__hs/triviaqa --manual docs/manual_labels/triviaqa_hs_30.json --sets generation
```

| Labels | Errors (30) | False alarms | Missed (of 15) | κ | Error without ambiguous |
|---|---|---|---|---|---|
| fuzzy (generate-time) | 2 (6.7%) | 1 | 1 | 0.87 | 3.6% |

**The two disagreements:**
- **sfq_4264 (missed):** "COBRA stands for Civil Contingencies Business Resilience Agency … Civil Contingencies Cabinet Office". The gold "Cabinet" appears inside a wrong expansion. This is the long-answer leak.
- **qw_7750 (false alarm, ambiguous):** "contains no adjectives" against gold "None". The answer is right, but the alias doesn't appear.

**Verdict:** the labels pass, at the same level as the SciQ check (3.4%). The leak is real but rare in this sample (1 of 30).
