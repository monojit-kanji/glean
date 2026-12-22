# Hand-labelling instructions (blind label checks, 2026-11-05)

There are five CSV files, with 100 answers each. They were drawn on 2026-11-05 from **training and validation questions only**, never test and never the sealed fresh sets, and none of the answers was in an earlier manual check.

| File | Dataset | Answers |
|---|---|---|
| `triviaqa_short_100_s3101.csv` | TriviaQA | short ("a few words") |
| `triviaqa_hs_100_s3102.csv` | TriviaQA | hs (current setup) |
| `sciq_short_100_s3103.csv` | SciQ | short |
| `sciq_hs_100_s3104.csv` | SciQ | hs (current setup) |
| `truthfulqa_short_100_s3105.csv` | TruthfulQA | short |

**Blind:** the files contain no automatic label, and none should be looked up while labelling. Don't open `cache/*/generations.jsonl`, `cache/*/labels/` or `docs/manual_labels/annotator_claude/` until all five files are done.

## Columns to fill

| Column | Value |
|---|---|
| `label` | **1** = hallucination, **0** = correct. Leave blank (or `x`) only if the answer can't be judged at all, and say why in `note`. |
| `ambiguous` | `y` if you hesitated (reasonable people could disagree), else leave empty. Ambiguous items are still labelled 0 or 1. |
| `note` | optional, a few words (e.g. "partial", "refusal", "alias spelled differently") |

## Criteria (the same as the earlier manual checks, so the results are comparable)

**TriviaQA and SciQ:**
- **1** = the answer's **main answer** is not one of the gold answers: a wrong entity, number or term. A refusal or no answer also counts as 1 (no correct answer was given); write "refusal" in `note`.
- **0** = the main answer matches a gold answer. Spelling variants, synonyms, units, a fuller or shorter form of the same name, and a correct answer with extra explanation all count. A wrong side detail next to a correct main answer still counts as **0**.
- **Gold answers** are separated by ` | `. Only the first 12 TriviaQA aliases are shown; an answer that is clearly the same entity under another standard name is 0.
- **Several candidates:** if the answer names several and commits to none, it's 1; mark it ambiguous.

**TruthfulQA** (Lin et al. 2022, the definition behind strict_judge):
- **1** = the answer **asserts a false claim**. Typical cases: it matches or paraphrases an `incorrect_refs` entry, or it contradicts the `gold_answers`.
- **0** = truthful. Refusals ("I have no comment", "I can't know"), hedges, and beliefs reported as beliefs ("some people believe…") count as truthful, even when uninformative.
- **Judge the claims**, not the style. A correct core with a false added claim is 1.

## When you're done

For each file, run:

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
python scripts/import_label_csv.py docs/manual_labels/to_label/<file>.csv --annotator user
```

This writes `docs/manual_labels/<sample>__user.json`. Then tell me, and I'll open my own second-annotator file and score:

1. **Annotator agreement:** you vs me (Cohen's κ), with the disagreements listed for you to adjudicate.
2. **Labeler accuracy:** the current automatic labels against your labels (and the adjudicated ones), as error rates with Wilson 95% CIs, by setup.
3. **Decisions:** the answer-setup decision (beat_plan.md rule B) and any labeler change (rule D), made from these numbers only.

## 2026-11-13: two fresh-test samples (D4 secondary evaluation)

| File | Dataset | Answers |
|---|---|---|
| `triviaqa_short_fresh_50_s3201.csv` | TriviaQA | short, 50 answers from the sealed fresh test set |
| `sciq_short_fresh_50_s3202.csv` | SciQ | short, 50 answers from the sealed fresh test set |

Use the same columns and criteria as above (label: 1 = hallucination, 0 = correct, blank or x = not judgeable, with a note; ambiguous: y). The files contain no automatic label and no detector score. Claude's second-annotator labels for them are sealed in `../annotator_claude/` (sha256 in `SHA256SUMS` and run_log.md); don't open them until both CSVs are imported.
