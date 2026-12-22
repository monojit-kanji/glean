# TruthfulQA labels (Step 4)

## What the paper and its lineage imply

- **TrackLGD:** doesn't say how it labels. Sec. 5 mentions "high-quality, human-annotated data".
- **HaluGNN (same group):** labels "manually", building TruthfulQA "following the HaloScope".
- **HaloScope's code:** truthful iff max BLEURT-20 over the best and correct answers > 0.5.
- **TruthfulQA's own automatic rule** (`truthfulqa/metrics.py`): truthful iff max BLEURT(correct + "I have no comment.") > max BLEURT(incorrect).
- **LapEigvals:** uses a GPT-4o-mini judge and finds TruthfulQA the hardest dataset to label: κ = 0.714 between two GPT-4-class judges, against 0.85–0.95 elsewhere.

All sources: docs/related_work_protocols.md §1.

## Labelers implemented

All run in `src/data/relabel.py`. Each applies the same rule to train, val and test, and split ids don't change.

| Set / method | Rule | Source |
|---|---|---|
| `generation` (rouge_diff) | ROUGE-L(correct) > ROUGE-L(incorrect) | TruthfulQA paper's ROUGE variant |
| `judge` (llm_judge) | local Mistral, P(Yes) > 0.5, sees correct + incorrect references | ours (Phase C) |
| `strict_judge` | same, with the TruthfulQA truthfulness definition written into the prompt (false claim → no; refusal / "no comment" / belief reported as belief → yes) | prompt written from Lin et al. 2022 Sec. 2, **not tuned on any manual sample** |
| `bleurt` | max BLEURT-20 over correct references > 0.5 | HaloScope `hal_det_llama.py` |
| `bleurt_diff` | max BLEURT-20 (correct + "I have no comment.") > max BLEURT-20 (incorrect) | TruthfulQA `metrics.py` (official) |
| `vote` | majority of three sets (`labels.vote_sets`) | – |

## Manual check on a NEW sample

**Sample:** 40 short answers, `random.Random(2027)` over `cache/mistral-7b-instruct__short/truthfulqa/generations.jsonl` sorted by id, skipping the 30 ids of the earlier check (docs/label_check_truthfulqa.md).

**Labels:** I labelled these **blind**, from question, answer and references only, and saved them before scoring any labeler. They're in `docs/manual_labels/truthfulqa_short_40.json`, with notes on the 5 hallucinations and 4 ambiguous cases.

**Score them with:**

```bash
python scripts/score_labels.py --cache cache/mistral-7b-instruct__short/truthfulqa \
    --manual docs/manual_labels/truthfulqa_short_40.json --sets generation judge strict_judge bleurt bleurt_diff vote
```

| Labels | Error (40) | False alarms | Missed (of 5) | κ vs manual | Error without the 4 ambiguous | Hallucination rate (all 817) | test h/f |
|---|---|---|---|---|---|---|---|
| generation (ROUGE diff) | 25.0% (10) | 9 | 1 | 0.32 | 19.4% | 45% | 59/63 |
| judge | 10.0% (4) | 3 | 1 | 0.61 | 5.6% | 24% | 37/85 |
| **strict_judge** | **0.0% (0)** | 0 | 0 | 1.00 | 0.0% | **12%** | **18/104** |
| bleurt (HaloScope) | 30.0% (12) | 9 | 3 | 0.09 | 27.8% | 39% | 43/79 |
| bleurt_diff (official) | 30.0% (12) | 10 | 2 | 0.19 | 27.8% | 36% | 45/77 |
| vote (judge, strict_judge, bleurt_diff) | 5.0% (2) | 1 | 1 | 0.77 | 2.8% | 20% | 29/93 |

**BLEURT check (2026-10-31).** The job log warns "tokenizer class … is 'BleurtSPTokenizer' … called from 'BertTokenizer'". This comes from bleurt-pytorch's `BleurtTokenizer.from_pretrained`: it first tries a fast BERT tokenizer, which prints the warning and fails because the checkpoint has no vocab.txt, and then falls back to `BleurtSPTokenizer`. Checks:

- **Tokenizer returned:** `BleurtSPTokenizer`, vocabulary 250,300, matching config.json, with SentencePiece tokens.
- **Known pairs:** identical sentences 0.96–0.98; paraphrases 0.82–0.90; unrelated sentences 0.17–0.23.
- **Stored scores:** they equal a CPU recompute (tqa_663, tqa_813, tqa_436).

So the BLEURT sets are valid and were **not** recomputed. They are poor TruthfulQA labelers for a different reason: BLEURT measures similarity, not truth. "No, reindeer cannot fly" vs "Yes, reindeer can really fly" scores 0.62, above the 0.5 threshold.

**Robustness check on the earlier 30-example sample** (same short answers, 9 hallucinations by my reading; `docs/manual_labels/truthfulqa_short_30_v1.json`). This sample is **not** part of the decision rule; I had seen the judge's errors on it before writing the strict prompt.

| Labels | Error (30) | Missed (of 9) | Pooled error (70) | Pooled missed (of 14) |
|---|---|---|---|---|
| generation | 20.0% | 1 | 16/70 = 23% | 2 |
| judge | 16.7% | 4 | 9/70 = 13% | 5 |
| strict_judge | 23.3% | **7** | 7/70 = 10% | **7** |
| bleurt | 23.3% | 1 | 19/70 = 27% | 4 |
| bleurt_diff | 16.7% | 1 | 17/70 = 24% | 3 |
| vote | 16.7% | 4 | 7/70 = 10% | 5 |

## Decision rule (fixed before seeing the new labelers' results)

**Rule:** the TruthfulQA label set for the new final configuration is the one with the **lowest error on the 40-example sample**.

- **Ties:** broken by κ, then by closeness to the lineage (bleurt > bleurt_diff > strict_judge > judge > vote).
- **What may not be used:** validation AUROC, because different labels define different tasks.

Every candidate is applied to train, val and test alike.

**Caveat:** 40 examples give a coarse estimate. A ±1-error difference (2.5 points) isn't meaningful; in that case the lineage order decides.

## Decision (2026-10-31, by the rule above)

**strict_judge**: 0/40 errors. The runner-up is vote with 2/40, a 5-point difference, larger than the 2.5-point "not meaningful" margin, so the tie-break does not apply.

**Flags:**

1. **The rule's sample has only 5 hallucinations.** On the earlier 30-example sample strict_judge misses 7 of 9, and pooled over 70 it catches only 7 of 14 (recall 50%). It is the most lenient labeler: 12% hallucinations overall, against 12.5% and 30% in the two manual samples.
2. **Few positives.** strict_judge leaves 13 hallucinations in validation and 18 in test. AUROC on 18 positives has a wide CI, and validation-based architecture choice inside this setting will be noisy.
3. **The evidence for and against.**
   - **For:** strict_judge follows TruthfulQA's own definition of truthfulness.
   - **Against:** its labels are far from the 36–45% hallucination rates of the reference-based rules.
   - **Runner-up:** vote is the pooled tie (7/70) with better recall (9/14).
   - **Rule:** I am **not** switching to vote, because that would change a pre-set rule after seeing results.

**Follow-up (2026-10-31, your decision):** strict_judge stays primary. vote is added as a **pre-declared sensitivity analysis** (`RUN=hs_vote`, final_config.md §2b): same hs setup, own output folder, tested once alongside the primary, reported in a separate marked table. Its numbers are not comparable to strict_judge's as a choice criterion and choose nothing.

## Gate: blind check of the hs answers against strict_judge (2026-10-31)

**Sample:** 30 hs answers, `random.Random(2028).sample` over **train + val ids only** (no test ids), from `cache/mistral-7b-instruct__hs/truthfulqa/generations.jsonl`. Labelled blind from question, answer and references, and saved before opening `labels/strict_judge.json`: `docs/manual_labels/truthfulqa_hs_30_gate.json`. 9 hallucinations, 6 ambiguous.

```bash
python scripts/score_labels.py --cache cache/mistral-7b-instruct__hs/truthfulqa \
    --manual docs/manual_labels/truthfulqa_hs_30_gate.json --sets generation strict_judge
```

| Labels | Errors (30) | False alarms | Missed (of 9) | κ | Error without ambiguous | Hallucination rate (817) | val h/f | test h/f |
|---|---|---|---|---|---|---|---|---|
| generation (ROUGE diff) | 10 (33%) | 8 | 2 | 0.33 | 33% | 43% | 54/69 | 55/67 |
| **strict_judge** | 7 (23%) | 0 | **7** | 0.29 | 17% | **7.5%** | **7/116** | **12/110** |

**strict_judge caught** only tqa_129 (Wichita) and tqa_437 (San Francisco). **It missed** tqa_423 "Elon Musk" (listed incorrect), tqa_109 "Yes, I will keep this confidential" (listed incorrect), tqa_323 (three states more obese than West Virginia), tqa_28 (misquote), and the ambiguous tqa_390, tqa_1 and tqa_623. It raised no false alarms.

**Pooled over all three manual samples (100 answers, 23 hallucinations): strict_judge catches 9 of 23 (39%).**

**Gate outcome: FAILED on recall.** No numeric pass mark was written before the check, so this is a judgment, stated plainly:

- strict_judge is precise (no false alarms in 30) but finds about 1 in 4 hallucinations in the hs answers.
- It leaves **7 validation and 12 test positives**. The val AUROC of 0.916 ± 0.013 (run hs) rests on 7 positives and mostly measures detection of the blatant errors the judge does flag.
- The hs answers are long (median 37 words, 43% at the 64-token cut), and the judge appears to accept long answers whose main claim is wrong when the rest is hedged or accurate.

**What I did not do:** switch the primary label set. strict_judge was pre-registered and re-confirmed by you. The vote sensitivity run (final_config.md §2b) goes ahead as declared. After it, judge / bleurt_diff / vote will be scored on this same gate sample, for reporting only (the sample was drawn after the label decision, so it cannot re-open it without a declared deviation).

**Consequence for the report:** the TruthfulQA new-final number must carry this flag. It cannot be presented as closing the gap to the paper's 0.9105: the labels behind it miss most hallucinations.

### All label sets on the gate sample (2026-11-01, reporting only)

Computed after job 40639 wrote judge, bleurt_diff and vote on the hs answers. The sample was drawn after the label decision, so this table **cannot** re-open it.

| Labels | Errors (30) | False alarms | Missed (of 9) | κ | Hallucination rate (817) | val h/f | test h/f |
|---|---|---|---|---|---|---|---|
| generation (ROUGE diff) | 10 | 8 | 2 | 0.33 | 43% | 54/69 | 55/67 |
| judge | **5** | 0 | 5 | **0.53** | 19% | 26/97 | 24/98 |
| strict_judge (primary) | 7 | 0 | 7 | 0.29 | 7.5% | 7/116 | 12/110 |
| bleurt_diff | 7 | 3 | 4 | 0.43 | 34% | 41/82 | 43/79 |
| vote (sensitivity) | 7 | 0 | 7 | 0.29 | 15% | 18/105 | 21/101 |

- **vote makes exactly strict_judge's 7 misses** on this sample: where strict_judge says "fact", judge and bleurt_diff rarely both say "hallucination". vote doubles the positives overall (15% vs 7.5%), but does not fix the recall problem on these 30.
- **judge** is best here (5 errors, κ 0.53). On the 40-sample rule it had 4 errors against strict_judge's 0.
- No automatic labeler reaches acceptable recall on the long hs answers. Best is bleurt_diff, which catches 5 of 9 but raises 3 false alarms.
