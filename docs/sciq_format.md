# SciQ input format (Step 3)

SciQ (Welbl et al., 2017) gives every question a support paragraph, three distractors and the correct answer. There are three ways to pose it:

- **(a)** with the support passage,
- **(b)** as multiple choice,
- **(c)** open-ended from the question alone.

## Evidence

| Source | What it says | Format it implies |
|---|---|---|
| TrackLGD Sec. 4.1 | SciQ is "designed for domain-specific question answering"; 1,000 samples. No prompt or example given | not stated |
| TrackLGD Sec. 4.4 | The HaluEval → SciQ transfer fails because "the backbone LLM encodes highly specialized scientific entities" | knowledge-based answering, i.e. no passage (weak) |
| HaluGNN / CausalGaze | "1,000 QA pairs" from SciQ | not stated. 1,000 is exactly the size of SciQ test (and of validation) |
| SAR code (`parse_sciq.py`) | validation split, 10-shot `Question: … Answer: …`, no support, no options | **(c)**, few-shot |
| Semantic Density (App.) | test split (LitCab, 990 questions), 10-shot, ROUGE vs reference | **(c)**, few-shot |
| HaloScope | zero-shot "Answer the question concisely" for closed-book QA (not SciQ) | (c), zero-shot, if applied to SciQ |
| Hallucination rate / accuracy | not reported by TrackLGD, HaluGNN or CausalGaze | nothing to compare against |

**Conclusion:** every protocol that can be checked uses **(c) open-ended without the passage**, which is what we already use. Neither alternative fits a hallucination benchmark well:

- **(a) Support passage:** the passage usually contains the answer word for word. In the first example, the passage contains "a clone, a genetically exact copy of an organism" for the question about a "genetically exact copy". That makes it reading comprehension, not closed-book QA.
- **(b) Multiple choice:** it turns answers into letters, so the graph carries the options rather than an answer.

The **few-shot vs zero-shot** question is open. The lineage (via HaloScope) is zero-shot; SAR and Semantic Density are 10-shot. A 10-shot prompt is 333 tokens, about 7× our zero-shot prompt, so every graph would be dominated by the examples.

## Implemented options

All are config options; the default is unchanged.

| Option | Config | Labels | Notes |
|---|---|---|---|
| (c) open, zero-shot chat (current `short`) | `dataset.sciq_format: open` | fuzzy_match | baseline and previous final |
| (c) open, zero-shot plain (HaloScope prompt) | `EXP=hs_prompt` | fuzzy_match | evidence-preferred prompt for all datasets |
| (c2) open, 10-shot (SAR) | `EXP=sciq_fewshot` | fuzzy_match | answers only |
| (a) support passage | `EXP=sciq_support` (`sciq_format: support`) | fuzzy_match | answers only |
| (b) multiple choice | `EXP=sciq_mc` (`sciq_format: mc`; options shuffled per question with a fixed seed) | `mc_match` (letter or unique option text) | answers only |

The alternatives are generated **answers only** (`STAGES="prepare generate"`, ~4 min each, no features). Their purpose is to measure the hallucination rate and class balance under each format. They are not candidates for training: changing the format changes the task, so their validation AUROCs couldn't be compared with ours anyway.

## Hallucination rate and class balance per split

Labels are hallucination / fact counts. Produce the table with:

```bash
python scripts/class_balance.py --dataset sciq --tags "" short hs sciq_fewshot sciq_support sciq_mc
```

| Format | n | Hallucination % | train h/f | val h/f | test h/f | Median answer words |
|---|---|---|---|---|---|---|
| (c) long chat answers, generation labels (baseline) | 1000 | 42.3% | 296/404 | 63/87 | 64/86 | 37 |
| (c) long chat answers, fuzzy labels | 1000 | 34.1% | 240/460 | 53/97 | 48/102 | 37 |
| (c) short chat answers, fuzzy labels (previous final) | 1000 | 38.4% | 271/429 | 55/95 | 58/92 | 10 |
| (c) plain HaloScope prompt (`hs`, fuzzy labels) | 1000 | 33.9% | 238/462 | 53/97 | 48/102 | 32 |
| (c2) 10-shot (SAR), fuzzy labels | 1000 | 34.9% | 233/467 | 58/92 | 58/92 | **2** |
| (a) support passage (generation-time fuzzy labels) | 1000 | **10.5%** | 75/625 | 12/138 | **18/132** | 21 |
| (b) multiple choice, mc_match labels | 1000 | 21.0% | 144/556 | 33/117 | 33/117 | 10 |

Paper / related work: **no reported SciQ hallucination rate or accuracy for Mistral-7B**, so a mismatch in task setup can't be detected this way.

**(a) result (2026-10-31):** 10.5% hallucinations, with 18 hallucinations against 132 facts in test. The model copies from the passage, e.g. "Oxidants or oxidizing agents. (According to the passage.)". This confirms (a) is reading comprehension, not the closed-book task of the checkable related work. With 18 test positives, any AUROC on it would also have a very wide CI. The comparison is by hallucination rate and class balance only; (a) is not a candidate. 

**(b) and (c2) results (2026-10-31, jobs 40553 / 40554):**

- **(b) multiple choice: 21.0%** hallucinations (test 33/117), below the 25% chance bound, as expected. Answers are letters plus a restated option ("The correct answer is C) circular."), so the graph would mostly carry the option text. With half as many positives as the open formats, it would also be the less balanced task. Not a candidate.
- **(c2) 10-shot: 34.9%** (test 58/92), the same rate as the zero-shot open formats (33.9–38.4%), with 1–3-word answers (median 2). So the few-shot prompt changes answer *length*, not the difficulty of the task. The prompt is ~7× longer than zero-shot, so the attention graph would be dominated by the 10 examples. It stays recorded, not adopted: the lineage (HaluGNN via HaloScope) is zero-shot, and switching only SciQ to 10-shot would give SciQ a different protocol from the other three datasets.

**Comparison, accounting for imbalance and the passage:** the three open-ended formats agree at 34–38% hallucinations with balanced splits (test 48–58 positives). The two formats that change the task move the rate in the direction the task change predicts: the passage lets the model copy the answer (10.5%), and options cap the error below chance (21%). Neither is evidence for the paper's setup. **Decision unchanged: (c) open-ended, zero-shot, HaloScope prompt (`hs`).**

The original expectations, for reference:

- **(a)** should drop well below 10%, since the answer is in the passage.
- **(b)** should be near the model's multiple-choice error rate. A 25% chance level bounds it.

If (a) or (b) gives a balanced rate and the open format does not, that would still not be evidence for using them: the checkable related work uses (c).
