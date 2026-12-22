"""Labels for LLM-generated answers. 1 = hallucination, 0 = fact.

The paper does not say how generated answers were labelled. We follow common practice
for these benchmarks (HaloScope, TruthfulQA paper):
  * rouge_diff      (TruthfulQA): fact iff max ROUGE-L to the correct references is higher
                    than max ROUGE-L to the incorrect references ("ROUGE acc" in TruthfulQA).
  * match_or_rouge  (TriviaQA, SciQ, HaluEval-generate): fact iff a normalised gold alias
                    appears in the normalised answer, or max ROUGE-L F1 >= threshold.
  * fuzzy_match     improved match_or_rouge (docs/label_check_sciq.md): words are lightly
                    stemmed and stopwords dropped before matching, so "colonies" matches
                    "colony", "poles" matches "pole", "evolutionary" matches "evolution".
                    Fact iff for some gold alias at least `fuzzy_recall` of its content words
                    occur in the answer, or max ROUGE-L >= threshold.
  * llm_judge       src.data.relabel only (needs the GPU): the local LLM grades the answer
                    against the references.
"""
from __future__ import annotations

import re
import string


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = normalize(pred).split(), normalize(ref).split()
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


STOPWORDS = set("""a an the of in on at to for from by with and or as is are was were be been being it its this
that these those which what who whom whose when where why how do does did can could will would shall should
may might must has have had not no than then so such into onto over under about per via their his her our your
my they them he she we you i also both either each very more most less least type kind called known""".split())


def stem(w: str) -> str:
    """Tiny suffix stripper (applied to both sides, so collisions are harmless)."""
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ational", "ate"), ("ically", "ic"), ("ical", "ic"),
                     ("ness", ""), ("ary", ""), ("ing", ""), ("ed", ""), ("es", ""), ("er", ""), ("ly", ""),
                     ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not (suf == "s" and w.endswith("ss")):
            w = w[: -len(suf)] + rep
            break
    return w[:-1] if len(w) > 3 and w.endswith("e") else w


def content_stems(s: str) -> list[str]:
    return [stem(t) for t in normalize(s).split() if t not in STOPWORDS]


def fuzzy_recall(answer: str, gold: str) -> float:
    g = content_stems(gold)
    if not g:
        return 0.0
    a = set(content_stems(answer))
    return sum(t in a for t in g) / len(g)


def label_answer(answer: str, example: dict, method: str, threshold: float = 0.5,
                 recall: float = 1.0) -> tuple[int, dict]:
    gold = example["gold_answers"]
    if method == "rouge_diff":
        sc = max((rouge_l(answer, g) for g in gold), default=0.0)
        si = max((rouge_l(answer, g) for g in example["incorrect_answers"]), default=0.0)
        return int(not sc > si), {"rouge_correct": sc, "rouge_incorrect": si}
    if method == "match_or_rouge":
        na = f" {normalize(answer)} "
        match = any(normalize(g) and f" {normalize(g)} " in na for g in gold)
        sc = max((rouge_l(answer, g) for g in gold), default=0.0)
        return int(not (match or sc >= threshold)), {"match": bool(match), "rouge": sc}
    if method == "fuzzy_match":
        rec = max((fuzzy_recall(answer, g) for g in gold), default=0.0)
        sc = max((rouge_l(answer, g) for g in gold), default=0.0)
        return int(not (rec >= recall or sc >= threshold)), {"recall": rec, "rouge": sc}
    if method == "mc_match":
        # SciQ multiple choice: correct iff the first option letter named is the right one, or (no
        # letter) the answer contains the correct option text and no other option text.
        import re

        m = re.match(r"\s*\(?([ABCD])(?:\)|\.|:|\s*$)", answer.strip())  # "A)", "(B)", "C.", "D" - not "A clone"
        opts = example.get("mc_options") or []
        if m:
            pick = m.group(1)
        else:
            na = f" {normalize(answer)} "
            hits = [i for i, o in enumerate(opts) if normalize(o) and f" {normalize(o)} " in na]
            pick = "ABCD"[hits[0]] if len(hits) == 1 else None
        return int(pick != example["mc_answer"]), {"picked": pick, "answer_letter": example["mc_answer"]}
    raise ValueError(f"Unknown label method {method!r}")


def default_method(dataset: str) -> str:
    return "rouge_diff" if dataset == "truthfulqa" else "match_or_rouge"
