"""How high can AUROC / F1 go when the labels themselves are wrong? (CPU, seconds)

    python scripts/label_ceiling.py

For each (setup, label set) with a blind manual check, it compares the automatic labels with the
manual ones (treated as the truth) on the manual sample and estimates
  a = P(truly hallucinated | labelled hallucinated),  b = P(truly correct | labelled correct).
A detector that ranks every TRUE hallucination above every true fact then scores, against the
automatic labels,
  AUROC_max = a*b + (a*(1-b) + (1-a)*b) / 2          (pairs of the same true class tie)
  F1_max    = 2*TP / (n_pred + n_labelled_pos)        (it predicts exactly the true hallucinations)
These are ceilings for detecting real hallucinations when label errors are NOT predictable from
the model's states. A probe can exceed them only by learning the labeler's own mistakes, which
raises the score without detecting more hallucinations. Ranges use the Wilson 95% interval of the
error rates; the manual samples are small (29-40 answers), so the ranges are wide.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = [  # (dataset, setup, cache, manual file, label set name; "generation" = generate-time labels)
    ("triviaqa", "hs", "cache/mistral-7b-instruct__hs/triviaqa", "docs/manual_labels/triviaqa_hs_30.json", "generation"),
    ("truthfulqa", "hs", "cache/mistral-7b-instruct__hs/truthfulqa", "docs/manual_labels/truthfulqa_hs_30_gate.json", "strict_judge"),
    ("truthfulqa", "hs", "cache/mistral-7b-instruct__hs/truthfulqa", "docs/manual_labels/truthfulqa_hs_30_gate.json", "vote"),
    ("truthfulqa", "short", "cache/mistral-7b-instruct__short/truthfulqa", "docs/manual_labels/truthfulqa_short_40.json", "strict_judge"),
]
PREV = {"triviaqa": 0.32, "sciq": 0.34, "truthfulqa": 0.075, "halueval": 0.5}  # label positive rates (hs, primary labels)
TARGET_AUROC = {"truthfulqa": 0.956, "triviaqa": 0.977, "sciq": 0.954, "halueval": 0.992}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def ceilings(a, b, n_pos, n_neg):
    auroc = a * b + (a * (1 - b) + (1 - a) * b) / 2
    tp = a * n_pos
    n_pred = a * n_pos + (1 - b) * n_neg
    f1 = 2 * tp / (n_pred + n_pos) if (n_pred + n_pos) else float("nan")
    return auroc, f1


def labels_for(cache: Path, name: str) -> dict:
    if name == "generation":
        with open(cache / "generations.jsonl", encoding="utf-8") as f:
            return {r["id"]: int(r["label"]) for r in map(json.loads, filter(str.strip, f))}
    return {k: int(v) for k, v in json.loads((cache / "labels" / f"{name}.json").read_text())["labels"].items()}


def main():
    print("| Dataset | Setup | Labels | n | Errors | False alarms | Misses | a = P(true h | lab h) | b = P(true f | lab f) "
          "| AUROC ceiling (range) | F1 ceiling (range) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for ds, setup, cache, man, name in CHECKS:
        cache, man = ROOT / cache, json.loads((ROOT / man).read_text())
        try:
            lab = labels_for(cache, name)
        except FileNotFoundError:
            print(f"| {ds} | {setup} | {name} | missing label set | | | | | | | |")
            continue
        ml = {k: int(v) for k, v in man["labels"].items() if v is not None}
        ids = [i for i in ml if i in lab]
        tp = sum(lab[i] == 1 and ml[i] == 1 for i in ids)
        fp = sum(lab[i] == 1 and ml[i] == 0 for i in ids)
        fn = sum(lab[i] == 0 and ml[i] == 1 for i in ids)
        tn = sum(lab[i] == 0 and ml[i] == 0 for i in ids)
        n_pos, n_neg = tp + fp, fn + tn
        a = tp / n_pos if n_pos else 1.0
        b = tn / n_neg if n_neg else 1.0
        au, f1 = ceilings(a, b, n_pos, n_neg)
        # range: Wilson interval on each conditional error rate, best and worst case
        alo, ahi = [1 - x for x in wilson(fp, n_pos)][::-1] if n_pos else (1.0, 1.0)
        blo, bhi = [1 - x for x in wilson(fn, n_neg)][::-1] if n_neg else (1.0, 1.0)
        lo, hi = ceilings(alo, blo, n_pos, n_neg), ceilings(ahi, bhi, n_pos, n_neg)
        print(f"| {ds} | {setup} | {name} | {len(ids)} | {fp + fn} | {fp} | {fn} | {a:.3f} | {b:.3f} | "
              f"{au:.3f} ({lo[0]:.3f}–{hi[0]:.3f}) | {f1:.3f} ({lo[1]:.3f}–{hi[1]:.3f}) |")
    print("\nSymmetric-noise rule of thumb: with a = b = 1 - e, AUROC_max = 1 - e. Error rates needed for the targets:")
    for ds, t in TARGET_AUROC.items():
        print(f"  {ds}: AUROC target {t} needs label error e <= {1 - t:.3f} even for a perfect detector")


if __name__ == "__main__":
    main()
