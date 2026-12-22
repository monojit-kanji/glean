"""Score automatic label sets against a manual-label file (CPU, seconds).

    python scripts/score_labels.py --cache cache/mistral-7b-instruct__short/truthfulqa \
        --manual docs/manual_labels/truthfulqa_short_40.json --sets generation judge strict_judge bleurt

"generation" = the labels written by src.features.generate; any other name = labels/<name>.json.
For each set: error rate, false alarms (labelled hallucination, manually truthful), misses,
Cohen's kappa, and the same error rate with the manually "ambiguous" examples left out.
Missing sets are reported, not skipped silently.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="dataset cache folder (holds generations.jsonl, labels/)")
    ap.add_argument("--manual", required=True)
    ap.add_argument("--sets", nargs="+", default=["generation"])
    args = ap.parse_args()
    cache = Path(args.cache)
    man = json.loads(Path(args.manual).read_text())
    ml, amb = man["labels"], set(man.get("ambiguous", []))
    ids = list(ml)
    gen = {}
    with open(cache / "generations.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                gen[r["id"]] = r["label"]
    print(f"manual sample: {len(ids)} examples, {sum(ml.values())} hallucinations, {len(amb)} ambiguous")
    print(f"{'set':16s} {'errors':>8s} {'error%':>7s} {'false_alarm':>11s} {'missed':>7s} {'kappa':>6s} "
          f"{'error%_unambig':>14s} {'pos_rate':>8s}")
    for s in args.sets:
        if s == "generation":
            lab = gen
        else:
            p = cache / "labels" / f"{s}.json"
            if not p.exists():
                print(f"{s:16s} missing ({p}); run the relabel stage first")
                continue
            lab = json.loads(p.read_text())["labels"]
        a = [int(lab[i]) for i in ids]
        b = [int(ml[i]) for i in ids]
        err = [i for i, x, y in zip(ids, a, b) if x != y]
        fa = sum(x == 1 and y == 0 for x, y in zip(a, b))
        miss = sum(x == 0 and y == 1 for x, y in zip(a, b))
        un = [i for i in ids if i not in amb]
        err_un = sum(int(lab[i]) != int(ml[i]) for i in un)
        print(f"{s:16s} {len(err):8d} {100 * len(err) / len(ids):6.1f}% {fa:11d} {miss:7d} {kappa(a, b):6.2f} "
              f"{100 * err_un / len(un):13.1f}% {sum(int(v) for v in lab.values()) / len(lab):8.2f}")
        print(f"{'':16s} disagreements: {', '.join(err) if err else 'none'}")


if __name__ == "__main__":
    main()
