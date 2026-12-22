"""Hallucination rate and class balance per split for several answer caches (CPU, seconds).

    python scripts/class_balance.py --dataset sciq --tags "" short sciq_support sciq_mc sciq_fewshot hs
    python scripts/class_balance.py --dataset sciq --tags short --label-set fuzzy

"" = the baseline cache (cache/<preset>/<dataset>). Labels: generate-time labels, or
labels/<label-set>.json when --label-set is given and exists. Also prints the median answer
length in words, since format changes mostly act through answer length.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--preset", default="mistral-7b-instruct")
    ap.add_argument("--label-set", default=None)
    args = ap.parse_args()
    print(f"{'cache':38s} {'n':>5s} {'halluc%':>8s} {'train h/f':>10s} {'val h/f':>8s} {'test h/f':>9s} {'med.words':>9s}")
    for tag in args.tags:
        d = ROOT / "cache" / (args.preset + (f"__{tag}" if tag else "")) / args.dataset
        g = d / "generations.jsonl"
        if not g.exists():
            print(f"{d.relative_to(ROOT)!s:38s} missing (run STAGES=\"prepare generate\")")
            continue
        rows = {r["id"]: r for r in map(json.loads, filter(str.strip, open(g, encoding="utf-8")))}
        lab = {i: int(r["label"]) for i, r in rows.items()}
        lf = d / "labels" / f"{args.label_set}.json" if args.label_set else None
        if lf is not None and lf.exists():
            lab = {k: int(v) for k, v in json.loads(lf.read_text())["labels"].items()}
        sp = json.loads((d / "split.json").read_text()) if (d / "split.json").exists() else {}
        cell = lambda k: (f"{sum(lab[i] for i in sp[k])}/{sum(1 - lab[i] for i in sp[k])}" if sp.get(k) else "-")
        words = statistics.median(len(r["answer"].split()) for r in rows.values())
        print(f"{str(d.relative_to(ROOT)):38s} {len(lab):5d} {100 * sum(lab.values()) / len(lab):7.1f}% "
              f"{cell('train'):>10s} {cell('val'):>8s} {cell('test'):>9s} {words:9.0f}")


if __name__ == "__main__":
    main()
