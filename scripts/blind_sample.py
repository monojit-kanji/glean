"""Draw a NEW blind manual-label sample (CPU). It never prints or stores any automatic label.

    python scripts/blind_sample.py --cache cache/mistral-7b-instruct__short/triviaqa --n 100 --seed 3101

Writes docs/manual_labels/<dataset>_<setup>_<n>_s<seed>_TODO.json with id / question / answer /
gold (and TruthfulQA's incorrect references), drawn from TRAIN + VAL ids only (split.json; never
test, never the sealed fresh sets). The manual labels go into its "labels" field (1 = hallucination,
0 = correct, null = not judgeable), with "ambiguous" ids listed, and the file is renamed without
_TODO before any labeler is scored against it (scripts/score_labels.py). Refuses to overwrite and
refuses ids already used in an earlier manual sample, so every check uses unseen answers (rule 3).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    cache = ROOT / a.cache
    ds, setup = cache.name, cache.parent.name.split("__")[-1] if "__" in cache.parent.name else "long"
    split = json.loads((cache / "split.json").read_text())
    pool = sorted(set(split["train"]) | set(split["val"]))
    used = set()
    for f in (ROOT / "docs" / "manual_labels").glob(f"{ds}_*.json"):
        used |= set(json.loads(f.read_text()).get("labels", {}) or {})
        used |= {r["id"] for r in json.loads(f.read_text()).get("items", [])}
    pool = [i for i in pool if i not in used]
    ids = sorted(random.Random(a.seed).sample(pool, a.n))
    with open(cache / "generations.jsonl", encoding="utf-8") as f:
        gens = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    q = {}
    proc = ROOT / "data" / "processed" / (ds + ("" if setup == "long" else f"__{setup}")) / "questions.jsonl"
    with open(proc, encoding="utf-8") as f:
        q = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    items = [{"id": i, "question": gens[i]["question"], "answer": gens[i]["answer"],
              "gold": q[i]["gold_answers"][:12], "incorrect_refs": q[i].get("incorrect_answers", [])[:6]} for i in ids]
    out = ROOT / "docs" / "manual_labels" / f"{ds}_{setup}_{a.n}_s{a.seed}_TODO.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text(json.dumps({"sample": f"{a.cache}/generations.jsonl; random.Random({a.seed}).sample of {a.n} "
                                         "train+val ids not used by any earlier manual sample",
                               "labelled_blind": None, "criterion": None, "labels": None, "ambiguous": [],
                               "items": items}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(items)} items; no automatic labels included)")


if __name__ == "__main__":
    main()
