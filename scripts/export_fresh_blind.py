"""D4 secondary evaluation (A11, A13 item 6): export N fresh-test answers for blind human labelling (CPU).

    python scripts/export_fresh_blind.py --dataset triviaqa --n 50 --seed 3201
    python scripts/export_fresh_blind.py --dataset sciq --n 50 --seed 3202

Reads cache/mistral-7b-instruct__short_fresh/<dataset>/generations.jsonl (written by the PBS stage
fresh_gen) through protocol.require_unsealed (the opening is logged). Writes
docs/manual_labels/<dataset>_short_fresh_<n>_s<seed>_TODO.json with id / question / answer / gold only:
no automatic label, no detector score, no label information of any kind, so the labelling is blind.
The sample is random.Random(seed).sample of the sorted fresh ids. Refuses to overwrite.
These files are never anchors (src.plus.nsr_data reads only docs/manual_labels/human_split.json).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.plus.protocol import require_unsealed  # noqa: E402

SETUP = "short"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["triviaqa", "sciq"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    out = ROOT / "docs" / "manual_labels" / f"{a.dataset}_{SETUP}_fresh_{a.n}_s{a.seed}_TODO.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    rec = require_unsealed(a.dataset, f"D4 blind export of {a.n} fresh answers (seed {a.seed})")
    cache = ROOT / "cache" / f"mistral-7b-instruct__{SETUP}_fresh" / a.dataset
    with open(cache / "generations.jsonl", encoding="utf-8") as f:
        gens = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    if sorted(gens) != sorted(rec["ids"]):
        raise SystemExit(f"{cache} does not hold exactly the sealed fresh ids")
    proc = ROOT / "data" / "processed" / f"{a.dataset}__{SETUP}_fresh" / "questions.jsonl"
    with open(proc, encoding="utf-8") as f:
        q = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    ids = sorted(random.Random(a.seed).sample(sorted(gens), a.n))
    items = [{"id": i, "question": gens[i]["question"], "answer": gens[i]["answer"],
              "gold": q[i]["gold_answers"][:12]} for i in ids]
    out.write_text(json.dumps({"sample": f"{cache.relative_to(ROOT)}/generations.jsonl; random.Random({a.seed}).sample "
                                         f"of {a.n} sealed fresh ids (D4 secondary evaluation)",
                               "labelled_blind": None, "criterion": None, "labels": None, "ambiguous": [],
                               "items": items}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(items)} items; no automatic labels or scores included)")


if __name__ == "__main__":
    main()
