"""D3 (amendment A11): split every human-label file once, seeded, into an ANCHOR half (may anchor the
noise model) and an EVAL half (measures label accuracy only; never used for training or any choice
other than the rules that are declared to use it, e.g. D2).

Only the ids are read, never the labels, so the split cannot depend on them. Pending files (the
five 100-answer samples) are split from their _TODO / to_label id lists, so the split is fixed
before the labels exist.

    python scripts/human_split.py            # writes docs/manual_labels/human_split.json (refuses to overwrite)
"""
from __future__ import annotations

import hashlib
import json
import random
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "manual_labels"
OUT = MD / "human_split.json"
SEED = 20261106

# (name, dataset, setup, source of the ids)
FILES = [
    ("triviaqa_hs_30", "triviaqa", "hs", "triviaqa_hs_30.json"),
    ("truthfulqa_hs_30_gate", "truthfulqa", "hs", "truthfulqa_hs_30_gate.json"),
    ("truthfulqa_short_40", "truthfulqa", "short", "truthfulqa_short_40.json"),
    ("truthfulqa_short_30_v1", "truthfulqa", "short", "truthfulqa_short_30_v1.json"),
    ("triviaqa_short_100_s3101", "triviaqa", "short", "triviaqa_short_100_s3101_TODO.json"),
    ("triviaqa_hs_100_s3102", "triviaqa", "hs", "triviaqa_hs_100_s3102_TODO.json"),
    ("sciq_short_100_s3103", "sciq", "short", "sciq_short_100_s3103_TODO.json"),
    ("sciq_hs_100_s3104", "sciq", "hs", "sciq_hs_100_s3104_TODO.json"),
    ("truthfulqa_short_100_s3105", "truthfulqa", "short", "truthfulqa_short_100_s3105_TODO.json"),
]


def file_ids(src: str) -> list[str]:
    d = json.loads((MD / src).read_text(encoding="utf-8"))
    if "items" in d:                       # pending sample: ids from the items, labels don't exist yet
        return sorted(it["id"] for it in d["items"])
    return sorted(d["labels"].keys())      # labelled file: keys only, values are never read


def split(name: str, ids: list[str]) -> tuple[list[str], list[str]]:
    rng = random.Random(SEED + zlib.crc32(name.encode()))
    perm = ids[:]
    rng.shuffle(perm)
    h = len(perm) // 2
    return sorted(perm[:h]), sorted(perm[h:])


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the split is made once (D3) and never redone")
    rec = {"rule": "D3 (A11, 2026-11-06): seeded 50/50 split on ids only; anchor = may anchor the noise "
                   "model; eval = label accuracy only", "seed": SEED,
           "seed_per_file": "SEED + crc32(name); random.Random.shuffle of the sorted ids; first half = anchor",
           "files": {}}
    for name, ds, setup, src in FILES:
        ids = file_ids(src)
        a, e = split(name, ids)
        assert not set(a) & set(e) and len(a) + len(e) == len(ids)
        rec["files"][name] = {"dataset": ds, "setup": setup, "source": src, "n": len(ids),
                              "anchor": a, "eval": e}
    body = json.dumps(rec["files"], sort_keys=True).encode()
    rec["sha256_files"] = hashlib.sha256(body).hexdigest()
    OUT.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    for n, f in rec["files"].items():
        print(f"{n:28s} n={f['n']:3d} anchor={len(f['anchor']):3d} eval={len(f['eval']):3d}")
    print("sha256", rec["sha256_files"])


if __name__ == "__main__":
    main()
