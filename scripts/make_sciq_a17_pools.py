"""A17 (2026-11-20), step 0 (CPU, raw questions only): draw and SEAL a new SciQ test set (sciq fresh_a17), then draw the
nested A17 training pool from what is left. Nothing here reads an answer, label, feature or score.

    python scripts/make_sciq_a17_pools.py            # writes once; refuses to overwrite
    python scripts/make_sciq_a17_pools.py --count    # only print the availability count
    python scripts/make_sciq_a17_pools.py --check    # re-derive and compare with the written files

Source: SciQ train (ids sciq2_<row>; the test and validation splits are fully used). Excluded, by id AND by normalised
question text: everything scripts/make_fresh_pools.py excluded for SciQ (main/extra pools, every processed SciQ pool,
the 32 few-shot exemplar rows), the first SciQ fresh set (docs/fresh_test_ids/sciq.json), the extra-training pool
(data/plus/sciq_train_extra_ids.json) and every cache's SciQ generations. 9,558 questions were unused on 2026-11-20.
Draws (seeds fixed here): fresh_a17 = 1,000 (seed 2050), then one permutation of the rest (seed 2051):
  val 1,000 | t5k 5,000 | t7k5_add 2,500   (nested: 5k = t5k, 7k5 = t5k + t7k5_add; one validation set for both)
Outputs:
  docs/fresh_test_ids/sciq_fresh_a17.json   SEALED (opened by `UNSEAL sciq_fresh_a17 <sha16>` in docs/final_config_a17.md)
  data/plus/sciq_a17_ids.json               training pool blocks
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import make_fresh_pools as MF  # noqa: E402
from src.utils.config import load_config  # noqa: E402

SOURCE_FILES = ["Sciq/test-00000-of-00001.parquet", "Sciq/validation-00000-of-00001.parquet", "Sciq/train-00000-of-00001.parquet"]
FRESH_SEED, POOL_SEED = 2050, 2051
N_FRESH = 1000
BLOCKS = [("val", 1000), ("t5k", 5000), ("t7k5_add", 2500)]
SEALED = ROOT / "docs" / "fresh_test_ids" / "sciq_fresh_a17.json"
POOL = ROOT / "data" / "plus" / "sciq_a17_ids.json"


def used(cfg):
    ids, qs, why = MF.used_questions("sciq", cfg)
    for f in ("docs/fresh_test_ids/sciq.json", "data/plus/sciq_train_extra_ids.json"):
        x = json.loads((ROOT / f).read_text())["ids"]; ids |= set(x); why[f] = len(x)
    n = 0
    for g in sorted(ROOT.glob("cache/*/sciq/generations.jsonl")):
        for r in map(json.loads, filter(str.strip, open(g, encoding="utf-8"))):
            ids.add(r["id"]); qs.add(MF.norm_q(r["question"])); n += 1
    why["cache/*/sciq/generations.jsonl (all rows)"] = n
    return ids, qs, why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    cfg = load_config(None, "sciq")
    used_ids, used_q, why = used(cfg)
    allc = MF.candidates("sciq", cfg)                       # SciQ train rows, ids sciq2_<row>
    for r in allc:                                           # texts of the id-only pools (fresh, extra train)
        if r["id"] in used_ids:
            used_q.add(MF.norm_q(r["question"]))
    cand, seen = [], set()
    for r in allc:
        q = MF.norm_q(r["question"])
        if r["id"] not in used_ids and q not in used_q and q not in seen:
            seen.add(q); cand.append(r)
    print(f"SciQ train: {len(allc)} candidates, {len(cand)} never used (by id and question text); excluded: {why}")
    if a.count:
        return
    fresh = MF.draw("sciq", cand, N_FRESH, FRESH_SEED)
    f_ids = [r["id"] for r in fresh]
    f_set, f_q = set(f_ids), {MF.norm_q(r["question"]) for r in fresh}
    rest = sorted((r for r in cand if r["id"] not in f_set and MF.norm_q(r["question"]) not in f_q), key=lambda r: r["id"])
    need = sum(n for _, n in BLOCKS)
    if len(rest) < need:
        sys.exit(f"only {len(rest)} questions left for the pool (< {need})")
    perm = np.random.default_rng(POOL_SEED).permutation(len(rest))
    blocks, k = {}, 0
    for name, n in BLOCKS:
        blocks[name] = sorted(rest[i]["id"] for i in perm[k:k + n]); k += n
    allp = [i for b in blocks.values() for i in b]
    assert len(set(allp)) == need and not (set(allp) & f_set) and not (set(allp) & used_ids) and not (f_set & used_ids)
    texts = {r["id"]: MF.norm_q(r["question"]) for r in rest}
    assert not ({texts[i] for i in allp} & (used_q | f_q)) and not (f_q & used_q)
    today = dt.date.today().isoformat()
    sealed = {"dataset": "sciq", "set": "fresh_a17", "purpose": "SEALED new SciQ test set (amendment A17, 2026-11-20)",
              "created": today, "seed": FRESH_SEED, "n": len(f_ids), "source_files": SOURCE_FILES,
              "n_candidates_after_exclusion": len(cand), "excluded_pools": why,
              "ids_sha256": MF.ids_sha256(f_ids), "ids": f_ids}
    poolrec = {"dataset": "sciq", "purpose": "A17 nested TRAINING pool (validation + 5k/7k5 train blocks); disjoint from "
               "the first SciQ fresh set, fresh_a17 and everything used before", "created": today, "seed": POOL_SEED,
               "source_files": SOURCE_FILES, "n": need, "sizes": {"5k": ["t5k"], "7k5": ["t5k", "t7k5_add"]},
               "ids_sha256": MF.ids_sha256(sorted(allp)), "blocks": blocks}
    if a.check:
        old, oldp = json.loads(SEALED.read_text()), json.loads(POOL.read_text())
        print("fresh_a17", "matches" if old["ids"] == f_ids else "DOES NOT match",
              "| pool", "matches" if oldp["blocks"] == blocks else "DOES NOT match")
        return
    for f in (SEALED, POOL):
        if f.exists():
            sys.exit(f"{f} exists: drawn once, never redrawn (use --check)")
    for f, obj in ((SEALED, sealed), (POOL, poolrec)):
        f.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    print(f"fresh_a17 {len(f_ids)} (sha16 {sealed['ids_sha256'][:16]}); pool {need} = "
          + ", ".join(f"{n} {len(v)}" for n, v in blocks.items()) + f"; {len(rest) - need} SciQ train questions left unused")


if __name__ == "__main__":
    main()
