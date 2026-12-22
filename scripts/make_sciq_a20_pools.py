"""A20 (2026-11-21; docs/beat_plan.md §19.1), step 0 (CPU, ids only): carve and SEAL a new SciQ test set fresh_a20 from the
A17 training block t7k5_add, and write the A20 training pool. Nothing here reads an answer, label, feature or score: the
only input is the A17 pool file data/plus/sciq_a17_ids.json (ids).

    python scripts/make_sciq_a20_pools.py            # writes once; refuses to overwrite
    python scripts/make_sciq_a20_pools.py --check    # re-derive and compare with the written files (writes nothing)

Draw (seed fixed here): fresh_a20 = 1,000 of the 2,500 t7k5_add ids (sorted ids, numpy default_rng(2060).permutation, the
first 1,000, then sorted). The rest of t7k5_add (1,500) becomes t7k5_rest.
Outputs:
  docs/fresh_test_ids/sciq_fresh_a20.json   SEALED (opened by `UNSEAL sciq_fresh_a20 <sha16>` in docs/final_config_a20.md,
                                             written only after the validation decision)
  data/plus/sciq_a20_ids.json               val = A17 val (1,000), t5k = A17 t5k (5,000), t7k5_rest (1,500); 6k5 = t5k + t7k5_rest
The answers of fresh_a20 already exist in the A17 master cache (short_a17); no A20 code reads them except through the seal
(src.plus.a20.build_fresh, protocol.require_unsealed). HARD RULE: no model that trained on a t7k5_add question (G7k5, FT7k5,
SP7k5, ENS, ...) is ever scored on fresh_a20 (src.plus.a20.hard_rule_*).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A17_POOL = ROOT / "data" / "plus" / "sciq_a17_ids.json"
SEALED = ROOT / "docs" / "fresh_test_ids" / "sciq_fresh_a20.json"
POOL = ROOT / "data" / "plus" / "sciq_a20_ids.json"
FRESH_SEED = 2060
N_FRESH = 1000


def ids_sha256(ids: list[str]) -> str:
    """= src.plus.protocol._ids_sha256 (sha256 of the ids joined by newlines, in the order given)."""
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def derive(a17: dict) -> tuple[list[str], dict]:
    """A17 pool record -> (fresh_a20 ids, A20 blocks). Pure function of the ids and FRESH_SEED."""
    b = a17["blocks"]
    allp = sorted(i for v in b.values() for i in v)
    if ids_sha256(allp) != a17["ids_sha256"]:
        raise ValueError("data/plus/sciq_a17_ids.json was edited (ids_sha256 mismatch)")
    add = sorted(b["t7k5_add"])
    if len(add) < N_FRESH + 1:
        raise ValueError(f"t7k5_add has {len(add)} ids (< {N_FRESH + 1})")
    perm = np.random.default_rng(FRESH_SEED).permutation(len(add))
    fresh = sorted(add[i] for i in perm[:N_FRESH])
    fs = set(fresh)
    rest = [i for i in add if i not in fs]
    blocks = {"val": sorted(b["val"]), "t5k": sorted(b["t5k"]), "t7k5_rest": rest}
    tr = blocks["t5k"] + blocks["t7k5_rest"]
    assert len(fresh) == N_FRESH and len(rest) == len(add) - N_FRESH and not (fs & set(tr)) and not (fs & set(blocks["val"]))
    assert not (set(blocks["val"]) & set(tr)) and fs <= set(add)
    return fresh, blocks


def records(a17: dict, today: str | None = None) -> tuple[dict, dict]:
    fresh, blocks = derive(a17)
    today = today or dt.date.today().isoformat()
    allp = sorted(i for v in blocks.values() for i in v)
    sealed = {"dataset": "sciq", "set": "fresh_a20",
              "purpose": "SEALED SciQ test set (amendment A20, 2026-11-21), carved from the A17 training block t7k5_add",
              "created": today, "seed": FRESH_SEED, "n": len(fresh),
              "drawn_from": "data/plus/sciq_a17_ids.json, block t7k5_add (2,500 ids, sorted; default_rng(seed).permutation, "
                            "first 1,000, sorted)",
              "a17_pool_ids_sha256": a17["ids_sha256"],
              "note": "former training data of G7k5 / FT7k5 / SP7k5 / ENS (A17/A18): none of those may ever be scored here. "
                      "No model evaluated in A20 trained on these questions, and they were never scored. Their answers and "
                      "labels exist in the A17 master cache (short_a17) and are read only through the seal.",
              "ids_sha256": ids_sha256(fresh), "ids": fresh}
    poolrec = {"dataset": "sciq", "purpose": "A20 TRAINING pool: A17 val + t5k + the 1,500 t7k5_add questions not in fresh_a20",
               "created": today, "from": "data/plus/sciq_a17_ids.json", "a17_pool_ids_sha256": a17["ids_sha256"],
               "n": len(allp), "sizes": {"6k5": ["t5k", "t7k5_rest"]},
               "fresh_a20_ids_sha256": sealed["ids_sha256"], "ids_sha256": ids_sha256(allp), "blocks": blocks}
    return sealed, poolrec


def main(argv=None, a17_file: Path = A17_POOL, sealed_file: Path = SEALED, pool_file: Path = POOL):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    a17 = json.loads(Path(a17_file).read_text())
    sealed, poolrec = records(a17)
    if a.check:
        old, oldp = json.loads(Path(sealed_file).read_text()), json.loads(Path(pool_file).read_text())
        ok = old["ids"] == sealed["ids"] and old["ids_sha256"] == sealed["ids_sha256"] and oldp["blocks"] == poolrec["blocks"]
        print("fresh_a20 and pool", "match" if ok else "DO NOT match", "the derivation")
        return 0 if ok else 1
    for f in (sealed_file, pool_file):
        if Path(f).exists():
            sys.exit(f"{f} exists: drawn once, never redrawn (use --check)")
    Path(sealed_file).write_text(json.dumps(sealed, indent=1) + "\n", encoding="utf-8")
    Path(pool_file).write_text(json.dumps(poolrec, indent=1) + "\n", encoding="utf-8")
    print(f"fresh_a20 {sealed['n']} (seed {FRESH_SEED}; sha16 {sealed['ids_sha256'][:16]}); pool: "
          + ", ".join(f"{k} {len(v)}" for k, v in poolrec["blocks"].items()) + "; 6k5 train = t5k + t7k5_rest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
