"""A15 (2026-11-16), step 0 (CPU, raw questions only): draw and SEAL a NEW TriviaQA fresh test set (fresh2),
then draw the enlarged training pool from what is left. Nothing here reads an answer, label, feature or score.

    python scripts/make_triviaqa_v2_pools.py            # writes once; refuses to overwrite
    python scripts/make_triviaqa_v2_pools.py --check    # re-derive and compare with the written files

Candidates: the TriviaQA dev files the main pool came from (scripts/make_fresh_pools.candidates), minus,
by id AND by normalised question text:
  * every pool make_fresh_pools.used_questions excludes (main pool train/val/test, the old extra test pool,
    every data/processed/triviaqa*/questions.jsonl, which now includes triviaqa__short_fresh),
  * the sealed fresh set docs/fresh_test_ids/triviaqa.json (also excluded explicitly),
  * every question in any cache/*/triviaqa/generations.jsonl,
  * for fresh2 only: the never-used extra-training pool data/plus/triviaqa_train_extra_ids.json (an earlier
    drawn pool, so fresh2 contains no question that was ever drawn for anything).
Draws (seeds fixed here): fresh2 = 1,000 (seed 2030); training pool = 5,000 from the remaining candidates,
the extra-training pool included (seed 2031), split once into 4,500 train + 500 validation (seed 2032).
Outputs:
  docs/fresh_test_ids/triviaqa_fresh2.json    SEALED (opened by UNSEAL triviaqa_fresh2 <sha16>)
  data/plus/triviaqa_pool5k_ids.json          training pool: "train" (4,500) and "val" (500) ids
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

FRESH2_SEED, POOL_SEED, SPLIT_SEED = 2030, 2031, 2032
N_FRESH2, N_POOL, N_POOL_VAL = 1000, 5000, 500
SEALED = ROOT / "docs" / "fresh_test_ids" / "triviaqa_fresh2.json"
POOL = ROOT / "data" / "plus" / "triviaqa_pool5k_ids.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ds = "triviaqa"
    cfg = load_config(None, ds)
    used_ids, used_q, why = MF.used_questions(ds, cfg)
    old_fresh = json.loads((ROOT / "docs" / "fresh_test_ids" / "triviaqa.json").read_text())["ids"]
    used_ids |= set(old_fresh); why["sealed fresh set (triviaqa.json)"] = len(old_fresh)
    n_cache = 0
    for g in sorted(ROOT.glob("cache/*/triviaqa/generations.jsonl")):
        with open(g, encoding="utf-8") as f:
            for r in map(json.loads, filter(str.strip, f)):
                used_ids.add(r["id"]); used_q.add(MF.norm_q(r["question"])); n_cache += 1
    why["cache/*/triviaqa/generations.jsonl (all rows)"] = n_cache
    extra = json.loads((ROOT / "data" / "plus" / "triviaqa_train_extra_ids.json").read_text())["ids"]
    cand, seen = [], set()
    for r in MF.candidates(ds, cfg):
        q = MF.norm_q(r["question"])
        if r["id"] in used_ids or q in used_q or q in seen:
            continue
        seen.add(q); cand.append(r)
    extra_set = set(extra)
    c_fresh = [r for r in cand if r["id"] not in extra_set]
    fresh2 = MF.draw(ds, c_fresh, N_FRESH2, FRESH2_SEED)
    f_ids = [r["id"] for r in fresh2]
    f_q = {MF.norm_q(r["question"]) for r in fresh2}
    rest = [r for r in cand if r["id"] not in set(f_ids) and MF.norm_q(r["question"]) not in f_q]
    if len(rest) < N_POOL:
        sys.exit(f"only {len(rest)} unused questions remain for the training pool (< {N_POOL})")
    pool = MF.draw(ds, rest, N_POOL, POOL_SEED)
    p_ids = [r["id"] for r in pool]
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(p_ids))
    val = sorted(p_ids[i] for i in perm[:N_POOL_VAL]); tr = sorted(p_ids[i] for i in perm[N_POOL_VAL:])
    assert not (set(f_ids) & set(p_ids)) and not (set(f_ids) & extra_set) and not (set(f_ids) & used_ids)
    assert not (f_q & used_q) and not ({MF.norm_q(r["question"]) for r in pool} & (used_q | f_q))
    today = dt.date.today().isoformat()
    sealed = {"dataset": ds, "set": "fresh2", "purpose": "SEALED second fresh test set (amendment A15, 2026-11-16)",
              "created": today, "seed": FRESH2_SEED, "n": len(f_ids), "n_candidates_after_exclusion": len(cand),
              "n_candidates_for_fresh2": len(c_fresh), "excluded_pools": why,
              "also_excluded_for_fresh2": "data/plus/triviaqa_train_extra_ids.json (1,000, never used)",
              "source": "same source files as the main pool", "ids_sha256": MF.ids_sha256(f_ids), "ids": f_ids}
    poolrec = {"dataset": ds, "purpose": "A15 enlarged TRAINING pool (train + validation); disjoint from both fresh sets",
               "created": today, "seed": POOL_SEED, "split_seed": SPLIT_SEED, "n": len(p_ids),
               "n_from_train_extra_pool": len(set(p_ids) & extra_set),
               "ids_sha256": MF.ids_sha256(sorted(p_ids)), "train": tr, "val": val}
    if a.check:
        old = json.loads(SEALED.read_text()); oldp = json.loads(POOL.read_text())
        print("fresh2", "matches" if old["ids"] == f_ids else "DOES NOT match",
              "| pool", "matches" if (oldp["train"], oldp["val"]) == (tr, val) else "DOES NOT match")
        return
    for f, obj in ((SEALED, sealed), (POOL, poolrec)):
        if f.exists():
            sys.exit(f"{f} exists: drawn once, never redrawn (use --check)")
    for f, obj in ((SEALED, sealed), (POOL, poolrec)):
        f.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    print(f"{len(cand)} unused candidates ({len(c_fresh)} outside the extra-training pool) -> fresh2 {len(f_ids)} "
          f"(sha16 {sealed['ids_sha256'][:16]}); pool {len(p_ids)} = {len(tr)} train + {len(val)} val "
          f"({poolrec['n_from_train_extra_pool']} from the extra-training pool); {len(rest) - len(p_ids)} left unused")
    print("excluded:", why)


if __name__ == "__main__":
    main()
