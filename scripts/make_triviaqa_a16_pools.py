"""A16 (2026-11-17), step 0 (CPU, raw questions only): draw and SEAL a third TriviaQA fresh test set (fresh3),
then draw the nested A16 training pool from what is left. Nothing here reads an answer, label, feature or score.

    python scripts/make_triviaqa_a16_pools.py            # writes once; refuses to overwrite
    python scripts/make_triviaqa_a16_pools.py --count    # only print the availability count
    python scripts/make_triviaqa_a16_pools.py --check    # re-derive and compare with the written files

Source (SOURCE_FILES): TriviaQA rc web-train + wikipedia-train. The rc dev files every earlier pool came from
have only ~800 unused questions left, fewer than one test set; TriviaQA's train and dev parts are random splits
of the same question collection. The unfiltered-only questions (no evidence documents) are not used, so the
source is the rc collection, as before.
Excluded, by id AND by normalised question text: everything scripts/make_triviaqa_v2_pools.py excluded
(main/extra/processed pools, every cache's generations), plus fresh (triviaqa.json), fresh2, the extra-training
pool and pool5k (their texts looked up in the dev files they came from).
Draws (seeds fixed here): fresh3 = 1,000 (seed 2040), then one permutation of the rest (seed 2041):
  val 2,000 | t10k 10,000 | t20k_add 10,000 | t40k_add 20,000   (nested: 10k = t10k, 20k = + t20k_add,
  40k = + t40k_add; one validation set for every size).
Outputs:
  docs/fresh_test_ids/triviaqa_fresh3.json    SEALED (opened by `UNSEAL triviaqa_fresh3 <sha16>` in final_config_a16.md)
  data/plus/triviaqa_a16_ids.json             training pool blocks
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
from src.data.loaders import load_triviaqa  # noqa: E402
from src.utils.config import load_config  # noqa: E402

SOURCE_FILES = ["Trivia dataset/trivia rc/qa/web-train.json", "Trivia dataset/trivia rc/qa/wikipedia-train.json"]
ALL_ANSWERED = ["Trivia dataset/trivia rc/qa/web-dev.json", "Trivia dataset/trivia rc/qa/wikipedia-dev.json",
                "Trivia dataset/trivia rc/qa/verified-web-dev.json", "Trivia dataset/trivia rc/qa/verified-wikipedia-dev.json",
                "Trivia dataset/trivia rc/qa/web-train.json", "Trivia dataset/trivia rc/qa/wikipedia-train.json",
                "Trivia dataset/triviaqa-unfiltered/unfiltered-web-dev.json",
                "Trivia dataset/triviaqa-unfiltered/unfiltered-web-train.json"]
FRESH3_SEED, POOL_SEED = 2040, 2041
N_FRESH3 = 1000
BLOCKS = [("val", 2000), ("t10k", 10000), ("t20k_add", 10000), ("t40k_add", 20000)]
SEALED = ROOT / "docs" / "fresh_test_ids" / "triviaqa_fresh3.json"
POOL = ROOT / "data" / "plus" / "triviaqa_a16_ids.json"


def used(cfg):
    ids, qs, why = MF.used_questions("triviaqa", cfg)
    for f in ("docs/fresh_test_ids/triviaqa.json", "docs/fresh_test_ids/triviaqa_fresh2.json",
              "data/plus/triviaqa_train_extra_ids.json"):
        x = json.loads((ROOT / f).read_text())["ids"]; ids |= set(x); why[f] = len(x)
    pk = json.loads((ROOT / "data/plus/triviaqa_pool5k_ids.json").read_text())
    ids |= set(pk["train"] + pk["val"]); why["data/plus/triviaqa_pool5k_ids.json"] = len(pk["train"] + pk["val"])
    n = 0
    for g in sorted(ROOT.glob("cache/*/triviaqa/generations.jsonl")):
        for r in map(json.loads, filter(str.strip, open(g, encoding="utf-8"))):
            ids.add(r["id"]); qs.add(MF.norm_q(r["question"])); n += 1
    why["cache/*/triviaqa/generations.jsonl (all rows)"] = n
    for r in load_triviaqa(root_of(cfg), cfg):       # texts of the id-only pools (they came from the dev files)
        if r["id"] in ids:
            qs.add(MF.norm_q(r["question"]))
    return ids, qs, why


def root_of(cfg):
    r = Path(cfg["paths"]["raw_data_root"])
    return r if r.is_absolute() else ROOT / r


def load(cfg, files):
    return load_triviaqa(root_of(cfg), {**cfg, "dataset": {**cfg["dataset"], "files": list(files)}})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    cfg = load_config(None, "triviaqa")
    used_ids, used_q, why = used(cfg)
    free = lambda r: r["id"] not in used_ids and MF.norm_q(r["question"]) not in used_q
    if a.count:
        seen, allr = set(), []
        for f in ALL_ANSWERED:
            for r in load(cfg, [f]):
                q = MF.norm_q(r["question"])
                if q not in seen:
                    seen.add(q); allr.append(r)
        print(f"all answered files: {len(allr)} unique questions, {sum(map(free, allr))} unused; excluded: {why}")
    cand, seen = [], set()
    for r in load(cfg, SOURCE_FILES):
        q = MF.norm_q(r["question"])
        if free(r) and q not in seen:
            seen.add(q); cand.append(r)
    print(f"rc train (web + wikipedia): {len(cand)} unused unique questions")
    if a.count:
        return
    fresh3 = MF.draw("triviaqa", cand, N_FRESH3, FRESH3_SEED)
    f_ids = [r["id"] for r in fresh3]
    f_set, f_q = set(f_ids), {MF.norm_q(r["question"]) for r in fresh3}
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
    sealed = {"dataset": "triviaqa", "set": "fresh3", "purpose": "SEALED third fresh test set (amendment A16, 2026-11-17)",
              "created": today, "seed": FRESH3_SEED, "n": len(f_ids), "source_files": SOURCE_FILES,
              "n_candidates_after_exclusion": len(cand), "excluded_pools": why,
              "ids_sha256": MF.ids_sha256(f_ids), "ids": f_ids}
    poolrec = {"dataset": "triviaqa", "purpose": "A16 nested TRAINING pool (validation + 10k/20k/40k train blocks); "
               "disjoint from fresh, fresh2, fresh3 and everything used before", "created": today,
               "seed": POOL_SEED, "source_files": SOURCE_FILES, "n": need, "sizes": {"10k": ["t10k"],
               "20k": ["t10k", "t20k_add"], "40k": ["t10k", "t20k_add", "t40k_add"]},
               "ids_sha256": MF.ids_sha256(sorted(allp)), "blocks": blocks}
    if a.check:
        old, oldp = json.loads(SEALED.read_text()), json.loads(POOL.read_text())
        print("fresh3", "matches" if old["ids"] == f_ids else "DOES NOT match",
              "| pool", "matches" if oldp["blocks"] == blocks else "DOES NOT match")
        return
    for f in (SEALED, POOL):
        if f.exists():
            sys.exit(f"{f} exists: drawn once, never redrawn (use --check)")
    for f, obj in ((SEALED, sealed), (POOL, poolrec)):
        f.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    print(f"fresh3 {len(f_ids)} (sha16 {sealed['ids_sha256'][:16]}); pool {need} = "
          + ", ".join(f"{n} {len(v)}" for n, v in blocks.items()) + f"; {len(rest) - need} rc-train questions left unused")
    print("excluded:", why)


if __name__ == "__main__":
    main()
