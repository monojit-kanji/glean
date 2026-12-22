"""A16 (2026-11-17): build the training view <preset>__<tag>_a16_<size> of the A16 master cache (CPU, no model).

    python -m src.plus.a16_view --dataset triviaqa --config configs/experiments/plus_short.yaml --size 10k

The master cache <preset>__<tag>_a16 holds the answers and labels of the generated A16 blocks and the COMPACT
features (features.store_scope=answer) of the extracted ones (data/plus/triviaqa_a16_ids.json). A view is what
one training size sees:
  split.json   train = the blocks of `sizes[<size>]` (10k: t10k; 20k: + t20k_add; 40k: + t40k_add),
               val = the "val" block (2,000, the same for every size), test = []
  features/    SYMLINKS to the master's files (no copy), index.json, generations.jsonl, labels/<set>.json
Signals and pooled states are written afterwards by `python -m src.plus.pool_features ... cache_tag=<tag>_a16_<size>
--pools last` (the run_experiment.pbs stage a16_view does both). Every TrackLGD+ tool then runs unchanged with
--override cache_tag=<tag>_a16_<size> graph.token_scope=answer. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils.config import PROJECT_ROOT, add_common_args, dataset_cache_dir, load_config
from src.utils.logging_utils import get_logger, read_json, write_json

LABEL_SETS = ["fuzzy", "match_or_rouge", "rouge_diff", "bleurt"]
POOL_FILE = PROJECT_ROOT / "data" / "plus" / "triviaqa_a16_ids.json"
# A17 (2026-11-20): the same views for the SciQ pool. A17 trains no noise model, so its views carry only the fuzzy
# label file (SciQ's primary labels are the generation-time fuzzy labels; rule D unchanged).
POOLS = {"a16": (POOL_FILE, LABEL_SETS), "a17": (PROJECT_ROOT / "data" / "plus" / "sciq_a17_ids.json", ["fuzzy"])}


def view_tag(cfg: dict, size: str, key: str = "a16") -> str:
    tag = cfg.get("cache_tag")
    if not tag or "_a16" in tag or "_a17" in tag:
        raise ValueError("run with the base answer setup's config (e.g. plus_short, cache_tag short)")
    return f"{tag}_{key}_{size}"


def build(cfg: dict, size: str, pool_file: Path | None = None, log=print, key: str = "a16") -> Path:
    pool_file = pool_file or POOLS[key][0]
    label_sets = POOLS[key][1]
    rec = read_json(pool_file)
    if size not in rec["sizes"]:
        raise ValueError(f"unknown size {size}; have {list(rec['sizes'])}")
    tag = view_tag(cfg, size, key)
    master = dataset_cache_dir({**cfg, "cache_tag": f"{cfg['cache_tag']}_{key}"})
    out = dataset_cache_dir({**cfg, "cache_tag": tag})
    if (out / "split.json").exists():
        raise FileExistsError(f"{out}/split.json exists: a view is built once")
    tr = sorted(i for b in rec["sizes"][size] for i in rec["blocks"][b])
    va = sorted(rec["blocks"]["val"])
    ids = tr + va
    if len(set(ids)) != len(ids):
        raise ValueError("train and val blocks overlap")
    idx = read_json(master / "index.json")
    if idx.get("store_scope") != "answer":
        raise ValueError(f"{master}/index.json: store_scope {idx.get('store_scope')!r}, expected 'answer' (compact)")
    ex = {e["id"]: e for e in idx["examples"]}
    missing = [i for i in ids if i not in ex or not (master / "features" / ex[i]["file"]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} ids of size {size} have no features in {master} "
                                f"(e.g. {missing[:3]}): run a16_feats for its blocks first")
    (out / "features").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    (out / "plus").mkdir(exist_ok=True)
    for i in ids:
        (out / "features" / f"{i}.pt").symlink_to((master / "features" / ex[i]["file"]).resolve())
    write_json(out / "index.json", {**{k: v for k, v in idx.items() if k != "examples"}, "n": len(ids),
                                    "a16_view": {"master": str(master), "size": size},
                                    "examples": [{**ex[i], "file": f"{i}.pt"} for i in ids]})
    gens = {}
    with open(master / "generations.jsonl", encoding="utf-8") as fh:
        for r in map(json.loads, filter(str.strip, fh)):
            gens[r["id"]] = r
    with open(out / "generations.jsonl", "w", encoding="utf-8") as fh:
        for i in ids:
            fh.write(json.dumps(gens[i], ensure_ascii=False) + "\n")
    lab = {i: int(ex[i]["label"]) for i in ids}
    write_json(out / "split.json", {"train": tr, "val": va, "test": [],
                                    "label_counts": {k: {"hallucination": sum(lab[i] for i in v),
                                                         "fact": sum(1 - lab[i] for i in v)}
                                                     for k, v in (("train", tr), ("val", va), ("test", []))},
                                    key: {"size": size, "blocks": rec["sizes"][size], "pool_sha256": rec["ids_sha256"]}})
    for s in label_sets:
        L = read_json(master / "labels" / f"{s}.json")
        sub = {}
        for i in ids:
            v = L["labels"].get(i)
            if v is None:
                raise ValueError(f"label set {s}: no label for {i} in {master}")
            sub[i] = int(v)
        write_json(out / "labels" / f"{s}.json", {"set": s, "method": L["method"], "n": len(sub), "ids_scope": "dev",
                                                  "a16_view_of": str(master), "labels": sub})
    log(f"{key.upper()} view {out}: train {len(tr)} (pos {np.mean([lab[i] for i in tr]):.3f}), val {len(va)} "
        f"(pos {np.mean([lab[i] for i in va]):.3f}); labels {label_sets}; next: pool_features --pools last")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--size", required=True, help="A16: 10k | 20k | 40k; A17: 5k | 7k5")
    ap.add_argument("--pool", default="a16", choices=sorted(POOLS), help="a16 (TriviaQA) | a17 (SciQ)")
    ap.add_argument("--print-tag", action="store_true", help="only print the view's cache_tag")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    if args.print_tag:
        print(view_tag(cfg, args.size, args.pool))
        return
    out = dataset_cache_dir({**cfg, "cache_tag": view_tag(cfg, args.size, args.pool)})
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("a16_view", out / "a16_view.log")
    build(cfg, args.size, log=log.info, key=args.pool)


if __name__ == "__main__":
    main()
