"""A15 (2026-11-16): build the combined TriviaQA development cache <preset>__<tag>_a15 (CPU, no model).

    python -m src.plus.a15_cache --dataset triviaqa --config configs/experiments/plus_short.yaml

Combines, without recomputing anything:
  * the existing development questions of <preset>__<tag> (protocol split: 700 train + 150 val; its old
    test split is never read or linked), and
  * the A15 pool <preset>__<tag>_pool5k (data/plus/triviaqa_pool5k_ids.json: 4,500 train + 500 val).
Result: split.json train 5,200 / val 650 / test [] (fixed by beat_plan §15 A15.1); features/<id>.pt as
SYMLINKS to the two caches (no copy); index.json and generations.jsonl rows of those ids; labels/<set>.json
for the four labellers (fuzzy, match_or_rouge, rouge_diff, bleurt), merged, scope "dev"; plus/ signals.json
merged and pooled_{last,mean}.npy concatenated (~1.7 GB each for 6,350 answers). Every existing
TrackLGD+ tool then runs on it unchanged with --override cache_tag=<tag>_a15. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.plus.protocol import plus_split
from src.utils.config import PROJECT_ROOT, add_common_args, dataset_cache_dir, load_config
from src.utils.logging_utils import get_logger, read_json, write_json

LABEL_SETS = ["fuzzy", "match_or_rouge", "rouge_diff", "bleurt"]
POOL_FILE = PROJECT_ROOT / "data" / "plus" / "triviaqa_pool5k_ids.json"


def build(cfg: dict, pool_file: Path = POOL_FILE, log=print) -> Path:
    ds, tag = cfg["dataset"]["name"], cfg.get("cache_tag")
    if not tag or tag.endswith("_a15"):
        raise ValueError("run with the base answer setup's config (e.g. plus_short, cache_tag short)")
    old = dataset_cache_dir(cfg)
    pool = dataset_cache_dir({**cfg, "cache_tag": f"{tag}_pool5k"})
    out = dataset_cache_dir({**cfg, "cache_tag": f"{tag}_a15"})
    if (out / "split.json").exists():
        raise FileExistsError(f"{out}/split.json exists: the A15 cache is built once")
    sp = plus_split({**cfg, "dataset": {**cfg["dataset"], "split": {**cfg["dataset"]["split"], "oof_k": None}}},
                    read_json(old / "split.json"), ds)
    assert not sp["test"]
    rec = read_json(pool_file)
    tr = list(sp["train"]) + list(rec["train"])
    va = list(sp["val"]) + list(rec["val"])
    src = {**{i: old for i in sp["train"] + sp["val"]}, **{i: pool for i in rec["train"] + rec["val"]}}
    if len(src) != len(tr) + len(va):
        raise ValueError("the old development ids and the pool overlap")
    pool_split = read_json(pool / "split.json")
    if sorted(pool_split["train"]) != sorted(rec["train"] + rec["val"]) or pool_split["val"] or pool_split["test"]:
        raise ValueError(f"{pool}/split.json does not hold exactly the pool ids (as all-train)")
    ids = tr + va
    (out / "features").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    (out / "plus").mkdir(exist_ok=True)
    # features: symlinks (checked to exist)
    for i in ids:
        f = src[i] / "features" / f"{i}.pt"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing (pool5k_feats not run?)")
        (out / "features" / f"{i}.pt").symlink_to(f.resolve())
    # index + generations
    idx = {d: read_json(d / "index.json") for d in (old, pool)}
    ex = {d: {e["id"]: e for e in idx[d]["examples"]} for d in idx}
    for k in ("top_k", "llm", "store_dtype"):
        if idx[old].get(k) != idx[pool].get(k):
            raise ValueError(f"index.json {k} differs between {old} and {pool}")
    write_json(out / "index.json", {**{k: v for k, v in idx[old].items() if k != "examples"}, "n": len(ids),
                                    "a15_sources": {"old": str(old), "pool": str(pool)},
                                    "examples": [ex[src[i]][i] for i in ids]})
    gens = {}
    for d in (old, pool):
        with open(d / "generations.jsonl", encoding="utf-8") as fh:
            for r in map(json.loads, filter(str.strip, fh)):
                if src.get(r["id"]) == d:
                    gens[r["id"]] = r
    with open(out / "generations.jsonl", "w", encoding="utf-8") as fh:
        for i in ids:
            fh.write(json.dumps(gens[i], ensure_ascii=False) + "\n")
    lab = {i: int(ex[src[i]][i]["label"]) for i in ids}
    write_json(out / "split.json", {"train": tr, "val": va, "test": [],
                                    "label_counts": {k: {"hallucination": sum(lab[i] for i in v),
                                                         "fact": sum(1 - lab[i] for i in v)}
                                                     for k, v in (("train", tr), ("val", va), ("test", []))},
                                    "a15": {"old_train": len(sp["train"]), "old_val": len(sp["val"]),
                                            "pool_train": len(rec["train"]), "pool_val": len(rec["val"])}})
    # labellers
    for s in LABEL_SETS:
        L = {d: read_json(d / "labels" / f"{s}.json") for d in (old, pool)}
        merged = {}
        for i in ids:
            v = L[src[i]]["labels"].get(i)
            if v is None:
                raise ValueError(f"label set {s}: no label for {i} in {src[i]}")
            merged[i] = int(v)
        write_json(out / "labels" / f"{s}.json", {"set": s, "method": L[old]["method"], "n": len(merged),
                                                  "ids_scope": "dev", "a15_merged_from": [str(old), str(pool)],
                                                  "labels": merged})
    # signals + pooled states
    sig = {d: read_json(d / "plus" / "signals.json")["signals"] for d in (old, pool)}
    write_json(out / "plus" / "signals.json", {"signals": {i: sig[src[i]][i] for i in ids}})
    pid = {d: {i: j for j, i in enumerate(read_json(d / "plus" / "pooled_ids.json")["ids"])} for d in (old, pool)}
    for k in ("last", "mean"):
        A = {d: np.load(d / "plus" / f"pooled_{k}.npy", mmap_mode="r") for d in (old, pool)}
        if A[old].shape[1:] != A[pool].shape[1:] or A[old].dtype != A[pool].dtype:
            raise ValueError(f"pooled_{k}: shapes/dtypes differ")
        M = np.lib.format.open_memmap(out / "plus" / f"pooled_{k}.npy", mode="w+", dtype=A[old].dtype,
                                      shape=(len(ids),) + A[old].shape[1:])
        for j, i in enumerate(ids):
            M[j] = A[src[i]][pid[src[i]][i]]
        M.flush(); del M
    write_json(out / "plus" / "pooled_ids.json", {"ids": ids, "pools": ["last", "mean"], "a15": True})
    log(f"A15 cache {out}: train {len(tr)} (pos {np.mean([lab[i] for i in tr]):.3f}), val {len(va)} "
        f"(pos {np.mean([lab[i] for i in va]):.3f}); labels {LABEL_SETS}; pooled + signals merged")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    log = get_logger("a15_cache", dataset_cache_dir({**cfg, "cache_tag": f"{cfg.get('cache_tag')}_a15"}) / "a15_cache.log")
    build(cfg, log=log.info)


if __name__ == "__main__":
    main()
