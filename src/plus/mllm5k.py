"""§22 (2026-11-22; docs/beat_plan.md §22): the 5k-train TriviaQA arm of the MLLM runs. A NEW module: the shared modules (and
§21's src/plus/mllm_final.py) were not edited while scripts/mllm_waiter.sh and scripts/mllm_final_waiter.sh ran.

    python -m src.plus.mllm5k run <module> <args...>   # in-process registration (below), then the unchanged module
    python -m src.plus.mllm5k split  --preset <P>      # cache/<P>__mllm5kadd/triviaqa/split.json (train = the 3,800)
    python -m src.plus.mllm5k view   --preset <P>      # cache/<P>__mllm5k/triviaqa: the 5k training view (CPU)
    python -m src.plus.mllm5k equiv  --preset <P>      # FULL vs COMPACT record -> the same G graph (cached §20 val answers)
    python -m src.plus.mllm5k fov    --preset <P>      # the sealed-test overrides of the 5k view (printed)

Registration (in this process only):
  * src.plus.mllm_final.register() (§21: fresh set "mllm", seal key triviaqa_mllm, docs/final_config_mllm.md);
  * loaders.AMEND_POOLS["mllm5k_triviaqa"] = data/plus/triviaqa_mllm5k_ids.json (block add3800; scripts/make_mllm5k_pool.py);
  * config.fresh_overrides: dataset.fresh_set=mllm with cache_tag mllm5k -> the same sealed cache as §21 (<P>__mllm_sealed).
`run` also refuses any sealed scoring (dataset.fresh_set=mllm) that is not one of the §22 configurations (cache_tag=mllm5k;
runs mllm_g5k / mllm_probes5k), or that comes before docs/final_config_mllm.md and docs/final_results_mllm.json exist.

The view (train = §20 train 1,200 + the 3,800; val = §20 val 300, unchanged):
  features/  SYMLINKS: §20 FULL records (1,500) and the new COMPACT records (3,800); G runs with graph.token_scope=answer,
             for which both give the same graph (src.data.graph_dataset.graph_item; checked by `equiv`)
  plus/      pooled_last / pooled_mean / pooled_ids / signals: the §20 rows, then the new rows, copied (no recomputation)
  index.json, generations.jsonl, split.json: the union (labels as generated); store_scope "mixed" (extract refuses it)
"""
from __future__ import annotations

import argparse
import json
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np

from src.utils.config import PROJECT_ROOT, dataset_cache_dir, load_config
from src.utils.logging_utils import read_json, write_json

CFG = "configs/experiments/mllm.yaml"
POOL_KEY, POOL_FILE, BLOCK = "mllm5k_triviaqa", PROJECT_ROOT / "data" / "plus" / "triviaqa_mllm5k_ids.json", "add3800"
POOL20 = PROJECT_ROOT / "data" / "plus" / "triviaqa_mllm_ids.json"
ADD_TAG, VIEW_TAG, BASE_TAG = "mllm5kadd", "mllm5k", "mllm"
RUNS = ("mllm_g5k", "mllm_probes5k")
FINAL_CFG = PROJECT_ROOT / "docs" / "final_config_mllm.md"
FINAL_RES = PROJECT_ROOT / "docs" / "final_results_mllm.json"


def _sha(ids) -> str:
    import hashlib
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def pool5k(pool_file: Path | None = None) -> dict:
    rec = read_json(Path(pool_file or POOL_FILE))
    if _sha(sorted(i for b in rec["blocks"].values() for i in b)) != rec["ids_sha256"]:
        raise ValueError(f"{pool_file or POOL_FILE} was edited")
    return rec


def register() -> None:
    import src.data.loaders as L
    import src.plus.mllm_final as MF
    import src.utils.config as C
    MF.register()
    L.AMEND_POOLS.setdefault(POOL_KEY, ("triviaqa", POOL_FILE.name))
    if getattr(C, "_mllm5k_registered", False):
        return
    inner = C.fresh_overrides

    def fresh_overrides(cfg: dict) -> list[str]:
        if cfg["dataset"].get("fresh_set") == MF.FSET and cfg.get("cache_tag") == VIEW_TAG:
            if cfg["dataset"]["name"] != "triviaqa":
                raise ValueError("the 5k arm exists for TriviaQA only")
            return inner({**cfg, "cache_tag": BASE_TAG})        # -> cache_tag=mllm_sealed (§21), all test, protocol off
        return inner(cfg)

    C.fresh_overrides = fresh_overrides
    for name in ("src.evaluate", "src.plus.fresh_linear"):
        if name in sys.modules and hasattr(sys.modules[name], "fresh_overrides"):
            sys.modules[name].fresh_overrides = fresh_overrides
    C._mllm5k_registered = True


def guard_sealed(mod: str, args: list[str], final_cfg: Path = FINAL_CFG, final_res: Path = FINAL_RES) -> None:
    """Refuse a sealed scoring that is not a §22 configuration, or that comes before §21 is finished."""
    if not any(a == "dataset.fresh_set=mllm" for a in args):
        return
    if mod not in ("src.evaluate", "src.plus.fresh_linear"):
        raise SystemExit(f"REFUSED: {mod} with dataset.fresh_set=mllm")
    if "cache_tag=mllm5k" not in args:
        raise SystemExit("REFUSED: this wrapper scores only the §22 5k configurations (cache_tag=mllm5k)")
    runs = [a.split("=", 1)[1] for a in args if a.startswith("train.run_name=")]
    specs = [a for i, a in enumerate(args) if i and args[i - 1] == "--spec"]
    named = runs + [s.split("/", 1)[0] for s in specs]
    if not named or any(r not in RUNS for r in named):
        raise SystemExit(f"REFUSED: runs {named}; only {RUNS} are §22 configurations")
    if not (Path(final_cfg).exists() and Path(final_res).exists()):
        raise SystemExit(f"REFUSED: {Path(final_cfg).name} and {Path(final_res).name} must exist first (§22.4)")


# ---------------------------------------------------------------- caches
def cfg_of(preset: str, tag: str = BASE_TAG) -> dict:
    return load_config(str(PROJECT_ROOT / CFG), "triviaqa", [f"llm.preset={preset}", f"cache_tag={tag}"])


def write_add_split(preset: str, pool_file: Path | None = None) -> Path:
    rec = pool5k(pool_file)
    d = dataset_cache_dir(cfg_of(preset, ADD_TAG))
    want = {"train": list(rec["blocks"][BLOCK]), "val": [], "test": [],
            "mllm5k": {"pool_sha256": rec["ids_sha256"], "note": "§22: the 3,800 new training questions (compact features)"}}
    f = d / "split.json"
    if f.exists():
        old = read_json(f)
        if (old["train"], old["val"], old["test"]) != (want["train"], [], []):
            raise ValueError(f"{f} exists with other ids")
        return f
    d.mkdir(parents=True, exist_ok=True)
    write_json(f, want)
    return f


def _gens(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return {r["id"]: r for r in map(json.loads, filter(str.strip, fh))}


def build_view(preset: str, cache_root: Path | None = None, pool_file: Path | None = None, pool20: Path | None = None,
               log=print) -> Path:
    def cdir(tag):
        d = dataset_cache_dir(cfg_of(preset, tag))
        return d if cache_root is None else Path(cache_root) / d.parent.name / d.name
    src, add, out = cdir(BASE_TAG), cdir(ADD_TAG), cdir(VIEW_TAG)
    if (out / "split.json").exists():
        raise FileExistsError(f"{out}/split.json exists: the view is built once")
    rec, p20 = pool5k(pool_file), read_json(Path(pool20 or POOL20))
    new = list(rec["blocks"][BLOCK])
    s20 = read_json(src / "split.json")
    if sorted(s20["train"]) != sorted(p20["blocks"]["train"]) or sorted(s20["val"]) != sorted(p20["blocks"]["val"]) or s20["test"]:
        raise ValueError(f"{src}/split.json is not the §20 train / val split")
    if set(new) & (set(s20["train"]) | set(s20["val"])):
        raise ValueError("the 3,800 overlap the §20 train / val ids")
    ia, i20 = read_json(add / "index.json"), read_json(src / "index.json")
    if ia.get("store_scope") != "answer" or ia.get("n") != len(new):
        raise ValueError(f"{add}/index.json: store_scope {ia.get('store_scope')!r}, n {ia.get('n')} (want answer, {len(new)})")
    if i20.get("store_scope") != "all" or i20.get("llm") != ia.get("llm"):
        raise ValueError("the §20 cache must hold FULL features of the same LLM")
    ex = {**{e["id"]: ("20", e) for e in i20["examples"]}, **{e["id"]: ("add", e) for e in ia["examples"]}}
    train, val = sorted(list(s20["train"]) + new), list(s20["val"])
    ids = train + val
    base = {"20": src, "add": add}
    miss = [i for i in ids if i not in ex or not (base[ex[i][0]] / "features" / ex[i][1]["file"]).exists()]
    if miss:
        raise FileNotFoundError(f"{len(miss)} ids have no features (e.g. {miss[:3]})")
    pid20, pida = read_json(src / "plus" / "pooled_ids.json"), read_json(add / "plus" / "pooled_ids.json")
    pools = [k for k in ("last", "mean") if k in pid20["pools"] and k in pida["pools"]]
    if pools != ["last", "mean"] or pid20["shape"][1:] != pida["shape"][1:]:
        raise ValueError(f"pooled files differ: {pid20['pools']} {pid20['shape']} vs {pida['pools']} {pida['shape']}")
    if set(pida["ids"]) != set(new) or not set(ids) - set(new) <= set(pid20["ids"]):
        raise ValueError("pooled ids do not cover the view")
    tmp = out.parent / (out.name + ".building")
    if tmp.is_symlink():
        raise ValueError(f"{tmp} is a symlink")
    if tmp.exists():
        shutil.rmtree(tmp)                                     # a crashed earlier build of this view (our own folder)
    for sub in ("features", "plus"):
        (tmp / sub).mkdir(parents=True, exist_ok=True)
    for i in ids:
        (tmp / "features" / f"{i}.pt").symlink_to((base[ex[i][0]] / "features" / ex[i][1]["file"]).resolve())
    g20, ga = _gens(src / "generations.jsonl"), _gens(add / "generations.jsonl")
    gens = {**{i: g20[i] for i in set(ids) - set(new)}, **{i: ga[i] for i in new}}
    with open(tmp / "generations.jsonl", "w", encoding="utf-8") as fh:
        for i in ids:
            fh.write(json.dumps(gens[i], ensure_ascii=False) + "\n")
    lab = {i: int(ex[i][1]["label"]) for i in ids}
    if any(int(gens[i]["label"]) != lab[i] for i in ids):
        raise ValueError("index and generation labels differ")
    write_json(tmp / "index.json", {**{k: v for k, v in i20.items() if k != "examples"}, "n": len(ids), "store_scope": "mixed",
                                    "mllm5k_view": {"full_from": str(src), "compact_from": str(add)},
                                    "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]})
    # plus/: §20 rows (the view's 1,500) then the new rows, copied
    rows20 = {i: j for j, i in enumerate(pid20["ids"])}
    rowsa = {i: j for j, i in enumerate(pida["ids"])}
    order = [i for i in ids if i not in rowsa] + [i for i in pida["ids"]]
    for k in pools:
        a20 = np.load(src / "plus" / f"pooled_{k}.npy", mmap_mode="r")
        aa = np.load(add / "plus" / f"pooled_{k}.npy", mmap_mode="r")
        o = np.lib.format.open_memmap(tmp / "plus" / f"pooled_{k}.npy", mode="w+", dtype=np.float16, shape=(len(order),) + a20.shape[1:])
        r20 = [rows20[i] for i in order if i not in rowsa]
        for s in range(0, len(r20), 256):
            ch = r20[s: s + 256]
            o[s: s + len(ch)] = a20[ch]
        n20 = len(r20)
        for s in range(0, len(aa), 256):
            ch = aa[s: s + 256]
            o[n20 + s: n20 + s + len(ch)] = ch
        if n20 + len(aa) != len(order):
            raise ValueError("pooled row count mismatch")
        o.flush(); del o
    write_json(tmp / "plus" / "pooled_ids.json", {"ids": order, "pools": pools, "shape": [len(order)] + list(pid20["shape"][1:]),
                                                  "dtype": "float16", "mllm5k_view": "rows copied from the two caches"})
    s20sig, sasig = read_json(src / "plus" / "signals.json"), read_json(add / "plus" / "signals.json")
    write_json(tmp / "plus" / "signals.json", {"cache": str(out), "lm_head_from": s20sig.get("lm_head_from"),
                                               "signals": {i: (sasig if i in rowsa else s20sig)["signals"][i] for i in order},
                                               "mllm5k_view_of": [str(src), str(add)]})
    write_json(tmp / "split.json", {"train": train, "val": val, "test": [],
                                    "label_counts": {k: {"hallucination": sum(lab[i] for i in v), "fact": sum(1 - lab[i] for i in v)}
                                                     for k, v in (("train", train), ("val", val), ("test", []))},
                                    "mllm5k": {"pool_sha256": rec["ids_sha256"], "mllm20_pool_sha256": p20["ids_sha256"],
                                               "train1200_sha256": _sha(sorted(s20["train"])), "val300_sha256": _sha(sorted(val))}})
    if out.exists():
        raise FileExistsError(f"{out} exists without split.json: remove it by hand")
    tmp.rename(out)
    log(f"§22 view {out}: train {len(train)} (pos {np.mean([lab[i] for i in train]):.3f}), val {len(val)} "
        f"(pos {np.mean([lab[i] for i in val]):.3f}); plus rows {len(order)}")
    return out


def view_complete(preset: str) -> bool:
    d = dataset_cache_dir(cfg_of(preset, VIEW_TAG))
    try:
        s, p = read_json(d / "split.json"), read_json(d / "plus" / "pooled_ids.json")
        return len(s["train"]) == 5000 and len(s["val"]) == 300 and len(p["ids"]) == 5300 and (d / "plus" / "signals.json").exists()
    except FileNotFoundError:
        return False


# ---------------------------------------------------------------- full vs compact graph
def equiv(preset: str, n: int = 8, cache_dir: Path | None = None) -> dict:
    """On n cached §20 VALIDATION answers (FULL records): graph_item(full) == graph_item(compact_record(full)) with
    token_scope=answer, the run's layers and drop_bos; the compact record round-trips through torch.save as extract writes it."""
    import io

    import torch

    from src.data.graph_dataset import graph_item
    from src.features.extract import compact_record
    cfg = cfg_of(preset)
    d = Path(cache_dir) if cache_dir else dataset_cache_dir(cfg)
    g = cfg["graph"]
    vids = sorted(read_json(d / "split.json")["val"])[:n]
    res, ok = {}, True
    for i in vids:
        full = torch.load(d / "features" / f"{i}.pt", map_location="cpu", weights_only=True)
        buf = io.BytesIO(); torch.save(compact_record(full), buf); buf.seek(0)
        comp = torch.load(buf, map_location="cpu", weights_only=True)
        a = graph_item(full, i, 0, g["layers"], "answer", g["drop_bos"])
        b = graph_item(comp, i, 0, g["layers"], "answer", g["drop_bos"])
        same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k] for k in a)
        res[i] = {"same": bool(same), "offset": int(comp.get("offset", 0)), "nodes": int(a["hidden"].shape[1]),
                  "n_answer": int(a["n_answer"])}
        ok &= bool(same) and res[i]["offset"] > 0
    return {"preset": preset, "cache": str(d), "n": len(vids), "all_equal": bool(ok and len(vids) == n), "ids": res}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("run", "split", "view", "equiv", "fov"):
        raise SystemExit(__doc__)
    register()
    if argv[0] == "run":
        mod, rest = argv[1], argv[2:]
        guard_sealed(mod, rest)
        sys.argv = [mod] + rest
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv[1:])
    if argv[0] == "split":
        print(write_add_split(a.preset))
    elif argv[0] == "view":
        print(build_view(a.preset))
    elif argv[0] == "fov":
        from src.utils.config import fresh_overrides
        print(" ".join(fresh_overrides(load_config(str(PROJECT_ROOT / CFG), "triviaqa",
                                                   [f"llm.preset={a.preset}", f"cache_tag={VIEW_TAG}", "dataset.fresh_set=mllm"]))))
    else:
        r = equiv(a.preset, a.n)
        if a.out:
            write_json(Path(a.out), r)
        print(json.dumps({k: v for k, v in r.items() if k != "ids"}))
        if not r["all_equal"]:
            raise SystemExit(f"FULL vs COMPACT graphs differ for {a.preset}: {r['ids']}")


if __name__ == "__main__":
    main()
