"""§26 (2026-11-25; docs/beat_plan.md §26): NQ-Open 5k-train arm with llama2-7b-chat, scored once on a FRESH sealed NQ-Open test,
together with the existing §25c 1.2k models. NEW module: src/plus/cwse.py, cwse7r.py and every shared module are imported, never
changed. The protocol is §25c (src.plus.cwse7r.register(): the §25 datasets, the §25b.4 answer cleaning).

    python -m src.plus.nq26 splits [--check]   # draw once (seed 0): data/plus/nq_open_nq26_ids.json + docs/fresh_test_ids/nq_open_fresh26.json
    python -m src.plus.nq26 sealcheck          # the seal file = its sha256, disjoint from the pool ids (ids only; reads no test file)
    python -m src.plus.nq26 addsplit           # cache/llama2-7b-chat__nq26add/nq_open/split.json (train = the 3,800 new ids)
    python -m src.plus.nq26 export             # 50 labelled rows of the 3,800 -> docs/manual_labels/nq26/cwse_check_nq_open.csv
    python -m src.plus.nq26 view               # cache/llama2-7b-chat__nq26/nq_open: the 5k training view (CPU; symlinks + copied rows)
    python -m src.plus.nq26 fov                # the sealed-test overrides (printed)
    python -m src.plus.nq26 run <module> <args...>   # registration + guard, then the unchanged module

Registration (this process only): src.plus.cwse7r.register(); the nq_open loader also serves dataset.pool=nq26add (the 3,800 new
train-file questions); fresh set "nq26" (seal key nq_open_fresh26, UNSEAL line in docs/beat_plan.md §26.7); fresh_overrides:
fresh_set=nq26 with cache_tag nq26 (5k) or cwse7r (the §25c 1.2k models) -> cache llama2-7b-chat__nq26_sealed (all test).
"""
from __future__ import annotations

import argparse
import json
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np

import src.plus.cwse as W
import src.plus.cwse7r as R
from src.utils.config import PROJECT_ROOT

PRESET, DS = "llama2-7b-chat", "nq_open"
FSET, TAG, ADD_TAG, SEALED_TAG, TAG12 = "nq26", "nq26", "nq26add", "nq26_sealed", "cwse7r"
SEAL_KEY = "nq_open_fresh26"
CFG, CFG12 = "configs/experiments/nq26.yaml", "configs/experiments/cwse7r.yaml"
POOL_DIR, SEAL_DIR = W.POOL_DIR, W.SEAL_DIR
POOL_FILE, SEAL_FILE = POOL_DIR / "nq_open_nq26_ids.json", SEAL_DIR / f"{SEAL_KEY}.json"
FINAL = PROJECT_ROOT / "docs" / "beat_plan.md"
RUNS5K, RUNS12 = ("nq26_g", "nq26_probes"), ("cwse7r_g", "cwse7r_probes")
NADD, NTEST = 3800, 1200


# ---------------------------------------------------------------- the draw (once, seed 0)
def derive(raw: Path = W.RAW, pool_dir: Path = POOL_DIR, seal_dir: Path = SEAL_DIR) -> tuple[dict, dict]:
    dev, test = W.records(DS, "dev", raw), W.records(DS, "test", raw)
    tq, dq = {W.norm_q(r["question"]) for r in test}, {W.norm_q(r["question"]) for r in dev}
    dcand, tcand = W.dedupe(dev, tq), W.dedupe(test, dq)          # = the §25 candidate lists (src.plus.cwse.derive)
    p25 = W.pool(DS, pool_dir)
    s25 = json.loads((Path(seal_dir) / f"{DS}_cwse.json").read_text())
    tr25, va25, te25 = list(p25["blocks"]["train"]), list(p25["blocks"]["val"]), list(s25["ids"])
    dids, tids_all = [r["id"] for r in dcand], [r["id"] for r in tcand]
    if not set(tr25 + va25) <= set(dids) or not set(te25) <= set(tids_all):
        raise ValueError("the §25 ids are not in the §25 candidate lists")
    rest = [i for i in dids if i not in set(tr25 + va25)]
    add = sorted(rest[i] for i in np.random.default_rng(0).choice(len(rest), NADD, replace=False))
    trest = [i for i in tids_all if i not in set(te25)]
    tids = sorted(trest[i] for i in np.random.default_rng(0).choice(len(trest), NTEST, replace=False))
    txt = {r["id"]: W.norm_q(r["question"]) for r in dev + test}
    trv = set(tr25) | set(add) | set(va25)
    assert len(trv) == 5300 and len({txt[i] for i in trv}) == 5300, "train / val not unique by normalised text"
    assert not {txt[i] for i in trv} & {txt[i] for i in tids + te25}, "train / val text in a test set"
    assert not set(tids) & set(te25)
    seal = {"dataset": DS, "set": FSET, "purpose": "§26 FRESH SEALED NQ-Open test (5k vs 1.2k, CWSE comparison); opened only by "
            "the §26 waiter's final stage via the UNSEAL line in docs/beat_plan.md §26.6", "seed": 0, "n": len(tids),
            "source_files": [W.SRC[DS]["test"]], "excluded": f"the {len(te25)} §25 sealed ids ({DS}_cwse.json)",
            "n_candidates": len(trest), "ids_sha256": W.sha(tids), "ids": tids}
    blocks = {"train1200": sorted(tr25), "add3800": add, "val300": sorted(va25)}
    pool = {"dataset": DS, "purpose": "§26 5k-train pool (llama2-7b-chat): the §25 train 1,200 + 3,800 new; the §25 val 300",
            "seed": 0, "source_files": [W.SRC[DS]["dev"]], "n": {k: len(v) for k, v in blocks.items()}, "blocks": blocks,
            "ids_sha256": W.sha(sorted(i for b in blocks.values() for i in b)), "sealed_test_ids_sha256": seal["ids_sha256"],
            "cwse_pool_sha256": p25["ids_sha256"], "n_dev_candidates": len(dcand), "n_new_candidates": len(rest)}
    return pool, seal


def make_splits(check: bool = False, pool_dir: Path = POOL_DIR, seal_dir: Path = SEAL_DIR, raw: Path = W.RAW) -> dict:
    import datetime as dt
    pool, seal = derive(raw, pool_dir, seal_dir)
    pf, sf = Path(pool_dir) / POOL_FILE.name, Path(seal_dir) / SEAL_FILE.name
    if check:
        op, os_ = json.loads(pf.read_text()), json.loads(sf.read_text())
        return {"pool": op["blocks"] == pool["blocks"], "seal": os_["ids"] == seal["ids"] and os_["ids_sha256"] == seal["ids_sha256"]}
    if pf.exists() or sf.exists():
        raise SystemExit(f"{pf.name} or {sf.name} exists: drawn once (use --check)")
    today = dt.date.today().isoformat()
    pf.write_text(json.dumps({**pool, "created": today}, indent=1) + "\n")
    sf.write_text(json.dumps({**seal, "created": today}, indent=1) + "\n")
    return {"pool": pool["n"], "test": seal["n"], "sha16": seal["ids_sha256"][:16]}


def pool26(pool_file: Path | None = None) -> dict:
    rec = json.loads(Path(pool_file or POOL_FILE).read_text())
    if W.sha(sorted(i for b in rec["blocks"].values() for i in b)) != rec["ids_sha256"]:
        raise ValueError(f"{Path(pool_file or POOL_FILE).name} was edited")
    return rec


def seal_check(pool_file: Path | None = None, seal_file: Path | None = None) -> dict:
    """ids only: the seal = its sha256; disjoint from the 5,300 pool ids and from the §25 sealed ids. Reads no test source."""
    s = json.loads(Path(seal_file or SEAL_FILE).read_text())
    p = pool26(pool_file)
    s25 = json.loads((SEAL_DIR / f"{DS}_cwse.json").read_text())["ids"]
    allp = {i for b in p["blocks"].values() for i in b}
    return {"sha": W.sha(s["ids"]) == s["ids_sha256"] == p["sealed_test_ids_sha256"], "n": len(s["ids"]) == NTEST,
            "disjoint": not (set(s["ids"]) & (allp | set(s25)))}


# ---------------------------------------------------------------- registration
def register() -> None:
    import src.data.loaders as L
    import src.plus.protocol as P
    import src.utils.config as C
    R.register()
    if getattr(C, "_nq26_registered", False):
        return
    prev = L.LOADERS[DS]

    def load(root, cfg):
        if cfg["dataset"].get("pool") == ADD_TAG:                  # the 3,800 new TRAIN-file questions (never the test source)
            want = set(pool26()["blocks"]["add3800"])
            out = [r for r in W.records(DS, "dev") if r["id"] in want]
            if len(out) != len(want):
                raise ValueError(f"nq26add: {len(want) - len(out)} ids missing in the train source")
            return sorted(out, key=lambda r: r["id"])
        return prev(root, cfg)

    L.LOADERS[DS] = load
    P.FINAL_FILES[FSET] = FINAL
    orig_key, orig_fo = P._seal_key, C.fresh_overrides

    def _seal_key(dataset, fresh_set):
        if fresh_set == FSET:
            if dataset != DS:
                raise ValueError(f"fresh set {FSET} exists for {DS} only")
            return SEAL_KEY
        return orig_key(dataset, fresh_set)

    def fresh_overrides(cfg):
        if cfg["dataset"].get("fresh_set") == FSET:
            if cfg["dataset"]["name"] != DS or cfg.get("cache_tag") not in (TAG, TAG12):
                raise ValueError(f"fresh_set={FSET} needs dataset {DS} and cache_tag {TAG} (5k) or {TAG12} (the §25c 1.2k models)")
            return [f"cache_tag={SEALED_TAG}", "dataset.pool=fresh", "dataset.split.mode=all_test",
                    "dataset.split.reuse_default_split=false", "protocol=null", f"dataset.files=[{W.source_rel(cfg, DS, 'test')}]"]
        return orig_fo(cfg)

    P._seal_key, C.fresh_overrides = _seal_key, fresh_overrides
    for name in ("src.evaluate", "src.plus.fresh_linear"):
        if name in sys.modules and hasattr(sys.modules[name], "fresh_overrides"):
            sys.modules[name].fresh_overrides = fresh_overrides
    C._nq26_registered = True


def cfg_of(tag: str = TAG, extra=(), config: str = CFG) -> dict:
    from src.utils.config import load_config
    register()
    return load_config(str(PROJECT_ROOT / config), DS, [f"llm.preset={PRESET}", f"cache_tag={tag}", *extra])


def training_done(out: Path | None = None) -> bool:
    o = Path(out or PROJECT_ROOT / "outputs") / PRESET / DS
    try:
        g = json.loads((o / "nq26_g" / "eval" / DS / "summary_val.json").read_text())["val_auroc"]["values"]
        p = json.loads((o / "nq26_probes" / "plus_probes" / "summary_val.json").read_text())["methods"]
    except (FileNotFoundError, KeyError):
        return False
    return len(g) == 5 and all(np.isfinite(g)) and {"saplma", "linear_last", "linear_mean"} <= set(p) \
        and all((o / "nq26_g" / f"seed{s}" / "done.json").exists() for s in range(5))


def guard(mod: str, args: list[str], out: Path | None = None) -> None:
    def val(flag):
        return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None
    if val("--dataset") != DS:
        raise SystemExit(f"REFUSED: src.plus.nq26 runs {DS} only")
    if any(a.startswith("llm.preset=") and a != f"llm.preset={PRESET}" for a in args):
        raise SystemExit(f"REFUSED: src.plus.nq26 runs {PRESET} only")
    config = val("--config") or ""
    tags = [a.split("=", 1)[1] for a in args if a.startswith("cache_tag=")]
    runs = [a.split("=", 1)[1] for a in args if a.startswith("train.run_name=")]
    specs = [a.split("/", 1)[0] for i, a in enumerate(args) if i and args[i - 1] == "--spec"]
    sealed = "dataset.fresh_set=nq26" in args
    if config.endswith(CFG12):        # the §25c 1.2k models: ONLY their scoring on the §26 fresh test (new output sub-folders)
        if not (sealed and mod in ("src.evaluate", "src.plus.fresh_linear") and not tags and (runs or specs)
                and all(r in RUNS12 for r in runs + specs)):
            raise SystemExit("REFUSED: with cwse7r.yaml this wrapper only scores the §25c models cwse7r_g / cwse7r_probes on the "
                             "§26 fresh test (it never writes a §25c cache or retrains)")
    elif config.endswith(CFG):
        if any(t not in (TAG, ADD_TAG, SEALED_TAG) for t in tags):
            raise SystemExit(f"REFUSED: src.plus.nq26 writes only the cache tags {TAG} / {ADD_TAG} / {SEALED_TAG}")
        if any(r not in RUNS5K for r in runs + specs):
            raise SystemExit(f"REFUSED: run names {runs + specs}; §26 runs are {RUNS5K}")
    else:
        raise SystemExit(f"REFUSED: --config must be {CFG} or {CFG12}")
    if sealed and not (training_done(out) and R.training_done(DS, out)):
        raise SystemExit("REFUSED: the §26 fresh test opens only in the final stage, after the 5k G (5 seeds) and probes are done "
                         "(and the §25c 1.2k ones exist)")


# ---------------------------------------------------------------- caches
def _cdir(tag: str, cache_root: Path | None = None) -> Path:
    from src.utils.config import dataset_cache_dir
    d = dataset_cache_dir(cfg_of(tag))
    return d if cache_root is None else Path(cache_root) / d.parent.name / d.name


def write_add_split(cache_root: Path | None = None, pool_file: Path | None = None) -> Path:
    rec = pool26(pool_file)
    d = _cdir(ADD_TAG, cache_root)
    want = {"train": list(rec["blocks"]["add3800"]), "val": [], "test": [],
            "nq26": {"pool_sha256": rec["ids_sha256"], "note": "§26: the 3,800 new training questions (compact features)"}}
    f = d / "split.json"
    if f.exists():
        old = json.loads(f.read_text())
        if (old["train"], old["val"], old["test"]) != (want["train"], [], []):
            raise ValueError(f"{f} exists with other ids")
        return f
    d.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(want, indent=1))
    return f


def _gens(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return {r["id"]: r for r in map(json.loads, filter(str.strip, fh))}


def build_view(cache_root: Path | None = None, pool_file: Path | None = None, log=print) -> Path:
    """The 5k training view: train = §25c train 1,200 + the 3,800 (sorted), val = §25c val 300. Feature files are SYMLINKS to the
    two compact caches; pooled rows and signals are copied (nothing is recomputed). Built once."""
    src, add, out = _cdir(TAG12, cache_root), _cdir(ADD_TAG, cache_root), _cdir(TAG, cache_root)
    if (out / "split.json").exists():
        raise FileExistsError(f"{out}/split.json exists: the view is built once")
    rec = pool26(pool_file)
    new, tr12, va = list(rec["blocks"]["add3800"]), list(rec["blocks"]["train1200"]), list(rec["blocks"]["val300"])
    s12 = json.loads((src / "split.json").read_text())
    if sorted(s12["train"]) != tr12 or sorted(s12["val"]) != va or s12["test"]:
        raise ValueError(f"{src}/split.json is not the §25c train / val split")
    ia, i12 = json.loads((add / "index.json").read_text()), json.loads((src / "index.json").read_text())
    for nm, ix, n in (("nq26add", ia, len(new)), ("cwse7r", i12, len(tr12) + len(va))):
        if ix.get("store_scope") != "answer" or ix.get("n") != n:
            raise ValueError(f"{nm} index: store_scope {ix.get('store_scope')!r}, n {ix.get('n')} (want answer, {n})")
    if ia.get("llm") != i12.get("llm") or {k: ia.get(k) for k in ("top_k", "store_dtype")} != {k: i12.get(k) for k in ("top_k", "store_dtype")}:
        raise ValueError("the two caches differ in LLM / top_k / dtype")
    ex = {**{e["id"]: ("12", e) for e in i12["examples"]}, **{e["id"]: ("add", e) for e in ia["examples"]}}
    train, ids = sorted(tr12 + new), sorted(tr12 + new) + va
    base = {"12": src, "add": add}
    miss = [i for i in ids if i not in ex or not (base[ex[i][0]] / "features" / ex[i][1]["file"]).exists()]
    if miss:
        raise FileNotFoundError(f"{len(miss)} ids have no features (e.g. {miss[:3]})")
    pid12, pida = (json.loads((d / "plus" / "pooled_ids.json").read_text()) for d in (src, add))
    if pid12["pools"] != ["last", "mean"] or pida["pools"] != ["last", "mean"] or pid12["shape"][1:] != pida["shape"][1:]:
        raise ValueError("pooled files differ")
    if set(pida["ids"]) != set(new) or set(pid12["ids"]) != set(tr12 + va):
        raise ValueError("pooled ids do not cover the view")
    tmp = out.parent / (out.name + ".building")
    if tmp.is_symlink():
        raise ValueError(f"{tmp} is a symlink")
    if tmp.exists():
        shutil.rmtree(tmp)
    for sub in ("features", "plus"):
        (tmp / sub).mkdir(parents=True, exist_ok=True)
    for i in ids:
        (tmp / "features" / f"{i}.pt").symlink_to((base[ex[i][0]] / "features" / ex[i][1]["file"]).resolve())
    g12, ga = _gens(src / "generations.jsonl"), _gens(add / "generations.jsonl")
    gens = {**{i: g12[i] for i in tr12 + va}, **{i: ga[i] for i in new}}
    with open(tmp / "generations.jsonl", "w", encoding="utf-8") as fh:
        for i in ids:
            fh.write(json.dumps(gens[i], ensure_ascii=False) + "\n")
    lab = {i: int(ex[i][1]["label"]) for i in ids}
    if any(int(gens[i]["label"]) != lab[i] for i in ids):
        raise ValueError("index and generation labels differ")
    (tmp / "index.json").write_text(json.dumps({**{k: v for k, v in i12.items() if k != "examples"}, "n": len(ids),
                                                "nq26_view": {"from": [str(src), str(add)]},
                                                "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]}))
    order = list(pid12["ids"]) + list(pida["ids"])
    for k in ("last", "mean"):
        a12 = np.load(src / "plus" / f"pooled_{k}.npy", mmap_mode="r")
        aa = np.load(add / "plus" / f"pooled_{k}.npy", mmap_mode="r")
        o = np.lib.format.open_memmap(tmp / "plus" / f"pooled_{k}.npy", mode="w+", dtype=a12.dtype, shape=(len(order),) + a12.shape[1:])
        for s in range(0, len(a12), 256):
            e = min(s + 256, len(a12))
            o[s: e] = a12[s: e]
        for s in range(0, len(aa), 256):
            e = min(s + 256, len(aa))
            o[len(a12) + s: len(a12) + e] = aa[s: e]
        o.flush(); del o
    (tmp / "plus" / "pooled_ids.json").write_text(json.dumps({"ids": order, "pools": ["last", "mean"], "shape": [len(order)] + list(pid12["shape"][1:]),
                                                             "dtype": pid12.get("dtype", "float16"), "nq26_view": "rows copied from the two caches"}))
    s12sig, sasig = (json.loads((d / "plus" / "signals.json").read_text()) for d in (src, add))
    (tmp / "plus" / "signals.json").write_text(json.dumps({"cache": str(out), "lm_head_from": s12sig.get("lm_head_from"),
                                                          "signals": {i: (sasig if i in set(new) else s12sig)["signals"][i] for i in order},
                                                          "nq26_view_of": [str(src), str(add)]}))
    (tmp / "split.json").write_text(json.dumps({"train": train, "val": va, "test": [],
                                                "label_counts": {k: {"hallucination": sum(lab[i] for i in v), "fact": sum(1 - lab[i] for i in v)}
                                                                 for k, v in (("train", train), ("val", va), ("test", []))},
                                                "nq26": {"pool_sha256": rec["ids_sha256"]}}, indent=1))
    if out.exists():
        raise FileExistsError(f"{out} exists without split.json: remove it by hand")
    tmp.rename(out)
    log(f"§26 view {out}: train {len(train)} (pos {np.mean([lab[i] for i in train]):.3f}), val {len(va)} "
        f"(pos {np.mean([lab[i] for i in va]):.3f}); plus rows {len(order)}")
    return out


def view_complete(cache_root: Path | None = None) -> bool:
    d = _cdir(TAG, cache_root)
    try:
        s, p = json.loads((d / "split.json").read_text()), json.loads((d / "plus" / "pooled_ids.json").read_text())
        return len(s["train"]) == 5000 and len(s["val"]) == 300 and len(p["ids"]) == 5300 and (d / "plus" / "signals.json").exists()
    except FileNotFoundError:
        return False


def export_check(out_dir: Path | None = None) -> Path:
    from src.utils.config import dataset_cache_dir, processed_file
    c = cfg_of(ADD_TAG, ["dataset.pool=nq26add"])
    return W.export_check(DS, cache_dir=dataset_cache_dir(c), processed=processed_file(c),
                          out_dir=out_dir or PROJECT_ROOT / "docs" / "manual_labels" / "nq26")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("splits", "sealcheck", "addsplit", "export", "view", "fov", "run"):
        raise SystemExit(__doc__)
    register()
    if argv[0] == "run":
        mod, rest = argv[1], argv[2:]
        guard(mod, rest)
        sys.argv = [mod] + rest
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv[1:])
    if argv[0] == "splits":
        r = make_splits(a.check)
        print(json.dumps(r))
        if a.check and not all(r.values()):
            raise SystemExit("the §26 pool / seal DO NOT match a re-derivation")
    elif argv[0] == "sealcheck":
        r = seal_check()
        print(json.dumps(r))
        if not all(r.values()):
            raise SystemExit("the §26 seal check FAILED")
    elif argv[0] == "addsplit":
        print(write_add_split())
    elif argv[0] == "export":
        print(export_check())
    elif argv[0] == "view":
        print(build_view())
    else:
        from src.utils.config import fresh_overrides
        print(" ".join(fresh_overrides(cfg_of(TAG, ["dataset.fresh_set=nq26"]))))


if __name__ == "__main__":
    main()
