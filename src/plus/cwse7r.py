"""§25c (2026-11-24; docs/beat_plan.md §25c): corrected re-run of the §25 7B CWSE arm with the §25b.4 answer cleaning and
max_new_tokens 64. NEW module; src/plus/cwse.py (§25) and src/plus/cwse13b.py (§25b) are imported, never changed.

    python -m src.plus.cwse7r seals [--check]        # docs/fresh_test_ids/<ds>_cwse7r.json = copies of <ds>_cwse.json; once
    python -m src.plus.cwse7r devsplit --dataset <ds>
    python -m src.plus.cwse7r label --tag cwse7r|cwse7r_sealed        # SVAMP number labels
    python -m src.plus.cwse7r export --dataset <ds>   # 50 labelled DEV rows -> docs/manual_labels/cwse7r/cwse_check_<ds>.csv
    python -m src.plus.cwse7r fov --dataset <ds>
    python -m src.plus.cwse7r run <module> <args...>  # registration (§25 datasets, fresh set cwse7r, the §25b.4 cleaning), guard
"""
from __future__ import annotations

import argparse
import inspect
import json
import runpy
import sys
from pathlib import Path

import numpy as np

import src.plus.cwse as W
import src.plus.cwse13b as T13
from src.utils.config import PROJECT_ROOT

PRESET, FSET, TAG, SEALED_TAG = "llama2-7b-chat", "cwse7r", "cwse7r", "cwse7r_sealed"
CFG = "configs/experiments/cwse7r.yaml"
DATASETS = ("squad", "nq_open", "svamp")
SEAL_DIR = PROJECT_ROOT / "docs" / "fresh_test_ids"
FINAL = PROJECT_ROOT / "docs" / "beat_plan.md"
CWSE7 = {"squad": 0.748, "nq_open": 0.722, "svamp": 0.843}
NDEV = {"squad": 1500, "nq_open": 1500, "svamp": 700}
NTEST = {"squad": 1200, "nq_open": 1200, "svamp": 300}


def seal_source(ds: str) -> Path:
    return SEAL_DIR / f"{ds}_cwse.json"


def make_seals(check: bool = False, seal_dir: Path = SEAL_DIR) -> dict:
    out = {}
    for ds in DATASETS:
        src = json.loads(seal_source(ds).read_text())
        if W.sha(src["ids"]) != src["ids_sha256"]:
            raise ValueError(f"{seal_source(ds).name} was edited")
        f = Path(seal_dir) / f"{ds}_cwse7r.json"
        rec = {"dataset": ds, "set": FSET, "purpose": "§25c SEALED test (corrected 7B re-run): the same ids as "
               f"{seal_source(ds).name}, ALREADY SCORED ONCE in §25; a declared second look; opened only by the §25c final stage",
               "copied_from": seal_source(ds).name, "n": len(src["ids"]), "source_files": src.get("source_files"),
               "ids_sha256": src["ids_sha256"], "ids": src["ids"]}
        if check:
            old = json.loads(f.read_text())
            out[ds] = old["ids"] == src["ids"] and old["ids_sha256"] == src["ids_sha256"]
            continue
        if f.exists():
            raise SystemExit(f"{f.name} exists: written once (use --check)")
        f.write_text(json.dumps(rec, indent=1) + "\n")
        out[ds] = {"n": rec["n"], "sha16": rec["ids_sha256"][:16]}
    return out


def register() -> None:
    import src.features.llm as LL
    import src.plus.protocol as P
    import src.utils.config as C
    W.register()                                        # §25 datasets + the §25 filler cleaning
    if not getattr(LL.clean_answer, "_cwse13b_colon", False):        # §25c: the §25b.4 cleaning (same function as 13B)
        LL.clean_answer = T13.make_clean_answer13(inspect.getclosurevars(LL.clean_answer).nonlocals["orig"])
    if getattr(C, "_cwse7r_registered", False):
        return
    P.FINAL_FILES[FSET] = FINAL
    orig_key, orig_fo = P._seal_key, C.fresh_overrides

    def _seal_key(dataset, fresh_set):
        if fresh_set == FSET:
            if dataset not in DATASETS:
                raise ValueError(f"fresh set {FSET} exists for {DATASETS} only")
            return f"{dataset}_{FSET}"
        return orig_key(dataset, fresh_set)

    def fresh_overrides(cfg):
        if cfg["dataset"].get("fresh_set") == FSET:
            ds = cfg["dataset"]["name"]
            if cfg.get("cache_tag") != TAG or ds not in DATASETS:
                raise ValueError(f"fresh_set={FSET} needs cache_tag {TAG} and one of {DATASETS}")
            return [f"cache_tag={SEALED_TAG}", "dataset.pool=fresh", "dataset.split.mode=all_test",
                    "dataset.split.reuse_default_split=false", "protocol=null", f"dataset.files=[{W.source_rel(cfg, ds, 'test')}]"]
        return orig_fo(cfg)

    P._seal_key, C.fresh_overrides = _seal_key, fresh_overrides
    for name in ("src.evaluate", "src.plus.fresh_linear"):
        if name in sys.modules and hasattr(sys.modules[name], "fresh_overrides"):
            sys.modules[name].fresh_overrides = fresh_overrides
    C._cwse7r_registered = True


def cfg_of(ds: str, tag: str = TAG, extra=()) -> dict:
    from src.utils.config import load_config
    register()
    return load_config(str(PROJECT_ROOT / CFG), ds, [f"llm.preset={PRESET}", f"cache_tag={tag}", *extra])


def training_done(ds: str, out: Path | None = None) -> bool:
    o = Path(out or PROJECT_ROOT / "outputs") / PRESET / ds
    try:
        g = json.loads((o / "cwse7r_g" / "eval" / ds / "summary_val.json").read_text())["val_auroc"]["values"]
        p = json.loads((o / "cwse7r_probes" / "plus_probes" / "summary_val.json").read_text())["methods"]
    except (FileNotFoundError, KeyError):
        return False
    return len(g) == 5 and all(np.isfinite(g)) and {"saplma", "linear_last", "linear_mean"} <= set(p) \
        and all((o / "cwse7r_g" / f"seed{s}" / "done.json").exists() for s in range(5))


def guard(args: list[str], out: Path | None = None) -> None:
    if any(a.startswith("llm.preset=") and a != f"llm.preset={PRESET}" for a in args):
        raise SystemExit(f"REFUSED: src.plus.cwse7r runs {PRESET} only")
    if any(a.startswith("cache_tag=") and a not in (f"cache_tag={TAG}", f"cache_tag={SEALED_TAG}") for a in args):
        raise SystemExit(f"REFUSED: src.plus.cwse7r writes only the cache tags {TAG} / {SEALED_TAG}")
    if "dataset.fresh_set=cwse7r" not in args:
        return
    ds = args[args.index("--dataset") + 1] if "--dataset" in args else None
    if ds not in DATASETS or not training_done(ds, out):
        raise SystemExit(f"REFUSED: the {ds} §25c sealed test opens only in the final stage, after G (5 seeds) and the probes are done")


def write_devsplit(ds: str, cache_dir: Path | None = None) -> Path:
    from src.utils.config import dataset_cache_dir
    p = W.pool(ds)
    tr, va = list(p["blocks"]["train"]), list(p["blocks"]["val"])
    d = Path(cache_dir) / ds if cache_dir else dataset_cache_dir(cfg_of(ds))
    f = d / "split.json"
    if f.exists():
        old = json.loads(f.read_text())
        if (old["train"], old["val"], old["test"]) != (tr, va, []):
            raise ValueError(f"{f} exists with other ids")
        return f
    d.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"train": tr, "val": va, "test": [], "cwse7r": {"source": f"{ds}_cwse_ids.json"}}, indent=1))
    return f


def label_svamp(tag: str) -> Path:
    from src.utils.config import dataset_cache_dir, processed_file
    c = cfg_of("svamp", tag)
    return W.label_svamp(tag, cache_dir=dataset_cache_dir(c), processed=processed_file(c))


def export_check(ds: str, out_dir: Path | None = None) -> Path:
    from src.utils.config import dataset_cache_dir, processed_file
    c = cfg_of(ds)
    return W.export_check(ds, cache_dir=dataset_cache_dir(c), processed=processed_file(c),
                          out_dir=out_dir or PROJECT_ROOT / "docs" / "manual_labels" / "cwse7r")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("seals", "devsplit", "label", "export", "fov", "run"):
        raise SystemExit(__doc__)
    register()
    if argv[0] == "run":
        mod, rest = argv[1], argv[2:]
        guard(rest)
        sys.argv = [mod] + rest
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--tag", default=TAG, choices=[TAG, SEALED_TAG])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv[1:])
    if argv[0] == "seals":
        r = make_seals(a.check)
        print(json.dumps(r))
        if a.check and not all(r.values()):
            raise SystemExit("seals DO NOT match their sources")
    elif argv[0] == "devsplit":
        print(write_devsplit(a.dataset))
    elif argv[0] == "label":
        print(label_svamp(a.tag))
    elif argv[0] == "export":
        print(export_check(a.dataset))
    else:
        from src.utils.config import fresh_overrides
        print(" ".join(fresh_overrides(cfg_of(a.dataset, TAG, ["dataset.fresh_set=cwse7r"]))))


if __name__ == "__main__":
    main()
