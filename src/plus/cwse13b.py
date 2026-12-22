"""§25b (2026-11-24; docs/beat_plan.md §25b): the CWSE-comparison arm with Llama-2-13B-chat. NEW module; src/plus/cwse.py (§25,
7B) is imported, never changed: its registration (SQuAD / NQ-Open / SVAMP loaders, the amendment-2/-3 filler cleaning of
clean_answer) is reused, and this module adds the fresh set "cwse13b" for TriviaQA, SQuAD, NQ-Open and SVAMP.

    python -m src.plus.cwse13b seals [--check]       # docs/fresh_test_ids/<ds>_cwse13b.json = copies of <ds>_cwse.json /
                                                     #   triviaqa_mllm.json (same ids, same sha256); written once
    python -m src.plus.cwse13b devsplit --dataset <ds>
    python -m src.plus.cwse13b label --tag cwse13b|cwse13b_sealed       # SVAMP number labels
    python -m src.plus.cwse13b export --dataset <ds>  # 50 labelled DEV rows -> docs/manual_labels/cwse13b/cwse_check_<ds>.csv
    python -m src.plus.cwse13b smoke_prep             # scratch tag cwse13b_smoke: the 20 longest-prompt SQuAD DEV questions
    python -m src.plus.cwse13b fov --dataset <ds>
    python -m src.plus.cwse13b run <module> <args...> # registration, sealed-step guard, then the unchanged module (+ peak GPU memory)
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np

import src.plus.cwse as W
from src.utils.config import PROJECT_ROOT

PRESET, FSET, TAG, SEALED_TAG, SMOKE_TAG = "llama2-13b-chat", "cwse13b", "cwse13b", "cwse13b_sealed", "cwse13b_smoke"
CFG = "configs/experiments/cwse13b.yaml"
DATASETS = ("triviaqa", "squad", "nq_open", "svamp")
SEAL_DIR = PROJECT_ROOT / "docs" / "fresh_test_ids"
POOL20 = PROJECT_ROOT / "data" / "plus" / "triviaqa_mllm_ids.json"
FINAL = PROJECT_ROOT / "docs" / "beat_plan.md"
CWSE13 = {"triviaqa": 0.738, "squad": 0.754, "nq_open": 0.706, "svamp": 0.879}
NDEV = {"triviaqa": 1500, "squad": 1500, "nq_open": 1500, "svamp": 700}
NTEST = {"triviaqa": 500, "squad": 1200, "nq_open": 1200, "svamp": 300}


def seal_source(ds: str) -> Path:
    return SEAL_DIR / ("triviaqa_mllm.json" if ds == "triviaqa" else f"{ds}_cwse.json")


def make_seals(check: bool = False, seal_dir: Path = SEAL_DIR) -> dict:
    out = {}
    for ds in DATASETS:
        src = json.loads(seal_source(ds).read_text())
        if W.sha(src["ids"]) != src["ids_sha256"]:
            raise ValueError(f"{seal_source(ds).name} was edited")
        f = Path(seal_dir) / f"{ds}_cwse13b.json"
        rec = {"dataset": ds, "set": FSET, "purpose": "§25b SEALED test (Llama-2-13B CWSE arm): the same ids as "
               f"{seal_source(ds).name}; opened only by the waiter's final stage via the UNSEAL line in docs/beat_plan.md §25b",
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


def dev_blocks(ds: str) -> tuple[list, list]:
    if ds == "triviaqa":
        from src.plus.mllm import pool as pool20          # checks the pool file's sha256
        r = pool20("triviaqa", POOL20)
        return sorted(r["blocks"]["train"]), sorted(r["blocks"]["val"])
    p = W.pool(ds)
    return list(p["blocks"]["train"]), list(p["blocks"]["val"])


# ---------------------------------------------------------------- 13B answer cleaning (§25b.4 amendment 4, 2026-11-24 23:02)
def skip_colon_lines(text: str) -> str:
    """(a) skip ANY leading non-empty line that ends with ':' while a later non-empty line exists."""
    lines = str(text).split("\n")
    nz = [k for k, l in enumerate(lines) if l.strip()]
    k = 0
    while k < len(nz) - 1 and lines[nz[k]].rstrip().endswith(":"):
        k += 1
    return "\n".join(lines[nz[k]:]) if nz and k else str(text)


def drop_colon_clause(text: str) -> str:
    """(b) inside the first non-empty line, drop a leading clause ending with ': ' when content follows it."""
    import re
    lines = str(text).split("\n")
    k = next((j for j, l in enumerate(lines) if l.strip()), None)
    if k is None:
        return str(text)
    m = re.match(r"^(.*?):\s+(\S.*)$", lines[k].strip())
    if m:
        lines[k] = m.group(2)
    return "\n".join(lines)


def make_clean_answer13(orig):
    """The §25 steps (filler lines, filler sentences; src.plus.cwse), then the 13B ':' steps, then the shared clean_answer."""
    def clean_answer(text: str, first_line_only: bool = True, first_sentence_only: bool = False) -> str:
        t = W.skip_filler_sentences(W.skip_filler_lines(text))
        return orig(drop_colon_clause(skip_colon_lines(t)), first_line_only, first_sentence_only)
    clean_answer._cwse_filler = True
    clean_answer._cwse13b_colon = True
    return clean_answer


# ---------------------------------------------------------------- registration
def register() -> None:
    import src.plus.protocol as P
    import src.utils.config as C
    W.register()                                        # §25 datasets + filler cleaning (unchanged module)
    import inspect
    import src.features.llm as LL
    if not getattr(LL.clean_answer, "_cwse13b_colon", False):       # §25b.4: the broader 13B rule, in THIS process only
        orig = inspect.getclosurevars(LL.clean_answer).nonlocals["orig"]   # the shared clean_answer that §25 wrapped
        LL.clean_answer = make_clean_answer13(orig)
    if getattr(C, "_cwse13b_registered", False):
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
            ov = [f"cache_tag={SEALED_TAG}", "dataset.pool=fresh", "dataset.split.mode=all_test",
                  "dataset.split.reuse_default_split=false", "protocol=null"]
            if ds != "triviaqa":                         # TriviaQA: the same rc dev files as the dev pool (configs/triviaqa.yaml)
                ov.append(f"dataset.files=[{W.source_rel(cfg, ds, 'test')}]")
            return ov
        return orig_fo(cfg)

    P._seal_key, C.fresh_overrides = _seal_key, fresh_overrides
    for name in ("src.evaluate", "src.plus.fresh_linear"):
        if name in sys.modules and hasattr(sys.modules[name], "fresh_overrides"):
            sys.modules[name].fresh_overrides = fresh_overrides
    C._cwse13b_registered = True


def cfg_of(ds: str, tag: str = TAG, extra=()) -> dict:
    from src.utils.config import load_config
    register()
    return load_config(str(PROJECT_ROOT / CFG), ds, [f"llm.preset={PRESET}", f"cache_tag={tag}", *extra])


def training_done(ds: str, out: Path | None = None) -> bool:
    o = Path(out or PROJECT_ROOT / "outputs") / PRESET / ds
    try:
        g = json.loads((o / "cwse_g" / "eval" / ds / "summary_val.json").read_text())["val_auroc"]["values"]
        p = json.loads((o / "cwse_probes" / "plus_probes" / "summary_val.json").read_text())["methods"]
    except (FileNotFoundError, KeyError):
        return False
    return len(g) == 5 and all(np.isfinite(g)) and {"saplma", "linear_last", "linear_mean"} <= set(p) \
        and all((o / "cwse_g" / f"seed{s}" / "done.json").exists() for s in range(5))


def guard(args: list[str], out: Path | None = None) -> None:
    """Sealed steps (dataset.fresh_set=cwse13b) only after that dataset's G (5 seeds) and probes; the 13B preset is required."""
    if any(a.startswith("llm.preset=") and a != f"llm.preset={PRESET}" for a in args):
        raise SystemExit(f"REFUSED: src.plus.cwse13b runs {PRESET} only")
    if "dataset.fresh_set=cwse13b" not in args:
        return
    ds = args[args.index("--dataset") + 1] if "--dataset" in args else None
    if ds not in DATASETS or not training_done(ds, out):
        raise SystemExit(f"REFUSED: the {ds} 13B sealed test opens only in the final stage, after G (5 seeds) and the probes are done")


# ---------------------------------------------------------------- dev split, SVAMP labels, spot-check, smoke questions
def write_devsplit(ds: str, cache_dir: Path | None = None, tag: str = TAG) -> Path:
    from src.utils.config import dataset_cache_dir
    tr, va = dev_blocks(ds)
    d = Path(cache_dir) / ds if cache_dir else dataset_cache_dir(cfg_of(ds, tag))
    want = {"train": tr, "val": va, "test": [], "cwse13b": {"source": "triviaqa_mllm_ids.json" if ds == "triviaqa" else f"{ds}_cwse_ids.json"}}
    f = d / "split.json"
    if f.exists():
        old = json.loads(f.read_text())
        if (old["train"], old["val"], old["test"]) != (tr, va, []):
            raise ValueError(f"{f} exists with other ids")
        return f
    d.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(want, indent=1))
    return f


def label_svamp(tag: str) -> Path:
    from src.utils.config import dataset_cache_dir, processed_file
    c = cfg_of("svamp", tag)
    return W.label_svamp(tag, cache_dir=dataset_cache_dir(c), processed=processed_file(c))


def export_check(ds: str, out_dir: Path | None = None) -> Path:
    from src.utils.config import dataset_cache_dir, processed_file
    c = cfg_of(ds)
    return W.export_check(ds, cache_dir=dataset_cache_dir(c), processed=processed_file(c),
                          out_dir=out_dir or PROJECT_ROOT / "docs" / "manual_labels" / "cwse13b")


def smoke_prep(n: int = 20, proc_dir: Path | None = None, cache_dir: Path | None = None) -> list[str]:
    """Scratch tag cwse13b_smoke: the n SQuAD DEV (train-pool) questions with the LONGEST passages (worst-case memory)."""
    from src.data.loaders import load_questions
    from src.utils.config import dataset_cache_dir, processed_file
    c = cfg_of("squad", SMOKE_TAG)
    recs = load_questions(c)                               # the §25 SQuAD dev pool (train source only)
    tr = set(dev_blocks("squad")[0])
    recs = sorted((r for r in recs if r["id"] in tr), key=lambda r: (-len(r["context"] or "") - len(r["question"]), r["id"]))[:n]
    qf = Path(proc_dir) / f"squad__{SMOKE_TAG}" / "questions.jsonl" if proc_dir else processed_file(c)
    qf.parent.mkdir(parents=True, exist_ok=True)
    qf.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    d = Path(cache_dir) / "squad" if cache_dir else dataset_cache_dir(c)
    d.mkdir(parents=True, exist_ok=True)
    ids = sorted(r["id"] for r in recs)
    (d / "split.json").write_text(json.dumps({"train": ids[: n - 5], "val": ids[n - 5:], "test": [], "smoke": True}))
    return ids


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("seals", "devsplit", "label", "export", "smoke_prep", "fov", "run"):
        raise SystemExit(__doc__)
    register()
    if argv[0] == "run":
        mod, rest = argv[1], argv[2:]
        guard(rest)
        sys.argv = [mod] + rest
        try:
            runpy.run_module(mod, run_name="__main__", alter_sys=True)
        finally:
            try:
                import torch
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    print(f"[cwse13b] {mod}: peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
                          f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
            except Exception:  # noqa: BLE001
                pass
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
    elif argv[0] == "smoke_prep":
        print(len(smoke_prep()), "smoke questions")
    else:
        from src.utils.config import fresh_overrides
        print(" ".join(fresh_overrides(cfg_of(a.dataset, TAG, ["dataset.fresh_set=cwse13b"]))))


if __name__ == "__main__":
    main()
