"""§31 E3 (docs/beat_plan.md §31, §31.1a): graph-component ablations of GLEAN, EXPLORATORY, VALIDATION ONLY. NEW module.

Arms (Mistral-7B-Instruct, TriviaQA, graph.token_scope=answer):
  A  §31-A (primary)   cache_tag=mllm5k  train 5,000 / val 300   reference = outputs/.../mllm_g5k (read-only)
  B  §31-B (secondary) cache_tag=mllm    train 1,200 / val 300   reference = outputs/.../mllm_g   (read-only)
Variants (each ONE switch vs the reference config; every switch defaults to OFF):
  v1 full GLEAN | v2 graph.ablate_intra | v3 graph.ablate_inter | v4 model.node_wise | v5 model.gamma_fixed
  v6 train.entropy_lambda=0 | v7 model.use_la2=false ([mean || max]) | v8 graph.include_prompt_last
Outputs only under outputs_e3_20261223/. No sealed test is read.

    python -m src.plus.e3 guard <A|B> <v1..v8>             # resolved config vs the reference's saved config
    python -m src.plus.e3 run <A|B> <v1..v8> train|eval_val # guarded + git-clean; train = one src.train call PER SEED
    python -m src.plus.e3 gate <A|B>                        # V1 reproducibility rule (§31-A: blocks v2..v8 unless PASS)
    python -m src.plus.e3 diag <A|B> <v1..v8>               # val diagnostics at the best checkpoints (H(omega), epochs, params)
    python -m src.plus.e3 edges <A|B>                       # retained intra-layer edges per node (V1 graphs, train + val; CPU)
    python -m src.plus.e3 status <A|B> <v1..v8>             # exit 0 if trained (5 seeds), evaluated and diagnosed
"""
from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

from src.utils.config import PROJECT_ROOT

CFG = "configs/experiments/mllm.yaml"
OUT_ROOT = "outputs_e3_20261223"
LLM, DS = "mistral-7b-instruct", "triviaqa"
BASE_COMMIT = "c9daf51072a1805875989da7332e339c5b1b31fc"   # registry §31/§31.1a/§32 (user, 2026-12-23); every run descends from it
ARMS = {"A": {"cache_tag": "mllm5k", "ref": "mllm_g5k"}, "B": {"cache_tag": "mllm", "ref": "mllm_g"}}
VARIANTS = {"v1": {}, "v2": {"graph.ablate_intra": True}, "v3": {"graph.ablate_inter": True}, "v4": {"model.node_wise": True},
            "v5": {"model.gamma_fixed": True}, "v6": {"train.entropy_lambda": 0.0}, "v7": {"model.use_la2": False},
            "v8": {"graph.include_prompt_last": True}}
NEW_KEYS = {"graph.ablate_intra", "graph.ablate_inter", "model.node_wise", "model.gamma_fixed", "graph.include_prompt_last"}
SEEDS = [0, 1, 2, 3, 4]
# V1 reproducibility rule (user, 2026-12-23, recorded in docs/run_log.md before any V1 run)
GATE_MEAN, GATE_SEED = 0.003, 0.005


def _no(msg):
    raise SystemExit(f"REFUSED (§31): {msg}")


def check_ids(arm, var=None):
    if arm not in ARMS or (var is not None and var not in VARIANTS):
        _no(f"unknown cell {arm} {var} (arms {tuple(ARMS)}, variants {tuple(VARIANTS)})")


def run_name(var: str) -> str:
    return f"e3_{var}"


def out_root(arm: str) -> Path:
    return PROJECT_ROOT / OUT_ROOT / f"arm{arm}"


def _val(v) -> str:
    return "true" if v is True else "false" if v is False else str(v)


def overrides(arm: str, var: str) -> list[str]:
    check_ids(arm, var)
    ov = [f"llm.preset={LLM}", f"cache_tag={ARMS[arm]['cache_tag']}", "graph.token_scope=answer",
          f"train.run_name={run_name(var)}", f"paths.output_dir={OUT_ROOT}/arm{arm}"]
    return ov + [f"{k}={_val(v)}" for k, v in VARIANTS[var].items()]


def _flat(d, p=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(_flat(v, p + k + "."))
        else:
            o[p + k] = v
    return o


def ref_dir(arm: str, outputs: Path | None = None) -> Path:
    return Path(outputs or PROJECT_ROOT / "outputs") / LLM / DS / ARMS[arm]["ref"]


def guard(arm: str, var: str, outputs: Path | None = None) -> dict:
    """The resolved config must equal the reference run's saved config except run name, output dir and the variant's ONE key."""
    from src.utils.config import load_config
    check_ids(arm, var)
    cfg = load_config(str(PROJECT_ROOT / CFG), DS, overrides(arm, var))
    ref = json.loads((ref_dir(arm, outputs) / "seed0" / "config.json").read_text())
    a, b = _flat(cfg), _flat(ref)
    changed = {"train.run_name", "paths.output_dir"} | set(VARIANTS[var])

    def inert(k):   # as §30: a preset-catalogue entry of ANOTHER preset, absent from the reference config
        return k.startswith("llm_presets.") and k.split(".")[1] != LLM and k not in b
    diff = {k: (b.get(k), a.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in changed and not inert(k)}
    if diff:
        _no(f"{arm} {var}: the config differs from {ARMS[arm]['ref']} beyond the variant's key: {diff}")
    for k, v in VARIANTS[var].items():
        if a.get(k) != v or (k not in NEW_KEYS and b.get(k) == v):
            _no(f"{arm} {var}: {k} = {a.get(k)!r} (want {v!r}; reference {b.get(k)!r})")
    for k in NEW_KEYS - set(VARIANTS[var]):
        if a.get(k, False) is not False or b.get(k, False) is not False:
            _no(f"{arm} {var}: switch {k} must be OFF (got {a.get(k)!r}, reference {b.get(k)!r})")
    if Path(a["paths.output_dir"]) != out_root(arm) or a["train.run_name"] != run_name(var):
        _no("output dir / run name mismatch")
    if a["graph.token_scope"] != "answer" or a["cache_tag"] != ARMS[arm]["cache_tag"] or a["llm.preset"] != LLM:
        _no("graph / cache / LLM mismatch")
    if cfg["train"]["seeds"] != SEEDS:
        _no(f"seeds {cfg['train']['seeds']} != {SEEDS}")
    return cfg


# ---------------------------------------------------------------- git: every run logs its commit; src/ and configs/ must be clean
def _git(*args) -> str:
    return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def git_state(require_clean: bool = True) -> dict:
    try:
        head = _git("rev-parse", "HEAD")
        dirty = _git("status", "--porcelain", "--", "src", "configs")
        anc = subprocess.run(["git", "-C", str(PROJECT_ROOT), "merge-base", "--is-ancestor", BASE_COMMIT, head],
                             capture_output=True).returncode == 0
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        _no(f"git unavailable: {e}")
    if require_clean and dirty:
        _no(f"uncommitted changes in src/ or configs/ (commit them first):\n{dirty}")
    if require_clean and not anc:
        _no(f"HEAD {head} does not descend from the registry commit {BASE_COMMIT}")
    return {"commit": head, "src_configs_clean": not dirty, "descends_from_registry": anc}


def _runmod(mod: str) -> None:            # module-level so the tests can replace the real training / evaluation
    runpy.run_module(mod, run_name="__main__", alter_sys=True)


def _run_dir(cfg: dict, seed=None) -> Path:
    from src.utils.config import run_dir
    return run_dir(cfg, seed) if seed is not None else run_dir(cfg)


def seeds_done(d: Path) -> list[int]:
    return [s for s in SEEDS if (Path(d) / f"seed{s}" / "done.json").exists()]


def append_record(f: Path, rec: dict) -> None:
    """APPEND one invocation record (earlier records unchanged; atomic replace)."""
    recs = json.loads(f.read_text())["invocations"] if f.exists() else []
    tmp = f.with_name(f.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps({"invocations": recs + [rec]}, indent=1) + "\n")
    os.replace(tmp, f)


def _invoke(cfg, arm, var, stage, seed, gs) -> None:
    import datetime as dt
    mod = "src.train" if stage == "train" else "src.evaluate"
    argv = ["--dataset", DS, "--config", CFG, "--override", *overrides(arm, var)]
    argv += ["--seed", str(seed)] if stage == "train" else ["--splits", "val"]
    sys.argv = [mod] + argv
    rec = {"arm": arm, "variant": var, "stage": stage, "seed": seed, "overrides": overrides(arm, var), **gs,
           "job": os.environ.get("PBS_JOBID", "local"), "host": os.uname().nodename,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "start": dt.datetime.now().isoformat(timespec="seconds")}
    status, err, t0 = "ok", None, time.time()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass
    try:
        _runmod(mod)
    except SystemExit as e:
        if e.code not in (None, 0):
            status, err = "failed", f"SystemExit({e.code!r})"
            raise
    except BaseException as e:  # noqa: BLE001
        status, err = "failed", f"{type(e).__name__}: {e}"[:500]
        raise
    finally:
        rec.update({"end": dt.datetime.now().isoformat(timespec="seconds"), "wall_s": round(time.time() - t0, 1), "status": status})
        if err:
            rec["error"] = err
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                rec.update({"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "device": torch.cuda.get_device_name(0)})
        except Exception:  # noqa: BLE001
            pass
        d = _run_dir(cfg)
        d.mkdir(parents=True, exist_ok=True)
        append_record(d / f"resources_{stage}.json", rec)
        print(f"[e3] {arm} {var} {stage} seed {seed}: {rec}", flush=True)


def run(arm: str, var: str, stage: str) -> None:
    cfg = guard(arm, var)
    if stage not in ("train", "eval_val"):
        _no(f"stage {stage} (train | eval_val only)")
    if arm == "A" and var != "v1":
        g = gate_file(arm)
        if not g.exists() or json.loads(g.read_text()).get("result") != "PASS":
            _no(f"§31-A {var}: the V1 reproducibility gate ({g.relative_to(PROJECT_ROOT)}) has not PASSED")
    gs = git_state(require_clean=True)
    d = _run_dir(cfg)
    if stage == "train":
        for s in SEEDS:
            if s in seeds_done(d):
                print(f"[e3] {arm} {var} train seed {s}: done; skipped", flush=True)
                continue
            _invoke(cfg, arm, var, "train", s, gs)
    else:
        if seeds_done(d) != SEEDS:
            _no(f"{arm} {var} eval_val: seeds done {seeds_done(d)} != {SEEDS}")
        _invoke(cfg, arm, var, "eval_val", None, gs)


# ---------------------------------------------------------------- V1 reproducibility gate
def gate_file(arm: str) -> Path:
    return out_root(arm) / "gate_v1.json"


def val_values(summary: Path) -> list[float]:
    v = json.loads(Path(summary).read_text())["val_auroc"]["values"]
    if len(v) != len(SEEDS):
        raise ValueError(f"{summary}: {len(v)} seeds")
    return [float(x) for x in v]


def gate(arm: str, root: Path | None = None, outputs: Path | None = None) -> dict:
    check_ids(arm)
    r = Path(root) if root else out_root(arm)
    new = val_values(r / LLM / DS / run_name("v1") / "eval" / DS / "summary_val.json")
    ref = val_values(ref_dir(arm, outputs) / "eval" / DS / "summary_val.json")
    d = [a - b for a, b in zip(new, ref)]
    md = sum(new) / len(new) - sum(ref) / len(ref)
    ok = abs(md) <= GATE_MEAN and max(abs(x) for x in d) <= GATE_SEED
    res = {"arm": arm, "reference": ARMS[arm]["ref"], "v1_values": new, "ref_values": ref, "per_seed_diff": d,
           "mean_v1": sum(new) / len(new), "mean_ref": sum(ref) / len(ref), "mean_diff": md,
           "rule": f"|mean diff| <= {GATE_MEAN} and every |seed diff| <= {GATE_SEED}",
           "result": "PASS" if ok else "STOP", "binding": arm == "A"}
    out = (Path(root) if root else out_root(arm)) / "gate_v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---------------------------------------------------------------- diagnostics (val, best checkpoints) and edge counts
def param_count(cfg: dict, d_model: int = 4096) -> dict:
    from src.models.tracklgd import TrackLGD
    return TrackLGD.from_config(cfg, d_model).param_counts()


def diag(arm: str, var: str) -> Path:
    from src.plus.la2sweep import diag_run
    cfg = guard(arm, var)
    d = _run_dir(cfg)
    res = diag_run(cfg, f"{arm}/{var}")
    res["params"] = param_count(cfg)
    res["best_epochs"] = {f"seed{s}": json.loads((d / f"seed{s}" / "done.json").read_text())["best_epoch"] for s in SEEDS}
    res["git"] = git_state(require_clean=False)
    out = d / "diag_val.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    return out


def edges(arm: str) -> Path:
    """Retained intra-layer in-edges per node of the V1 (GLEAN) graphs, train and val, as graph_item builds them (no labels)."""
    import numpy as np
    import torch
    from src.data.graph_dataset import graph_item
    from src.utils.config import dataset_cache_dir
    cfg = guard(arm, "v1")
    ddir = dataset_cache_dir(cfg, DS)
    split = json.loads((ddir / "split.json").read_text())
    res = {}
    for part in ("train", "val"):
        tot = None
        for i in split[part]:
            r = dict(torch.load(ddir / "features" / f"{i}.pt", map_location="cpu", weights_only=True, mmap=True))
            r["hidden"] = torch.zeros(r["hidden"].shape[0], r["hidden"].shape[1], 1)   # hidden states are not needed
            g = graph_item(r, i, 0, cfg["graph"]["layers"], "answer", cfg["graph"]["drop_bos"])
            m = g["nbr_mask"].sum(-1).double()                                         # [L, N] intra in-edges per node
            s = torch.stack([m.sum(1), torch.full((m.shape[0],), float(m.shape[1]), dtype=torch.double)])
            tot = s if tot is None else tot + s
        per_layer = (tot[0] / tot[1]).numpy()
        res[part] = {"n_graphs": len(split[part]), "k": int(cfg["features"]["top_k"]),
                     "mean_all_layers": float(tot[0].sum() / tot[1].sum()), "mean_layer1": float(per_layer[0]),
                     "mean_layers2plus": float(tot[0][1:].sum() / tot[1][1:].sum()),
                     "per_layer_min": float(per_layer.min()), "per_layer_max": float(per_layer.max()),
                     "per_layer": [round(float(x), 4) for x in per_layer]}
    out = out_root(arm) / "edges_v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    return out


def done(arm: str, var: str) -> bool:
    d = out_root(arm) / LLM / DS / run_name(var)
    try:
        return len(val_values(d / "eval" / DS / "summary_val.json")) == 5 and (d / "diag_val.json").exists()
    except (FileNotFoundError, KeyError, ValueError):
        return False


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("guard", "run", "gate", "diag", "edges", "status"):
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "guard":
        cfg = guard(*rest[:2])
        print(f"guard OK {' '.join(rest[:2])}: {Path(cfg['paths']['output_dir']).relative_to(PROJECT_ROOT)}/{LLM}/{DS}/"
              f"{cfg['train']['run_name']}; switch {VARIANTS[rest[1]] or 'none (full GLEAN)'}; params {param_count(cfg)}; "
              f"only run name / output dir / the switch differ from {ARMS[rest[0]]['ref']}")
    elif cmd == "run":
        run(*rest[:3])
    elif cmd == "gate":
        r = gate(rest[0])
        print(json.dumps(r, indent=1))
        if r["binding"] and r["result"] != "PASS":
            raise SystemExit(1)
    elif cmd == "diag":
        print(diag(*rest[:2]))
    elif cmd == "edges":
        print(edges(rest[0]))
    else:
        ok = done(*rest[:2])
        print(f"{' '.join(rest[:2])}: {'done' if ok else 'not done'}")
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
