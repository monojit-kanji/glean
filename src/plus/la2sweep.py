"""§30 (2026-12-11; docs/beat_plan.md §30): LA2 entropy-regularisation sweep, VALIDATION ONLY. NEW module; nothing existing is changed.

Reference = the existing §20 runs mllm_g (G, graph.token_scope=answer) / mllm_r (R, full sequence), λ = 1, entropy_norm none (read-only).
Conditions (one factor vs the reference): lam0 / lam0p001 / lam0p01 / lam0p1 (train.entropy_lambda, norm none) and ln1 (λ 1, norm
log_nodes). Outputs under the NEW root outputs_la2_20261211/ only.

    python -m src.plus.la2sweep guard <llm> <dataset> <g|r> <cond>        # resolved config vs the reference's saved config; prints it
    python -m src.plus.la2sweep run <llm> <dataset> <g|r> <cond> train|eval_val   # guarded; src.train / src.evaluate --splits val
    python -m src.plus.la2sweep diag <llm> <dataset> <g|r>                 # val diagnostics at the best checkpoints (5 conds + reference)
    python -m src.plus.la2sweep status <llm> <dataset> <g|r>               # exit 0 if all 5 conditions + diagnostics are done
"""
from __future__ import annotations

import json
import math
import runpy
import sys
import time
from pathlib import Path

from src.utils.config import PROJECT_ROOT

CFG = "configs/experiments/mllm.yaml"
OUT_ROOT = "outputs_la2_20261211"
LLMS = ("qwen2-7b-instruct", "llama2-7b-chat", "mistral-7b-instruct")
DATASETS = ("triviaqa", "sciq")
GRAPHS = {"g": "answer", "r": "all"}
CONDS = {"lam0": (0.0, "none"), "lam0p001": (0.001, "none"), "lam0p01": (0.01, "none"), "lam0p1": (0.1, "none"), "ln1": (1.0, "log_nodes")}
REF_LAMBDA, REF_NORM = 1.0, "none"
CHANGED = {"train.run_name", "train.entropy_lambda", "train.entropy_norm", "paths.output_dir"}
SEEDS = [0, 1, 2, 3, 4]


def _no(msg):
    raise SystemExit(f"REFUSED (§30): {msg}")


def check_ids(llm, ds, gr, cond=None):
    if llm not in LLMS or ds not in DATASETS or gr not in GRAPHS or (cond is not None and cond not in CONDS):
        _no(f"unknown cell {llm} {ds} {gr} {cond} (llm {LLMS}, dataset {DATASETS}, graph g|r, cond {tuple(CONDS)})")


def run_name(gr: str, cond: str) -> str:
    return f"la2_{gr}_{cond}"


def overrides(llm: str, ds: str, gr: str, cond: str) -> list[str]:
    check_ids(llm, ds, gr, cond)
    lam, norm = CONDS[cond]
    ov = [f"llm.preset={llm}", f"train.run_name={run_name(gr, cond)}", f"paths.output_dir={OUT_ROOT}",
          f"train.entropy_lambda={lam}", f"train.entropy_norm={norm}"]
    return ov + (["graph.token_scope=answer"] if gr == "g" else [])


def ref_overrides(llm: str, gr: str) -> list[str]:
    return [f"llm.preset={llm}", f"train.run_name=mllm_{gr}"] + (["graph.token_scope=answer"] if gr == "g" else [])


def _flat(d, p=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(_flat(v, p + k + "."))
        else:
            o[p + k] = v
    return o


def ref_dir(llm: str, ds: str, gr: str, outputs: Path | None = None) -> Path:
    return Path(outputs or PROJECT_ROOT / "outputs") / llm / ds / f"mllm_{gr}"


def guard(llm: str, ds: str, gr: str, cond: str, outputs: Path | None = None) -> dict:
    """The resolved config must equal the reference run's saved config except the §30 keys, which must hold the condition."""
    from src.utils.config import load_config
    check_ids(llm, ds, gr, cond)
    cfg = load_config(str(PROJECT_ROOT / CFG), ds, overrides(llm, ds, gr, cond))
    ref = json.loads((ref_dir(llm, ds, gr, outputs) / "seed0" / "config.json").read_text())
    a, b = _flat(cfg), _flat(ref)
    def inert(k):   # §30 clarification: a preset-catalogue entry of ANOTHER preset, absent from the reference config
        return k.startswith("llm_presets.") and k.split(".")[1] != llm and k not in b
    diff = {k: (b.get(k), a.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in CHANGED and not inert(k)}
    if diff:
        _no(f"{llm} {ds} {gr} {cond}: the config differs from the reference beyond the §30 keys: {diff}")
    lam, norm = CONDS[cond]
    if (b.get("train.entropy_lambda"), b.get("train.entropy_norm")) != (REF_LAMBDA, REF_NORM):
        _no(f"reference {ref_dir(llm, ds, gr, outputs)} is not λ 1 / none")
    if (a["train.entropy_lambda"], a["train.entropy_norm"]) != (lam, norm) or float(a["train.entropy_lambda"]) != lam:
        _no(f"resolved λ / norm {a['train.entropy_lambda']!r} / {a['train.entropy_norm']!r} != {lam} / {norm}")
    if Path(a["paths.output_dir"]) != PROJECT_ROOT / OUT_ROOT:
        _no(f"output_dir {a['paths.output_dir']} is not {PROJECT_ROOT / OUT_ROOT}")
    if a["graph.token_scope"] != GRAPHS[gr] or a["train.run_name"] != run_name(gr, cond):
        _no("graph / run name mismatch")
    if cfg["train"]["seeds"] != SEEDS:
        _no(f"seeds {cfg['train']['seeds']} != {SEEDS}")
    return cfg


def _run_dir(cfg: dict) -> Path:          # module-level so the tests can point it at a temporary root
    from src.utils.config import run_dir
    return run_dir(cfg)


def _runmod(mod: str) -> None:            # module-level so the tests can replace the real training / evaluation
    runpy.run_module(mod, run_name="__main__", alter_sys=True)


def seeds_done(d: Path) -> int:
    return sum((Path(d) / f"seed{s}" / "done.json").exists() for s in SEEDS)


def read_records(f: Path) -> list[dict]:
    """resources_<stage>.json -> its list of invocation records (an old single-record file counts as one record)."""
    if not Path(f).exists():
        return []
    x = json.loads(Path(f).read_text())
    return list(x["invocations"]) if isinstance(x, dict) and "invocations" in x else [x]


def append_record(f: Path, rec: dict) -> list[dict]:
    """APPEND one invocation record; earlier records are kept unchanged (atomic replace of the file)."""
    import os
    recs = read_records(f) + [rec]
    tmp = Path(f).with_name(Path(f).name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps({"invocations": recs}, indent=1) + "\n")
    os.replace(tmp, f)
    return recs


def run(llm: str, ds: str, gr: str, cond: str, stage: str) -> None:
    import datetime as dt
    import os
    cfg = guard(llm, ds, gr, cond)
    if stage not in ("train", "eval_val"):
        _no(f"stage {stage} (train | eval_val only)")
    d = _run_dir(cfg)
    if stage == "train" and seeds_done(d) == len(SEEDS):
        print(f"[la2sweep] {llm} {ds} {gr} {cond} train: all {len(SEEDS)} seeds done; skipped (resource records untouched)", flush=True)
        return
    mod = "src.train" if stage == "train" else "src.evaluate"
    argv = ["--dataset", ds, "--config", CFG, "--override", *overrides(llm, ds, gr, cond)] + (["--splits", "val"] if stage == "eval_val" else [])
    sys.argv = [mod] + argv
    rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "t": time.time(), "job": os.environ.get("PBS_JOBID", "local"), "stage": stage,
           "seeds_done_before": seeds_done(d)}
    t0 = time.time()
    status, err = "ok", None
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
        rec.update({"wall_s": round(time.time() - t0, 1), "status": status, "seeds_done_after": seeds_done(d)})
        if err:
            rec["error"] = err
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                rec.update({"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "device": torch.cuda.get_device_name(0)})
        except Exception:  # noqa: BLE001
            pass
        d.mkdir(parents=True, exist_ok=True)
        append_record(d / f"resources_{stage}.json", rec)
        print(f"[la2sweep] {llm} {ds} {gr} {cond} {stage}: {rec}", flush=True)


# ---------------------------------------------------------------- diagnostics at the best checkpoints, on the 300 val answers
def graph_stats(om, n_valid: int) -> dict:
    """om: [L, N] ω of ONE graph restricted to its valid nodes (sums to 1)."""
    import torch
    om = om[:, :n_valid].double()
    L, N = om.shape
    ent = lambda p: float(-(p * torch.log(p + 1e-12)).sum())  # noqa: E731
    beta, tok = om.sum(1), om.sum(0)
    return {"H_nats": ent(om.flatten()), "H_norm": ent(om.flatten()) / math.log(max(2, L * N)), "top1_mass": float(om.max()),
            "layer_H_norm": ent(beta) / math.log(L) if L > 1 else float("nan"), "top_layer": int(beta.argmax()),
            "top_layer_mass": float(beta.max()),
            "token_H_norm": ent(tok) / math.log(N) if N > 1 else float("nan"), "top_token_mass": float(tok.max()),
            "top_token_relpos": float(tok.argmax()) / (N - 1) if N > 1 else float("nan"), "n_nodes": N}


def diag_run(cfg: dict, label: str) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    from src.models.tracklgd import TrackLGD
    from src.train import build_loaders, forward_batch, to_device
    from src.utils.checkpoint import load_checkpoint
    from src.utils.config import run_dir
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = cfg["train"]["bf16"] and dev.type == "cuda"
    loader = list(build_loaders(cfg, cfg["dataset"]["name"], shuffle_train=False, parts=("val",))["val"])   # read once, reused per seed
    per_seed = {}
    for s in cfg["train"]["seeds"]:
        st = load_checkpoint(run_dir(cfg, s) / "best.pt", map_location=dev, restore_rng=False)   # read only
        model = TrackLGD.from_config(cfg, st["d_model"]).to(dev)
        model.load_state_dict(st["model"])
        model.eval()
        rows, ys, ps, ce = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                b = to_device(batch, dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                    out = forward_batch(model, b)
                lg = out["logits"].float()
                ce += F.cross_entropy(lg, b["label"], reduction="none").cpu().tolist()
                ps += torch.softmax(lg, -1)[:, 1].cpu().tolist()
                ys += batch["label"].tolist()
                om = out["omega"].float().cpu()
                nv = batch["node_mask"].sum(-1).tolist()
                rows += [graph_stats(om[k], int(nv[k])) for k in range(om.shape[0])]
        keys = [k for k in rows[0] if k not in ("top_layer",)]
        agg = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
        L = int(om.shape[1])
        agg["top_layer_hist"] = np.bincount([r["top_layer"] for r in rows], minlength=L).tolist()
        agg["val_ce"] = float(np.mean(ce))
        agg["val_auroc"] = float(roc_auc_score(ys, ps))
        agg["best_epoch"] = int(st["epoch"])
        per_seed[f"seed{s}"] = agg
    return {"label": label, "run_dir": str(run_dir(cfg).relative_to(PROJECT_ROOT)), "n_val": len(ys), "seeds": per_seed}


def diag(llm: str, ds: str, gr: str) -> Path:
    from src.utils.config import load_config
    check_ids(llm, ds, gr)
    out = PROJECT_ROOT / OUT_ROOT / llm / ds / f"diag_{gr}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    ref_cfg = load_config(str(PROJECT_ROOT / CFG), ds, ref_overrides(llm, gr))
    todo = [("ref", ref_cfg)] + [(c, guard(llm, ds, gr, c)) for c in CONDS]
    for name, cfg in todo:
        if name in res:
            continue
        res[name] = diag_run(cfg, name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")             # after each condition (resumable)
        print(f"[la2sweep] diag {llm} {ds} {gr} {name}: done", flush=True)
    return out


def done(llm: str, ds: str, gr: str, root: Path | None = None) -> bool:
    r = Path(root or PROJECT_ROOT / OUT_ROOT) / llm / ds
    try:
        for c in CONDS:
            v = json.loads((r / run_name(gr, c) / "eval" / ds / "summary_val.json").read_text())["val_auroc"]["values"]
            if len(v) != 5:
                return False
        d = json.loads((r / f"diag_{gr}.json").read_text())
    except (FileNotFoundError, KeyError):
        return False
    return set(d) == {"ref", *CONDS}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("guard", "run", "diag", "status"):
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "guard":
        cfg = guard(*rest[:4])
        t = cfg["train"]
        print(f"guard OK {' '.join(rest[:4])}: run {Path(cfg['paths']['output_dir']).name}/{cfg['llm']['preset']}/{rest[1]}/{t['run_name']}; "
              f"λ {t['entropy_lambda']} norm {t['entropy_norm']}; token_scope {cfg['graph']['token_scope']}; seeds {t['seeds']}; "
              f"only §30 keys differ from {ref_dir(*rest[:3]).relative_to(PROJECT_ROOT)}")
    elif cmd == "run":
        run(*rest[:5])
    elif cmd == "diag":
        print(diag(*rest[:3]))
    else:
        ok = done(*rest[:3])
        print(f"{' '.join(rest[:3])}: {'done' if ok else 'not done'}")
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
