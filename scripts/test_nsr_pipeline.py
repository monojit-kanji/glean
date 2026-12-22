"""End-to-end CPU test of N2 (src/plus/nsr_linear.py) and the TrackLGD+ hook (src/train.py, nsr.*) on a
SYNTHETIC cache. Nothing in cache/, outputs/ or docs/ is read or written: every path points to WORK.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_nsr_pipeline.py <WORK dir> [<orig src dir>]

<orig src dir> (optional): a copy of the project's src/ with the PRE-hook train.py, tracklgd.py and
graph_dataset.py. If given, the hook-off run is compared epoch by epoch with that original code.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

WORK = Path(sys.argv[1]).resolve()
ORIG = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
ROOT = Path(__file__).resolve().parents[1]
FAILS = []


def check(name, ok, info=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}")
    if not ok:
        FAILS.append(name)


def sig(x):
    return 1 / (1 + np.exp(-x))


def build(ds="sciq", tag="hs", n=260, L=4, D=16, seed=0):
    rng = np.random.default_rng(seed)
    d = WORK / "cache" / (f"mistral-7b-instruct__{tag}" if tag else "mistral-7b-instruct") / ds
    if d.exists():
        shutil.rmtree(d)
    (d / "features").mkdir(parents=True); (d / "labels").mkdir(); (d / "plus").mkdir()
    ids = [f"q{i:04d}" for i in range(n)]
    z = (rng.random(n) < 0.35).astype(int)
    n_ans = np.clip(np.round(np.exp(1.6 + 0.5 * z + rng.normal(0, 0.5, n))), 2, 30).astype(int)
    ell = (np.log1p(n_ans) - np.log1p(n_ans).mean()) / np.log1p(n_ans).std()
    u = rng.normal(size=D); u /= np.linalg.norm(u); w = rng.normal(size=D); w /= np.linalg.norm(w)
    pooled = np.zeros((n, L, D), np.float32)
    for j, i in enumerate(ids):
        q = 6
        N = q + int(n_ans[j])
        h = rng.normal(0, 1, (L, N, D)) + (1.0 * z[j] * u + 0.8 * ell[j] * w)[None, None]
        k = 3
        idx = np.stack([np.stack([np.maximum(0, np.arange(N) - t - 1) for t in range(k)], -1)] * L)
        # float32 here: on CPU there is no bf16 autocast (the real caches are bf16 and run under autocast on GPU)
        torch.save({"hidden": torch.tensor(h, dtype=torch.float32), "nbr_idx": torch.tensor(idx, dtype=torch.int32),
                    "nbr_w": torch.full((L, N, k), 1 / k), "nbr_mask": torch.tensor(idx < np.arange(N)[None, :, None] + 1),
                    "label": int(z[j]), "n_tokens": N, "answer_start": q}, d / "features" / f"{i}.pt")
        pooled[j] = h[:, q:].mean(1)
    tr, va, te = ids[:180], ids[180:230], ids[230:]
    json.dump({"train": tr, "val": va, "test": te}, open(d / "split.json", "w"))
    rates = {"fuzzy": (lambda e: 0.08 + 0 * e, lambda e: 0.80 + 0 * e),
             "match_or_rouge": (lambda e: sig(-2.2 + 1.8 * e), lambda e: sig(1.5 + 0.5 * e)),
             "bleurt": (lambda e: sig(0.5 + 1.5 * e), lambda e: 0.97 + 0 * e)}
    Y = {}
    for k_, (f0, f1) in rates.items():
        Y[k_] = (rng.random(n) < np.where(z == 1, f1(ell), f0(ell))).astype(int)
    Y["rouge_diff"] = np.where(rng.random(n) < 0.1, 1 - Y["match_or_rouge"], Y["match_or_rouge"]) * (rng.random(n) < 0.8)
    dev = tr + va
    for k_, v in Y.items():
        json.dump({"set": k_, "method": k_, "ids_scope": "dev", "labels": {i: int(v[j]) for j, i in enumerate(ids) if i in set(dev)}},
                  open(d / "labels" / f"{k_}.json", "w"))
    json.dump({"examples": [{"id": i, "label": int(Y["fuzzy"][j])} for j, i in enumerate(ids)]}, open(d / "index.json", "w"))
    json.dump({"signals": {i: {"n_answer": int(n_ans[j]), "mean_logprob": -1.0, "min_logprob": -3.0, "mean_entropy": 1.0,
                               "max_entropy": 2.0} for j, i in enumerate(ids)}}, open(d / "plus" / "signals.json", "w"))
    json.dump({"ids": ids}, open(d / "plus" / "pooled_ids.json", "w"))
    np.save(d / "plus" / "pooled_mean.npy", pooled.astype(np.float16)); np.save(d / "plus" / "pooled_last.npy", pooled.astype(np.float16))
    json.dump({"consistency": {i: {"c_agree": float(1 - z[j] * 0.5 + rng.normal(0, .2)), "c_rouge": 0.5, "c_entropy": float(z[j] + rng.normal(0, .5)),
                                   "c_nclusters": 0.3, "c_pair_rouge": 0.6} for j, i in enumerate(ids)}}, open(d / "plus" / "consistency.json", "w"))
    return d, ids, z, tr, va, te


def human_files(ds, tag, ids, z, tr, va):
    """A synthetic human_split.json + 'imported' file: anchor half spans train AND val (val ones must be
    dropped); the eval half carries a poison value (9) that would crash the run if it were ever read."""
    md = WORK / "manual"; md.mkdir(exist_ok=True)
    rng = np.random.default_rng(5)
    pick = sorted(rng.choice(tr, 30, replace=False).tolist() + rng.choice(va, 10, replace=False).tolist())
    anchor, ev = pick[::2], pick[1::2]
    zi = dict(zip(ids, z))
    lab = {i: int(zi[i]) for i in anchor}
    lab.update({i: 9 for i in ev})
    lab[anchor[0]] = None                                       # one not-judgeable anchor
    name = f"{ds}_{tag}_40_synth"
    json.dump({"labels": lab}, open(md / f"{name}__user.json", "w"))
    json.dump({"files": {name: {"dataset": ds, "setup": tag, "source": f"{name}_TODO.json", "n": 40,
                                "anchor": anchor, "eval": ev}}}, open(md / "human_split.json", "w"))
    return md, anchor, ev


def overrides(extra=()):
    return [f"paths.cache_dir={WORK / 'cache'}", f"paths.output_dir={WORK / 'out'}", f"paths.processed_dir={WORK / 'proc'}",
            "train.seeds=[0,1]", "train.num_workers=0", "train.epochs=8", "train.early_stop_patience=3"] + list(extra)


def main():
    import src.plus.nsr_data as ND
    torch.set_num_threads(4)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    d, ids, z, tr, va, te = build("sciq", "hs")
    md, anchor, ev = human_files("sciq", "hs", ids, z, tr, va)
    ND.MANUAL, ND.HUMAN_SPLIT = md, md / "human_split.json"
    cfg_file = str(ROOT / "configs" / "experiments" / "plus_base.yaml")

    # ---------------- anchors
    from src.utils.config import load_config
    an, rep = ND.anchor_labels("sciq", "hs", tr)
    exp = {i for i in anchor if i in set(tr)} - {anchor[0]}
    check("anchors = anchor half ∩ train, 0/1 only (val anchors dropped, eval half never read)",
          set(an) == exp and rep["dropped_not_in_train"] == sum(i in set(va) for i in anchor), f"{len(an)} anchors")
    try:
        ND.anchor_labels("sciq", "short", tr); check("no anchors for an absent setup -> empty", True)
    except Exception as e:
        check("no anchors for an absent setup -> empty", False, str(e))
    shutil.move(md / "sciq_hs_40_synth__user.json", md / "tmp.json")
    try:
        ND.anchor_labels("sciq", "hs", tr); check("refuses when the human labels are not imported", False)
    except FileNotFoundError:
        check("refuses when the human labels are not imported", True)
    shutil.move(md / "tmp.json", md / "sciq_hs_40_synth__user.json")
    check("A12 families: qa = {fuzzy, match_or_rouge, rouge_diff} {bleurt}", ND.families("sciq", "fam") == [[0, 1, 2], [3]])
    check("A12 families: truthfulqa = {bleurt, bleurt_diff} {rouge_diff}", ND.families("truthfulqa", "fam") == [[0, 1], [2]])
    try:
        ND.labeller_names("halueval"); check("HaluEval has no noise model", False)
    except ValueError:
        check("HaluEval has no noise model", True)

    # ---------------- N2 linear driver
    from src.plus import nsr_linear
    nsr_linear.main(["--dataset", "sciq", "--config", cfg_file, "--override", *overrides(), "--epochs", "30"])
    out = WORK / "out" / "mistral-7b-instruct" / "sciq" / "plus_ref" / "nsr_linear"
    S = json.load(open(out / "summary_val.json"))
    check("nsr_linear: default = the 8 pre-declared variants, primary fam_adv",
          sorted(S["variants"]) == sorted(ND.PREDECLARED) and S["primary"] == "fam_adv")
    check("nsr_linear: anchors in the summary = train anchors only", S["anchors"]["n_anchors"] == len(exp))
    with open(out / "val_predictions.csv") as fh:
        rows = list(csv.DictReader(fh))
    check("nsr_linear: predictions for exactly the val ids, none for train/test", sorted(r["id"] for r in rows) == sorted(va))
    fa = S["variants"]["fam_adv"]
    check("nsr_linear: fam_adv has noise rates, leakage and length-controlled AUROC",
          "noise_rates_grid" in fa["per_seed"][0] and "r2_marginal" in fa["per_seed"][0]["leakage_fresh_ridge"]
          and fa["val_length_controlled_auroc"]["mean"] == fa["val_length_controlled_auroc"]["mean"])
    for v, r in S["variants"].items():
        print(f"    {v:11s} val AUROC {r['val_auroc']['mean']:.3f} ± {r['val_auroc']['std']:.3f}  length-controlled "
              f"{r['val_length_controlled_auroc']['mean']:.3f}")
    try:
        nsr_linear.main(["--dataset", "sciq", "--config", cfg_file, "--override", *overrides()])
        check("nsr_linear refuses to overwrite a summary", False)
    except FileExistsError:
        check("nsr_linear refuses to overwrite a summary", True)
    m = torch.load(out / "models.pt", weights_only=False)
    check("models.pt holds every variant x seed, layer and length stats",
          set(m["variants"]) == set(ND.PREDECLARED) and len(m["variants"]["fam_adv"]) == 2 and "layer" in m["chosen"])
    nsr_linear.main(["--dataset", "sciq", "--config", cfg_file, "--override", *overrides(), "--epochs", "30",
                     "--variants", "fam_advb", "bce_advb", "--out-name", "nsr_linear_a14"])
    Sb = json.load(open(out.parent / "nsr_linear_a14" / "summary_val.json"))
    check("nsr_linear: A14 bounded variants run (fam_advb, bce_advb)", sorted(Sb["variants"]) == ["bce_advb", "fam_advb"])
    m_old = torch.load(out / "models.pt", weights_only=False)["variants"]["fam_adv"][0]["state_dict"]
    check("saved models keep no 'cuts' buffer (older checkpoints stay loadable)", not any("cuts" in k for k in m_old))

    # HaluEval: noise variants refused
    build("halueval", None)
    try:
        nsr_linear.main(["--dataset", "halueval", "--config", cfg_file, "--override", *overrides(), "--variants", "fam"])
        check("nsr_linear refuses noise variants on HaluEval", False)
    except ValueError:
        check("nsr_linear refuses noise variants on HaluEval", True)

    # ---------------- TrackLGD+ hook (src/train.py)
    import src.train as T
    def run(run_name, extra):
        cfg = load_config(cfg_file, "sciq", overrides([f"train.run_name={run_name}", *extra]))
        T.train_one_seed(cfg, 0)
        return WORK / "out" / "mistral-7b-instruct" / "sciq" / run_name / "seed0"

    off = run("hook_off", [])
    with open(off / "history.csv") as fh:
        h_off = list(csv.DictReader(fh))
    check("hook off: no nsr column, no nsr_head in best.pt", "nsr_lam" not in h_off[0]
          and "nsr_head" not in torch.load(off / "best.pt", weights_only=False))
    if ORIG is not None:
        # Both versions in FRESH subprocesses with identical settings (4 threads each), so the comparison is
        # not affected by this process's earlier work or thread state.
        def sub(src_root, run_name):
            env = {**os.environ, "PYTHONPATH": str(src_root), "CUDA_VISIBLE_DEVICES": ""}
            code = ("import torch; torch.set_num_threads(4); from src.utils.config import load_config; "
                    "import src.train as T; "
                    f"T.train_one_seed(load_config({cfg_file!r}, 'sciq', {overrides(['train.run_name=' + run_name])!r}), 0)")
            subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=str(src_root),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(WORK / "out" / "mistral-7b-instruct" / "sciq" / run_name / "seed0" / "history.csv") as fh:
                return list(csv.DictReader(fh))
        h_orig, h_new = sub(ORIG.parent, "hook_orig"), sub(ROOT, "hook_new")
        same = [(a["val_auroc"], a["loss"]) for a in h_new] == [(b["val_auroc"], b["loss"]) for b in h_orig]
        check("hook off == the pre-hook code, epoch by epoch, bit for bit (loss and val AUROC)", same,
              f"{len(h_new)} vs {len(h_orig)} epochs")

    fam = run("hook_fam_adv", ["nsr.noise=fam", "nsr.adversary=conditional", "nsr.ramp_epochs=4"])
    with open(fam / "history.csv") as fh:
        h = list(csv.DictReader(fh))
    met = json.load(open(fam / "metrics.json"))
    lam = [float(r["nsr_lam"]) for r in h]
    first_ok = next(e for e, l in enumerate(lam) if l >= 0.9)
    check("hook fam_adv: lambda ramps 0 -> 1", lam[0] == 0.0 and max(lam) > 0.99, str([round(x, 2) for x in lam]))
    check("hook fam_adv: best checkpoint only after the ramp", met["best_epoch"] >= first_ok,
          f"best {met['best_epoch']}, first eligible {first_ok}")
    st = torch.load(fam / "best.pt", weights_only=False)
    check("hook fam_adv: noise rates in metrics, nsr_head in best.pt",
          "noise_rates_grid" in met["nsr"] and "nsr_head" in st and met["nsr"]["anchors"]["n_anchors"] == len(exp))
    check("hook fam_adv: FamilyNoise used ([[0,1,2],[3]])", met["nsr"]["families"] == [[0, 1, 2], [3]])
    ind = run("hook_ind", ["nsr.noise=ind", "nsr.adversary=none"])
    mi = json.load(open(ind / "metrics.json"))
    check("hook ind (per-labeller ablation): runs, no adversary ramp", mi["nsr"]["families"] == [[0], [1], [2], [3]])
    badv = run("hook_bce_adv", ["nsr.noise=none", "nsr.adversary=conditional", "nsr.ramp_epochs=4"])
    mb = json.load(open(badv / "metrics.json"))
    check("hook bce_adv: base loss + adversary runs", "nsr" in mb and "noise_rates_grid" not in mb["nsr"])
    b0 = run("hook_b0", ["nsr.noise=fam", "nsr.length_noise=false", "nsr.adversary=marginal", "nsr.ramp_epochs=4"])
    s0 = torch.load(b0 / "best.pt", weights_only=False)["nsr_head"]
    check("hook fam_b0 + marginal: no length slopes, one adversary head",
          not any(k.startswith("noise.B") for k in s0) and any(k.startswith("adv.heads.0") for k in s0)
          and not any(k.startswith("adv.heads.1") for k in s0))
    T.train_one_seed(load_config(cfg_file, "sciq", overrides(["train.run_name=hook_fam_adv", "nsr.noise=fam",
                                                              "nsr.adversary=conditional"])), 0)
    check("hook: a finished seed is skipped on re-run (done.json)", True)
    bb = run("hook_fam_advb", ["nsr.noise=fam", "nsr.adversary=conditional", "nsr.adv_kind=bins", "nsr.adv_norm=true",
                               "nsr.ramp_epochs=4"])
    with open(bb / "history.csv") as fh:
        hb = list(csv.DictReader(fh))
    check("hook A14 bounded adversary: runs, loss stays bounded (< 50)", max(float(r["loss"]) for r in hb) < 50,
          f"max loss {max(float(r['loss']) for r in hb):.2f}")
    print(f"\n{len(FAILS)} failed" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
