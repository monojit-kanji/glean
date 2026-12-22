"""N2, linear backbone: noise- and shortcut-robust detection on cached features (A10-A12), validation only.

    python -m src.plus.nsr_linear --dataset triviaqa --config configs/experiments/plus_base.yaml \\
        --variants bce fam fam_adv ...                      (default: every variant valid for the dataset)
    TruthfulQA: add --override dataset.split.mode=cv dataset.split.cv_fold=<k>   (PBS: FOLDS="0 1 2 3 4")

Inputs x (fixed, declared before any N2 result):
  state  pooled MEAN answer-token hidden state at ONE layer (the linear_mean probe's input); the layer and
         C are chosen exactly as src/plus/probes.py chooses linear_mean: logistic regression on train,
         best val AUROC against the evaluation labels. Chosen once per run, shared by every variant.
  cons   the five chain 3 sampling-consistency features (label-free).
  oof    (--oof-base RUN, hs TriviaQA/SciQ only) TrackLGD's out-of-fold logit: train from the chain 4
         fold runs (plus_stack__RUN/oof_train.csv), val from RUN's own val predictions; seed s uses seed s.
         Caveat: RUN's val predictions come from a checkpoint chosen on val (optimistic, as in chain 4).
All inputs are standardised on train. Encoder h = W x (64-d, linear), detector = linear head on h.

Labels:
  evaluation labels (val AUROC, checkpoint choice) = the run's labels (labels.set, else generation-time);
  labeller labels (TRAIN only) = src.plus.nsr_data; human anchors = anchor half, train items only.
Variants: src.plus.nsr_data.VARIANTS (primary: fam_adv). HaluEval: bce and bce_adv only.

Writes outputs/<llm>/<dataset>/<run>/<out-name>/ : summary_val.json (per variant: val AUROC, F1, AUPR,
length-controlled AUROC, mean ± std over seeds, 95% CI; noise rates on a length grid; length leakage of h
with a fresh ridge probe), val_predictions.csv, models.pt (everything needed for the sealed final test).
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.evaluate import length_analysis, val_thresholds
from src.plus.nsr_data import (PREDECLARED, PRIMARY, VARIANTS, anchor_labels, families, labeller_matrix, labeller_names,
                               length_stats, std_length)
from src.plus.probes import auc, standardise
from src.plus.protocol import is_plus, plus_split
from src.plus.robust import Batch, FitConfig, LinearEncoder, NSRModel, fit_nsr, length_leakage
from src.plus.sampling import load_consistency
from src.train import _labels, load_signals
from src.utils.config import add_common_args, dataset_cache_dir, load_config, run_dir
from src.utils.logging_utils import get_logger, read_json, write_csv, write_json
from src.utils.metrics import binary_metrics, bootstrap_mean_auroc_ci

CONS = ["c_agree", "c_rouge", "c_entropy", "c_nclusters", "c_pair_rouge"]
GRID = [-2.0, -1.0, 0.0, 1.0, 2.0]


def choose_layer(pooled, rows_tr, rows_va, ytr, yva, layers=None, Cs=(0.01, 0.1, 1.0)):
    """linear_mean's rule (src/plus/probes.py): LR on train, best val AUROC; returns (layer0, C, auroc)."""
    best = (-1.0, None, None)
    for layer in (layers if layers is not None else range(pooled.shape[1])):
        Xt = np.asarray(pooled[rows_tr, layer], np.float32); Xv = np.asarray(pooled[rows_va, layer], np.float32)
        (Xt, Xv), _ = standardise(Xt, Xv)
        for C in Cs:
            a = auc(yva, LogisticRegression(C=C, max_iter=2000).fit(Xt, ytr).predict_proba(Xv)[:, 1])
            if a > best[0]:
                best = (a, layer, C)
    return best[1], best[2], best[0]


def oof_inputs(cfg, base, tr, va, seeds):
    """TrackLGD logit per seed: train = out-of-fold (chain 4), val = the base run's val predictions."""
    root = run_dir({**cfg, "train": {**cfg["train"], "run_name": base}})
    stack = root.parent / f"plus_stack__{base}" / "oof_train.csv"
    vf = root / "eval" / cfg["dataset"]["name"] / "val_predictions.csv"
    for f in (stack, vf):
        if not f.exists():
            raise FileNotFoundError(f"{f} missing (oof input needs chain 4's fold runs and the base run's eval_val)")
    with open(stack) as fh:
        o = {r["id"]: r for r in csv.DictReader(fh)}
    with open(vf) as fh:
        v = {r["id"]: r for r in csv.DictReader(fh)}
    lg = lambda p: float(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))))
    out = {}
    for s in seeds:
        out[s] = (np.array([[lg(float(o[i][f"tracklgd_seed{s}"]))] for i in tr], np.float32),
                  np.array([[lg(float(v[i][f"p_seed{s}"]))] for i in va], np.float32))
    return out


def summarise(y, P, na, ev):
    per = []
    for p in P:
        m = binary_metrics(y, p, ev["threshold"], ev["ece_bins"])
        thr = val_thresholds(y, p)
        m["f1_maxf1_insample"] = float(f1_score(y, (p >= thr["max_f1"]).astype(int), zero_division=0))
        m["length_controlled_auroc"] = length_analysis({"y": y, "p": p, "n_answer": na}, {"y": y, "p": p, "n_answer": na},
                                                       ev["length_bins"])["length_controlled_auroc"]
        per.append(m)
    agg = lambda k: {"mean": float(np.nanmean([m[k] for m in per])), "std": float(np.nanstd([m[k] for m in per]))}
    return {**{f"val_{k}": agg(k) for k in ("auroc", "f1", "aupr", "f1_maxf1_insample", "length_controlled_auroc")},
            "val_auroc_ensemble": auc(y, np.mean(P, 0)),
            "val_auroc_ci95_seedmean": bootstrap_mean_auroc_ci(y, np.stack(P), ev["bootstrap"], seed=0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--inputs", nargs="*", default=["state", "cons"], choices=["state", "cons", "oof"])
    ap.add_argument("--oof-base", default=None, help="TrackLGD run whose chain 4 fold runs give the oof input")
    ap.add_argument("--out-name", default="nsr_linear")
    ap.add_argument("--annotator", default="user")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--d-h", type=int, default=64)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.dataset, args.override)
    if not is_plus(cfg):
        raise SystemExit("nsr_linear runs only under protocol: plus")
    ds = cfg["dataset"]["name"]
    ddir = dataset_cache_dir(cfg)
    labels = _labels(cfg, ddir, None)
    split = plus_split(cfg, read_json(ddir / "split.json"), ds, labels)
    assert not split["test"], "validation only"
    out = run_dir(cfg) / args.out_name
    if (out / "summary_val.json").exists():
        raise FileExistsError(f"{out}/summary_val.json exists; use another --out-name")
    log = get_logger("nsr_linear", out / "nsr_linear.log")
    tr, va = list(split["train"]), list(split["val"])
    ytr, yva = np.array([labels[i] for i in tr]), np.array([labels[i] for i in va])
    seeds, ev = cfg["train"]["seeds"], cfg["eval"]
    variants = args.variants or (["bce", "bce_adv"] if ds == "halueval" else list(PREDECLARED))
    if ds == "halueval" and any(VARIANTS[v]["noise"] != "none" for v in variants):
        raise ValueError("HaluEval: only bce and bce_adv (single labeller, A12)")
    if "oof" in args.inputs and not args.oof_base:
        raise ValueError("--inputs oof needs --oof-base")

    # ---- labellers and anchors (TRAIN only); first, so a missing import stops the run before any val scoring
    lab_rep, anch_rep, Y = None, None, None
    if any(VARIANTS[v]["noise"] != "none" for v in variants):
        names = labeller_names(ds)
        Y, M, lab_rep = labeller_matrix(ddir, tr, names)
        anch, anch_rep = anchor_labels(ds, cfg.get("cache_tag"), tr, args.annotator)
        H = np.array([anch.get(i, 0) for i in tr], np.float32); Hm = np.array([float(i in anch) for i in tr], np.float32)
        log.info(f"labellers {names} (coverage {[round(v['coverage'], 3) for v in lab_rep.values()]}); "
                 f"anchors {anch_rep['n_anchors']} ({anch_rep['n_pos']} pos; {anch_rep['dropped_not_in_train']} "
                 f"dropped: not in train)")
    # ---- inputs (identical for every variant)
    sig = load_signals(ddir)
    lstats = length_stats(sig, tr)
    ell_tr, ell_va = std_length(sig, tr, lstats), std_length(sig, va, lstats)
    na_va = np.array([sig[i]["n_answer"] for i in va])
    pid = read_json(ddir / "plus" / "pooled_ids.json")["ids"]
    pos = {i: j for j, i in enumerate(pid)}
    pooled = np.load(ddir / "plus" / "pooled_mean.npy", mmap_mode="r")
    rows_tr, rows_va = [pos[i] for i in tr], [pos[i] for i in va]
    blocks_tr, blocks_va, chosen = [], [], {"inputs": args.inputs}
    if "state" in args.inputs:
        layer, C, a = choose_layer(pooled, rows_tr, rows_va, ytr, yva)
        chosen.update({"layer": layer + 1, "layer_C": C, "layer_val_auroc_lr": a})
        blocks_tr.append(np.asarray(pooled[rows_tr, layer], np.float32))
        blocks_va.append(np.asarray(pooled[rows_va, layer], np.float32))
        log.info(f"state: layer {layer + 1} (C {C}, LR val AUROC {a:.4f}; linear_mean rule)")
    if "cons" in args.inputs:
        cons = load_consistency(ddir)
        blocks_tr.append(np.array([[cons[i][k] for k in CONS] for i in tr], np.float32))
        blocks_va.append(np.array([[cons[i][k] for k in CONS] for i in va], np.float32))
    oof = oof_inputs(cfg, args.oof_base, tr, va, seeds) if "oof" in args.inputs else None

    def inputs(seed):
        bt = blocks_tr + ([oof[seed][0]] if oof else []); bv = blocks_va + ([oof[seed][1]] if oof else [])
        (Xt, Xv), st = standardise(np.concatenate(bt, 1), np.concatenate(bv, 1))
        return Xt.astype(np.float32), Xv.astype(np.float32), st

    log.info(f"{ddir} | train {len(tr)} ({ytr.mean():.3f} pos) | val {len(va)} | variants {variants} | "
             f"primary {PRIMARY} | fold {split.get('cv_fold')}")

    T = torch.tensor
    preds, summary, fitted = {}, {}, {}
    for v in variants:
        spec = VARIANTS[v]
        use_noise = spec["noise"] != "none"
        P, diag, states = [], [], []
        for s in seeds:
            Xt, Xv, st = inputs(s)
            torch.manual_seed(s)
            fam = families(ds, spec["noise"]) if use_noise else None
            model = NSRModel(LinearEncoder(Xt.shape[1], args.d_h), args.d_h, Y.shape[1] if use_noise else 0,
                             spec["length_noise"], spec["adversary"], families=fam,
                             adv_kind=spec.get("adv_kind", "mse"), adv_norm=spec.get("adv_norm", False),
                             cuts=np.quantile(ell_tr, [1 / 3, 2 / 3]).astype(np.float32))
            b = Batch(x=T(Xt), ell=T(ell_tr), y_primary=T(ytr))
            if use_noise:
                b.Y, b.M, b.H, b.Hm = T(Y), T(M), T(H), T(Hm)
            r = fit_nsr(model, b, T(Xv), yva, FitConfig(epochs=args.epochs, lr=1e-3, batch_size=64, lam_max=1.0,
                                                        use_noise=use_noise, patience=10, seed=s, ramp_epochs=10))
            p = model.score(T(Xv)).numpy()
            P.append(p)
            with torch.no_grad():
                h_tr, h_va = model.encoder(T(Xt)).numpy(), model.encoder(T(Xv)).numpy()
            d = {"seed": s, "best_val_auroc": r["best_val_auroc"], "epochs_run": len(r["history"]),
                 "leakage_fresh_ridge": length_leakage(h_tr, ell_tr, ytr, h_va, ell_va, yva)}
            if use_noise:
                d["noise_rates_grid"] = model.noise.rates(T(GRID, dtype=torch.float32)).detach().numpy().round(4).tolist()
            diag.append(d)
            states.append({"state_dict": model.state_dict(), "stats": st})
        preds[v] = np.stack(P)
        summary[v] = {"spec": spec, **summarise(yva, preds[v], na_va, ev), "per_seed": diag}
        fitted[v] = states
        sm = summary[v]
        log.info(f"{v:11s} val AUROC {sm['val_auroc']['mean']:.4f} ± {sm['val_auroc']['std']:.4f} | "
                 f"length-controlled {sm['val_length_controlled_auroc']['mean']:.4f} | "
                 f"R2(len|h) val {np.mean([x['leakage_fresh_ridge']['r2_marginal'] for x in diag]):.3f}")

    write_json(out / "summary_val.json", {
        "dataset": ds, "setup": cfg.get("cache_tag"), "cv_fold": split.get("cv_fold"), "n_train": len(tr),
        "n_val": len(va), "val_pos_rate": float(yva.mean()), "seeds": seeds, "primary": PRIMARY,
        "chosen_on_val": chosen, "labellers": lab_rep, "anchors": anch_rep, "length_stats": lstats,
        "length_grid": GRID, "variants": summary})
    write_csv(out / "val_predictions.csv", [{"id": i, "label": int(y), "n_answer": int(n),
                                             **{f"{v}_seed{s}": float(preds[v][k][j]) for v in preds
                                                for k, s in enumerate(seeds)}}
                                            for j, (i, y, n) in enumerate(zip(va, yva, na_va))])
    torch.save({"chosen": chosen, "length_stats": lstats, "variants": fitted, "inputs": args.inputs,
                "oof_base": args.oof_base, "d_h": args.d_h}, out / "models.pt")
    log.info("SUMMARY " + json.dumps({v: round(summary[v]["val_auroc"]["mean"], 4) for v in summary}))


if __name__ == "__main__":
    main()
