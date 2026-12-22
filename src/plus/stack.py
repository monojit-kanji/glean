"""TrackLGD+ lever A (stacking) and the stacking part of lever C (docs/beat_plan.md §1, §9).

    python -m src.plus.stack --dataset sciq --config configs/experiments/plus_base.yaml --base-run plus_sce

CPU only (logistic regressions); it reads finished runs and cached features. Works on any answer
setup: everything comes from the experiment config (plus_base = hs, plus_short = short).

Base detectors, each with OUT-OF-FOLD predictions on TRAIN (the folds of protocol.oof_folds, k = 5)
and a full-train model for validation (and, at Step 5, the sealed fresh test):
  tracklgd     the run --base-run (val: its eval/<ds>/val_predictions.csv, per seed) and its fold runs
               <base-run>_oof<f> (seed s of fold f predicts fold f; trained with the same config,
               checked below). Seed s of the stack uses seed s of every TrackLGD model.
  signals_lr   logistic regression on the five token signals (src.plus.pool_features)
  linear_mean  logistic regression on one layer's answer-mean hidden state. Layer (from
               --linear-layers) and C (0.01, 0.1, 1) are chosen INSIDE each training fold by a
               3-fold CV on that fold's training part (nested: the held-out fold never picks); the
               full-train model takes the pair with the best out-of-fold train AUROC. Validation is
               never used for these choices (unlike src.plus.probes, which picks on val).
Lever C adds the five consistency features (src.plus.sampling) as raw, standardised inputs.

Meta-learner: logistic regression (C = 1.0, fixed: nothing is tuned on validation) on the bases'
logits [+ consistency features], standardised with the out-of-fold train statistics, fitted on train.
  stack     tracklgd + signals_lr + linear_mean
  stack_c   stack + consistency features            (only if consistency.json covers train + val)
Reported for reference (not candidates): each base, consistency_lr (the five features alone) and the
single features c_entropy and 1 - c_agree as unsupervised scores.

Decisions printed (§1, declared before results):
  stacking   kept if stack beats the best single base (tracklgd, signals_lr, linear_mean) by more than
             one std (the larger of the two) in val AUROC
  lever C    kept if stack_c beats stack by more than one std

Outputs in outputs/<llm>/<dataset>/plus_stack__<base-run>/: summary_val.json, val_predictions.csv,
oof_train.csv (the out-of-fold base predictions, for auditing) and models.pt (everything Step 5 needs to
score the sealed fresh test: full-train base models, standardisation statistics, meta-learners per seed).
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from src.evaluate import length_analysis, val_thresholds
from src.plus.protocol import is_plus, oof_folds, plus_split
from src.plus.sampling import FEATURES as C_FEATURES
from src.train import _labels, load_signals
from src.utils.config import add_common_args, dataset_cache_dir, load_config, run_dir
from src.utils.logging_utils import get_logger, read_json, write_csv, write_json
from src.utils.metrics import binary_metrics, bootstrap_mean_auroc_ci

SIGNALS = ["log_n_answer", "mean_logprob", "min_logprob", "mean_entropy", "max_entropy"]
C_GRID = (0.01, 0.1, 1.0)
EPS = 1e-6
# config parts that must be identical between the base run and its fold runs
SAME_KEYS = ("model", "graph", "features", "labels", "cache_tag", "generation", "llm", "protocol")
TRAIN_SKIP = ("run_name",)
# A15 options (2026-11-16): --bases (subset of tracklgd signals_lr linear_mean), --oof-seeds (fold runs trained
# with these seeds only; every full-train seed s then uses the out-of-fold predictions of seed s if present,
# else of the first listed seed), --linear-from <run>/<folder> (linear_mean's layer and C taken from that
# src.plus.probes summary, i.e. chosen on validation for the full model; the meta-learner itself still sees
# only out-of-fold TRAIN predictions)


def auc(y, s):
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def logit(p):
    q = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(q / (1 - q))


def standardise(Xtr, *rest):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    f = lambda X: np.nan_to_num((X - mu) / sd, nan=0.0)
    return [f(Xtr)] + [f(X) for X in rest], (mu, sd)


def fit_lr(Xtr, ytr, C=1.0):
    return LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)


def lr_oof_and_full(X: dict, ids_tr, ytr, folds, ids_va, C=1.0):
    """Out-of-fold train predictions and a full-train model's val predictions for one feature table."""
    pos = {i: j for j, i in enumerate(ids_tr)}
    A = np.array([X[i] for i in ids_tr], float)
    oof = np.zeros(len(ids_tr))
    for fo in folds:
        te = np.array([pos[i] for i in fo])
        trm = np.setdiff1d(np.arange(len(ids_tr)), te)
        (a, b), _ = standardise(A[trm], A[te])
        oof[te] = fit_lr(a, ytr[trm], C).predict_proba(b)[:, 1]
    (a, v), stats = standardise(A, np.array([X[i] for i in ids_va], float))
    m = fit_lr(a, ytr, C)
    return oof, m.predict_proba(v)[:, 1], {"lr": m, "stats": stats}


# ------------------------------------------------------------------ linear_mean, nested choice
def linear_mean_base(pooled, rowpos, ids_tr, ytr, folds, ids_va, layers, labels, seed, log):
    get = lambda ids, L: np.asarray(pooled[[rowpos[i] for i in ids], L - 1], dtype=np.float32)

    def cv_auc(ids, y, L, C, k=3):
        sub = oof_folds(ids, labels, k, seed + 1)
        p, yy = [], []
        pos = {i: j for j, i in enumerate(ids)}
        for fo in sub:
            te = set(fo)
            tr_ids = [i for i in ids if i not in te]
            (a, b), _ = standardise(get(tr_ids, L), get(fo, L))
            p.append(fit_lr(a, np.array([y[pos[i]] for i in tr_ids]), C).predict_proba(b)[:, 1])
            yy.append(np.array([y[pos[i]] for i in fo]))
        return auc(np.concatenate(yy), np.concatenate(p))

    pos = {i: j for j, i in enumerate(ids_tr)}
    oof = np.zeros(len(ids_tr))
    oof_grid = {(L, C): np.zeros(len(ids_tr)) for L in layers for C in C_GRID}
    picks = []
    for f, fo in enumerate(folds):
        te = set(fo)
        tr_ids = [i for i in ids_tr if i not in te]
        y_in = np.array([ytr[pos[i]] for i in tr_ids])
        best = max(((cv_auc(tr_ids, y_in, L, C), L, C) for L in layers for C in C_GRID))
        picks.append({"fold": f, "layer": best[1], "C": best[2], "inner_cv_auroc": best[0]})
        rows = np.array([pos[i] for i in fo])
        for L in layers:
            (a, b), _ = standardise(get(tr_ids, L), get(fo, L))
            for C in C_GRID:
                p = fit_lr(a, y_in, C).predict_proba(b)[:, 1]
                oof_grid[(L, C)][rows] = p
                if (L, C) == (best[1], best[2]):
                    oof[rows] = p
        log.info(f"  linear_mean fold {f}: layer {best[1]} C {best[2]} (inner CV AUROC {best[0]:.4f})")
    # full-train model: the (layer, C) with the best out-of-fold train AUROC (validation not used)
    grid_auc = {k: auc(ytr, v) for k, v in oof_grid.items()}
    L, C = max(grid_auc, key=grid_auc.get)
    (a, v), stats = standardise(get(ids_tr, L), get(ids_va, L))
    m = fit_lr(a, ytr, C)
    log.info(f"  linear_mean full-train: layer {L} C {C} (oof train AUROC {grid_auc[(L, C)]:.4f})")
    return oof, m.predict_proba(v)[:, 1], {"lr": m, "stats": stats, "layer": L, "C": C, "fold_picks": picks,
                                           "oof_auroc_grid": {f"{k[0]}_{k[1]}": a_ for k, a_ in grid_auc.items()}}


# ------------------------------------------------------------------ TrackLGD base
def _cfg_view(c: dict) -> dict:
    v = {k: c.get(k) for k in SAME_KEYS}
    v["train"] = {k: x for k, x in c["train"].items() if k not in TRAIN_SKIP}
    v["split_extra_train"] = c["dataset"]["split"].get("extra_train")
    return v


def tracklgd_base(cfg, base_run, ds, ids_tr, ids_va, folds, k, oof_seed, seeds, log, oof_seeds=None):
    root = run_dir({**cfg, "train": {**cfg["train"], "run_name": base_run}})
    vf = root / "eval" / ds / "val_predictions.csv"
    if not vf.exists():
        raise FileNotFoundError(f"{vf} missing: run eval_val for {base_run}")
    with open(vf) as f:
        vrows = {r["id"]: r for r in csv.DictReader(f)}
    if set(vrows) != set(ids_va):
        raise ValueError(f"{vf}: ids differ from the protocol validation split")
    val = {s: np.array([float(vrows[i][f"p_seed{s}"]) for i in ids_va]) for s in seeds}
    base_cfg = read_json(root / f"seed{seeds[0]}" / "config.json")
    view = (lambda c: {**_cfg_view(c), "train": {x: v for x, v in _cfg_view(c)["train"].items() if x != "seeds"}}) \
        if oof_seeds else _cfg_view
    ref = view(base_cfg)
    pos = {i: j for j, i in enumerate(ids_tr)}
    fseeds = list(oof_seeds or seeds)
    oof = {s: np.full(len(ids_tr), np.nan) for s in fseeds}
    for f in range(k):
        froot = root.parent / f"{base_run}_oof{f}"
        for s in fseeds:
            sd = froot / f"seed{s}"
            if not (sd / "done.json").exists() or not (sd / "oof_predictions.csv").exists():
                raise FileNotFoundError(f"{sd}: fold run unfinished (need done.json and oof_predictions.csv)")
            fc = read_json(sd / "config.json")
            spf = fc["dataset"]["split"]
            if (int(spf.get("oof_k") or 0), int(spf.get("oof_fold", -1)), int(spf.get("oof_seed", -1))) != (k, f, oof_seed):
                raise ValueError(f"{sd}: trained on fold {spf.get('oof_fold')}/{spf.get('oof_k')} seed "
                                 f"{spf.get('oof_seed')}, expected {f}/{k} seed {oof_seed}")
            if view(fc) != ref:
                diff = [x for x in ref if ref[x] != view(fc)[x]]
                raise ValueError(f"{sd}: config differs from {base_run} in {diff}")
            with open(sd / "oof_predictions.csv") as fh:
                rows = list(csv.DictReader(fh))
            if sorted(r["id"] for r in rows) != sorted(folds[f]):
                raise ValueError(f"{sd}: predicted ids are not fold {f}")
            for r in rows:
                oof[s][pos[r["id"]]] = float(r["p"])
    for s in fseeds:
        if np.isnan(oof[s]).any():
            raise ValueError("out-of-fold TrackLGD predictions incomplete")
    oof = {s: oof[s if s in oof else fseeds[0]] for s in seeds}
    log.info(f"  tracklgd: {base_run}, {k} fold runs x seeds {fseeds} (full-train seeds {seeds}), "
             f"configs identical to the base run{' apart from train.seeds' if oof_seeds else ''}")
    return oof, val


# ------------------------------------------------------------------ metrics
def summarise(y, P, na, ev):
    per = []
    for p in P:
        m = binary_metrics(y, p, ev["threshold"], ev["ece_bins"])
        thr = val_thresholds(y, p)
        m["f1_maxf1_insample"] = float(f1_score(y, (p >= thr["max_f1"]).astype(int), zero_division=0))
        m["length_controlled_auroc"] = length_analysis({"y": y, "p": p, "n_answer": na},
                                                       {"y": y, "p": p, "n_answer": na},
                                                       ev["length_bins"])["length_controlled_auroc"]
        per.append(m)
    agg = lambda k: {"mean": float(np.nanmean([m[k] for m in per])), "std": float(np.nanstd([m[k] for m in per]))}
    return {**{f"val_{k}": agg(k) for k in ("auroc", "f1", "aupr", "f1_maxf1_insample", "length_controlled_auroc")},
            "val_auroc_ensemble": auc(y, np.mean(P, 0)),
            "val_auroc_ci95_seedmean": bootstrap_mean_auroc_ci(y, np.stack(P), ev["bootstrap"], seed=0)}


def beats(a: dict, b: dict) -> tuple[bool, float, float]:
    d = a["val_auroc"]["mean"] - b["val_auroc"]["mean"]
    tol = max(a["val_auroc"]["std"], b["val_auroc"]["std"])
    return d > tol, d, tol


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--base-run", required=True, help="TrackLGD run whose <run>_oof<f> fold runs exist")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--linear-layers", type=int, nargs="*", default=[4, 8, 12, 16, 20, 24, 28, 32])
    ap.add_argument("--bases", nargs="*", default=["tracklgd", "signals_lr", "linear_mean"],
                    choices=["tracklgd", "signals_lr", "linear_mean"])
    ap.add_argument("--oof-seeds", type=int, nargs="*", default=None)
    ap.add_argument("--linear-from", default=None, help="<run>/<folder> of a src.plus.probes summary (A15)")
    ap.add_argument("--out-name", default=None, help="output folder name (default plus_stack__<base-run>)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    if not is_plus(cfg):
        raise SystemExit("src.plus.stack runs only under protocol: plus")
    ds = args.dataset
    if ds == "truthfulqa":
        raise SystemExit("stacking for TruthfulQA is not implemented (out-of-fold runs inside its CV folds; §9)")
    ddir = dataset_cache_dir(cfg)
    labels = _labels(cfg, ddir, None)
    sp = cfg["dataset"]["split"]
    oof_seed = int(sp.get("oof_seed", 7))
    split = plus_split({**cfg, "dataset": {**cfg["dataset"], "split": {**sp, "oof_k": None}}},
                       read_json(ddir / "split.json"), ds, labels)
    assert not split["test"], "validation only"
    ids_tr, ids_va = list(split["train"]), list(split["val"])
    ytr = np.array([int(labels[i]) for i in ids_tr])
    yva = np.array([int(labels[i]) for i in ids_va])
    folds = oof_folds(ids_tr, labels, args.k, oof_seed)
    seeds, ev = cfg["train"]["seeds"], cfg["eval"]
    out = run_dir({**cfg, "train": {**cfg["train"], "run_name": args.out_name or f"plus_stack__{args.base_run}"}})
    if (out / "summary_val.json").exists():
        raise FileExistsError(f"{out}/summary_val.json exists")
    if "tracklgd" not in args.bases or len(args.bases) < 2:
        raise ValueError("--bases needs tracklgd and at least one other base")
    log = get_logger("stack", out / "stack.log")
    log.info(f"{ddir} | train {len(ids_tr)} ({ytr.mean():.3f} pos) | val {len(ids_va)} | folds {[len(f) for f in folds]}")

    sig = load_signals(ddir)
    na_va = np.array([sig[i]["n_answer"] for i in ids_va])
    base_oof, base_val, fitted = {}, {}, {}
    trk_oof, trk_val = tracklgd_base(cfg, args.base_run, ds, ids_tr, ids_va, folds, args.k, oof_seed, seeds, log,
                                     oof_seeds=args.oof_seeds)
    if "signals_lr" in args.bases:
        Xs = {i: [np.nan if sig[i].get(n) is None else float(sig[i][n]) for n in SIGNALS] for i in ids_tr + ids_va}
        base_oof["signals_lr"], base_val["signals_lr"], fitted["signals_lr"] = lr_oof_and_full(Xs, ids_tr, ytr, folds, ids_va)
    if "linear_mean" in args.bases:
        pid = read_json(ddir / "plus" / "pooled_ids.json")["ids"]
        rowpos = {i: j for j, i in enumerate(pid)}
        pooled = np.load(ddir / "plus" / "pooled_mean.npy", mmap_mode="r")
        if args.linear_from:
            prun, pfolder = args.linear_from.split("/", 1)
            ps = read_json(run_dir({**cfg, "train": {**cfg["train"], "run_name": prun}}) / pfolder / "summary_val.json")
            ch = ps["chosen_on_val"]["linear_mean"]
            L, C = int(ch["layer"]), float(ch["C"])
            Xl = {i: np.asarray(pooled[rowpos[i], L - 1], np.float32) for i in ids_tr + ids_va}
            base_oof["linear_mean"], base_val["linear_mean"], fitted["linear_mean"] = lr_oof_and_full(Xl, ids_tr, ytr, folds,
                                                                                                    ids_va, C)
            fitted["linear_mean"].update({"layer": L, "C": C, "fold_picks": f"fixed from {args.linear_from} (val-chosen)"})
            log.info(f"  linear_mean: layer {L} C {C} fixed from {args.linear_from}")
        else:
            base_oof["linear_mean"], base_val["linear_mean"], fitted["linear_mean"] = linear_mean_base(
                pooled, rowpos, ids_tr, ytr, folds, ids_va, args.linear_layers, labels, oof_seed, log)

    cons = None
    cf = ddir / "plus" / "consistency.json"
    if cf.exists():
        c = read_json(cf)["consistency"]
        if all(i in c for i in ids_tr + ids_va):
            cons = {i: [c[i][n] for n in C_FEATURES] for i in ids_tr + ids_va}
        else:
            log.warning(f"{cf} does not cover train + val: stack_c skipped")
    else:
        log.info("no consistency.json: stack_c skipped (run the sample + consistency stages for lever C)")

    variants = ["stack"] + (["stack_c"] if cons else [])
    P = {"tracklgd": [trk_val[s] for s in seeds], **{b: [base_val[b]] * len(seeds) for b in base_val}}
    others = [b for b in args.bases if b != "tracklgd"]
    if cons:
        o, v, fitted["consistency_lr"] = lr_oof_and_full(cons, ids_tr, ytr, folds, ids_va)
        P["consistency_lr"] = [v] * len(seeds)
        ent = np.array([cons[i][C_FEATURES.index("c_entropy")] for i in ids_va])
        agr = np.array([cons[i][C_FEATURES.index("c_agree")] for i in ids_va])
        P["c_entropy"], P["one_minus_c_agree"] = [ent] * len(seeds), [1 - agr] * len(seeds)
    meta = {v: [] for v in variants}
    for v in variants:
        P[v] = []
        for s in seeds:
            Atr = np.stack([logit(trk_oof[s])] + [logit(base_oof[b]) for b in others], 1)
            Ava = np.stack([logit(trk_val[s])] + [logit(base_val[b]) for b in others], 1)
            if v == "stack_c":
                Atr = np.concatenate([Atr, np.array([cons[i] for i in ids_tr])], 1)
                Ava = np.concatenate([Ava, np.array([cons[i] for i in ids_va])], 1)
            (a, b), stats = standardise(Atr, Ava)
            m = fit_lr(a, ytr, 1.0)
            P[v].append(m.predict_proba(b)[:, 1])
            meta[v].append({"seed": s, "lr": m, "stats": stats, "coef": m.coef_[0].tolist()})
        log.info(f"  {v} meta coefficients (seed {seeds[0]}): {np.round(meta[v][0]['coef'], 3).tolist()}")

    summ = {n: summarise(yva, p, na_va, ev) for n, p in P.items()}
    for n, s_ in summ.items():
        log.info(f"{n:18s} val AUROC {s_['val_auroc']['mean']:.4f} ± {s_['val_auroc']['std']:.4f} | "
                 f"F1 max-F1 {s_['val_f1_maxf1_insample']['mean']:.4f} | length-controlled "
                 f"{s_['val_length_controlled_auroc']['mean']:.4f}")
    best = max(args.bases, key=lambda n: summ[n]["val_auroc"]["mean"])
    w, d, tol = beats(summ["stack"], summ[best])
    decision = {"best_single_base": best, "stack_vs_best": {"diff": d, "one_std": tol, "kept": w}}
    log.info(f"DECISION stacking: stack vs best single base {best}: {d:+.4f} (one std {tol:.4f}) -> "
             f"{'KEEP' if w else 'not kept'}")
    if cons:
        w2, d2, tol2 = beats(summ["stack_c"], summ["stack"])
        decision["stack_c_vs_stack"] = {"diff": d2, "one_std": tol2, "kept": w2}
        log.info(f"DECISION lever C: stack_c vs stack: {d2:+.4f} (one std {tol2:.4f}) -> {'KEEP' if w2 else 'not kept'}")

    write_json(out / "summary_val.json", {"dataset": ds, "base_run": args.base_run, "cache_tag": cfg.get("cache_tag"),
                                          "bases": args.bases, "oof_seeds": args.oof_seeds, "linear_from": args.linear_from,
                                          "n_train": len(ids_tr), "n_val": len(ids_va), "k": args.k,
                                          "oof_seed": oof_seed, "seeds": seeds, "decision": decision,
                                          "linear_mean_choice": ({k_: fitted["linear_mean"][k_] for k_ in
                                                                  ("layer", "C", "fold_picks")} if "linear_mean" in fitted else None),
                                          "methods": summ})
    write_csv(out / "val_predictions.csv", [{"id": i, "label": int(y), "n_answer": int(n),
                                             **{f"{m}_seed{s}": float(P[m][k_][j]) for m in P
                                                for k_, s in enumerate(seeds)}}
                                            for j, (i, y, n) in enumerate(zip(ids_va, yva, na_va))])
    write_csv(out / "oof_train.csv", [{"id": i, "label": int(y), **{b: float(base_oof[b][j]) for b in base_oof},
                                       **{f"tracklgd_seed{s}": float(trk_oof[s][j]) for s in seeds}}
                                      for j, (i, y) in enumerate(zip(ids_tr, ytr))])
    torch.save({"bases": fitted, "meta": meta, "folds": folds, "signals": SIGNALS, "c_features": C_FEATURES,
                "base_run": args.base_run, "base_order": ["tracklgd"] + others, "oof_seeds": args.oof_seeds},
               out / "models.pt")
    log.info("SUMMARY " + json.dumps({n: round(v["val_auroc"]["mean"], 4) for n, v in summ.items()}))


if __name__ == "__main__":
    main()
