"""TrackLGD+ Step 5: score saved linear-family detectors on the SEALED test, once (A13 item 5).

    python -m src.plus.fresh_linear --dataset sciq --config configs/experiments/plus_short.yaml \\
        --spec plus_short_baselines/plus_probes:signals_lr+linear_last+linear_mean+saplma+haloscope \\
               plus_short_baselines/plus_sep:sep  plus_short_nsr/nsr_linear:fam
    TruthfulQA: add --override dataset.split.mode=cv dataset.split.cv_fold=<k> (PBS: FOLDS); the run
    names get _f<k> and the sealed test is that fold's CV test part (same cache, bleurt_diff labels).

Each --spec is <run>/<folder>:<method>+<method> ("=" also accepted; ":" is safe inside qsub -v; folder "." = the
run folder itself, as src.plus.stack writes it, e.g. plus_stack__a15_g5k/.:stack): a folder written by src.plus.probes (plus_probes,
plus_sep) or src.plus.nsr_linear (nsr_linear), and the methods/variants to test. Nothing is refitted:
the models in <folder>/models.pt are applied as saved.

Order of work, so a reload error can never consume the test:
  1. rebuild every requested model's VALIDATION predictions from models.pt and the development cache,
     and require them to match <folder>/val_predictions.csv (max |diff| <= 5e-4); otherwise stop;
  2. only then open the sealed test (protocol.require_unsealed; logged) and score it.

Test metrics per method, per seed: AUROC (+ bootstrap CI), F1 at the seed's VALIDATION max-F1 threshold,
AUPR, accuracy, length-only AUROC, length-controlled AUROC (bin edges from validation), as
src/evaluate.py. Summary: mean ± std over the 5 seeds and the 95% CI of the seed-mean AUROC.
Writes <run>/<folder>/fresh/summary_test.json and test_predictions.csv; refuses to overwrite.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.evaluate import length_analysis, val_thresholds
from src.plus.nsr_data import VARIANTS, families, labeller_names
from src.plus.probes import MLP, SIGNALS, SINGLE, auc, sig_matrix
from src.plus.protocol import is_plus, plus_split, require_unsealed
from src.plus.robust import LinearEncoder, NSRModel
from src.train import _labels, load_signals
from src.utils.config import add_common_args, dataset_cache_dir, fresh_overrides, load_config, run_dir
from src.utils.logging_utils import get_logger, read_json, write_csv, write_json
from src.utils.metrics import binary_metrics, bootstrap_auroc_ci, bootstrap_mean_auroc_ci

CONS = ["c_agree", "c_rouge", "c_entropy", "c_nclusters", "c_pair_rouge"]   # = src.plus.nsr_linear.CONS
TOL = 5e-4


def apply_stats(X, stats):
    mu, sd = stats
    return np.nan_to_num((np.asarray(X, float) - mu) / sd, nan=0.0)


class Source:
    """Cached inputs of one pool: pooled states, signals and (optionally) consistency features."""

    def __init__(self, ddir, need_cons=False):
        self.ddir = ddir
        pid = read_json(ddir / "plus" / "pooled_ids.json")["ids"]
        self.pos = {i: j for j, i in enumerate(pid)}
        self.pooled = {k: np.load(ddir / "plus" / f"pooled_{k}.npy", mmap_mode="r") for k in ("last", "mean")
                       if (ddir / "plus" / f"pooled_{k}.npy").exists()}
        self.sig = load_signals(ddir)
        self.cons = None
        if need_cons:
            from src.plus.sampling import load_consistency
            self.cons = load_consistency(ddir)

    def state(self, pool, layer1, ids):
        return np.asarray(self.pooled[pool][[self.pos[i] for i in ids], layer1 - 1], np.float32)

    def n_answer(self, ids):
        return np.array([self.sig[i]["n_answer"] for i in ids])


def score_probe(name, f, src: Source, ids, n_seeds) -> np.ndarray:
    """[n_seeds, n] probabilities of one src.plus.probes method, exactly as probes.py computed them."""
    if name in SINGLE:
        X = apply_stats(f["sign"] * sig_matrix(src.sig, ids, [f["key"]]), f["stats"])
        return np.stack([f["lr"].predict_proba(X)[:, 1]] * n_seeds)
    if name == "signals_lr":
        X = apply_stats(sig_matrix(src.sig, ids, f.get("names", SIGNALS)), f["stats"])
        return np.stack([f["lr"].predict_proba(X)[:, 1]] * n_seeds)
    if name.startswith("linear_") or name == "sep":
        X = apply_stats(src.state(f["pool"], f["layer"], ids), f["stats"])
        return np.stack([f["lr"].predict_proba(X)[:, 1]] * n_seeds)
    if name in ("saplma", "haloscope"):
        X = torch.tensor(apply_stats(src.state("last", f["layer"], ids), f["stats"]), dtype=torch.float32)
        hidden = (256, 128, 64) if name == "saplma" else (1024,)
        out = []
        for sd in f["state_dicts"]:
            m = MLP(X.shape[1], hidden)
            m.load_state_dict({k: v.cpu() for k, v in sd.items()})
            m.eval()
            with torch.no_grad():
                out.append(torch.sigmoid(m(X)).numpy())
        return np.stack(out)
    raise ValueError(f"unknown probe method {name}")


def score_nsr(variant, saved, ds, src: Source, ids) -> np.ndarray:
    """[n_seeds, n] probabilities of one src.plus.nsr_linear variant (linear backbone)."""
    if saved.get("oof_base") or "oof" in saved["inputs"]:
        raise ValueError("oof inputs are not part of any final configuration")
    spec, ch = VARIANTS[variant], saved["chosen"]
    blocks = []
    if "state" in saved["inputs"]:
        blocks.append(src.state("mean", ch["layer"], ids))
    if "cons" in saved["inputs"]:
        blocks.append(np.array([[src.cons[i][k] for k in CONS] for i in ids], np.float32))
    Xraw = np.concatenate(blocks, 1)
    use_noise = spec["noise"] != "none"
    out = []
    for st in saved["variants"][variant]:
        X = torch.tensor(apply_stats(Xraw, st["stats"]), dtype=torch.float32)
        m = NSRModel(LinearEncoder(X.shape[1], saved["d_h"]), saved["d_h"],
                     len(labeller_names(ds)) if use_noise else 0, spec["length_noise"], spec["adversary"],
                     families=families(ds, spec["noise"]) if use_noise else None,
                     adv_kind=spec.get("adv_kind", "mse"), adv_norm=spec.get("adv_norm", False),
                     cuts=np.zeros(2, np.float32))
        m.load_state_dict(st["state_dict"], strict=True)
        m.eval()
        with torch.no_grad():
            out.append(m.score(X).numpy())
    return np.stack(out)


def _logit(p):
    q = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def tracklgd_preds(cfg, base_run, ds, ids, where, seeds):
    """[seeds, n] TrackLGD probabilities of base_run for ids: where = "val" (eval/<ds>/val_predictions.csv) or a
    fresh set name (eval/<ds>_<set>/seed<s>_predictions.csv, written by that run's own eval_fresh job)."""
    root = run_dir({**cfg, "train": {**cfg["train"], "run_name": base_run}}) / "eval"
    if where == "val":
        with open(root / ds / "val_predictions.csv") as fh:
            r = {x["id"]: x for x in csv.DictReader(fh)}
        return np.array([[float(r[i][f"p_seed{s}"]) for i in ids] for s in seeds])
    out = []
    for s in seeds:
        f = root / f"{ds}_{where}" / f"seed{s}_predictions.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: score {base_run} on the {where} set (eval_fresh) first")
        with open(f) as fh:
            r = {x["id"]: x for x in csv.DictReader(fh)}
        out.append([float(r[i]["p"]) for i in ids])
    return np.array(out)


def score_stack(saved, src: Source, trk: np.ndarray) -> np.ndarray:
    """A15 ensemble (src.plus.stack, variant "stack"): meta-learner of seed s on [logit TrackLGD seed s, logit
    of each other base]; the other bases are the stack's own full-train models (from models.pt)."""
    order = saved.get("base_order") or ["tracklgd", "signals_lr", "linear_mean"]
    if any(b not in ("tracklgd", "linear_mean") for b in order):
        raise ValueError(f"fresh_linear scores stacks of tracklgd + linear_mean only (got {order})")
    lm = saved["bases"]["linear_mean"]
    pl = lm["lr"].predict_proba(apply_stats(src.state("mean", lm["layer"], src._ids), lm["stats"]))[:, 1]
    out = []
    for k, m in enumerate(saved["meta"]["stack"]):
        A = np.stack([_logit(trk[k]), _logit(pl)], 1)
        out.append(m["lr"].predict_proba(apply_stats(A, m["stats"]))[:, 1])
    return np.stack(out)


def read_val_predictions(folder):
    with open(folder / "val_predictions.csv") as fh:
        rows = list(csv.DictReader(fh))
    return [r["id"] for r in rows], np.array([int(r["label"]) for r in rows]), rows


def check_val(method, P, rows, seeds):
    """P [seeds, n_val] rebuilt; rows = val_predictions.csv. Returns the max |difference|."""
    saved = np.array([[float(r[f"{method}_seed{s}"]) for r in rows] for s in seeds])
    d = float(np.abs(saved - P).max())
    if not np.isfinite(d) or d > TOL:
        raise RuntimeError(f"{method}: rebuilt validation predictions differ from the saved ones by {d:.2e} "
                           f"(> {TOL}); the sealed test was NOT opened")
    return d


def test_metrics(yt, Pt, nat, yv, Pv, nav, seeds, ev) -> dict:
    per = []
    for k, s in enumerate(seeds):
        m = binary_metrics(yt, Pt[k], ev["threshold"], ev["ece_bins"])
        m["auroc_ci95"] = bootstrap_auroc_ci(yt, Pt[k], ev["bootstrap"], seed=s)
        thr = val_thresholds(yv, Pv[k])
        m["f1_valthr_maxf1"] = float(f1_score(yt, (Pt[k] >= thr["max_f1"]).astype(int), zero_division=0))
        la = length_analysis({"y": yv, "p": Pv[k], "n_answer": nav}, {"y": yt, "p": Pt[k], "n_answer": nat},
                             ev["length_bins"])
        m["length_controlled_auroc"] = la["length_controlled_auroc"]
        m["length_only_auroc"] = la["length_only_auroc"]
        per.append({"seed": s, **m})
    agg = lambda k: {"mean": float(np.nanmean([m[k] for m in per])), "std": float(np.nanstd([m[k] for m in per])),
                     "values": [float(m[k]) for m in per]}
    return {**{f"test_{k}": agg(k) for k in ("auroc", "f1_valthr_maxf1", "f1", "aupr", "accuracy",
                                             "length_controlled_auroc")},
            "test_length_only_auroc": per[0]["length_only_auroc"],
            "test_auroc_ci95_seedmean": bootstrap_mean_auroc_ci(yt, Pt, ev["bootstrap"], seed=0),
            "test_auroc_ensemble": auc(yt, Pt.mean(0)), "per_seed": per}


def parse_spec(s):
    sep = ":" if ":" in s else "="
    path, _, meths = s.partition(sep)
    run, _, folder = path.partition("/")
    if not (run and folder and meths) or "/" in folder:
        raise ValueError(f"--spec {s!r}: expected <run>/<folder>:<method>+<method>")
    return run, folder, meths.split("+")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--spec", nargs="+", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.dataset, args.override)
    if not is_plus(cfg):
        raise SystemExit("fresh_linear runs only under protocol: plus")
    ds, ev, seeds = cfg["dataset"]["name"], cfg["eval"], cfg["train"]["seeds"]
    fold = cfg["dataset"]["split"].get("cv_fold") if cfg["dataset"]["split"].get("mode") == "cv" else None
    ddir = dataset_cache_dir(cfg)
    labels = _labels(cfg, ddir, None)
    split = plus_split(cfg, read_json(ddir / "split.json"), ds, labels)
    specs = [parse_spec(s) for s in args.spec]
    fset = cfg["dataset"].get("fresh_set", "fresh")      # A15: "fresh2" -> outputs in <folder>/fresh2/

    jobs = []
    for run, folder, meths in specs:
        rname = f"{run}_f{fold}" if fold is not None else run
        fdir = run_dir({**cfg, "train": {**cfg["train"], "run_name": rname}}) / folder
        if (fdir / fset / "summary_test.json").exists():
            raise FileExistsError(f"{fdir}/{fset}/summary_test.json exists: each final configuration is tested ONCE")
        saved = torch.load(fdir / "models.pt", map_location="cpu", weights_only=False)
        kind = ("nsr" if "variants" in saved and "chosen" in saved else
                "stack" if "meta" in saved and "bases" in saved else "probe")
        avail = saved["variants"] if kind == "nsr" else saved["meta"] if kind == "stack" else saved
        bad = [m for m in meths if m not in avail]
        if bad:
            raise KeyError(f"{fdir}: methods {bad} not in models.pt (has {sorted(avail)})")
        jobs.append((rname, folder, fdir, kind, saved, meths))
    if fset == "fresh_a20" and ds != "truthfulqa":   # A20 HARD RULE (beat_plan.md §19.1), before anything is scored
        from src.plus.a20 import hard_rule_linear
        for _, _, fdir, kind, _, _ in jobs:
            hard_rule_linear(cfg, fdir, kind)
    need_cons = any(k == "nsr" and "cons" in sv["inputs"] for _, _, _, k, sv, _ in jobs)
    log = get_logger("fresh_linear", jobs[0][2].parent / "fresh_linear.log")

    # ---- 1. validation reproduction (development data only)
    dev = Source(ddir, need_cons)

    def score(kind, saved, m, src, ids, where="val"):
        if kind == "stack":
            src._ids = ids
            return score_stack(saved, src, tracklgd_preds(cfg, saved["base_run"], ds, ids, where, seeds))
        return score_nsr(m, saved, ds, src, ids) if kind == "nsr" else score_probe(m, saved[m], src, ids, len(seeds))

    val = {}
    for rname, folder, fdir, kind, saved, meths in jobs:
        vids, yv, rows = read_val_predictions(fdir)
        if sorted(vids) != sorted(split["val"]):
            raise ValueError(f"{fdir}: val ids differ from the run's validation split")
        for m in meths:
            Pv = score(kind, saved, m, dev, vids)
            d = check_val(m, Pv, rows, seeds)
            val[(fdir, m)] = (vids, yv, Pv, dev.n_answer(vids))
            log.info(f"{rname}/{folder} {m}: validation reproduced (max |diff| {d:.1e}, AUROC "
                     f"{np.mean([auc(yv, p) for p in Pv]):.4f})")

    # ---- 2. the sealed test (opened only now)
    if ds == "truthfulqa":
        rec = require_unsealed("truthfulqa", f"linear-family test, CV fold {fold}: {args.spec}")
        tids, tdir, tlab = list(rec["folds"][fold]["test"]), ddir, labels
        if set(tids) & (set(split["train"]) | set(split["val"])):
            raise ValueError("CV test fold overlaps the fold's train/val ids")
    else:
        rec = require_unsealed(ds, f"linear-family {fset} test: {args.spec}", fset)
        fcfg = load_config(args.config, args.dataset, list(args.override or []) + fresh_overrides(cfg))
        tdir = dataset_cache_dir(fcfg)
        tids = list(read_json(tdir / "split.json")["test"])
        if sorted(tids) != sorted(rec["ids"]):
            raise ValueError(f"{tdir} does not hold exactly the sealed ids; run the fresh_gen stage")
        tlab = _labels(fcfg, tdir, None)
    test_src = dev if tdir == ddir else Source(tdir, need_cons)
    yt = np.array([tlab[i] for i in tids])
    nat = test_src.n_answer(tids)
    log.info(f"sealed test: {ds} {'fold ' + str(fold) if fold is not None else fset} | {len(tids)} questions | "
             f"pos rate {yt.mean():.3f} | cache {tdir}")
    for rname, folder, fdir, kind, saved, meths in jobs:
        res, pred_cols = {}, {}
        for m in meths:
            vids, yv, Pv, nav = val[(fdir, m)]
            Pt = score(kind, saved, m, test_src, tids, where=fset)
            res[m] = test_metrics(yt, Pt, nat, yv, Pv, nav, seeds, ev)
            pred_cols.update({f"{m}_seed{s}": Pt[k] for k, s in enumerate(seeds)})
            r = res[m]
            log.info(f"{rname}/{folder} {m}: test AUROC {r['test_auroc']['mean']:.4f} ± {r['test_auroc']['std']:.4f} "
                     f"CI95 {np.round(r['test_auroc_ci95_seedmean'], 4).tolist()} | F1@valthr "
                     f"{r['test_f1_valthr_maxf1']['mean']:.4f} | length-controlled {r['test_length_controlled_auroc']['mean']:.4f}")
        out = fdir / fset
        write_json(out / "summary_test.json", {
            "dataset": ds, "run": rname, "folder": folder, "cv_fold": fold, "test_pool": str(tdir),
            "n_test": len(tids), "test_pos_rate": float(yt.mean()), "seeds": seeds,
            "label_set": (cfg.get("labels") or {}).get("set"), "methods": res})
        write_csv(out / "test_predictions.csv", [{"id": i, "label": int(y), "n_answer": int(n),
                                                  **{c: float(v[j]) for c, v in pred_cols.items()}}
                                                 for j, (i, y, n) in enumerate(zip(tids, yt, nat))])
        log.info("SUMMARY " + json.dumps({"run": rname, "folder": folder,
                                          **{m: round(v["test_auroc"]["mean"], 4) for m, v in res.items()}}))


if __name__ == "__main__":
    main()
