"""Step 5 (GPU): evaluate trained seeds and report the paper's metrics.

    python -m src.evaluate --dataset sciq --splits val          # tuning: validation only, test untouched
    python -m src.evaluate --dataset sciq                        # final: val + test (once per final config)
    python -m src.evaluate --dataset halueval --eval-dataset sciq   # cross-dataset (Fig. 6)

For every finished seed:
  * AUROC / F1@0.5 / AUPR / accuracy / ECE / Brier on raw probabilities
  * F1 at thresholds chosen on VALIDATION (max-F1 and Youden's J), applied unchanged to test
  * temperature / isotonic / Beta calibrators fitted on validation, ECE / Brier after calibration
  * length analysis (all fitted on validation, applied to test):
      - length-only AUROC (answer token count as the score)
      - length-controlled AUROC: AUROC inside answer-length quantile bins (edges from val), averaged
        with bin-size weights
      - logistic regression y ~ log(length) vs y ~ log(length) + logit(p); the AUROC difference is
        what TrackLGD adds beyond length
  * LA2 layer scores beta^(l) averaged over the scored split (Fig. 3)

Outputs in outputs/<llm>/<dataset>/<run_name>/eval/<eval_dataset>/:
  val-only: summary_val.json / summary_val.csv / seed<k>_val_metrics.json
  final:    summary.json / summary.csv / seed<k>_metrics.json / seed<k>_predictions.csv / layer_scores.csv
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from src.models.tracklgd import TrackLGD
from src.plus.protocol import is_plus, open_cv_test, require_unsealed, side_feature_names
from src.train import build_loaders, predict
from src.utils.calibration import CALIBRATORS
from src.utils.checkpoint import load_checkpoint
from src.utils.config import DATASETS, add_common_args, dataset_cache_dir, fresh_overrides, load_config, run_dir
from src.utils.logging_utils import get_logger, read_json, write_csv, write_json
from src.utils.metrics import binary_metrics, bootstrap_auroc_ci, bootstrap_mean_auroc_ci

EPS = 1e-6


def _auc(y, s):
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def val_thresholds(y, p) -> dict:
    """Thresholds chosen on validation only."""
    cand = np.unique(np.concatenate([p, [0.5]]))
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in cand]
    t_f1 = float(cand[int(np.argmax(f1s))])
    fpr, tpr, thr = roc_curve(y, p)
    t_j = float(np.clip(thr[int(np.argmax(tpr - fpr))], 0.0, 1.0))
    return {"max_f1": t_f1, "youden": t_j}


def _feat(length, p=None):
    x = [np.log1p(np.asarray(length, float))]
    if p is not None:
        q = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        x.append(np.log(q / (1 - q)))
    return np.stack(x, 1)


def length_analysis(val: dict, test: dict, n_bins: int) -> dict:
    """How much does the TrackLGD score add beyond answer length? Everything is fitted on val."""
    res = {"length_only_auroc": _auc(test["y"], test["n_answer"])}
    edges = np.unique(np.quantile(val["n_answer"], np.linspace(0, 1, n_bins + 1)[1:-1]))
    b = np.digitize(test["n_answer"], edges)
    per_bin, tot, acc = [], 0, 0.0
    for k in np.unique(b):
        m = b == k
        a = _auc(test["y"][m], test["p"][m])
        per_bin.append({"bin": int(k), "n": int(m.sum()), "pos_rate": float(test["y"][m].mean()), "auroc": a})
        if not np.isnan(a):
            tot += m.sum(); acc += a * m.sum()
    res["length_bin_edges_from_val"] = edges.tolist()
    res["auroc_per_length_bin"] = per_bin
    res["length_controlled_auroc"] = float(acc / tot) if tot else float("nan")
    try:
        lr_len = LogisticRegression(max_iter=1000).fit(_feat(val["n_answer"]), val["y"])
        lr_both = LogisticRegression(max_iter=1000).fit(_feat(val["n_answer"], val["p"]), val["y"])
        a_len = _auc(test["y"], lr_len.predict_proba(_feat(test["n_answer"]))[:, 1])
        a_both = _auc(test["y"], lr_both.predict_proba(_feat(test["n_answer"], test["p"]))[:, 1])
        res.update({"lr_length_auroc": a_len, "lr_length_plus_tracklgd_auroc": a_both,
                    "tracklgd_gain_over_length": a_both - a_len,
                    "lr_coef_length_and_score": lr_both.coef_[0].tolist()})
    except ValueError:  # one class only
        pass
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--eval-dataset", default=None, choices=DATASETS,
                    help="dataset whose test split is scored (default: --dataset)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--splits", nargs="+", default=None, choices=["val", "test"],
                    help="'val' = tuning mode, test predictions are never computed")
    ap.add_argument("--fresh", action="store_true",
                    help="TrackLGD+ Step 5: score the SEALED fresh test set (cache <tag>_fresh, built by the PBS "
                         "stage fresh_gen) once; needs the dataset's UNSEAL line in docs/final_config_plus.md")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    ev = cfg["eval"]
    splits = ["val", "test"] if args.fresh else (args.splits or ev["splits"])
    do_test = "test" in splits
    target = args.eval_dataset or args.dataset
    if target != args.dataset and not do_test:
        raise ValueError("cross-dataset evaluation scores the target's test split; drop --splits val")
    fcfg = None
    if args.fresh:
        if not is_plus(cfg) or target != args.dataset:
            raise SystemExit("--fresh is for TrackLGD+ runs (protocol: plus) on their own dataset")
        if args.dataset == "truthfulqa":
            raise SystemExit("TruthfulQA's sealed test is its CV test folds: use --splits val test (PBS eval_test, FOLDS)")
        if (side_feature_names(cfg["model"])):
            raise SystemExit("--fresh does not build side features for the fresh pool (no final configuration uses them)")
        fset = cfg["dataset"].get("fresh_set", "fresh")
        if fset == "fresh_a20":   # A20 HARD RULE (beat_plan.md §19.1), checked BEFORE the seal is opened
            from src.plus.a20 import hard_rule_tracklgd
            hard_rule_tracklgd(cfg, args.seeds if args.seeds is not None else cfg["train"]["seeds"])
        rec = require_unsealed(args.dataset, f"TrackLGD {fset} test, run {cfg['train']['run_name']}", fset)
        fcfg = load_config(args.config, args.dataset, list(args.override or []) + fresh_overrides(cfg))
        fids = read_json(dataset_cache_dir(fcfg) / "split.json")["test"]
        if sorted(fids) != sorted(rec["ids"]):
            raise ValueError(f"fresh cache {dataset_cache_dir(fcfg)} does not hold exactly the sealed ids "
                             f"({len(fids)} vs {len(rec['ids'])}); run the fresh_gen stage")
    elif is_plus(cfg) and do_test:
        # TrackLGD+ phase: the old test splits are never scored; the only test here is TruthfulQA's
        # sealed CV test fold, opened by docs/final_config_plus.md (src/plus/protocol.py)
        if target != args.dataset or cfg["dataset"]["split"].get("mode") != "cv":
            raise SystemExit("protocol: plus forbids scoring the reproduction's test splits (and cross-dataset "
                             "tests); evaluate on validation (--splits val) or on the sealed fresh sets at the end")
        cfg = open_cv_test(cfg, f"TruthfulQA CV test fold {cfg['dataset']['split']['cv_fold']}, "
                                f"run {cfg['train']['run_name']}")
    base = run_dir(cfg)
    out = base / "eval" / (f"{target}_{cfg['dataset'].get('fresh_set', 'fresh')}" if args.fresh else target)
    if is_plus(cfg) and do_test and (out / "summary.json").exists():
        raise FileExistsError(f"{out}/summary.json exists: each final configuration is tested ONCE")
    log = get_logger("evaluate", out / ("evaluate.log" if do_test else "evaluate_val.log"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = cfg["train"]["bf16"] and dev.type == "cuda"

    seeds = args.seeds if args.seeds is not None else cfg["train"]["seeds"]
    missing = [s for s in seeds if not (run_dir(cfg, s) / "done.json").exists()]
    if missing:
        raise FileNotFoundError(f"seeds {missing} not finished under {base}; all {len(seeds)} seeds are required "
                                "(no partial or cherry-picked seed sets)")
    src_loaders = build_loaders(cfg, args.dataset, shuffle_train=False, parts=("val", "test"))  # never reads train features
    if fcfg is not None:
        tgt_loaders = build_loaders(fcfg, args.dataset, shuffle_train=False)   # all fresh ids are in "test"
        if len(tgt_loaders["train"].dataset) or len(tgt_loaders["val"].dataset):
            raise ValueError("fresh cache must hold test questions only")
    else:
        tgt_loaders = src_loaders if target == args.dataset else build_loaders(cfg, target, shuffle_train=False)
    log.info(f"run {base} | eval {target} | splits {splits} | seeds {seeds}")

    rows, layer_rows, pred_files, val_preds = [], [], {}, {}
    for s in seeds:
        st = load_checkpoint(run_dir(cfg, s) / "best.pt", map_location=dev, restore_rng=False)
        model = TrackLGD.from_config(cfg, st["d_model"]).to(dev)
        model.load_state_dict(st["model"])
        val = predict(model, src_loaders["val"], dev, bf16, collect_beta=not do_test)
        thr = val_thresholds(val["y"], val["p"])
        res = {"seed": s, "best_epoch": st["epoch"], "train_dataset": args.dataset, "eval_dataset": target,
               "val": binary_metrics(val["y"], val["p"], ev["threshold"], ev["ece_bins"]),
               "val_thresholds": thr}
        # in-sample F1 at the val-chosen max-F1 threshold (optimistic by construction: reporting only)
        res["val"]["f1_maxf1_insample"] = float(f1_score(val["y"], (val["p"] >= thr["max_f1"]).astype(int), zero_division=0))
        res["val"]["length_controlled_auroc"] = length_analysis(val, val, ev["length_bins"])["length_controlled_auroc"]
        val_preds[s] = val
        scored = val
        if do_test:
            test = predict(model, tgt_loaders["test"], dev, bf16, collect_beta=True)
            scored = test
            m = binary_metrics(test["y"], test["p"], ev["threshold"], ev["ece_bins"])
            m["auroc_ci95"] = bootstrap_auroc_ci(test["y"], test["p"], ev["bootstrap"], seed=s)
            m["f1_valthr_maxf1"] = float(f1_score(test["y"], (test["p"] >= thr["max_f1"]).astype(int), zero_division=0))
            m["f1_valthr_youden"] = float(f1_score(test["y"], (test["p"] >= thr["youden"]).astype(int), zero_division=0))
            res["test"] = m
            res["calibration"] = {}
            for name in ev["calibrators"]:
                cal = CALIBRATORS[name]().fit(val["p"], val["y"])
                pc = cal.transform(test["p"])
                cm = binary_metrics(test["y"], pc, ev["threshold"], ev["ece_bins"])
                res["calibration"][name] = {"params": cal.params(), "ece": cm["ece"], "brier": cm["brier"],
                                            "auroc": cm["auroc"], "f1": cm["f1"]}
                test[f"p_{name}"] = pc
            res["length"] = length_analysis(val, test, ev["length_bins"])
            pred_files[s] = [{"id": i, "label": int(y), "p": float(p), "n_answer": int(na),
                              **{f"p_{c}": float(test[f"p_{c}"][j]) for c in ev["calibrators"]}}
                             for j, (i, y, p, na) in enumerate(zip(test["ids"], test["y"], test["p"], test["n_answer"]))]
        beta = scored["beta"].mean(0)
        layer_rows += [{"seed": s, "layer": l, "beta": float(b)} for l, b in enumerate(beta)]
        rows.append(res)
        msg = f"seed {s}: val AUROC {res['val']['auroc']:.4f}"
        if do_test:
            msg += (f" | test AUROC {res['test']['auroc']:.4f} F1@0.5 {res['test']['f1']:.4f} "
                    f"F1@valthr {res['test']['f1_valthr_maxf1']:.4f} | len-controlled AUROC "
                    f"{res['length']['length_controlled_auroc']:.4f}")
        log.info(msg + f" | top LA2 layer {int(beta.argmax())}")
        write_json(out / (f"seed{s}_metrics.json" if do_test else f"seed{s}_val_metrics.json"), res)

    def agg(get):
        v = np.array([get(r) for r in rows], dtype=float)
        return {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "values": v.tolist()}

    summary = {"llm": cfg["llm"]["repo_id"], "experiment": cfg["train"]["run_name"],
               "test_pool": ("fresh: " + str(dataset_cache_dir(fcfg))) if fcfg is not None else
                            ("truthfulqa CV test fold" if is_plus(cfg) and do_test else "split.json test"),
               "cache_tag": cfg.get("cache_tag"), "label_set": (cfg.get("labels") or {}).get("set"),
               "train_dataset": args.dataset, "eval_dataset": target, "seeds": seeds,
               "n_val": rows[0]["val"]["n"], "val_pos_rate": rows[0]["val"]["pos_rate"]}
    for k in ("auroc", "f1", "ece", "brier", "aupr", "f1_maxf1_insample", "length_controlled_auroc"):
        summary[f"val_{k}"] = agg(lambda r, k=k: r["val"][k])
    # seed ensemble (item 6): average the seeds' probabilities, one AUROC + bootstrap CI
    yv = val_preds[seeds[0]]["y"]
    if all(np.array_equal(val_preds[s]["ids"], val_preds[seeds[0]]["ids"]) for s in seeds):
        Pv = np.stack([val_preds[s]["p"] for s in seeds])
        summary["val_auroc_ensemble"] = _auc(yv, Pv.mean(0))
        summary["val_auroc_ci95_seedmean"] = bootstrap_mean_auroc_ci(yv, Pv, ev["bootstrap"], seed=0)
    write_csv(out / ("val_predictions.csv"), [{"id": i, "label": int(y), "n_answer": int(n),
                                               **{f"p_seed{s}": float(val_preds[s]["p"][j]) for s in seeds}}
                                              for j, (i, y, n) in enumerate(zip(val_preds[seeds[0]]["ids"], yv,
                                                                                val_preds[seeds[0]]["n_answer"]))])
    if do_test:
        summary.update({"n_test": rows[0]["test"]["n"], "test_pos_rate": rows[0]["test"]["pos_rate"]})
        for k in ("auroc", "f1", "f1_valthr_maxf1", "f1_valthr_youden", "aupr", "accuracy", "ece", "brier"):
            summary[f"test_{k}"] = agg(lambda r, k=k: r["test"][k])
        for c in ev["calibrators"]:
            for k in ("ece", "brier"):
                summary[f"test_{k}_{c}"] = agg(lambda r, c=c, k=k: r["calibration"][c][k])
        for k in ("length_controlled_auroc", "lr_length_auroc", "lr_length_plus_tracklgd_auroc",
                  "tracklgd_gain_over_length"):
            if k in rows[0]["length"]:
                summary[k] = agg(lambda r, k=k: r["length"][k])
        summary["length_baseline_auroc_answer_tokens"] = rows[0]["length"]["length_only_auroc"]
        # 95% CI of the seed-mean test AUROC over resampled test questions (same draw for all seeds)
        yt = np.array([r["label"] for r in pred_files[seeds[0]]])
        P = np.stack([[r["p"] for r in pred_files[s]] for s in seeds])
        summary["test_auroc_ci95_seedmean"] = bootstrap_mean_auroc_ci(yt, P, ev["bootstrap"], seed=0)
        for s, pr in pred_files.items():
            write_csv(out / f"seed{s}_predictions.csv", pr)
    stem = "summary" if do_test else "summary_val"
    write_json(out / f"{stem}.json", summary)
    flat = {k: (f"{v['mean']:.4f} ± {v['std']:.4f}" if isinstance(v, dict) and "mean" in v else v)
            for k, v in summary.items() if k != "seeds"}
    write_csv(out / f"{stem}.csv", [flat])
    write_csv(out / ("layer_scores.csv" if do_test else "layer_scores_val.csv"), layer_rows)
    log.info("SUMMARY " + " | ".join(f"{k}={v}" for k, v in flat.items()))


if __name__ == "__main__":
    main()
