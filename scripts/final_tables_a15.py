"""A15 final tables: TriviaQA fresh2 (CPU; reads saved predictions and summaries only, refits nothing).

    python scripts/final_tables_a15.py [out.json]   # default docs/final_results_a15.json; prints the tables

Rules (docs/final_config_a15.md §4 / beat_plan A15.3.5, fixed before any fresh2 result):
  * AUROC = mean over the 5 seeds; 95% CI = question bootstrap, 1,000 draws (seed 0), the SAME draws for every
    seed and every configuration (paired); cross-checked against each scoring job's own point estimate and CI.
  * F1 = each seed's validation max-F1 threshold (recomputed here from the saved validation predictions with
    src.evaluate.val_thresholds and asserted to reproduce the scoring job's F1) applied to fresh2; seed mean;
    CI from the same draws.
  * Length-controlled AUROC: taken from the scoring jobs (validation bin edges).
  * Claims: "beats R5k" = CI of (G5k - R5k) above 0; "beats best baseline" = CI of (G5k - SP5k) above 0
    (SP5k = better of LM5k/SP5k on validation); "beats the paper" = AUROC CI low > 0.9308 AND F1 CI low > 0.8338;
    "+5% goal" = > 0.977 / 0.875. Data size (R700 vs R5k, F700 vs F5k) is descriptive.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import val_thresholds  # noqa: E402

O = ROOT / "outputs" / "mistral-7b-instruct" / "triviaqa"
SEEDS, B, ALPHA = [0, 1, 2, 3, 4], 1000, 0.05
PAPER, TARGET = (0.9308, 0.8338), (0.977, 0.875)
LABEL_ACC = "fuzzy: 1/50 = 2% [0.4, 10.5] vs user (dev, adjudicated); 2/50 on the first fresh set (D4)"
CONF = {  # name: (kind, run, folder, method)
    "R5k": ("t", "a15_r5k"), "G5k": ("t", "a15_g5k"), "F5k": ("t", "a15_g5k_fam"),
    "LM5k": ("l", "a15_baselines", "plus_probes", "linear_mean"),
    "SP5k": ("l", "a15_baselines", "plus_probes", "saplma"),
    "R700": ("t", "plus_short_ref"), "F700": ("t", "plus_short_ansgraph_nsrfam"),
}
HEADLINE, BEST_BASELINE = "G5k", "SP5k"
PAIRS = [("G5k", "R5k"), ("G5k", "SP5k"), ("F5k", "R5k"), ("F5k", "G5k"), ("G5k", "LM5k"), ("R5k", "SP5k"),
         ("R5k", "R700"), ("F5k", "F700"), ("SP5k", "LM5k")]


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def load(spec):
    """ids, y, P [seeds, n], thresholds [seeds], job F1 values, job LC mean, job AUROC mean, job CI, n_val."""
    if spec[0] == "t":
        d = O / spec[1] / "eval" / "triviaqa_fresh2"
        R = [rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
        ids = [r["id"] for r in R[0]]
        assert all([r["id"] for r in x] == ids for x in R)
        y = np.array([int(r["label"]) for r in R[0]])
        P = np.array([[float(r["p"]) for r in x] for x in R])
        V = rows(d / "val_predictions.csv")
        vy = np.array([int(r["label"]) for r in V])
        thr = [val_thresholds(vy, np.array([float(r[f"p_seed{s}"]) for r in V]))["max_f1"] for s in SEEDS]
        stored = [json.load(open(d / f"seed{s}_metrics.json"))["val_thresholds"]["max_f1"] for s in SEEDS]
        assert np.allclose(thr, stored), (spec, thr, stored)
        S = json.load(open(d / "summary.json"))
        return (ids, y, P, thr, S["test_f1_valthr_maxf1"]["values"], S["length_controlled_auroc"]["mean"],
                S["test_auroc"]["mean"], S["test_auroc_ci95_seedmean"], len(vy))
    base = O / spec[1] / spec[2]
    R = rows(base / "fresh2" / "test_predictions.csv")
    ids = [r["id"] for r in R]
    y = np.array([int(r["label"]) for r in R])
    P = np.array([[float(r[f"{spec[3]}_seed{s}"]) for r in R] for s in SEEDS])
    V = rows(base / "val_predictions.csv")
    vy = np.array([int(r["label"]) for r in V])
    thr = [val_thresholds(vy, np.array([float(r[f"{spec[3]}_seed{s}"]) for r in V]))["max_f1"] for s in SEEDS]
    m = json.load(open(base / "fresh2" / "summary_test.json"))["methods"][spec[3]]
    return (ids, y, P, thr, m["test_f1_valthr_maxf1"]["values"], m["test_length_controlled_auroc"]["mean"],
            m["test_auroc"]["mean"], m["test_auroc_ci95_seedmean"], len(vy))


def q(a):
    return [float(np.quantile(a, ALPHA / 2)), float(np.quantile(a, 1 - ALPHA / 2))]


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "final_results_a15.json"
    data = {k: load(v) for k, v in CONF.items()}
    ref = data["R5k"][0]
    assert len(ref) == 1000 and len(set(ref)) == 1000
    for k, (ids, y, P, thr, *rest) in list(data.items()):    # align to R5k's question order
        pos = {i: j for j, i in enumerate(ids)}
        assert set(ids) == set(ref), k
        idx = np.array([pos[i] for i in ref])
        data[k] = (ref, y[idx], P[:, idx], thr, *rest)
    y = data["R5k"][1]
    for k in data:
        assert np.array_equal(data[k][1], y), f"{k}: labels differ"
    rng = np.random.default_rng(0)
    D = [rng.integers(0, len(y), len(y)) for _ in range(B)]

    def auc(P, ii):
        return float(np.mean([roc_auc_score(y[ii], p[ii]) for p in P]))

    def f1(P, thr, ii):
        return float(np.mean([f1_score(y[ii], (p[ii] >= t).astype(int), zero_division=0) for p, t in zip(P, thr)]))

    tab, bA, bF = {}, {}, {}
    full = np.arange(len(y))
    for k, (_, _, P, thr, f1_job, lc, auc_job, ci_job, nval) in data.items():
        a = auc(P, full)
        assert abs(a - auc_job) < 1e-9, (k, a, auc_job)
        f_seed = [f1_score(y, (p >= t).astype(int), zero_division=0) for p, t in zip(P, thr)]
        assert np.allclose(f_seed, f1_job, atol=1e-9), (k, f_seed, f1_job)
        bA[k] = np.array([auc(P, ii) for ii in D])
        bF[k] = np.array([f1(P, thr, ii) for ii in D])
        ca, cf = q(bA[k]), q(bF[k])
        tab[k] = {"auroc": a, "auroc_seed_std": float(np.std([roc_auc_score(y, p) for p in P])), "auroc_ci95": ca,
                  "auroc_ci95_scoring_job": ci_job, "f1_valthr": float(np.mean(f_seed)), "f1_seed_std": float(np.std(f_seed)),
                  "f1_ci95": cf, "length_controlled_auroc": lc, "n_val_for_thresholds": nval,
                  "auroc_ci_low_above_paper": ca[0] > PAPER[0], "f1_ci_low_above_paper": cf[0] > PAPER[1],
                  "auroc_ci_low_above_target": ca[0] > TARGET[0], "f1_ci_low_above_target": cf[0] > TARGET[1]}
        assert np.allclose(ci_job, ca, atol=0.01), (k, ci_job, ca)
    paired = {}
    for a_, b_ in PAIRS:
        paired[f"{a_} - {b_}"] = {"auroc_diff": tab[a_]["auroc"] - tab[b_]["auroc"], "auroc_ci95": q(bA[a_] - bA[b_]),
                                  "f1_diff": tab[a_]["f1_valthr"] - tab[b_]["f1_valthr"], "f1_ci95": q(bF[a_] - bF[b_])}
    above = lambda c: c[0] > 0
    claims = {
        "beats_reproduced_tracklgd (G5k - R5k CI > 0)": above(paired["G5k - R5k"]["auroc_ci95"]),
        "beats_best_baseline (G5k - SP5k CI > 0)": above(paired["G5k - SP5k"]["auroc_ci95"]),
        "beats_paper (AUROC CI low > 0.9308 and F1 CI low > 0.8338)":
            {k: tab[k]["auroc_ci_low_above_paper"] and tab[k]["f1_ci_low_above_paper"] for k in tab},
        "plus5_goal (> 0.977 / 0.875)": {k: tab[k]["auroc_ci_low_above_target"] and tab[k]["f1_ci_low_above_target"] for k in tab},
    }
    out = {"rules": __doc__, "n_test": int(len(y)), "pos_rate": float(y.mean()), "label_accuracy": LABEL_ACC,
           "paper": PAPER, "target": TARGET, "headline": HEADLINE, "best_baseline_on_val": BEST_BASELINE,
           "table": tab, "paired": paired, "claims": claims}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"TriviaQA fresh2: n={len(y)}, pos {y.mean():.3f}; labels {LABEL_ACC}")
    print(f"{'config':6s} {'AUROC':>15s} {'95% CI':>18s} {'LC':>7s} {'F1':>7s} {'95% CI':>18s}  job CI")
    for k, e in tab.items():
        print(f"{k:6s} {e['auroc']:.4f}±{e['auroc_seed_std']:.4f} [{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] "
              f"{e['length_controlled_auroc']:.4f} {e['f1_valthr']:.4f} [{e['f1_ci95'][0]:.4f}, {e['f1_ci95'][1]:.4f}]  "
              f"[{e['auroc_ci95_scoring_job'][0]:.4f}, {e['auroc_ci95_scoring_job'][1]:.4f}]")
    for k, e in paired.items():
        print(f"{k:12s} dAUROC {e['auroc_diff']:+.4f} [{e['auroc_ci95'][0]:+.4f}, {e['auroc_ci95'][1]:+.4f}]  "
              f"dF1 {e['f1_diff']:+.4f} [{e['f1_ci95'][0]:+.4f}, {e['f1_ci95'][1]:+.4f}]")
    print(json.dumps(claims, indent=1))


if __name__ == "__main__":
    main()
