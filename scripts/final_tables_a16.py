"""A16 final tables: TriviaQA fresh3 (CPU; reads saved predictions and summaries only, refits nothing).

    python scripts/final_tables_a16.py [out.json]     # default docs/final_results_a16.json; prints the tables
    python scripts/final_tables_a16.py --selftest-a15  # same code on A15/fresh2: must reproduce docs/final_results_a15.json

Rules (docs/final_config_a16.md §4, beat_plan.md §16 A16.4 rule 4 and A16b, fixed before any fresh3 result):
  * AUROC = mean over the 5 seeds; 95% CI = question bootstrap, 1,000 draws (seed 0), the SAME draws for every seed
    and every configuration (paired); cross-checked against each scoring job's own point estimate and CI.
  * F1 = each seed's validation max-F1 threshold (recomputed from the saved validation predictions and asserted to
    reproduce the scoring job) applied to fresh3; seed mean; CI from the same draws.
  * "Beats the paper" (single primary claim) = the FINAL configuration's AUROC CI lower end > 0.9308; its F1 is
    reported against 0.8338, descriptively.
  * "Beats SAPLMA" = CI of (final - SAPLMA comparator chosen on validation) above 0.
  * Data size (G5k/G10k/G20k/G40k, F5k/F10k): descriptive (A16e: 40k reinstated, F40k not trained).
  * A16b (secondary, descriptive): the final's seed-mean AUROC vs the paper's 0.931, its CI, and the share of the
    same bootstrap draws above 0.931 (and above 0.9308).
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
PAPER, PAPER_ROUNDED = (0.9308, 0.8338), 0.931
LABEL_ACC = "fuzzy: 1/50 = 2% [0.4, 10.5] vs user (dev, adjudicated); 2/50 on the first fresh set (D4)"


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def load(spec, fset, ds="triviaqa"):
    """spec (kind, run[, folder, method]) -> ids, y, P [seeds, n], thresholds, job F1 values, job LC, job AUROC, job CI, n_val."""
    if spec[0] == "t":
        d = O.parent / ds / spec[1] / "eval" / f"{ds}_{fset}"   # A17: ds=sciq (O is TriviaQA's folder)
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
    base = O.parent / ds / spec[1] / spec[2]
    R = rows(base / fset / "test_predictions.csv")
    ids = [r["id"] for r in R]
    y = np.array([int(r["label"]) for r in R])
    P = np.array([[float(r[f"{spec[3]}_seed{s}"]) for r in R] for s in SEEDS])
    V = rows(base / "val_predictions.csv")
    vy = np.array([int(r["label"]) for r in V])
    thr = [val_thresholds(vy, np.array([float(r[f"{spec[3]}_seed{s}"]) for r in V]))["max_f1"] for s in SEEDS]
    m = json.load(open(base / fset / "summary_test.json"))["methods"][spec[3]]
    return (ids, y, P, thr, m["test_f1_valthr_maxf1"]["values"], m["test_length_controlled_auroc"]["mean"],
            m["test_auroc"]["mean"], m["test_auroc_ci95_seedmean"], len(vy))


def q(a):
    return [float(np.quantile(a, ALPHA / 2)), float(np.quantile(a, 1 - ALPHA / 2))]


def tables(conf: dict, fset: str, ref_name: str, pairs: list, ds: str = "triviaqa"):
    """Shared core (A15 and A16): per-configuration table and paired differences, with the same draws."""
    data = {k: load(v, fset, ds) for k, v in conf.items()}
    ref = data[ref_name][0]
    assert len(ref) == 1000 and len(set(ref)) == 1000
    for k, (ids, y, P, thr, *rest) in list(data.items()):    # align to the reference's question order
        pos = {i: j for j, i in enumerate(ids)}
        assert set(ids) == set(ref), k
        idx = np.array([pos[i] for i in ref])
        data[k] = (ref, y[idx], P[:, idx], thr, *rest)
    y = data[ref_name][1]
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
                  "f1_ci95": cf, "length_controlled_auroc": lc, "n_val_for_thresholds": nval}
        assert np.allclose(ci_job, ca, atol=0.01), (k, ci_job, ca)
    paired = {f"{a_} - {b_}": {"auroc_diff": tab[a_]["auroc"] - tab[b_]["auroc"], "auroc_ci95": q(bA[a_] - bA[b_]),
                               "f1_diff": tab[a_]["f1_valthr"] - tab[b_]["f1_valthr"], "f1_ci95": q(bF[a_] - bF[b_])}
              for a_, b_ in pairs}
    return y, tab, paired, bA


def show(name, y, tab, paired, label_acc=None):
    print(f"{name}: n={len(y)}, pos {y.mean():.3f}; labels {label_acc or LABEL_ACC}")
    print(f"{'config':6s} {'AUROC':>15s} {'95% CI':>18s} {'LC':>7s} {'F1':>7s} {'95% CI':>18s}  job CI")
    for k, e in tab.items():
        print(f"{k:6s} {e['auroc']:.4f}±{e['auroc_seed_std']:.4f} [{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] "
              f"{e['length_controlled_auroc']:.4f} {e['f1_valthr']:.4f} [{e['f1_ci95'][0]:.4f}, {e['f1_ci95'][1]:.4f}]  "
              f"[{e['auroc_ci95_scoring_job'][0]:.4f}, {e['auroc_ci95_scoring_job'][1]:.4f}]")
    for k, e in paired.items():
        print(f"{k:14s} dAUROC {e['auroc_diff']:+.4f} [{e['auroc_ci95'][0]:+.4f}, {e['auroc_ci95'][1]:+.4f}]  "
              f"dF1 {e['f1_diff']:+.4f} [{e['f1_ci95'][0]:+.4f}, {e['f1_ci95'][1]:+.4f}]")


def selftest_a15():
    conf = {"R5k": ("t", "a15_r5k"), "G5k": ("t", "a15_g5k"), "F5k": ("t", "a15_g5k_fam"),
            "LM5k": ("l", "a15_baselines", "plus_probes", "linear_mean"),
            "SP5k": ("l", "a15_baselines", "plus_probes", "saplma"),
            "R700": ("t", "plus_short_ref"), "F700": ("t", "plus_short_ansgraph_nsrfam")}
    pairs = [("G5k", "R5k"), ("G5k", "SP5k"), ("F5k", "R5k"), ("F5k", "G5k"), ("G5k", "LM5k"), ("R5k", "SP5k"),
             ("R5k", "R700"), ("F5k", "F700"), ("SP5k", "LM5k")]
    y, tab, paired, _ = tables(conf, "fresh2", "R5k", pairs)
    old = json.load(open(ROOT / "docs" / "final_results_a15.json"))
    keys = ("auroc", "auroc_ci95", "f1_valthr", "f1_ci95", "length_controlled_auroc")
    bad = [(k, f) for k in tab for f in keys if not np.allclose(tab[k][f], old["table"][k][f], atol=1e-12)]
    bad += [(k, f) for k in paired for f in ("auroc_diff", "auroc_ci95", "f1_diff", "f1_ci95")
            if not np.allclose(paired[k][f], old["paired"][k][f], atol=1e-12)]
    print(f"selftest-a15: {len(tab)} configurations, {len(paired)} pairs vs docs/final_results_a15.json: "
          + ("identical" if not bad else f"DIFFER {bad[:5]}"))
    sys.exit(1 if bad else 0)


def main():
    if "--selftest-a15" in sys.argv:
        selftest_a15()
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "final_results_a16.json"
    fc = json.load(open(ROOT / "docs" / "final_config_a16.json"))
    final, sp = fc["final"], fc["saplma_comparator"]
    conf = {k: (("t", c[3]) if c[2] == "t" else ("l", c[3], "plus_probes", "saplma")) for k, c in fc["configs"].items()}
    others = [k for k in conf if k not in (final, sp)]
    pairs = [(final, sp)] + [(final, k) for k in others]
    pairs += [p for p in (("G40k", "G20k"), ("G40k", "G10k"), ("G40k", "G5k"), ("G20k", "G10k"), ("G10k", "G5k"),
                          ("G20k", "G5k"), ("F10k", "F5k"), ("F10k", "G10k"), ("F5k", "G5k"), ("SP40k", "SP20k"),
                          ("SP20k", "SP10k"), ("SP10k", "SP5k")) if p not in pairs and p[0] != p[1] and p[0] in conf and p[1] in conf]
    y, tab, paired, bA = tables(conf, "fresh3", final, pairs)
    t = tab[final]
    claims = {
        f"beats_paper (primary: {final} AUROC CI low > 0.9308)": t["auroc_ci95"][0] > PAPER[0],
        f"{final} F1 vs 0.8338 (descriptive)": {"f1": t["f1_valthr"], "f1_ci95": t["f1_ci95"], "ci_low_above": t["f1_ci95"][0] > PAPER[1]},
        f"beats_saplma ({final} - {sp} CI > 0)": paired[f"{final} - {sp}"]["auroc_ci95"][0] > 0,
        "A16b (secondary, descriptive)": {"auroc": t["auroc"], "ci95": t["auroc_ci95"], "paper": PAPER_ROUNDED,
                                          "share_draws_above_0.931": float(np.mean(bA[final] > PAPER_ROUNDED)),
                                          "share_draws_above_0.9308": float(np.mean(bA[final] > PAPER[0])),
                                          "note": "share of bootstrap draws of the seed-mean AUROC; not P(true AUROC > paper)"},
    }
    out = {"rules": __doc__, "n_test": int(len(y)), "pos_rate": float(y.mean()), "label_accuracy": LABEL_ACC,
           "paper": PAPER, "final": final, "saplma_comparator": sp, "final_config": "docs/final_config_a16.md",
           "table": tab, "paired": paired, "claims": claims}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    show("TriviaQA fresh3", y, tab, paired)
    print(json.dumps(claims, indent=1))


if __name__ == "__main__":
    main()
