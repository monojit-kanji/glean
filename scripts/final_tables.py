"""Final sealed-test tables (CPU; reads saved predictions and summaries only, refits nothing).

    python scripts/final_tables.py          # writes docs/final_results.json and prints the tables

Rules (docs/final_config_plus.md §4, fixed before any test result):
  * headline = test AUROC averaged over the 5 seeds; 95% CI = question bootstrap with the same draws for
    every seed (1,000 draws, seed 0: src.utils.metrics.bootstrap_mean_auroc_ci); recomputed here from the
    saved predictions and cross-checked against the summaries the scoring jobs wrote;
  * F1 = each seed's validation max-F1 threshold applied to test; length-controlled AUROC with validation
    bin edges (both taken from the scoring jobs' summaries);
  * TruthfulQA: mean over the 5 CV test folds of the seed-mean AUROC; CI by resampling questions within
    each fold (same draws for all seeds); secondary: AUROC pooled over the 817 out-of-fold predictions;
  * "beat the paper" = CI lower end above the target (paper x 1.05); the paper's own mean is shown too.
Added here (descriptive, decides nothing): paired bootstrap of the AUROC difference between the proposed
method and each comparison (same draws); "best baseline" = the baseline with the highest VALIDATION AUROC
(declared in final_config_plus.md §3), the best on test is shown separately.
D4: the user's blind labels on 50 fresh answers each (TriviaQA, SciQ): agreement with Claude's sealed
second-annotator labels, accuracy of the evaluation labeller (fuzzy) against the user, and detector AUROC
on those 50 against the user's labels.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs" / "mistral-7b-instruct"
MD = ROOT / "docs" / "manual_labels"
SEEDS, B, ALPHA = [0, 1, 2, 3, 4], 1000, 0.05
BASE = ["signals_lr", "linear_last", "linear_mean", "saplma", "haloscope", "sep"]
PAPER = {"truthfulqa": (0.9105, 0.8371), "triviaqa": (0.9308, 0.8338), "sciq": (0.9086, 0.8312), "halueval": (0.9448, 0.9122)}
TARGET = {"truthfulqa": (0.956, 0.879), "triviaqa": (0.977, 0.875), "sciq": (0.954, 0.873), "halueval": (0.992, 0.958)}
LABEL_ACC = {"triviaqa": "fuzzy 1/50 = 2% [0.4, 10.5] (dev, adjudicated)", "sciq": "fuzzy 3/50 = 6% [2.1, 16.2] (dev)",
             "halueval": "provided labels (not human-checked)", "truthfulqa": "bleurt_diff 9/50 = 18% [9.8, 30.8] (dev; kappa 0.39)"}
VAL_BEST = {"triviaqa": "linear_mean", "sciq": "sep", "halueval": "linear_mean", "truthfulqa": "linear_last"}
CONF = {  # role: (kind, run, folder/method)
    "triviaqa": {"R": ("t", "plus_short_ref"), "TrackLGD+ (ansgraph)": ("t", "plus_short_ansgraph"),
                 "Proposed fam, TrackLGD+": ("t", "plus_short_ansgraph_nsrfam"), "Proposed fam, linear": ("l", "plus_short_nsr", "nsr_linear", "fam")},
    "sciq": {"R": ("t", "plus_short_ref"), "TrackLGD+ (sce)": ("t", "plus_short_sce"),
             "Proposed fam, TrackLGD+": ("t", "plus_short_sce_nsrfam"), "Proposed fam, linear": ("l", "plus_short_nsr", "nsr_linear", "fam")},
    "halueval": {"R": ("t", "plus_ref"), "TrackLGD+ (combo)": ("t", "plus_combo")},
    "truthfulqa": {"R": ("t", "plus_short_ref"), "TrackLGD+ (combo, transfer)": ("t", "plus_short_combo"),
                   "Proposed fam, TrackLGD+": ("t", "plus_short_combo_nsrfam"), "Proposed fam, linear": ("l", "plus_short_nsr", "nsr_linear", "fam")},
}
BL_RUN = {"triviaqa": "plus_short_baselines", "sciq": "plus_short_baselines", "halueval": "plus_baselines", "truthfulqa": "plus_short_baselines"}
for ds in CONF:
    for m in BASE:
        CONF[ds][m] = ("l", BL_RUN[ds], "plus_sep" if m == "sep" else "plus_probes", m)


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def load(ds, spec, fold=None):
    """ids, y, P [seeds, n], f1 (mean over seeds), lc (mean over seeds), summary AUROC/CI for the cross-check."""
    sfx = f"_f{fold}" if fold is not None else ""
    if spec[0] == "t":
        d = O / ds / (spec[1] + sfx) / "eval" / (ds if fold is not None else f"{ds}_fresh")
        R = [rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
        ids = [r["id"] for r in R[0]]
        assert all([r["id"] for r in x] == ids for x in R)
        y = np.array([int(r["label"]) for r in R[0]])
        P = np.array([[float(r["p"]) for r in x] for x in R])
        S = json.load(open(d / "summary.json"))
        return ids, y, P, S["test_f1_valthr_maxf1"]["mean"], S["length_controlled_auroc"]["mean"], S["test_auroc"]["mean"], S["test_auroc_ci95_seedmean"]
    d = O / ds / (spec[1] + sfx) / spec[2] / "fresh"
    R = rows(d / "test_predictions.csv")
    ids = [r["id"] for r in R]
    y = np.array([int(r["label"]) for r in R])
    P = np.array([[float(r[f"{spec[3]}_seed{s}"]) for r in R] for s in SEEDS])
    m = json.load(open(d / "summary_test.json"))["methods"][spec[3]]
    return ids, y, P, m["test_f1_valthr_maxf1"]["mean"], m["test_length_controlled_auroc"]["mean"], m["test_auroc"]["mean"], m["test_auroc_ci95_seedmean"]


def smean_auc(y, P):
    return float(np.mean([roc_auc_score(y, p) for p in P]))


def draws(groups, seed=0):
    """B lists of index arrays; groups = list of index arrays (one per fold); resampling within each group."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        out.append([g[rng.integers(0, len(g), len(g))] for g in groups])
    return out


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe)


def main():
    res = {"rules": __doc__, "datasets": {}}
    for ds, conf in CONF.items():
        folds = list(range(5)) if ds == "truthfulqa" else [None]
        data = {}
        for role, spec in conf.items():
            per = [load(ds, spec, f) for f in folds]
            data[role] = per
        ref_ids = [p[0] for p in data["R"]]
        for role, per in data.items():          # align every configuration to R's question order, per fold
            al = []
            for (ids, y, P, *rest), rids in zip(per, ref_ids):
                pos = {i: j for j, i in enumerate(ids)}
                idx = np.array([pos[i] for i in rids])
                assert len(ids) == len(rids)
                al.append((rids, y[idx], P[:, idx], *rest))
            data[role] = al
        ys = [p[1] for p in data["R"]]
        for role, per in data.items():
            assert all(np.array_equal(p[1], y) for p, y in zip(per, ys)), f"{ds} {role}: labels differ from R's"
        groups, off = [], 0
        for y in ys:
            groups.append(np.arange(off, off + len(y))); off += len(y)
        D = draws([np.arange(len(y)) for y in ys])

        def stat(per, dr=None):  # fold-mean of seed-mean AUROC (one fold = the plain seed-mean AUROC)
            v = []
            for k, (_, y, P, *_r) in enumerate(per):
                ii = dr[k] if dr is not None else slice(None)
                yy = y[ii]
                if len(np.unique(yy)) < 2:
                    return np.nan
                v.append(smean_auc(yy, P[:, ii]))
            return float(np.mean(v))

        boot = {role: np.array([stat(per, dr) for dr in D]) for role, per in data.items()}
        tab = {}
        for role, per in data.items():
            pt = stat(per)
            b = boot[role][np.isfinite(boot[role])]
            seed_auc = [np.mean([roc_auc_score(p[1], p[2][s]) for p in per]) for s in range(len(SEEDS))]
            e = {"auroc": pt, "auroc_seed_std": float(np.std(seed_auc)),
                 "ci95": [float(np.quantile(b, ALPHA / 2)), float(np.quantile(b, 1 - ALPHA / 2))],
                 "f1_valthr": float(np.mean([p[3] for p in per])), "f1_fold_std": float(np.std([p[3] for p in per])) if len(per) > 1 else None,
                 "length_controlled_auroc": float(np.mean([p[4] for p in per]))}
            if len(per) == 1:      # cross-check against the scoring job's own numbers
                assert abs(per[0][5] - pt) < 1e-9, (ds, role, per[0][5], pt)
                e["ci95_scoring_job"] = per[0][6]   # same rule; draws differ when the stored question order differs
                assert np.allclose(per[0][6], e["ci95"], atol=0.01), (ds, role, per[0][6], e["ci95"])
            else:
                yall = np.concatenate([p[1] for p in per]); Pall = np.concatenate([p[2] for p in per], 1)
                e["pooled_817_auroc"] = smean_auc(yall, Pall)
                e["fold_auroc"] = [smean_auc(p[1], p[2]) for p in per]
            tab[role] = e
        props = [r for r in conf if r.startswith("Proposed")]
        test_best = max(BASE, key=lambda m: tab[m]["auroc"])
        comp = {}
        for pr in props:
            for other in [VAL_BEST[ds], test_best, "R", next(r for r in conf if r.startswith("TrackLGD+"))]:
                d = boot[pr] - boot[other]; d = d[np.isfinite(d)]
                comp[f"{pr} - {other}"] = {"diff": tab[pr]["auroc"] - tab[other]["auroc"],
                                           "ci95": [float(np.quantile(d, ALPHA / 2)), float(np.quantile(d, 1 - ALPHA / 2))]}
        pa, pf = PAPER[ds]; ta, tf = TARGET[ds]
        paper = {role: {"auroc_ci_low_above_paper": e["ci95"][0] > pa, "auroc_ci_low_above_target": e["ci95"][0] > ta,
                        "f1_above_paper": e["f1_valthr"] > pf, "f1_above_target": e["f1_valthr"] > tf} for role, e in tab.items()}
        res["datasets"][ds] = {"n_test": int(sum(len(y) for y in ys)), "pos_rate": float(np.mean(np.concatenate(ys))),
                               "label_accuracy_dev": LABEL_ACC[ds], "paper": PAPER[ds], "target": TARGET[ds],
                               "val_best_baseline": VAL_BEST[ds], "test_best_baseline": test_best,
                               "table": tab, "paired": comp, "vs_paper": paper}

    # ---------------- D4: human labels on 50 fresh answers
    sums = {l.split()[1]: l.split()[0] for l in (MD / "annotator_claude" / "SHA256SUMS").read_text().splitlines() if l.strip()}
    res["d4"] = {}
    for ds, name in (("triviaqa", "triviaqa_short_fresh_50_s3201"), ("sciq", "sciq_short_fresh_50_s3202")):
        cf = MD / "annotator_claude" / f"{name}__claude.json"
        assert hashlib.sha256(cf.read_bytes()).hexdigest() == sums[cf.name], "sealed file changed"
        u = json.load(open(MD / f"{name}__user.json")); c = json.load(open(cf))
        ul, cl = u["labels"], c["labels"]
        ids = sorted(ul)
        idx = json.load(open(ROOT / "cache" / "mistral-7b-instruct__short_fresh" / ds / "index.json"))["examples"]
        auto = {e["id"]: int(e["label"]) for e in idx}
        U = [ul[i] for i in ids]; C = [cl[i] for i in ids]; A = [auto[i] for i in ids]
        err = [i for i in ids if auto[i] != ul[i]]
        dis = [i for i in ids if ul[i] != cl[i]]
        out = {"n": len(ids), "user_pos": sum(U), "claude_pos": sum(C), "auto_pos": sum(A),
               "kappa_user_claude": kappa(U, C), "agreement_user_claude": 1 - len(dis) / len(ids),
               "disagreements_user_claude": [{"id": i, "user": ul[i], "claude": cl[i], "auto": auto[i]} for i in dis],
               "fuzzy_vs_user": {"errors": len(err), "error_rate_ci": wilson(len(err), len(ids)),
                                 "false_alarms": sum(ul[i] == 0 for i in err), "misses": sum(ul[i] == 1 for i in err)},
               "fuzzy_vs_claude_errors": sum(auto[i] != cl[i] for i in ids),
               "kappa_fuzzy_user": kappa(A, U), "detector_auroc_on_50": {}}
        rng = np.random.default_rng(0)
        bd = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
        yu, ya = np.array(U), np.array(A)
        for role, spec in CONF[ds].items():
            pid, _, P, *_r = load(ds, spec)
            pos = {i: j for j, i in enumerate(pid)}
            Pq = P[:, [pos[i] for i in ids]]
            bs = [smean_auc(yu[b], Pq[:, b]) for b in bd if len(np.unique(yu[b])) == 2]
            out["detector_auroc_on_50"][role] = {"vs_user": smean_auc(yu, Pq), "vs_user_ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                                  "vs_fuzzy": smean_auc(ya, Pq)}
        res["d4"][ds] = out
    (ROOT / "docs" / "final_results.json").write_text(json.dumps(res, indent=1) + "\n")

    for ds, r in res["datasets"].items():
        print(f"\n### {ds}: n {r['n_test']}, pos {r['pos_rate']:.3f}; paper {r['paper']}, target {r['target']}; "
              f"val-best baseline {r['val_best_baseline']}, test-best {r['test_best_baseline']}")
        for role, e in r["table"].items():
            ex = f" pooled817 {e['pooled_817_auroc']:.4f} folds {np.round(e['fold_auroc'], 3).tolist()}" if "pooled_817_auroc" in e else ""
            print(f"  {role:28s} AUROC {e['auroc']:.4f} ±{e['auroc_seed_std']:.4f} CI [{e['ci95'][0]:.4f}, {e['ci95'][1]:.4f}] "
                  f"LC {e['length_controlled_auroc']:.4f} F1 {e['f1_valthr']:.4f}{ex}")
        for k, v in r["paired"].items():
            print(f"  {k:45s} {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    for ds, r in res["d4"].items():
        print(f"\n### D4 {ds}: kappa user/claude {r['kappa_user_claude']:.3f} (agree {r['agreement_user_claude']:.2f}); pos user {r['user_pos']} "
              f"claude {r['claude_pos']} fuzzy {r['auto_pos']}; fuzzy vs user {r['fuzzy_vs_user']}; fuzzy vs claude errors {r['fuzzy_vs_claude_errors']}; "
              f"kappa fuzzy/user {r['kappa_fuzzy_user']:.3f}")
        print("   disagreements", r["disagreements_user_claude"])
        for role, v in r["detector_auroc_on_50"].items():
            print(f"   {role:28s} AUROC vs user {v['vs_user']:.3f} [{v['vs_user_ci95'][0]:.3f}, {v['vs_user_ci95'][1]:.3f}]  vs fuzzy {v['vs_fuzzy']:.3f}")


if __name__ == "__main__":
    main()
