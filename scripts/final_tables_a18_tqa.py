"""A18 TruthfulQA tables: G40k zero-shot (ZS) and fine-tuned (FT) on the 5 CV test folds, next to the 13 Nov TruthfulQA
configurations, on exactly the same questions (CPU; reads saved predictions only, refits nothing).

    python scripts/final_tables_a18_tqa.py [out.json]   # default docs/final_results_a18_truthfulqa.json
    python scripts/final_tables_a18_tqa.py --selftest   # the 13 Nov configurations alone must reproduce docs/final_results.json

Rules (beat_plan.md §17 A18, fixed 2026-11-20; = final_config_plus.md §4 for TruthfulQA):
  * AUROC = mean over the 5 CV test folds of each fold's seed-mean AUROC; 95% CI: questions resampled within each fold
    (1,000 draws, seed 0, the same draws for every configuration); pooled AUROC over the 817 out-of-fold predictions;
    F1 at each fold's validation max-F1 threshold; labels bleurt_diff (unchanged).
  * Every A18 configuration is reported, good or bad, with the paired differences against R, the 13 Nov proposed method
    (TrackLGD+ backbone), linear_last (best baseline on validation) and SAPLMA (best baseline on test, 13 Nov).
  * The CV test folds were opened on 13 Nov; these results are a second, declared look at them (A18), not a fresh test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import final_tables as T  # noqa: E402

DS = "truthfulqa"
A18 = {"A18 ZS (G40k zero-shot)": ("t", "a18_zs_g40k"), "A18 FT (G40k fine-tuned)": ("t", "a18_ft_g40k")}
REF_ROLES = ["R", "Proposed fam, TrackLGD+", "linear_last", "saplma"]


def compute(conf):
    folds = list(range(5))
    data = {role: [T.load(DS, spec, f) for f in folds] for role, spec in conf.items()}
    ref_ids = [p[0] for p in data["R"]]
    for role, per in data.items():                       # align to R's question order, per fold
        al = []
        for (ids, y, P, *rest), rids in zip(per, ref_ids):
            pos = {i: j for j, i in enumerate(ids)}
            assert len(ids) == len(rids) and set(ids) == set(rids), role
            idx = np.array([pos[i] for i in rids])
            al.append((rids, y[idx], P[:, idx], *rest))
        data[role] = al
    ys = [p[1] for p in data["R"]]
    for role, per in data.items():
        assert all(np.array_equal(p[1], y) for p, y in zip(per, ys)), f"{role}: labels differ from R's"
    D = T.draws([np.arange(len(y)) for y in ys])

    def stat(per, dr=None):
        v = []
        for k, (_, y, P, *_r) in enumerate(per):
            ii = dr[k] if dr is not None else slice(None)
            if len(np.unique(y[ii])) < 2:
                return np.nan
            v.append(T.smean_auc(y[ii], P[:, ii]))
        return float(np.mean(v))

    boot = {role: np.array([stat(per, dr) for dr in D]) for role, per in data.items()}
    tab = {}
    for role, per in data.items():
        b = boot[role][np.isfinite(boot[role])]
        seed_auc = [np.mean([roc_auc_score(p[1], p[2][s]) for p in per]) for s in range(len(T.SEEDS))]
        yall = np.concatenate([p[1] for p in per]); Pall = np.concatenate([p[2] for p in per], 1)
        tab[role] = {"auroc": stat(per), "auroc_seed_std": float(np.std(seed_auc)),
                     "ci95": [float(np.quantile(b, T.ALPHA / 2)), float(np.quantile(b, 1 - T.ALPHA / 2))],
                     "f1_valthr": float(np.mean([p[3] for p in per])), "f1_fold_std": float(np.std([p[3] for p in per])),
                     "length_controlled_auroc": float(np.mean([p[4] for p in per])),
                     "pooled_817_auroc": T.smean_auc(yall, Pall), "fold_auroc": [T.smean_auc(p[1], p[2]) for p in per]}
    return ys, tab, boot


def selftest():
    conf = dict(T.CONF[DS])
    ys, tab, _ = compute(conf)
    old = json.load(open(ROOT / "docs" / "final_results.json"))["datasets"][DS]["table"]
    keys = ("auroc", "ci95", "f1_valthr", "length_controlled_auroc", "pooled_817_auroc", "fold_auroc")
    bad = [(r, k) for r in tab for k in keys if not np.allclose(tab[r][k], old[r][k], atol=1e-12)]
    print(f"selftest: {len(tab)} 13 Nov TruthfulQA configurations vs docs/final_results.json: "
          + ("identical" if not bad else f"DIFFER {bad[:6]}"))
    sys.exit(1 if bad else 0)


def main():
    if "--selftest" in sys.argv:
        selftest()
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "final_results_a18_truthfulqa.json"
    conf = {**T.CONF[DS], **A18}
    ys, tab, boot = compute(conf)
    paired = {}
    for a in A18:
        for b in REF_ROLES + [r for r in A18 if r != a]:
            d = boot[a] - boot[b]; d = d[np.isfinite(d)]
            paired[f"{a} - {b}"] = {"diff": tab[a]["auroc"] - tab[b]["auroc"],
                                    "ci95": [float(np.quantile(d, T.ALPHA / 2)), float(np.quantile(d, 1 - T.ALPHA / 2))]}
    val = {}
    for a, spec in A18.items():          # validation fold means, for naming the A18 headline (reporting only)
        v = [json.load(open(T.O / DS / f"{spec[1]}_f{k}" / "eval" / DS / "summary_val.json"))["val_auroc"]["mean"] for k in range(5)]
        val[a] = {"fold_mean": float(np.mean(v)), "per_fold": v}
    out = {"rules": __doc__, "n_test": int(sum(len(y) for y in ys)), "pos_rate": float(np.mean(np.concatenate(ys))),
           "label_accuracy_dev": T.LABEL_ACC[DS], "paper": T.PAPER[DS], "validation_a18": val,
           "a18_headline_on_validation": max(val, key=lambda k: val[k]["fold_mean"]), "table": tab, "paired": paired}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"TruthfulQA, 5 CV test folds (817 questions, pos {out['pos_rate']:.3f}); labels {T.LABEL_ACC[DS]}")
    for r, e in tab.items():
        print(f"{r:32s} {e['auroc']:.4f} [{e['ci95'][0]:.4f}, {e['ci95'][1]:.4f}]  pooled {e['pooled_817_auroc']:.4f}  "
              f"LC {e['length_controlled_auroc']:.4f}  F1 {e['f1_valthr']:.4f}")
    for k, e in paired.items():
        print(f"{k:60s} {e['diff']:+.4f} [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]")
    print("validation (fold means):", {k: round(v["fold_mean"], 4) for k, v in val.items()})


if __name__ == "__main__":
    main()
