"""A17/A18 final tables: SciQ, new sealed set fresh_a17 (CPU; reads saved predictions and summaries only, refits nothing).

    python scripts/final_tables_a17.py [out.json]     # default docs/final_results_a17.json; prints the tables

Same code as scripts/final_tables_a16.py (load / tables / show; its --selftest-a15 reproduces A15 exactly), with ds=sciq:
  * AUROC = mean over the 5 seeds; 95% CI = question bootstrap, 1,000 draws (seed 0), the same draws for every
    configuration (paired); cross-checked against each scoring job's own numbers.
  * F1 = each seed's validation max-F1 threshold applied to fresh_a17; seed mean; CI from the same draws.
  * Primary claim: the FINAL configuration's AUROC CI lower end > 0.9086 (paper, SciQ). F1 vs 0.8312 descriptive.
  * "Improves on our 13 Nov SciQ method": CI of (final - PROP0.7k) > 0. "Beats SAPLMA": CI of (final - comparator) > 0.
  * Data size and transfer: descriptive.
  * A17b ENS (a rule-1 candidate, so scored once like the others): per seed, the mean of the G7k5 and SP7k5 fresh scores,
    each standardised with that seed's own VALIDATION mean / std; F1 threshold = ENS's own validation max-F1 threshold;
    LC with validation length bins; no GPU job. Computed by ens_load() from the saved predictions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables_a16 as FT  # noqa: E402
import make_final_config_a17 as MF  # noqa: E402

PAPER = (0.9086, 0.8312)
_LOAD = FT.load


def ens_load(fset: str = "fresh_a17", o: Path | None = None):
    """A17b ENS on the sealed set, in final_tables_a16.load's format: ids, y, P [seeds, n], thresholds, F1 values, LC,
    AUROC (seed mean), CI (bootstrap_mean_auroc_ci, as every scoring job), n_val."""
    from sklearn.metrics import f1_score, roc_auc_score
    from src.evaluate import length_analysis, val_thresholds
    from src.utils.config import load_config
    from src.utils.metrics import bootstrap_mean_auroc_ci
    o = o or MF.O
    ev = load_config(str(ROOT / "configs" / "experiments" / "plus_short.yaml"), "sciq")["eval"]
    v = MF.ens_validation(o)
    G = [FT.rows(o / MF.ENS_PARTS[0] / "eval" / f"sciq_{fset}" / f"seed{s}_predictions.csv") for s in v["seeds"]]
    S = {r["id"]: r for r in FT.rows(o / MF.ENS_PARTS[1] / "plus_probes" / fset / "test_predictions.csv")}
    ids = [r["id"] for r in G[0]]
    assert all([r["id"] for r in g] == ids for g in G) and set(ids) == set(S) and len(ids) == len(S), "ENS: fresh ids differ"
    y = np.array([int(r["label"]) for r in G[0]])
    assert all(int(S[i]["label"]) == int(t) for i, t in zip(ids, y)), "ENS: fresh labels differ"
    nt = np.array([int(r["n_answer"]) for r in G[0]])
    P, thr, f1s, lcs = [], [], [], []
    for k, s in enumerate(v["seeds"]):
        g = np.array([float(r["p"]) for r in G[k]])
        p = np.array([float(S[i][f"saplma_seed{s}"]) for i in ids])
        e = (MF.zstd(v["g"][s], g) + MF.zstd(v["p"][s], p)) / 2
        t = float(val_thresholds(v["y"], v["e"][s])["max_f1"])
        P.append(e); thr.append(t)
        f1s.append(float(f1_score(y, (e >= t).astype(int), zero_division=0)))
        lcs.append(length_analysis({"y": v["y"], "p": v["e"][s], "n_answer": v["n_answer"]},
                                   {"y": y, "p": e, "n_answer": nt}, ev["length_bins"])["length_controlled_auroc"])
    P = np.array(P)
    auc = float(np.mean([roc_auc_score(y, e) for e in P]))
    return ids, y, P, thr, f1s, float(np.mean(lcs)), auc, list(bootstrap_mean_auroc_ci(y, P, ev["bootstrap"], seed=0)), len(v["y"])


def _load(spec, fset, ds="triviaqa"):
    return ens_load(fset) if spec[0] == "e" else _LOAD(spec, fset, ds)


FT.load = _load


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "final_results_a17.json"
    fc = json.load(open(ROOT / "docs" / "final_config_a17.json"))
    final, sp = fc["final"], fc["saplma_comparator"]
    allc = {**fc["configs"], **fc.get("derived", {}), **fc["refs"]}
    conf = {k: (("t", c[3]) if c[2] == "t" else ("e",) if c[2] == "e" else ("l", c[3], "plus_probes", "saplma"))
            for k, c in allc.items()}
    pairs = [(final, sp), (final, "PROP0.7k")] + [(final, k) for k in conf if k not in (final, sp, "PROP0.7k")]
    pairs += [p for p in (("G7k5", "G5k"), ("FT7k5", "G7k5"), ("ZS", "G7k5"), ("FT7k5", "ZS"), ("G5k", "R0.7k"),
                          ("G7k5", "PROP0.7k"), ("PROP0.7k", "R0.7k"), ("SP7k5", "SP5k"),
                          ("ENS", "G7k5"), ("ENS", "SP7k5"), ("ENS", "PROP0.7k"), ("ENS", "FT7k5"))
              if p not in pairs and p[0] != p[1] and p[0] in conf and p[1] in conf]
    y, tab, paired, bA = FT.tables(conf, "fresh_a17", final, pairs, ds="sciq")
    t = tab[final]
    claims = {
        f"beats_paper (primary: {final} AUROC CI low > {PAPER[0]})": t["auroc_ci95"][0] > PAPER[0],
        f"{final} F1 vs {PAPER[1]} (descriptive)": {"f1": t["f1_valthr"], "f1_ci95": t["f1_ci95"], "ci_low_above": t["f1_ci95"][0] > PAPER[1]},
        f"improves_on_13nov_method ({final} - PROP0.7k CI > 0)": paired[f"{final} - PROP0.7k"]["auroc_ci95"][0] > 0,
        f"beats_saplma ({final} - {sp} CI > 0)": paired[f"{final} - {sp}"]["auroc_ci95"][0] > 0,
    }
    out = {"rules": __doc__, "n_test": int(len(y)), "pos_rate": float(y.mean()),
           "label_accuracy": "fuzzy: 3/50 = 6% [2.1, 16.2] (dev eval half); 3/50 on the first SciQ fresh set (user)",
           "paper": PAPER, "final": final, "saplma_comparator": sp, "final_config": "docs/final_config_a17.md",
           "table": tab, "paired": paired, "claims": claims}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    FT.show("SciQ fresh_a17", y, tab, paired, label_acc=out["label_accuracy"])
    print(json.dumps(claims, indent=1))


if __name__ == "__main__":
    main()
