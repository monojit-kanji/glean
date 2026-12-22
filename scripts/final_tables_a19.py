"""A19 tables (beat_plan.md §18, §18.1, §18.2): FT7k5, FT7k5+CONS and CONS on the FIRST SciQ sealed set
(docs/fresh_test_ids/sciq.json), next to the 10 13 Nov SciQ configurations on the same 1,000 questions. CPU; reads saved
predictions and the declared models in docs/final_config_a19.json (applied, never refit). fresh_a17 is not read.

    python scripts/final_tables_a19.py                  # docs/final_results_a19.json + .md
    python scripts/final_tables_a19.py --selftest-13nov # the 13 Nov SciQ configurations alone must reproduce docs/final_results.json

Rules (fixed in §18 before any result):
  * AUROC = seed mean; 95% CIs and paired differences from the same paired question bootstrap (1,000 draws, seed 0) as
    A15-A17 (scripts/final_tables_a16.tables); F1 at each seed's validation max-F1 threshold; LC from validation length bins.
  * "consistency helps" = 95% CI of (FT7k5+CONS - FT7k5) AUROC > 0.
  * Paired differences of FT7k5+CONS and FT7k5 against every 13 Nov SciQ configuration; CONS - FT7k5; FT7k5+CONS - CONS.
  * Secondary: AUROC on the user's 50 blind human labels (D4; bootstrap 1,000 draws, seed 0). Paper 0.9086 descriptive.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables as T  # noqa: E402
import final_tables_a16 as FT  # noqa: E402
import make_final_config_a19 as MF  # noqa: E402

PAPER = (0.9086, 0.8312)
FC = ROOT / "docs" / "final_config_a19.json"
D4_USER = ROOT / "docs" / "manual_labels" / "sciq_short_fresh_50_s3202__user.json"
NOV13 = {f"13Nov {k}": v for k, v in T.CONF["sciq"].items()}
_LOAD = FT.load


def declared(fc_path: Path = FC) -> dict:
    if not fc_path.exists():
        sys.exit(f"REFUSED: {fc_path} missing: the A19 declaration (make_final_config_a19.py --write) comes before scoring")
    return json.load(open(fc_path))


def refit_check(fc: dict, o: Path, view: Path) -> dict:
    """The declared models must be what the recipe gives on the (unchanged) validation inputs."""
    v = MF.load_validation(o, view)
    assert v["sha256"] == fc["inputs"]["sha256"], "validation inputs changed since the declaration"
    b = MF.build(v)
    for s, m in fc["models"]["FT7k5+CONS"].items():
        for k in ("mu", "sd", "coef", "intercept"):
            assert np.allclose(b["models"]["FT7k5+CONS"][s][k], m[k], atol=1e-10), (s, k)
    for k in ("mu", "sd", "coef", "intercept"):
        assert np.allclose(b["models"]["CONS"][k], fc["models"]["CONS"][k], atol=1e-10), ("CONS", k)
    return v


def c_load(name: str, fc: dict, v: dict, o: Path, fresh: Path):
    """FT7k5+CONS / CONS on the first sealed set, in final_tables_a16.load's format."""
    from src.evaluate import length_analysis, val_thresholds
    from src.utils.config import load_config
    from src.utils.metrics import bootstrap_mean_auroc_ci
    ev = load_config(str(MF.CFG), "sciq")["eval"]
    d = o / MF.FT_RUN / "eval" / "sciq_fresh"
    G = [FT.rows(d / f"seed{s}_predictions.csv") for s in FT.SEEDS]
    ids = [r["id"] for r in G[0]]
    assert all([r["id"] for r in g] == ids for g in G), "FT7k5 fresh ids differ between seeds"
    y = np.array([int(r["label"]) for r in G[0]])
    nt = np.array([int(r["n_answer"]) for r in G[0]])
    cons = json.load(open(fresh / "plus" / "consistency.json"))["consistency"]
    assert set(ids) <= set(cons), "fresh consistency.json lacks some fresh ids"
    P, thr, f1s, lcs = [], [], [], []
    for k, s in enumerate(FT.SEEDS):
        if name == "FT7k5+CONS":
            m = fc["models"]["FT7k5+CONS"][f"seed{s}"]
            e = MF.apply_lr(m, MF.design(np.array([float(r["p"]) for r in G[k]]), cons, ids))
            ve = MF.apply_lr(m, MF.design(v["P"][k], v["cons"], v["ids"]))
            t = fc["validation"]["FT7k5+CONS"]["val_maxf1_thresholds"][k]
        else:
            m = fc["models"]["CONS"]
            e = MF.apply_lr(m, MF.design(None, cons, ids))
            ve = MF.apply_lr(m, MF.design(None, v["cons"], v["ids"]))
            t = fc["validation"]["CONS"]["val_maxf1_thresholds"][0]
        assert abs(float(val_thresholds(v["y"], ve)["max_f1"]) - t) < 1e-12, (name, s, "threshold != declared")
        P.append(e); thr.append(t)
        f1s.append(float(f1_score(y, (e >= t).astype(int), zero_division=0)))
        lcs.append(length_analysis({"y": v["y"], "p": ve, "n_answer": v["n_answer"]},
                                   {"y": y, "p": e, "n_answer": nt}, ev["length_bins"])["length_controlled_auroc"])
    P = np.array(P)
    a = float(np.mean([roc_auc_score(y, e) for e in P]))
    return ids, y, P, thr, f1s, float(np.mean(lcs)), a, list(bootstrap_mean_auroc_ci(y, P, ev["bootstrap"], seed=0)), len(v["y"])


def d4(data_P: dict, ids: list, y_auto: np.ndarray, user_file: Path = D4_USER, B: int = 1000) -> dict:
    u = json.load(open(user_file))["labels"]
    pos = {i: j for j, i in enumerate(ids)}
    sel = sorted(u)
    assert all(i in pos for i in sel), "D4 ids are not all in the first sealed set"
    idx = np.array([pos[i] for i in sel]); yu = np.array([int(u[i]) for i in sel]); ya = y_auto[idx]
    rng = np.random.default_rng(0)
    bd = [rng.integers(0, len(sel), len(sel)) for _ in range(B)]
    sm = lambda yy, P, ii: float(np.mean([roc_auc_score(yy[ii], p[ii]) for p in P])) if 0 < yy[ii].sum() < len(ii) else np.nan
    full = np.arange(len(sel))
    out = {"n": len(sel), "user_pos": int(yu.sum()), "fuzzy_pos": int(ya.sum()), "fuzzy_errors_vs_user": int((yu != ya).sum()),
           "auroc_user_labels": {}}
    boots = {}
    for k, P in data_P.items():
        Pk = P[:, idx]
        boots[k] = np.array([sm(yu, Pk, ii) for ii in bd])
        b = boots[k][np.isfinite(boots[k])]
        out["auroc_user_labels"][k] = {"auroc": sm(yu, Pk, full), "ci95": FT.q(b), "auroc_fuzzy_labels_same_50": sm(ya, Pk, full)}
    if "FT7k5+CONS" in boots and "FT7k5" in boots:
        dd = boots["FT7k5+CONS"] - boots["FT7k5"]; dd = dd[np.isfinite(dd)]
        out["FT7k5+CONS - FT7k5 (user labels)"] = {"diff": out["auroc_user_labels"]["FT7k5+CONS"]["auroc"]
                                                   - out["auroc_user_labels"]["FT7k5"]["auroc"], "ci95": FT.q(dd)}
    return out


def compute(fc: dict, o: Path, view: Path, fresh: Path, nov13: dict = NOV13, user_file: Path = D4_USER):
    v = refit_check(fc, o, view)
    cache = {}

    def _load(spec, fset, ds="triviaqa"):
        if spec[0] == "c":
            if spec[1] not in cache:
                cache[spec[1]] = c_load(spec[1], fc, v, o, fresh)
            return cache[spec[1]]
        return _LOAD(spec, fset, ds)
    FT.load = _load
    try:
        conf = {"FT7k5": ("t", MF.FT_RUN), "FT7k5+CONS": ("c", "FT7k5+CONS"), "CONS": ("c", "CONS"), **nov13}
        pairs = [("FT7k5+CONS", "FT7k5"), ("CONS", "FT7k5"), ("FT7k5+CONS", "CONS")]
        pairs += [(a, k) for a in ("FT7k5+CONS", "FT7k5") for k in nov13]
        y, tab, paired, bA = FT.tables(conf, "fresh", "FT7k5", pairs, ds="sciq")
        data = {k: FT.load(sp, "fresh", "sciq") for k, sp in conf.items()}
    finally:
        FT.load = _LOAD
    ref = data["FT7k5"][0]
    P_al = {}
    for k, (ids, yy, P, *_) in data.items():
        pos = {i: j for j, i in enumerate(ids)}
        P_al[k] = P[:, np.array([pos[i] for i in ref])]
    return y, tab, paired, d4(P_al, ref, y, user_file), v


def selftest_13nov():
    old = json.load(open(ROOT / "docs" / "final_results.json"))["datasets"]["sciq"]["table"]
    y, tab, _, _ = FT.tables(dict(T.CONF["sciq"]), "fresh", "R", [], ds="sciq")
    bad = [(k, f) for k in tab for f, g in (("auroc", "auroc"), ("auroc_ci95", "ci95"), ("f1_valthr", "f1_valthr"))
           if not np.allclose(tab[k][f], old[k][g], atol=1e-12)]
    print(f"selftest-13nov: {len(tab)} 13 Nov SciQ configurations vs docs/final_results.json: " + ("identical" if not bad else f"DIFFER {bad}"))
    return not bad


def markdown(out: dict) -> str:
    t, p, c = out["table"], out["paired"], out["claims"]
    L = ["# A19 results: SciQ consistency on the first SciQ sealed set", "",
         "Declared in docs/beat_plan.md §18 / §18.1 / §18.2 and docs/final_config_a19.md before scoring; each configuration",
         f"scored once. n = {out['n_test']} (positive rate {out['pos_rate']:.3f}; fuzzy labels, 3/50 errors vs the user's blind labels).",
         "fresh_a17 was not read. Written by scripts/final_tables_a19.py.", "",
         "| Configuration | AUROC (seed mean ± std) | 95% CI | LC AUROC | F1 (val thr) | F1 95% CI |", "|---|---|---|---|---|---|"]
    for k, e in t.items():
        L.append(f"| {k} | {e['auroc']:.4f} ± {e['auroc_seed_std']:.4f} | [{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] | "
                 f"{e['length_controlled_auroc']:.4f} | {e['f1_valthr']:.4f} | [{e['f1_ci95'][0]:.4f}, {e['f1_ci95'][1]:.4f}] |")
    L += ["", "| Paired difference | ΔAUROC | 95% CI | ΔF1 | 95% CI |", "|---|---|---|---|---|"]
    for k, e in p.items():
        L.append(f"| {k} | {e['auroc_diff']:+.4f} | [{e['auroc_ci95'][0]:+.4f}, {e['auroc_ci95'][1]:+.4f}] | "
                 f"{e['f1_diff']:+.4f} | [{e['f1_ci95'][0]:+.4f}, {e['f1_ci95'][1]:+.4f}] |")
    L += ["", "## Claims (fixed in §18)", "", "```", json.dumps(c, indent=1), "```", "", "## D4: the user's 50 blind labels (secondary)", "",
          f"n = {out['d4']['n']}; user hallucinations {out['d4']['user_pos']}, fuzzy {out['d4']['fuzzy_pos']}, fuzzy errors {out['d4']['fuzzy_errors_vs_user']}.", "",
          "| Configuration | AUROC (user labels) | 95% CI | AUROC (fuzzy, same 50) |", "|---|---|---|---|"]
    for k, e in out["d4"]["auroc_user_labels"].items():
        L.append(f"| {k} | {e['auroc']:.4f} | [{e['ci95'][0]:.4f}, {e['ci95'][1]:.4f}] | {e['auroc_fuzzy_labels_same_50']:.4f} |")
    if "FT7k5+CONS - FT7k5 (user labels)" in out["d4"]:
        e = out["d4"]["FT7k5+CONS - FT7k5 (user labels)"]
        L += ["", f"FT7k5+CONS − FT7k5 on the user labels: {e['diff']:+.4f} [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]"]
    r = out.get("replication_vs_fresh_a17")
    if r:
        L += ["", f"Replication (descriptive): FT7k5 on fresh_a17 (A17, published) {r['fresh_a17_auroc']:.4f} "
              f"[{r['fresh_a17_ci95'][0]:.4f}, {r['fresh_a17_ci95'][1]:.4f}] vs first sealed set {r['first_set_auroc']:.4f} "
              f"[{r['first_set_ci95'][0]:.4f}, {r['first_set_ci95'][1]:.4f}]."]
    return "\n".join(L) + "\n"


def main(argv=None, o: Path = MF.O, view: Path = MF.VIEW, fresh: Path = MF.FRESH, fc_path: Path = FC,
         out_json: Path | None = None, nov13: dict = NOV13, user_file: Path = D4_USER, a17_results: Path | None = None):
    argv = sys.argv[1:] if argv is None else argv
    if "--selftest-13nov" in argv:
        sys.exit(0 if selftest_13nov() else 1)
    out_json = out_json or ROOT / "docs" / "final_results_a19.json"
    fc = declared(fc_path)
    y, tab, paired, d4r, v = compute(fc, o, view, fresh, nov13, user_file)
    nov_t = {k: v_ for k, v_ in tab.items() if k.startswith("13Nov ")}
    if nov13 is NOV13:     # the 13 Nov rows must be the published ones
        old = json.load(open(ROOT / "docs" / "final_results.json"))["datasets"]["sciq"]["table"]
        assert all(np.allclose(e["auroc"], old[k[6:]]["auroc"], atol=1e-12) and np.allclose(e["auroc_ci95"], old[k[6:]]["ci95"], atol=1e-12)
                   for k, e in nov_t.items()), "13 Nov rows differ from docs/final_results.json"
    prim = paired["FT7k5+CONS - FT7k5"]
    claims = {
        "consistency_helps (95% CI of FT7k5+CONS - FT7k5 AUROC > 0)": prim["auroc_ci95"][0] > 0,
        "FT7k5+CONS - FT7k5": {"auroc_diff": prim["auroc_diff"], "ci95": prim["auroc_ci95"]},
        "vs_paper_descriptive": {k: {"auroc": tab[k]["auroc"], "ci95": tab[k]["auroc_ci95"], "paper_auroc": PAPER[0],
                                     "ci_low_above_paper": tab[k]["auroc_ci95"][0] > PAPER[0],
                                     "ci_high_below_paper": tab[k]["auroc_ci95"][1] < PAPER[0],
                                     "f1": tab[k]["f1_valthr"], "paper_f1": PAPER[1]} for k in ("FT7k5", "FT7k5+CONS")},
    }
    out = {"rules": __doc__, "declaration": str(fc_path.relative_to(ROOT)) if fc_path.is_relative_to(ROOT) else str(fc_path),
           "n_test": int(len(y)), "pos_rate": float(y.mean()), "validation_declared": fc["validation"],
           "table": tab, "paired": paired, "claims": claims, "d4": d4r}
    a17 = a17_results if a17_results is not None else ROOT / "docs" / "final_results_a17.json"
    if a17.exists():
        t17 = json.load(open(a17))["table"].get("FT7k5")
        if t17:
            out["replication_vs_fresh_a17"] = {"fresh_a17_auroc": t17["auroc"], "fresh_a17_ci95": t17["auroc_ci95"],
                                               "first_set_auroc": tab["FT7k5"]["auroc"], "first_set_ci95": tab["FT7k5"]["auroc_ci95"],
                                               "source": "docs/final_results_a17.json (published A17 table; fresh_a17 data not read)"}
    out_json.write_text(json.dumps(out, indent=1) + "\n")
    out_json.with_suffix(".md").write_text(markdown(out))
    print(markdown(out))
    return out


if __name__ == "__main__":
    main()
