"""A19 declaration (beat_plan.md §18 20:49 IST, §18.1 20:57, amendment §18.2 21:04: FT7k5 input = logit(p), p clipped to [1e-6, 1-1e-6]): docs/final_config_a19.md/.json, written on CPU from
VALIDATION data only, BEFORE the first SciQ sealed set (docs/fresh_test_ids/sciq.json) is touched for A19.

    python scripts/make_final_config_a19.py            # preview (validation numbers; writes nothing)
    python scripts/make_final_config_a19.py --write    # docs/final_config_a19.md + .json (refuses to overwrite)
    python scripts/make_final_config_a19.py --selftest # synthetic checks of the LR code

Declared configurations (each scored ONCE on the first SciQ sealed set by scripts/final_tables_a19.py):
  (i)   FT7k5        a18_ft_g40k_7k5 alone (eval_fresh with dataset.fresh_set=fresh; a replication on an independent set)
  (ii)  FT7k5+CONS   per seed s: logistic regression on [logit(FT7k5 seed-s score), c_agree, c_rouge, c_entropy,
                     c_nclusters, c_pair_rouge], fitted on the 1,000 A17 validation answers ONLY. Inputs standardised
                     with their validation mean / population std; sklearn LogisticRegression defaults (L2, C=1, lbfgs),
                     max_iter=1000 only so that it converges; no tuning. F1 threshold = validation max-F1 of its own
                     (in-sample) validation scores.
  (iii) CONS         consistency alone (descriptive): the same recipe on the 5 consistency features (one model, no seeds).
The fitted coefficients are stored in the .json; the tables apply them and never refit.
Protocol: the first SciQ sealed set is opened by the EXISTING line `UNSEAL sciq 175162f759cdb317` in
docs/final_config_plus.md (13 Nov); no new UNSEAL line is needed. This file is the A19 declaration.
fresh_a17 is CLOSED: nothing here reads it.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import val_thresholds  # noqa: E402
from src.plus.sampling import FEATURES  # noqa: E402

O = ROOT / "outputs" / "mistral-7b-instruct" / "sciq"
VIEW = ROOT / "cache" / "mistral-7b-instruct__short_a17_7k5" / "sciq"
FRESH = ROOT / "cache" / "mistral-7b-instruct__short_fresh" / "sciq"
OUT_MD, OUT_JSON = ROOT / "docs" / "final_config_a19.md", ROOT / "docs" / "final_config_a19.json"
CFG = ROOT / "configs" / "experiments" / "plus_short.yaml"
FT_RUN = "a18_ft_g40k_7k5"
FT_OV = "cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh"
SEEDS = [0, 1, 2, 3, 4]
EPS = 1e-6
PAPER = 0.9086
UNSEAL = "UNSEAL sciq 175162f759cdb317"


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def logit(p):
    q = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(q / (1 - q))


def design(ft_p, cons: dict, ids) -> np.ndarray:
    """[logit(FT score)] + the 5 consistency features (ft_p None = consistency only)."""
    C = np.array([[float(cons[i][f]) for f in FEATURES] for i in ids])
    return C if ft_p is None else np.column_stack([logit(ft_p), C])


def fit_lr(X, y) -> dict:
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    lr = LogisticRegression(max_iter=1000).fit((X - mu) / sd, y)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def apply_lr(m: dict, X) -> np.ndarray:
    z = ((np.asarray(X, float) - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def cv_auroc(X, y, seed=0) -> float:
    """Descriptive only: 5-fold cross-validated AUROC of the same recipe inside the validation set."""
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        s[te] = apply_lr(fit_lr(X[tr], y[tr]), X[te])
    return float(roc_auc_score(y, s))


def summ(v):
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": [float(x) for x in v]}


def load_validation(o: Path = O, view: Path = VIEW):
    """FT7k5 validation predictions + the view's validation consistency features (aligned, checked)."""
    f_pred = o / FT_RUN / "eval" / "sciq" / "val_predictions.csv"
    R = rows(f_pred)
    ids = [r["id"] for r in R]
    y = np.array([int(r["label"]) for r in R])
    n_answer = np.array([int(r["n_answer"]) for r in R])
    P = np.array([[float(r[f"p_seed{s}"]) for r in R] for s in SEEDS])
    split = json.load(open(view / "split.json"))
    assert sorted(ids) == sorted(split["val"]) and len(ids) == len(set(ids)), "FT7k5 validation ids != the view's validation split"
    fz = json.load(open(view / "labels" / "fuzzy.json"))["labels"]
    assert all(int(fz[i]) == int(t) for i, t in zip(ids, y)), "FT7k5 validation labels != the view's fuzzy labels"
    f_cons = view / "plus" / "consistency.json"
    rec = json.load(open(f_cons))
    cons = rec["consistency"]
    assert rec.get("ids_scope") == "val" and set(cons) == set(ids), "validation consistency.json must hold exactly the validation ids"
    return {"ids": ids, "y": y, "n_answer": n_answer, "P": P, "cons": cons, "settings": rec["settings"],
            "files": {"ft_val_predictions": str(f_pred.relative_to(ROOT)) if f_pred.is_relative_to(ROOT) else str(f_pred),
                      "val_consistency": str(f_cons.relative_to(ROOT)) if f_cons.is_relative_to(ROOT) else str(f_cons)},
            "sha256": {"ft_val_predictions": sha(f_pred), "val_consistency": sha(f_cons)}}


def settings_check(settings: dict, fresh: Path = FRESH) -> dict:
    """The validation samples must use EXACTLY the settings of the first fresh set's own samples (its consistency.json,
    13 Nov) and of plus_short.yaml; batch_questions (throughput, per-call seed) is the only accepted difference (§18.2)."""
    from src.plus.sampling import sampling_settings
    from src.utils.config import load_config
    want = sampling_settings(load_config(str(CFG), "sciq"))
    fr = json.load(open(fresh / "plus" / "consistency.json"))
    fset = fr["settings"]
    keys = set(want) | set(fset) | set(settings)
    diff = {k: {"validation": settings.get(k), "config": want.get(k), "fresh_13nov": fset.get(k)} for k in sorted(keys)
            if k != "batch_questions" and not (settings.get(k) == want.get(k) == fset.get(k))}
    if fr.get("features") != FEATURES:
        diff["features"] = {"fresh_13nov": fr.get("features"), "code": FEATURES}
    return {"config_settings": want, "fresh_13nov_settings": fset, "validation_settings": settings,
            "differences_except_batch_questions": diff}


def build(v: dict) -> dict:
    y, ids, cons = v["y"], v["ids"], v["cons"]
    models = {"FT7k5+CONS": {}, "CONS": None}
    val = {"FT7k5": {"auroc": [], "thr": [], "cv5": []}, "FT7k5+CONS": {"auroc": [], "thr": [], "cv5": []},
           "CONS": {"auroc": [], "thr": [], "cv5": []}}
    for k, s in enumerate(SEEDS[: len(v["P"])]):
        p = v["P"][k]
        val["FT7k5"]["auroc"].append(roc_auc_score(y, p)); val["FT7k5"]["thr"].append(val_thresholds(y, p)["max_f1"])
        X = design(p, cons, ids)
        m = fit_lr(X, y)
        e = apply_lr(m, X)
        models["FT7k5+CONS"][f"seed{s}"] = m
        val["FT7k5+CONS"]["auroc"].append(roc_auc_score(y, e)); val["FT7k5+CONS"]["thr"].append(val_thresholds(y, e)["max_f1"])
        val["FT7k5+CONS"]["cv5"].append(cv_auroc(X, y))
    Xc = design(None, cons, ids)
    mc = fit_lr(Xc, y); ec = apply_lr(mc, Xc)
    models["CONS"] = mc
    val["CONS"] = {"auroc": [roc_auc_score(y, ec)], "thr": [val_thresholds(y, ec)["max_f1"]], "cv5": [cv_auroc(Xc, y)]}
    out = {k: {"val_auroc_in_sample": summ(d["auroc"]), "val_maxf1_thresholds": [float(t) for t in d["thr"]],
               **({"val_auroc_cv5_descriptive": summ(d["cv5"])} if d["cv5"] else {})} for k, d in val.items()}
    feat = {f: float(roc_auc_score(y, Xc[:, j])) for j, f in enumerate(FEATURES)}
    feat["length_only (n_answer)"] = float(roc_auc_score(y, v["n_answer"]))
    return {"models": models, "validation": out, "feature_val_auroc_descriptive": feat}


def guards(o: Path = O, fresh: Path = FRESH, out_md: Path = OUT_MD, out_json: Path = OUT_JSON) -> list[str]:
    bad = []
    if (o / FT_RUN / "eval" / "sciq_fresh").exists():
        bad.append(f"{o / FT_RUN / 'eval' / 'sciq_fresh'} exists: FT7k5 was already scored on the first sealed set")
    if (fresh / "features").exists() and any((fresh / "features").glob("*.pt")):
        bad.append(f"{fresh / 'features'} holds features: the declaration must come before the re-extraction")
    for f in (out_md, out_json):
        if f.exists():
            bad.append(f"{f} exists (written once)")
    return bad


def protocol_check() -> dict:
    from src.plus import protocol as P
    rec = P.seal_record("sciq")
    line = f"UNSEAL sciq {rec['ids_sha256'][:16]}"
    return {"unseal_line": line, "file": "docs/final_config_plus.md", "line_present": P.unsealed("sciq", "fresh"),
            "matches_declared": line == UNSEAL, "n_ids": len(rec["ids"])}


def markdown(rec: dict) -> str:
    V = rec["validation"]
    L = [f"# A19 final configuration (SciQ consistency; first SciQ sealed set), written {rec['written']}", "",
         "Declared in docs/beat_plan.md §18 (2026-11-20 20:49 IST), §18.1 (20:57) and §18.2 (21:04; FT7k5 input = logit(p),",
         "p clipped to [1e-6, 1 - 1e-6]), all before any code change or result. Written by",
         "scripts/make_final_config_a19.py from VALIDATION data only (the 1,000 A17 validation answers), before the first",
         "SciQ sealed set was touched for A19. fresh_a17 is CLOSED and is not read.", "",
         "## Protocol", "",
         f"- Sealed set: docs/fresh_test_ids/sciq.json ({rec['protocol']['n_ids']} questions), opened 13 Nov by the EXISTING line "
         f"`{rec['protocol']['unseal_line']}` in docs/final_config_plus.md (present: {rec['protocol']['line_present']}).",
         "- No new UNSEAL line is needed; this file fixes the A19 configurations and their fitted models before scoring.",
         "- Each configuration below is scored ONCE (scripts/final_tables_a19.py); every result is reported.", "",
         "## Configurations", "",
         f"- **(i) FT7k5** = a18_ft_g40k_7k5, eval_fresh with `{FT_OV}`.",
         "- **(ii) FT7k5+CONS**: per seed, logistic regression on [logit(FT7k5 seed-s score), " + ", ".join(FEATURES) + "];",
         "  inputs standardised with validation mean / population std; sklearn defaults (L2, C=1), max_iter=1000; fitted on",
         "  validation only; F1 threshold = validation max-F1. Coefficients in final_config_a19.json (applied, never refit).",
         "- **(iii) CONS** (descriptive): the same recipe on the 5 consistency features alone (one model).", "",
         "## Claims (fixed in §18)", "",
         "- \"Consistency helps\" = 95% CI of (FT7k5+CONS − FT7k5) > 0 (paired question bootstrap, 1,000 draws, seed 0).",
         "- Paired differences against every 13 Nov SciQ configuration on the same set (their saved predictions).",
         "- Secondary: AUROC on the user's 50 blind human labels (D4). The paper's 0.9086 is compared descriptively.", "",
         "## Consistency settings", "",
         f"- Validation samples: {json.dumps(rec['settings_check']['validation_settings'])}",
         f"- First fresh set's samples (13 Nov): {json.dumps(rec['settings_check']['fresh_13nov_settings'])}",
         f"- Differences (validation vs fresh 13 Nov vs plus_short.yaml) other than batch_questions: {rec['settings_check']['differences_except_batch_questions'] or 'none'}",
         "", "## Validation (A17 validation set, 1,000 answers; fuzzy labels)", "",
         "| Configuration | Val AUROC (in-sample for the LR) | 5-fold CV inside validation (descriptive) |", "|---|---|---|"]
    for k, e in V.items():
        a = e["val_auroc_in_sample"]; c = e.get("val_auroc_cv5_descriptive")
        L.append(f"| {k} | {a['mean']:.4f} ± {a['std']:.4f} | " + (f"{c['mean']:.4f} ± {c['std']:.4f}" if c else "–") + " |")
    L += ["", "Single features on validation (descriptive AUROC, raw orientation): "
          + ", ".join(f"{k} {v:.3f}" for k, v in rec["feature_val_auroc_descriptive"].items()), ""]
    return "\n".join(L) + "\n"


def make(o: Path = O, view: Path = VIEW, fresh: Path = FRESH) -> dict:
    v = load_validation(o, view)
    b = build(v)
    return {"written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "declared_in": "docs/beat_plan.md §18 (2026-11-20 20:49 IST), §18.1 (20:57), §18.2 amendment (21:04: logit(p))",
            "first_fresh_set": "docs/fresh_test_ids/sciq.json (cache mistral-7b-instruct__short_fresh/sciq)",
            "configs": {"FT7k5": {"kind": "t", "run": FT_RUN, "overrides": FT_OV},
                        "FT7k5+CONS": {"kind": "c", "inputs": ["logit(FT7k5 p_seed{s})"] + FEATURES},
                        "CONS": {"kind": "c", "inputs": FEATURES, "descriptive": True}},
            "lr_recipe": "standardise with validation mean/population std; LogisticRegression(max_iter=1000), else sklearn defaults",
            "claims": {"consistency_helps": "95% CI of (FT7k5+CONS - FT7k5) AUROC > 0", "paper": PAPER},
            "n_val": len(v["y"]), "val_pos_rate": float(v["y"].mean()), "inputs": {**v["files"], "sha256": v["sha256"]},
            "settings_check": settings_check(v["settings"], fresh), **b}


def selftest():
    rng = np.random.default_rng(0)
    fails = []

    def check(name, ok):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            fails.append(name)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    ids = [f"q{i}" for i in range(n)]
    cons = {i: {"c_agree": float(1 - 0.4 * t + rng.normal(0, .2)), "c_rouge": float(rng.random()), "c_entropy": float(t + rng.normal(0, .5)),
                "c_nclusters": float(rng.random()), "c_pair_rouge": 0.5} for i, t in zip(ids, y)}   # constant column: sd 0 -> 1
    p = 1 / (1 + np.exp(-(1.2 * y + rng.normal(0, 1, n) - 0.5)))
    X = design(p, cons, ids)
    m = fit_lr(X, y)
    mu, sd = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1)
    ref = LogisticRegression(max_iter=1000).fit((X - mu) / sd, y).predict_proba((X - mu) / sd)[:, 1]
    check("apply_lr(stored coefficients) == sklearn predict_proba of the same fit", np.allclose(apply_lr(m, X), ref, atol=1e-12))
    check("fit is deterministic", fit_lr(X, y) == m)
    check("constant feature: sd set to 1, no NaN", m["sd"][-1] == 1.0 and np.all(np.isfinite(apply_lr(m, X))))
    check("design = [logit(p), 5 features]; consistency-only = 5 columns", X.shape == (n, 6) and design(None, cons, ids).shape == (n, 5)
          and np.allclose(X[:, 0], np.log(p / (1 - p))))
    check("cv_auroc runs (descriptive)", 0.5 < cv_auroc(X, y) <= 1.0)
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); (t / "o" / FT_RUN / "eval" / "sciq_fresh").mkdir(parents=True); (t / "f" / "features").mkdir(parents=True)
        g1 = guards(t / "o", t / "f", t / "a.md", t / "a.json")
        (t / "o" / FT_RUN / "eval" / "sciq_fresh").rmdir(); (t / "f" / "features" / "x.pt").write_bytes(b"")
        g2 = guards(t / "o", t / "f", t / "a.md", t / "a.json")
        (t / "f" / "features" / "x.pt").unlink(); (t / "a.md").write_text("x")
        g3 = guards(t / "o", t / "f", t / "a.md", t / "a.json")
        (t / "a.md").unlink()
        g4 = guards(t / "o", t / "f", t / "a.md", t / "a.json")
    check("refuses after FT7k5 fresh scoring / after re-extraction / on overwrite; passes when clean",
          len(g1) == 1 and len(g2) == 1 and len(g3) == 1 and g4 == [])
    print(f"selftest: {len(fails)} failure(s)")
    sys.exit(1 if fails else 0)


def main(argv=None, o: Path | None = None, view: Path | None = None, fresh: Path | None = None,
         out_md: Path | None = None, out_json: Path | None = None):
    argv = sys.argv[1:] if argv is None else argv
    o, view, fresh = o or O, view or VIEW, fresh or FRESH
    out_md, out_json = out_md or OUT_MD, out_json or OUT_JSON
    if "--selftest" in argv:
        selftest()
    write = "--write" in argv
    if write:
        bad = guards(o, fresh, out_md, out_json)
        if bad:
            sys.exit("REFUSED: " + "; ".join(bad))
    pc = protocol_check()
    if not (pc["line_present"] and pc["matches_declared"]):
        sys.exit(f"REFUSED: the first SciQ sealed set's UNSEAL line is not as expected: {pc}")
    rec = make(o, view, fresh)
    rec["protocol"] = pc
    if rec["settings_check"]["differences_except_batch_questions"]:
        sys.exit(f"REFUSED: validation consistency settings differ from the 13 Nov settings: {rec['settings_check']}")
    for k, e in rec["validation"].items():
        a = e["val_auroc_in_sample"]
        c = e.get("val_auroc_cv5_descriptive")
        print(f"{k:11s} val AUROC {a['mean']:.4f} ± {a['std']:.4f}" + (f"   cv5 {c['mean']:.4f} ± {c['std']:.4f}" if c else ""))
    print("single features (val AUROC):", {k: round(v, 3) for k, v in rec["feature_val_auroc_descriptive"].items()})
    if not write:
        print("preview only (--write writes docs/final_config_a19.md/.json)")
        return
    out_json.write_text(json.dumps(rec, indent=1) + "\n")
    out_md.write_text(markdown(rec))
    print(f"wrote {out_md} and {out_json}")
    return rec


if __name__ == "__main__":
    main()
