"""§20.7 Part B (2026-11-22): certainty diagnostics. READ-ONLY, CPU only; existing scores / signals / labels; no sealed set is
opened (the TruthfulQA ZS out-of-fold predictions are A18's already-scored, published files; nothing calls the protocol).

    python scripts/check_certainty.py      # writes docs/check_certainty.md and .json; prints the B1 verdict and B2 PASS/FAIL

Files read (exactly these):
  TruthfulQA (817): outputs/mistral-7b-instruct/truthfulqa/a18_zs_g40k_f{0..4}/eval/truthfulqa/seed{0..4}_predictions.csv
                    cache/mistral-7b-instruct__short/truthfulqa/labels/bleurt_diff.json
                    cache/mistral-7b-instruct__short/truthfulqa/plus/signals.json
                    docs/final_results_a18_truthfulqa.json   (published ZS AUROC, reproduction check only)
  TriviaQA val (2,000): outputs/mistral-7b-instruct/triviaqa/a16_g40k/eval/triviaqa/val_predictions.csv
                    cache/mistral-7b-instruct__short_a16_40k/triviaqa/plus/signals.json
  SciQ val (1,000): outputs/mistral-7b-instruct/sciq/a18_ft_g40k_7k5/eval/sciq/val_predictions.csv
                    cache/mistral-7b-instruct__short_a17_7k5/sciq/plus/signals.json
Rules (docs/beat_plan.md §20.7, fixed before any number): ZS / G score = per-question mean over the 5 seeds; AUROCs with a
paired question bootstrap (1,000 draws, seed 0); "more certain" = AUROC(mean_logprob -> hallucination) > 0.5 with CI low > 0.5;
controlled AUROC = size-weighted mean of the within-tercile AUROCs (terciles from the full sample, fixed per question); (e)
residual of an OLS of the ZS score on [mean_logprob, min_logprob, mean_entropy, n_answer] (refitted in every draw).
Verdict: CERTAINTY if more certain AND (e) >= 0.50; else LENGTH if length-tercile controlled >= 0.50 and
mean_logprob-tercile controlled < 0.50; else UNCLEAR. B2: most-certain mean_logprob tercile; PASS if on both datasets
AnsGraph (mean of seed AUROCs) >= 0.65 and >= certainty-only (-mean_logprob) + 0.10.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs" / "mistral-7b-instruct"
C = ROOT / "cache"
SIG = ["mean_logprob", "min_logprob", "mean_entropy"]
B, SEED = 1000, 0
FILES = []


def rows(p):
    FILES.append(str(Path(p).relative_to(ROOT)))
    with open(p) as fh:
        return list(csv.DictReader(fh))


def jload(p):
    FILES.append(str(Path(p).relative_to(ROOT)))
    return json.load(open(p))


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def q(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.quantile(a, .025)), float(np.quantile(a, .975))] if len(a) else [float("nan")] * 2


def boot(n, stat, draws):
    return q([stat(ii) for ii in draws])


def draws_for(n):
    rng = np.random.default_rng(SEED)
    return [rng.integers(0, n, n) for _ in range(B)]


def terciles(x):
    e = np.quantile(x, [1 / 3, 2 / 3])
    return np.digitize(x, e)          # 0 = lowest third, 2 = highest


def controlled(y, s, g, ii=None):
    ii = np.arange(len(y)) if ii is None else ii
    num = den = 0.0
    for t in (0, 1, 2):
        m = ii[g[ii] == t]
        a = auc(y[m], s[m])
        if np.isfinite(a):
            num += a * len(m); den += len(m)
    return num / den if den else float("nan")


def load_tqa():
    lab = jload(C / "mistral-7b-instruct__short/truthfulqa/labels/bleurt_diff.json")["labels"]
    sig = jload(C / "mistral-7b-instruct__short/truthfulqa/plus/signals.json")["signals"]
    ids, P, fold_auc, yl = [], [], [], []
    for k in range(5):
        R = [rows(O / f"truthfulqa/a18_zs_g40k_f{k}/eval/truthfulqa/seed{s}_predictions.csv") for s in range(5)]
        fid = [r["id"] for r in R[0]]
        assert all([r["id"] for r in x] == fid for x in R)
        y = np.array([int(r["label"]) for r in R[0]])
        assert all(int(lab[i]) == int(v) for i, v in zip(fid, y)), "prediction labels != bleurt_diff labels"
        Pk = np.array([[float(r["p"]) for r in x] for x in R])
        fold_auc.append(np.mean([auc(y, p) for p in Pk]))
        ids += fid; P.append(Pk); yl.append(y)
    assert len(ids) == len(set(ids)) == 817
    return ids, np.concatenate(yl), np.concatenate(P, 1).mean(0), sig, float(np.mean(fold_auc))


def load_val(pred, sigf):
    R = rows(pred)
    ids = [r["id"] for r in R]
    y = np.array([int(r["label"]) for r in R])
    seeds = sorted(int(k[6:]) for k in R[0] if k.startswith("p_seed"))
    P = np.array([[float(r[f"p_seed{s}"]) for r in R] for s in seeds])
    return ids, y, P, jload(sigf)["signals"]


def sigmat(ids, sig):
    X = {k: np.array([np.nan if sig[i].get(k) is None else float(sig[i][k]) for i in ids]) for k in SIG}
    X["length"] = np.array([float(sig[i]["n_answer"]) for i in ids])
    return X


def signal_aucs(y, X, draws):
    out = {}
    for k, x in X.items():
        a = auc(y, x)
        out[k] = {"auroc": a, "ci95": boot(len(y), lambda ii: auc(y[ii], x[ii]), draws),
                  "direction": ("higher in hallucinations" if a > 0.5 else "lower in hallucinations")}
    lp = out["mean_logprob"]
    out["hallucinations_more_certain"] = bool(lp["auroc"] > 0.5 and lp["ci95"][0] > 0.5)
    return out


def spear(z, X, draws):
    return {k: {"rho": float(spearmanr(z, x).correlation),
                "ci95": boot(len(z), lambda ii: spearmanr(z[ii], x[ii]).correlation, draws)} for k, x in X.items()}


def tercile_block(y, z, x, draws):
    g = terciles(x)
    res = {"terciles": [], "controlled": controlled(y, z, g), "controlled_ci95": boot(len(y), lambda ii: controlled(y, z, g, ii), draws)}
    for t in (0, 1, 2):
        m = np.where(g == t)[0]
        res["terciles"].append({"tercile": ["low", "mid", "high"][t], "n": int(len(m)), "pos_rate": float(y[m].mean()),
                                "zs_auroc": auc(y[m], z[m]),
                                "ci95": boot(len(m), lambda ii: auc(y[m][ii], z[m][ii]), draws_for(len(m)))})
    return res


def residual_auc(y, z, X, ii=None):
    ii = np.arange(len(y)) if ii is None else ii
    A = np.column_stack([np.ones(len(ii))] + [X[k][ii] for k in SIG + ["length"]])
    beta, *_ = np.linalg.lstsq(A, z[ii], rcond=None)
    return auc(y[ii], z[ii] - A @ beta)


def b1():
    ids, y, z, sig, fold_mean = load_tqa()
    pub = jload(ROOT / "docs/final_results_a18_truthfulqa.json")["table"]["A18 ZS (G40k zero-shot)"]["auroc"]
    X = sigmat(ids, sig)
    ok = np.all([np.isfinite(v) for v in X.values()], axis=0)
    ids = [i for i, o in zip(ids, ok) if o]; y, z = y[ok], z[ok]; X = {k: v[ok] for k, v in X.items()}
    D = draws_for(len(y))
    tv_ids, tv_y, tv_P, tv_sig = load_val(O / "triviaqa/a16_g40k/eval/triviaqa/val_predictions.csv",
                                          C / "mistral-7b-instruct__short_a16_40k/triviaqa/plus/signals.json")
    TX = sigmat(tv_ids, tv_sig)
    tok = np.all([np.isfinite(v) for v in TX.values()], axis=0)
    tv_y, tz = tv_y[tok], tv_P.mean(0)[tok]; TX = {k: v[tok] for k, v in TX.items()}
    TD = draws_for(len(tv_y))
    res = {"n_truthfulqa": int(len(y)), "n_dropped_missing_signals": int((~ok).sum()), "pos_rate": float(y.mean()),
           "zs_auroc_pooled_seedmean_score": auc(y, z), "zs_auroc_ci95": boot(len(y), lambda ii: auc(y[ii], z[ii]), D),
           "zs_fold_mean_auroc_reproduced": fold_mean, "zs_fold_mean_auroc_published": pub,
           "a_truthfulqa_signal_aurocs": signal_aucs(y, X, D),
           "b_triviaqa_val_signal_aurocs": {**signal_aucs(tv_y, TX, TD), "n": int(len(tv_y)), "pos_rate": float(tv_y.mean()),
                                            "g40k_val_auroc": auc(tv_y, tz)},
           "c_spearman_zs_vs_signals": {"truthfulqa": spear(z, X, D), "triviaqa_val_g40k": spear(tz, TX, TD)},
           "d_zs_within_terciles": {"mean_logprob": tercile_block(y, z, X["mean_logprob"], D),
                                    "mean_entropy": tercile_block(y, z, X["mean_entropy"], D),
                                    "length": tercile_block(y, z, X["length"], D)},
           "e_residual_auroc": residual_auc(y, z, X),
           "e_residual_ci95": boot(len(y), lambda ii: residual_auc(y, z, X, ii), D)}
    more = res["a_truthfulqa_signal_aurocs"]["hallucinations_more_certain"]
    cl_len = res["d_zs_within_terciles"]["length"]["controlled"]
    cl_cert = res["d_zs_within_terciles"]["mean_logprob"]["controlled"]
    if more and res["e_residual_auroc"] >= 0.50:
        v = "CERTAINTY"
    elif cl_len >= 0.50 and cl_cert < 0.50:
        v = "LENGTH"
    else:
        v = "UNCLEAR"
    res["verdict"] = v
    res["verdict_inputs"] = {"hallucinations_more_certain": more, "e_residual_auroc": res["e_residual_auroc"],
                             "length_controlled": cl_len, "certainty_controlled": cl_cert}
    return res


def b2_one(pred, sigf):
    ids, y, P, sig = load_val(pred, sigf)
    lp = np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in ids])
    ok = np.isfinite(lp)
    g = terciles(lp[ok])
    m = np.where(ok)[0][g == 2]                       # most certain = highest mean log-prob
    ym, Pm, cm = y[m], P[:, m], -lp[m]
    D = draws_for(len(m))
    ag = float(np.mean([auc(ym, p) for p in Pm]))
    ce = auc(ym, cm)
    return {"n_val": int(len(y)), "n_top_tercile": int(len(m)), "pos_rate": float(ym.mean()),
            "pos_rate_ci95": boot(len(m), lambda ii: ym[ii].mean(), D), "mean_logprob_cut": float(lp[m].min()),
            "ansgraph_auroc": ag, "ansgraph_ci95": boot(len(m), lambda ii: float(np.nanmean([auc(ym[ii], p[ii]) for p in Pm])), D),
            "certainty_only_auroc": ce, "certainty_only_ci95": boot(len(m), lambda ii: auc(ym[ii], cm[ii]), D),
            "difference": ag - ce, "difference_ci95": boot(len(m), lambda ii: float(np.nanmean([auc(ym[ii], p[ii]) for p in Pm])) - auc(ym[ii], cm[ii]), D),
            "all_val_ansgraph_auroc": float(np.mean([auc(y, p) for p in P])),
            "pass": bool(ag >= 0.65 and ag >= ce + 0.10)}


def b2():
    r = {"triviaqa_val_G40k": b2_one(O / "triviaqa/a16_g40k/eval/triviaqa/val_predictions.csv",
                                     C / "mistral-7b-instruct__short_a16_40k/triviaqa/plus/signals.json"),
         "sciq_val_FT7k5": b2_one(O / "sciq/a18_ft_g40k_7k5/eval/sciq/val_predictions.csv",
                                  C / "mistral-7b-instruct__short_a17_7k5/sciq/plus/signals.json")}
    r["verdict"] = "PASS" if all(v["pass"] for v in r.values()) else "FAIL"
    return r


def f(a, ci=None):
    return f"{a:.4f}" + (f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "")


def markdown(r1, r2) -> str:
    L = ["# Certainty diagnostics (§20.7 Part B; read-only, CPU, existing files only)", "",
         f"**B1 verdict: {r1['verdict']}** · **B2: {r2['verdict']}**", "",
         "## Files read", *[f"- `{x}`" for x in sorted(set(FILES))], "",
         "## B1. TruthfulQA inversion (A18 ZS = G40k zero-shot, out-of-fold, 817 questions)",
         f"- n = {r1['n_truthfulqa']} (dropped for missing signals: {r1['n_dropped_missing_signals']}); hallucination rate "
         f"{r1['pos_rate']:.3f}. ZS fold-mean AUROC reproduced {r1['zs_fold_mean_auroc_reproduced']:.4f} "
         f"(published {r1['zs_fold_mean_auroc_published']:.4f}); pooled AUROC of the seed-mean score "
         f"{f(r1['zs_auroc_pooled_seedmean_score'], r1['zs_auroc_ci95'])}.", "",
         "### (a, b) AUROC of each signal for predicting hallucination (> 0.5: the signal is higher in hallucinations)", "",
         "| Signal | TruthfulQA | direction | TriviaQA val | direction |", "|---|---|---|---|---|"]
    A, Bv = r1["a_truthfulqa_signal_aurocs"], r1["b_triviaqa_val_signal_aurocs"]
    for k in SIG + ["length"]:
        L.append(f"| {k} | {f(A[k]['auroc'], A[k]['ci95'])} | {A[k]['direction']} | {f(Bv[k]['auroc'], Bv[k]['ci95'])} | {Bv[k]['direction']} |")
    L += ["", f"Hallucinations MORE certain on TruthfulQA (rule: mean_logprob AUROC > 0.5 with CI low > 0.5): "
              f"**{A['hallucinations_more_certain']}**; on TriviaQA val: {Bv['hallucinations_more_certain']} "
              f"(TriviaQA val n = {Bv['n']}, rate {Bv['pos_rate']:.3f}, G40k val AUROC {Bv['g40k_val_auroc']:.4f}).", "",
          "### (c) Spearman correlation of the ZS / G40k score with each signal", "",
          "| Signal | TruthfulQA (ZS) | TriviaQA val (G40k) |", "|---|---|---|"]
    S = r1["c_spearman_zs_vs_signals"]
    for k in SIG + ["length"]:
        L.append(f"| {k} | {f(S['truthfulqa'][k]['rho'], S['truthfulqa'][k]['ci95'])} | "
                 f"{f(S['triviaqa_val_g40k'][k]['rho'], S['triviaqa_val_g40k'][k]['ci95'])} |")
    L += ["", "### (d) ZS AUROC within terciles (TruthfulQA)", "", "| Stratifier | low | mid | high | controlled (size-weighted) |", "|---|---|---|---|---|"]
    for k, v in r1["d_zs_within_terciles"].items():
        L.append(f"| {k} | " + " | ".join(f"{f(t['zs_auroc'], t['ci95'])} (n {t['n']}, rate {t['pos_rate']:.2f})" for t in v["terciles"])
                 + f" | {f(v['controlled'], v['controlled_ci95'])} |")
    L += ["", f"### (e) ZS AUROC of the residual after OLS on [mean_logprob, min_logprob, mean_entropy, length]: "
              f"{f(r1['e_residual_auroc'], r1['e_residual_ci95'])}", "",
          f"**Verdict {r1['verdict']}** (rules §20.7): {r1['verdict_inputs']}", "",
          "## B2. Signal among confident answers (validation only; most-certain mean_logprob tercile)", "",
          "| Dataset (scores) | n top tercile | hallucination rate | AnsGraph AUROC | certainty-only AUROC | difference | PASS |",
          "|---|---|---|---|---|---|---|"]
    for k, v in r2.items():
        if k == "verdict":
            continue
        L.append(f"| {k} | {v['n_top_tercile']} of {v['n_val']} | {f(v['pos_rate'], v['pos_rate_ci95'])} | "
                 f"{f(v['ansgraph_auroc'], v['ansgraph_ci95'])} | {f(v['certainty_only_auroc'], v['certainty_only_ci95'])} | "
                 f"{f(v['difference'], v['difference_ci95'])} | {v['pass']} |")
    L += ["", f"**B2 {r2['verdict']}** (rule: on both datasets AnsGraph ≥ 0.65 AND ≥ certainty-only + 0.10, point estimates)."]
    return "\n".join(L) + "\n"


def main():
    r1, r2 = b1(), b2()
    out = {"rules": __doc__, "files_read": sorted(set(FILES)), "B1": r1, "B2": r2}
    (ROOT / "docs" / "check_certainty.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / "docs" / "check_certainty.md").write_text(markdown(r1, r2))
    print(f"B1 verdict: {r1['verdict']}  {r1['verdict_inputs']}")
    print(f"B2: {r2['verdict']}  " + "; ".join(f"{k}: AnsGraph {v['ansgraph_auroc']:.4f} vs certainty {v['certainty_only_auroc']:.4f}"
                                              for k, v in r2.items() if k != "verdict"))


if __name__ == "__main__":
    sys.exit(main())
