"""§21.5 (2026-11-22): MLLM final tables on the sealed tests (CPU; saved predictions, job summaries and certainty signals only;
refits nothing). Writes docs/final_results_mllm.md and .json.

    python scripts/final_tables_mllm.py

Per LLM x dataset ("cell"; TriviaQA, SciQ, HaluEval sealed tests; TruthfulQA = the 5 CV fold tests, out-of-fold):
  * ONE set of bootstrap draws per cell (default_rng(0), 1,000 draws; TruthfulQA: questions resampled within each fold),
    used for EVERY method and arm of that cell (the cell records a hash of its draws);
  * AUROC = mean over groups (folds; one group otherwise) of the seed-mean AUROC, cross-checked against each scoring job;
  * F1 at each seed's validation max-F1 threshold (seed mean); length-only AUROC (n_answer, the sealed cache's signals);
    length-controlled AUROC = the scoring job's (validation length bins; TruthfulQA: fold mean);
  * (c) G − SAPLMA and G − R (full train): holds if the 95% CI lower end > 0;
  * (d) most-certain mean_logprob tercile (terciles of the cell's own signals; TruthfulQA pooled 817): G (full) AUROC vs
    certainty-only (−mean_logprob), difference, n, hallucination rate, CIs from the cell's draws restricted to the tercile;
    holds if G >= 0.65 and G >= certainty-only + 0.10 (B2 rule).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import val_thresholds  # noqa: E402
from src.plus.mllm import PREF  # noqa: E402

SEEDS, B = [0, 1, 2, 3, 4], 1000
RUN = {"G": "mllm_g", "R": "mllm_r"}
PROBE = {"SAPLMA": "saplma", "linear_mean": "linear_mean", "linear_last": "linear_last"}
DATASETS = ["triviaqa", "sciq", "halueval", "truthfulqa"]


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def q(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.quantile(a, .025)), float(np.quantile(a, .975))]


def load(out: Path, P: str, ds: str, m: str, arm: str, k: int | None) -> dict:
    f = "" if k is None else f"_f{k}"
    if m in RUN:
        d = out / P / ds / f"{RUN[m]}{arm}{f}" / "eval" / (ds if k is not None else f"{ds}_mllm")
        R = [rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
        ids = [r["id"] for r in R[0]]
        assert all([r["id"] for r in x] == ids for x in R)
        S = json.loads((d / "summary.json").read_text())
        return {"ids": ids, "y": np.array([int(r["label"]) for r in R[0]]),
                "P": np.array([[float(r["p"]) for r in x] for x in R]),
                "thr": [json.loads((d / f"seed{s}_metrics.json").read_text())["val_thresholds"]["max_f1"] for s in SEEDS],
                "lc": S["length_controlled_auroc"]["mean"], "job_auroc": S["test_auroc"]["mean"]}
    base = out / P / ds / f"mllm_probes{arm}{f}" / "plus_probes"
    R = rows(base / ("fresh" if k is not None else "mllm") / "test_predictions.csv")
    V = rows(base / "val_predictions.csv")
    vy = np.array([int(r["label"]) for r in V])
    pm = PROBE[m]
    S = json.loads((base / ("fresh" if k is not None else "mllm") / "summary_test.json").read_text())["methods"][pm]
    return {"ids": [r["id"] for r in R], "y": np.array([int(r["label"]) for r in R]),
            "P": np.array([[float(r[f"{pm}_seed{s}"]) for r in R] for s in SEEDS]),
            "thr": [val_thresholds(vy, np.array([float(r[f"{pm}_seed{s}"]) for r in V]))["max_f1"] for s in SEEDS],
            "lc": S["test_length_controlled_auroc"]["mean"], "job_auroc": S["test_auroc"]["mean"]}


def draws(sizes: list[int], seed: int = 0, n: int = B) -> list[list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [[rng.integers(0, s, s) for s in sizes] for _ in range(n)]


def draws_sha(D) -> str:
    h = hashlib.sha256()
    for d in D:
        for a in d:
            h.update(np.asarray(a, np.int64).tobytes())
    return h.hexdigest()[:16]


def stat_auc(G, D=None):
    """mean over groups of the seed-mean AUROC; G = list of (y, P) per group; D = one draw (list of index arrays) or None."""
    vals = []
    for g, (y, P) in enumerate(G):
        ii = np.arange(len(y)) if D is None else D[g]
        vals.append(np.mean([auc(y[ii], p[ii]) for p in P]))
    return float(np.mean(vals))


def stat_f1(G, thr, D=None):
    vals = []
    for g, (y, P) in enumerate(G):
        ii = np.arange(len(y)) if D is None else D[g]
        vals.append(np.mean([f1_score(y[ii], (p[ii] >= t).astype(int), zero_division=0) for p, t in zip(P, thr[g])]))
    return float(np.mean(vals))


def cell(out: Path, cache: Path, P: str, ds: str) -> dict:
    groups = list(range(5)) if ds == "truthfulqa" else [None]
    arms = ["", "400"] if ds in ("triviaqa", "sciq") else [""]
    data = {(m, a): [load(out, P, ds, m, a, k) for k in groups] for m in PREF for a in arms}
    ref = data[("G", "")]
    for key, gl in data.items():                     # align every method to G's question order, per group
        for g, x in enumerate(gl):
            pos = {i: j for j, i in enumerate(x["ids"])}
            assert set(pos) == set(ref[g]["ids"]), (P, ds, key)
            idx = np.array([pos[i] for i in ref[g]["ids"]])
            x["y"], x["P"], x["ids"] = x["y"][idx], x["P"][:, idx], ref[g]["ids"]
            assert np.array_equal(x["y"], ref[g]["y"]), (P, ds, key, "labels differ")
    sigf = cache / f"{P}__{'mllm' if ds == 'truthfulqa' else 'mllm_sealed'}" / ds / "plus" / "signals.json"
    sig = json.loads(sigf.read_text())["signals"]
    sizes = [len(x["ids"]) for x in ref]
    D = draws(sizes)
    res = {"n": int(sum(sizes)), "pos_rate": float(np.concatenate([x["y"] for x in ref]).mean()), "draws_sha16": draws_sha(D),
           "groups": len(groups), "methods": {}}
    bA = {}
    for (m, a), gl in data.items():
        G_ = [(x["y"], x["P"]) for x in gl]
        thr = [x["thr"] for x in gl]
        A = stat_auc(G_)
        job = float(np.mean([x["job_auroc"] for x in gl]))
        assert abs(A - job) < 1e-6, (P, ds, m, a, A, job)
        bA[(m, a)] = np.array([stat_auc(G_, d) for d in D])
        bF = np.array([stat_f1(G_, thr, d) for d in D])
        L = [(x["y"], np.array([[float(sig[i]["n_answer"]) for i in x["ids"]]])) for x in gl]
        res["methods"][f"{m}{' (400)' if a else ''}"] = {
            "auroc": A, "auroc_seed_std": float(np.mean([np.std([auc(x["y"], p) for p in x["P"]]) for x in gl])),
            "auroc_ci95": q(bA[(m, a)]), "f1_valthr": stat_f1(G_, thr), "f1_ci95": q(bF),
            "length_only_auroc": stat_auc(L), "length_only_ci95": q([stat_auc(L, d) for d in D]),
            "length_controlled_auroc": float(np.mean([x["lc"] for x in gl])), "draws_sha16": res["draws_sha16"]}
    res["claims"] = {}
    for other in ("SAPLMA", "R"):
        dlt = bA[("G", "")] - bA[(other, "")]
        ci = q(dlt)
        res["claims"][f"G - {other}"] = {"auroc_diff": res["methods"]["G"]["auroc"] - res["methods"][other]["auroc"],
                                         "ci95": ci, "holds": bool(ci[0] > 0)}
    # (d) most-certain tercile, pooled over groups
    ids = [i for x in ref for i in x["ids"]]
    off = np.cumsum([0] + sizes[:-1])
    y = np.concatenate([x["y"] for x in ref])
    Pg = np.concatenate([x["P"] for x in ref], axis=1)
    lp = np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in ids])
    ok = np.isfinite(lp)
    top = np.zeros(len(y), bool)
    top[ok] = np.digitize(lp[ok], np.quantile(lp[ok], [1 / 3, 2 / 3])) == 2

    def d_stats(ii):
        ii = ii[top[ii]]
        g = float(np.mean([auc(y[ii], p[ii]) for p in Pg]))
        c = auc(y[ii], -lp[ii])
        return g, c, g - c, float(y[ii].mean())
    full = d_stats(np.arange(len(y)))
    bs = np.array([d_stats(np.concatenate([off[gi] + d[gi] for gi in range(len(sizes))])) for d in D])
    res["confident_check"] = {"n_top_tercile": int(top.sum()), "pos_rate": full[3], "pos_rate_ci95": q(bs[:, 3]),
                              "G_auroc": full[0], "G_ci95": q(bs[:, 0]), "certainty_only_auroc": full[1],
                              "certainty_ci95": q(bs[:, 1]), "difference": full[2], "difference_ci95": q(bs[:, 2]),
                              "holds": bool(full[0] >= 0.65 and full[0] >= full[1] + 0.10)}
    return res


def f(x, ci=None):
    return f"{x:.4f}" + (f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "")


def markdown(res, fc) -> str:
    L = ["# MLLM final results (§21; sealed tests, each configuration scored once)", "",
         "AUROC = seed mean (TruthfulQA: fold mean, out-of-fold CV tests); 95% CIs from a paired question bootstrap (1,000 draws,",
         "seed 0), the same draws for every method of a cell. F1 at the validation max-F1 threshold. Rule 1 finals from",
         "docs/final_config_mllm.md.", ""]
    for P, cells in res.items():
        for ds, c in cells.items():
            fin = fc["results"][P][ds]["rule1"]["final"]
            L += [f"## {P} / {ds} (n {c['n']}, hallucination rate {c['pos_rate']:.3f}; Rule 1 final {fin})", "",
                  "| Method | AUROC | F1 @ val thr | length-only AUROC | length-controlled AUROC |", "|---|---|---|---|---|"]
            for m, e in c["methods"].items():
                L.append(f"| {m}{' (final)' if m == fin else ''} | {f(e['auroc'], e['auroc_ci95'])} | {f(e['f1_valthr'], e['f1_ci95'])} | "
                         f"{f(e['length_only_auroc'], e['length_only_ci95'])} | {e['length_controlled_auroc']:.4f} |")
            L += [""] + [f"- **{k}:** {v['auroc_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] → "
                         f"{'holds' if v['holds'] else 'does not hold'}" for k, v in c["claims"].items()]
            d = c["confident_check"]
            L += [f"- **Confident hallucinations (top mean_logprob tercile, n {d['n_top_tercile']}, rate {d['pos_rate']:.3f}):** "
                  f"G {f(d['G_auroc'], d['G_ci95'])} vs certainty-only {f(d['certainty_only_auroc'], d['certainty_ci95'])}; "
                  f"difference {f(d['difference'], d['difference_ci95'])} → {'holds' if d['holds'] else 'does not hold'}", ""]
    L += ["## Claims summary (§21.3)", "", "| LLM | dataset | G − SAPLMA | G − R | confident check |", "|---|---|---|---|---|"]
    for P, cells in res.items():
        for ds, c in cells.items():
            cl = c["claims"]
            L.append(f"| {P} | {ds} | {cl['G - SAPLMA']['auroc_diff']:+.4f} {'✓' if cl['G - SAPLMA']['holds'] else '✗'} | "
                     f"{cl['G - R']['auroc_diff']:+.4f} {'✓' if cl['G - R']['holds'] else '✗'} | {'✓' if c['confident_check']['holds'] else '✗'} |")
    return "\n".join(L) + "\n"


def main(argv=None, out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", fc_path: Path = ROOT / "docs" / "final_config_mllm.json",
         out_json: Path = ROOT / "docs" / "final_results_mllm.json", datasets=DATASETS):
    fc = json.loads(Path(fc_path).read_text())
    res = {P: {ds: cell(out, cache, P, ds) for ds in datasets} for P in fc["presets"]}
    out_json.write_text(json.dumps({"rules": __doc__, "final_config": str(fc_path), "results": res}, indent=1) + "\n")
    out_json.with_suffix(".md").write_text(markdown(res, fc))
    print(out_json.with_suffix(".md").read_text())
    return res


if __name__ == "__main__":
    main()
