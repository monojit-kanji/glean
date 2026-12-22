"""§25.4 / §25.5 (2026-11-24): CWSE-comparison table (CPU; saved sealed-test predictions and signals only; refits nothing).
Writes docs/cwse_comparison.md and .json.

    python scripts/cwse_table.py

Per dataset (SQuAD, NQ-Open, SVAMP; llama2-7b-chat) and method (G, SAPLMA, linear_mean, linear_last, certainty-only =
−mean token log-probability):
  (a) AUROC on the full sealed test: seed mean ± std, paired question bootstrap 95% CI (1,000 draws, seed 0, the SAME draws for
      every method of a dataset; scripts/final_tables_mllm.draws), cross-checked against each scoring job;
  (b) CWSE-style: SQuAD / NQ-Open mean ± std over 3 random 400-question subsets (subset s = sorted test ids,
      default_rng(s).choice(n, 400, no replacement), s = 0, 1, 2; seed-mean AUROC per subset); SVAMP all 300;
  (c) length-only AUROC (answer tokens); (d) hallucination rate.
Claims: C1 G (b) > the CWSE value reported for Llama-2 7B (indicative only); C2 G − SAPLMA > 0 with the 95% CI lower end > 0.
TriviaQA rows: §20 (1.2k train; docs/final_results_mllm.json) and §22 (5k; docs/final_results_mllm5k.json), labelled; no claim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables_mllm as FT  # noqa: E402

P = "llama2-7b-chat"
DATASETS = ["squad", "nq_open", "svamp"]
CWSE = {"triviaqa": 0.783, "squad": 0.748, "nq_open": 0.722, "svamp": 0.843}
PROBES = {"SAPLMA": "saplma", "linear_mean": "linear_mean", "linear_last": "linear_last"}
SEEDS = [0, 1, 2, 3, 4]
NSUB, KSUB = 400, 3


def load(out: Path, cache: Path, ds: str) -> dict:
    d = out / P / ds / "cwse_g" / "eval" / f"{ds}_cwse"
    R = [FT.rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
    ids = [r["id"] for r in R[0]]
    assert all([r["id"] for r in x] == ids for x in R)
    y = np.array([int(r["label"]) for r in R[0]])
    M = {"G": {"P": np.array([[float(r["p"]) for r in x] for x in R]),
               "job": json.loads((d / "summary.json").read_text())["test_auroc"]["mean"]}}
    pb = out / P / ds / "cwse_probes" / "plus_probes" / "cwse"
    T = FT.rows(pb / "test_predictions.csv")
    pos = {r["id"]: j for j, r in enumerate(T)}
    assert set(pos) == set(ids), ds
    T = [T[pos[i]] for i in ids]
    assert [int(r["label"]) for r in T] == list(y), (ds, "labels differ")
    S = json.loads((pb / "summary_test.json").read_text())["methods"]
    for m, k in PROBES.items():
        M[m] = {"P": np.array([[float(r[f"{k}_seed{s}"]) for r in T] for s in SEEDS]), "job": S[k]["test_auroc"]["mean"]}
    sig = json.loads((cache / f"{P}__cwse_sealed" / ds / "plus" / "signals.json").read_text())["signals"]
    lp = np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in ids])
    M["certainty-only"] = {"P": np.nan_to_num(-lp, nan=np.nanmax(-lp))[None, :], "job": None}
    return {"ids": ids, "y": y, "M": M, "len": np.array([float(sig[i]["n_answer"]) for i in ids])[None, :]}


def subsets(ids: list[str], ds: str) -> list[np.ndarray]:
    order = np.argsort(np.array(ids))                     # positions of the sorted test ids
    if ds == "svamp":
        return [np.arange(len(ids))]
    return [order[np.random.default_rng(s).choice(len(ids), NSUB, replace=False)] for s in range(KSUB)]


def cell(out: Path, cache: Path, ds: str) -> dict:
    L = load(out, cache, ds)
    y, n = L["y"], len(L["ids"])
    D = FT.draws([n])
    subs = subsets(L["ids"], ds)
    res = {"n": n, "hallucination_rate": float(y.mean()), "draws_sha16": FT.draws_sha(D), "methods": {}, "claims": {}}
    boot = {}
    for m, x in L["M"].items():
        Pm = x["P"]
        A = FT.stat_auc([(y, Pm)])
        if x["job"] is not None:
            assert abs(A - x["job"]) < 1e-6, (ds, m, A, x["job"])
        boot[m] = np.array([FT.stat_auc([(y, Pm)], d) for d in D])
        sb = [float(np.mean([FT.auc(y[ii], p[ii]) for p in Pm])) for ii in subs]
        res["methods"][m] = {"auroc": A, "auroc_seed_std": float(np.std([FT.auc(y, p) for p in Pm])), "auroc_ci95": FT.q(boot[m]),
                             "cwse_style_auroc": float(np.mean(sb)), "cwse_style_std": float(np.std(sb)), "cwse_style_subsets": sb,
                             "n_seeds": int(Pm.shape[0])}
    res["length_only_auroc"] = FT.stat_auc([(y, L["len"])])
    res["length_only_ci95"] = FT.q([FT.stat_auc([(y, L["len"])], d) for d in D])
    g = res["methods"]["G"]
    res["claims"]["C1"] = {"G_cwse_style": g["cwse_style_auroc"], "cwse_reported": CWSE[ds], "holds": bool(g["cwse_style_auroc"] > CWSE[ds]),
                           "note": "indicative: reported CWSE value, different questions / labels / decoding"}
    dl = boot["G"] - boot["SAPLMA"]
    ci = FT.q(dl)
    res["claims"]["C2"] = {"G_minus_SAPLMA": g["auroc"] - res["methods"]["SAPLMA"]["auroc"], "ci95": ci, "holds": bool(ci[0] > 0)}
    return res


def trivia_rows(docs: Path) -> dict:
    out = {}
    try:
        r = json.loads((docs / "final_results_mllm.json").read_text())["results"][P]["triviaqa"]
        out["§20 (1.2k train)"] = {"n": r["n"], "hallucination_rate": r["pos_rate"],
                                                    "methods": {m: {"auroc": e["auroc"], "auroc_ci95": e["auroc_ci95"]}
                                                                for m, e in r["methods"].items() if "(400)" not in m},
                                                    "length_only_auroc": r["methods"]["G"]["length_only_auroc"]}
    except (FileNotFoundError, KeyError):
        pass
    try:
        r = json.loads((docs / "final_results_mllm5k.json").read_text())["results"]["trivia5k"][P]
        out["§22 (5k train)"] = {"n": r["n"], "methods": {m.replace("5k", ""): {"auroc": e["auroc"], "auroc_ci95": e["auroc_ci95"]}
                                                                          for m, e in r["methods"].items()}}
    except (FileNotFoundError, KeyError):
        pass
    return out


def f(x, ci=None):
    return "–" if x is None else f"{x:.4f}" + (f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "")


def markdown(res: dict, tri: dict) -> str:
    L = ["# §25 CWSE comparison: G (GLEAN) and baselines on SQuAD, NQ-Open, SVAMP (llama2-7b-chat; sealed tests, scored once)", "",
         "§20 decoding (T 0.6, top-k 50, top-p 0.9); labels fixed in beat_plan.md §25 (SQuAD / NQ-Open: the TriviaQA fuzzy_match function vs all gold answers;",
         "SVAMP: first number, |pred − gold| < 1e-6). (a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0];",
         "(b) CWSE-style: mean ± std over 3 random 400-question subsets (SVAMP: all 300). CWSE values are REPORTED by Wang, Liao &",
         "Zhang (2026) for LLaMA-2 7B on other questions with entailment labels: C1 is indicative, not a controlled comparison.", ""]
    for ds, c in res.items():
        L += [f"## {ds} (n {c['n']}; hallucination rate {c['hallucination_rate']:.3f}; length-only AUROC "
              f"{f(c['length_only_auroc'], c['length_only_ci95'])}; CWSE reported {CWSE[ds]:.3f})", "",
              "| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC |", "|---|---|---|"]
        for m, e in c["methods"].items():
            L.append(f"| {m} | {e['auroc']:.4f} ± {e['auroc_seed_std']:.4f} [{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] | "
                     f"{e['cwse_style_auroc']:.4f} ± {e['cwse_style_std']:.4f} |")
        c1, c2 = c["claims"]["C1"], c["claims"]["C2"]
        L += ["", f"- **C1** G (b) {c1['G_cwse_style']:.4f} vs CWSE {c1['cwse_reported']:.3f} → {'holds' if c1['holds'] else 'does not hold'} (indicative)",
              f"- **C2** G − SAPLMA {c2['G_minus_SAPLMA']:+.4f} [{c2['ci95'][0]:+.4f}, {c2['ci95'][1]:+.4f}] → {'holds' if c2['holds'] else 'does not hold'}", ""]
    L += ["## TriviaQA (not rerun; earlier results, labelled; CWSE reported 0.783; no claim)", "",
          "| Source | G | SAPLMA | linear_mean | linear_last |", "|---|---|---|---|---|"]
    for k, r in tri.items():
        L.append(f"| {k} | " + " | ".join(f(r['methods'][m]['auroc'], r['methods'][m]['auroc_ci95']) if m in r["methods"] else "–"
                                          for m in ("G", "SAPLMA", "linear_mean", "linear_last")) + " |")
    L += ["", "## Claims summary (§25.5; 6 claims, no multiplicity correction)", "", "| dataset | C1 (indicative) | C2 |", "|---|---|---|"]
    for ds, c in res.items():
        L.append(f"| {ds} | {'holds' if c['claims']['C1']['holds'] else 'does not hold'} | {'holds' if c['claims']['C2']['holds'] else 'does not hold'} |")
    return "\n".join(L) + "\n"


def main(argv=None, out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs", datasets=DATASETS):
    res = {ds: cell(out, cache, ds) for ds in datasets}
    tri = trivia_rows(docs)
    (docs / "cwse_comparison.json").write_text(json.dumps({"rules": __doc__, "results": res, "triviaqa": tri}, indent=1) + "\n")
    (docs / "cwse_comparison.md").write_text(markdown(res, tri))
    print((docs / "cwse_comparison.md").read_text())
    return res


if __name__ == "__main__":
    main()
