"""§25b (2026-11-24): CWSE-comparison table for Llama-2-13B-chat (CPU; saved sealed-test predictions and signals only; refits
nothing). Writes docs/cwse13b_comparison.md and .json. Same report as §25 (scripts/cwse_table.py, whose subset rule and
final_tables_mllm's statistics / draws are reused), for TriviaQA, SQuAD, NQ-Open and SVAMP:
  (a) AUROC seed mean ± std, paired question bootstrap 95% CI (1,000 draws, seed 0; the same draws for every method of a dataset);
  (b) CWSE-style: mean ± std over 3 random 400-question subsets (sorted ids, default_rng(s), s = 0, 1, 2); SVAMP all 300;
  (c) length-only AUROC; (d) hallucination rate.
Claims: C1 G (b) > the CWSE value for LLaMA-2 13B (Table 3: TriviaQA 0.738, SQuAD 0.754, NQ-Open 0.706, SVAMP 0.879; indicative);
C2 G − SAPLMA > 0 with the 95% CI lower end > 0. The §25 7B rows (docs/cwse_comparison.json) are shown for reference.

    python scripts/cwse13b_table.py [--datasets triviaqa nq_open svamp [squad]]

§25b.5 (amendment 5): the waiter passes the datasets whose sealed test was scored in time; a dataset not passed is shown as
"not run (compute cost; §25b.5)" and the claims are counted over the datasets that ran.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import cwse_table as T7  # noqa: E402
import final_tables_mllm as FT  # noqa: E402

P = "llama2-13b-chat"
DATASETS = ["triviaqa", "squad", "nq_open", "svamp"]
CWSE13 = {"triviaqa": 0.738, "squad": 0.754, "nq_open": 0.706, "svamp": 0.879}
PROBES, SEEDS = T7.PROBES, T7.SEEDS
MISSING = ("not run: compute cost (§25b.6, amendment 6 of 2026-11-25: 13B SQuAD was dropped before any 13B sealed result "
           "was seen, to free GPU time for §26; its sealed test was never opened)")


def load(out: Path, cache: Path, ds: str) -> dict:
    d = out / P / ds / "cwse_g" / "eval" / f"{ds}_cwse13b"
    R = [FT.rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
    ids = [r["id"] for r in R[0]]
    assert all([r["id"] for r in x] == ids for x in R)
    y = np.array([int(r["label"]) for r in R[0]])
    M = {"G": {"P": np.array([[float(r["p"]) for r in x] for x in R]),
               "job": json.loads((d / "summary.json").read_text())["test_auroc"]["mean"]}}
    pb = out / P / ds / "cwse_probes" / "plus_probes" / "cwse13b"
    Tr = FT.rows(pb / "test_predictions.csv")
    pos = {r["id"]: j for j, r in enumerate(Tr)}
    assert set(pos) == set(ids), ds
    Tr = [Tr[pos[i]] for i in ids]
    assert [int(r["label"]) for r in Tr] == list(y), (ds, "labels differ")
    S = json.loads((pb / "summary_test.json").read_text())["methods"]
    for m, k in PROBES.items():
        M[m] = {"P": np.array([[float(r[f"{k}_seed{s}"]) for r in Tr] for s in SEEDS]), "job": S[k]["test_auroc"]["mean"]}
    sig = json.loads((cache / f"{P}__cwse13b_sealed" / ds / "plus" / "signals.json").read_text())["signals"]
    lp = np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in ids])
    M["certainty-only"] = {"P": np.nan_to_num(-lp, nan=np.nanmax(-lp))[None, :], "job": None}
    return {"ids": ids, "y": y, "M": M, "len": np.array([float(sig[i]["n_answer"]) for i in ids])[None, :]}


def cell(out: Path, cache: Path, ds: str) -> dict:
    L = load(out, cache, ds)
    y, n = L["y"], len(L["ids"])
    D = FT.draws([n])
    subs = T7.subsets(L["ids"], ds)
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
                             "cwse_style_auroc": float(np.mean(sb)), "cwse_style_std": float(np.std(sb)), "cwse_style_subsets": sb}
    res["length_only_auroc"] = FT.stat_auc([(y, L["len"])])
    res["length_only_ci95"] = FT.q([FT.stat_auc([(y, L["len"])], d) for d in D])
    g = res["methods"]["G"]
    res["claims"]["C1"] = {"G_cwse_style": g["cwse_style_auroc"], "cwse_reported": CWSE13[ds], "holds": bool(g["cwse_style_auroc"] > CWSE13[ds]),
                           "note": "indicative: reported CWSE value (LLaMA-2 13B), different questions / labels"}
    ci = FT.q(boot["G"] - boot["SAPLMA"])
    res["claims"]["C2"] = {"G_minus_SAPLMA": g["auroc"] - res["methods"]["SAPLMA"]["auroc"], "ci95": ci, "holds": bool(ci[0] > 0)}
    return res


def markdown(res: dict, r7: dict, missing=()) -> str:
    L = ["# §25b CWSE comparison with Llama-2-13B-chat: G (GLEAN) and baselines (sealed tests, scored once)", "",
         "§20 decoding (T 0.6, top-k 50, top-p 0.9) with the §25 filler cleaning; labels as §25 (TriviaQA / SQuAD / NQ-Open: fuzzy_match vs",
         "all gold answers; SVAMP: first number). (a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style:",
         "mean ± std over 3 random 400-question subsets (SVAMP: all 300). CWSE values are REPORTED for LLaMA-2 13B (Wang, Liao & Zhang",
         "2026, Table 3) on other questions with entailment labels: C1 is indicative, not a controlled comparison.", ""]
    for ds in missing:
        L += [f"## {ds}: {MISSING}", ""]
    for ds, c in res.items():
        L += [f"## {ds} (n {c['n']}; hallucination rate {c['hallucination_rate']:.3f}; length-only AUROC "
              f"{T7.f(c['length_only_auroc'], c['length_only_ci95'])}; CWSE 13B reported {CWSE13[ds]:.3f})", "",
              "| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC | 7B (§25) (a) AUROC |", "|---|---|---|---|"]
        for m, e in c["methods"].items():
            e7 = ((r7.get(ds) or {}).get("methods") or {}).get(m)
            L.append(f"| {m} | {e['auroc']:.4f} ± {e['auroc_seed_std']:.4f} [{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] | "
                     f"{e['cwse_style_auroc']:.4f} ± {e['cwse_style_std']:.4f} | {T7.f(e7['auroc']) if e7 else '– (not run for 7B)'} |")
        c1, c2 = c["claims"]["C1"], c["claims"]["C2"]
        L += ["", f"- **C1** G (b) {c1['G_cwse_style']:.4f} vs CWSE 13B {c1['cwse_reported']:.3f} → {'holds' if c1['holds'] else 'does not hold'} (indicative)",
              f"- **C2** G − SAPLMA {c2['G_minus_SAPLMA']:+.4f} [{c2['ci95'][0]:+.4f}, {c2['ci95'][1]:+.4f}] → {'holds' if c2['holds'] else 'does not hold'}", ""]
    L += [f"## Claims summary (§25b; {2 * len(res)} claims over {len(res)} datasets, no multiplicity correction)", "",
          "| dataset | C1 (indicative) | C2 |", "|---|---|---|"]
    for ds, c in res.items():
        L.append(f"| {ds} | {'holds' if c['claims']['C1']['holds'] else 'does not hold'} | {'holds' if c['claims']['C2']['holds'] else 'does not hold'} |")
    for ds in missing:
        L.append(f"| {ds} | not run (compute; §25b.5) | not run (compute; §25b.5) |")
    return "\n".join(L) + "\n"


def main(argv=None, out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs", datasets=None):
    if datasets is None:
        ap = argparse.ArgumentParser()
        ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
        datasets = ap.parse_args(argv or []).datasets
    datasets = [d for d in DATASETS if d in datasets]
    missing = [d for d in DATASETS if d not in datasets]
    res = {ds: cell(out, cache, ds) for ds in datasets}
    f7 = docs / "cwse_comparison.json"
    r7 = json.loads(f7.read_text())["results"] if f7.exists() else {}
    (docs / "cwse13b_comparison.json").write_text(json.dumps({"rules": __doc__, "datasets": datasets, "missing": {d: MISSING for d in missing}, "results": res,
                                                         "results_7b": str(f7)}, indent=1) + "\n")
    (docs / "cwse13b_comparison.md").write_text(markdown(res, r7, missing))
    print((docs / "cwse13b_comparison.md").read_text())
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
