"""§25c (2026-11-24): CWSE-comparison table for the CORRECTED 7B re-run (Llama-2-7B-chat, §25b.4 answer cleaning) (CPU; saved sealed-test predictions and signals only; refits
nothing). Writes docs/cwse7r_comparison.md and .json. The ORIGINAL §25 numbers (docs/cwse_comparison.json) are shown alongside. Same report as §25 (scripts/cwse_table.py, whose subset rule and
final_tables_mllm's statistics / draws are reused), for SQuAD, NQ-Open and SVAMP:
  (a) AUROC seed mean ± std, paired question bootstrap 95% CI (1,000 draws, seed 0; the same draws for every method of a dataset);
  (b) CWSE-style: mean ± std over 3 random 400-question subsets (sorted ids, default_rng(s), s = 0, 1, 2); SVAMP all 300;
  (c) length-only AUROC; (d) hallucination rate.
Claims: C1 G (b) > the CWSE value for LLaMA-2 7B (Table 2: SQuAD 0.748, NQ-Open 0.722, SVAMP 0.843; indicative);
C2 G − SAPLMA > 0 with the 95% CI lower end > 0. §25c is a declared second look at the §25 sealed questions (beat_plan.md §25c).

    python scripts/cwse7r_table.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import cwse_table as T7  # noqa: E402
import final_tables_mllm as FT  # noqa: E402

P = "llama2-7b-chat"
DATASETS = ["squad", "nq_open", "svamp"]
CWSE13 = {"squad": 0.748, "nq_open": 0.722, "svamp": 0.843}   # name kept from cwse13b_table: the 7B values here
PROBES, SEEDS = T7.PROBES, T7.SEEDS


def load(out: Path, cache: Path, ds: str) -> dict:
    d = out / P / ds / "cwse7r_g" / "eval" / f"{ds}_cwse7r"
    R = [FT.rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
    ids = [r["id"] for r in R[0]]
    assert all([r["id"] for r in x] == ids for x in R)
    y = np.array([int(r["label"]) for r in R[0]])
    M = {"G": {"P": np.array([[float(r["p"]) for r in x] for x in R]),
               "job": json.loads((d / "summary.json").read_text())["test_auroc"]["mean"]}}
    pb = out / P / ds / "cwse7r_probes" / "plus_probes" / "cwse7r"
    Tr = FT.rows(pb / "test_predictions.csv")
    pos = {r["id"]: j for j, r in enumerate(Tr)}
    assert set(pos) == set(ids), ds
    Tr = [Tr[pos[i]] for i in ids]
    assert [int(r["label"]) for r in Tr] == list(y), (ds, "labels differ")
    S = json.loads((pb / "summary_test.json").read_text())["methods"]
    for m, k in PROBES.items():
        M[m] = {"P": np.array([[float(r[f"{k}_seed{s}"]) for r in Tr] for s in SEEDS]), "job": S[k]["test_auroc"]["mean"]}
    sig = json.loads((cache / f"{P}__cwse7r_sealed" / ds / "plus" / "signals.json").read_text())["signals"]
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
                           "note": "indicative: reported CWSE value (LLaMA-2 7B), different questions / labels"}
    ci = FT.q(boot["G"] - boot["SAPLMA"])
    res["claims"]["C2"] = {"G_minus_SAPLMA": g["auroc"] - res["methods"]["SAPLMA"]["auroc"], "ci95": ci, "holds": bool(ci[0] > 0)}
    return res


def markdown(res: dict, r7: dict) -> str:
    L = ["# §25c CWSE comparison, CORRECTED 7B re-run (Llama-2-7B-chat): G (GLEAN) and baselines", "",
         "DECLARED second look at the §25 sealed questions (already scored once in §25, docs/cwse_comparison.md) under the corrected answer",
         "cleaning of §25b.4 (lead-in lines ending with ':' skipped) and max_new_tokens 64; everything else as §25. The paper reports this run;",
         "the original §25 numbers are shown alongside and kept in the log.", "",
         "§20 decoding (T 0.6, top-k 50, top-p 0.9) with the §25 filler cleaning; labels as §25 (TriviaQA / SQuAD / NQ-Open: fuzzy_match vs",
         "all gold answers; SVAMP: first number). (a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style:",
         "mean ± std over 3 random 400-question subsets (SVAMP: all 300). CWSE values are REPORTED for LLaMA-2 7B (Wang, Liao & Zhang",
         "2026, Table 2) on other questions with entailment labels: C1 is indicative, not a controlled comparison.", ""]
    for ds, c in res.items():
        L += [f"## {ds} (n {c['n']}; hallucination rate {c['hallucination_rate']:.3f}; length-only AUROC "
              f"{T7.f(c['length_only_auroc'], c['length_only_ci95'])}; CWSE 7B reported {CWSE13[ds]:.3f})", "",
              "| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC | §25 original protocol (a) / (b) |", "|---|---|---|---|"]
        for m, e in c["methods"].items():
            e7 = ((r7.get(ds) or {}).get("methods") or {}).get(m)
            L.append(f"| {m} | {e['auroc']:.4f} ± {e['auroc_seed_std']:.4f} [{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] | "
                     f"{e['cwse_style_auroc']:.4f} ± {e['cwse_style_std']:.4f} | {(T7.f(e7['auroc']) + ' / ' + T7.f(e7['cwse_style_auroc'])) if e7 else '–'} |")
        c1, c2 = c["claims"]["C1"], c["claims"]["C2"]
        L += ["", f"- **C1** G (b) {c1['G_cwse_style']:.4f} vs CWSE 7B {c1['cwse_reported']:.3f} → {'holds' if c1['holds'] else 'does not hold'} (indicative)",
              f"- **C2** G − SAPLMA {c2['G_minus_SAPLMA']:+.4f} [{c2['ci95'][0]:+.4f}, {c2['ci95'][1]:+.4f}] → {'holds' if c2['holds'] else 'does not hold'}", ""]
    L += ["## Claims summary (§25c; 6 claims, no multiplicity correction; §25 original in brackets)", "", "| dataset | C1 (indicative) | C2 |", "|---|---|---|"]
    for ds, c in res.items():
        o = ((r7.get(ds) or {}).get("claims") or {})
        h = lambda x: "holds" if x else "does not hold"
        L.append(f"| {ds} | {h(c['claims']['C1']['holds'])} ({h(o['C1']['holds']) if o else '–'}) | {h(c['claims']['C2']['holds'])} ({h(o['C2']['holds']) if o else '–'}) |")
    return "\n".join(L) + "\n"


def main(argv=None, out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs", datasets=DATASETS):
    res = {ds: cell(out, cache, ds) for ds in datasets}
    f7 = docs / "cwse_comparison.json"
    r7 = json.loads(f7.read_text())["results"] if f7.exists() else {}
    (docs / "cwse7r_comparison.json").write_text(json.dumps({"rules": __doc__, "results": res, "results_original_25": str(f7)}, indent=1) + "\n")
    (docs / "cwse7r_comparison.md").write_text(markdown(res, r7))
    print((docs / "cwse7r_comparison.md").read_text())
    return res


if __name__ == "__main__":
    main()
