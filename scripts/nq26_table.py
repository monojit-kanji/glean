"""§26 (2026-11-25): NQ-Open 5k vs 1.2k on the FRESH sealed NQ-Open test (nq_open_fresh26), llama2-7b-chat (CPU; saved
fresh-test predictions and signals only; refits nothing). Writes docs/nq26_comparison.md and .json. Report as §25.4
(scripts/cwse_table.py's subset rule and final_tables_mllm's statistics / draws are reused), for the 5k models (nq26_g,
nq26_probes) and the §25c 1.2k models (cwse7r_g, cwse7r_probes), all on the same 1,200 questions:
  (a) AUROC seed mean ± std, paired question bootstrap 95% CI (1,000 draws, seed 0; the same draws for every method);
  (b) CWSE-style: mean ± std over 3 random 400-question subsets (sorted ids, default_rng(s), s = 0, 1, 2);
  (c) length-only AUROC; (d) hallucination rate.
Claims (docs/beat_plan.md §26.5): C1 G5k (b) > 0.722 (CWSE 7B, indicative); C2 G5k − SAPLMA5k > 0 with the paired 95% CI lower
end > 0; C3 G5k − G1.2k > 0 with the paired 95% CI lower end > 0.

    python scripts/nq26_table.py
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

P, DS, FSET = "llama2-7b-chat", "nq_open", "nq26"
CWSE7 = 0.722
ARMS = {"5k": ("nq26_g", "nq26_probes"), "1.2k": ("cwse7r_g", "cwse7r_probes")}
PROBES, SEEDS = T7.PROBES, T7.SEEDS


def load(out: Path, cache: Path) -> dict:
    ids = y = None
    M = {}
    for arm, (g, pr) in ARMS.items():
        d = out / P / DS / g / "eval" / f"{DS}_{FSET}"
        Rr = [FT.rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
        i0 = [r["id"] for r in Rr[0]]
        assert all([r["id"] for r in x] == i0 for x in Rr)
        y0 = np.array([int(r["label"]) for r in Rr[0]])
        if ids is None:
            ids, y = i0, y0
        pos = {i: j for j, i in enumerate(i0)}
        assert set(pos) == set(ids), (arm, "ids differ")
        perm = [pos[i] for i in ids]
        assert list(y0[perm]) == list(y), (arm, "labels differ")
        M[f"G{arm}"] = {"P": np.array([[float(x[j]["p"]) for j in perm] for x in Rr]),
                        "job": json.loads((d / "summary.json").read_text())["test_auroc"]["mean"]}
        pb = out / P / DS / pr / "plus_probes" / FSET
        Tr = FT.rows(pb / "test_predictions.csv")
        tp = {r["id"]: r for r in Tr}
        assert set(tp) == set(ids), arm
        Tr = [tp[i] for i in ids]
        assert [int(r["label"]) for r in Tr] == list(y), (arm, "probe labels differ")
        S = json.loads((pb / "summary_test.json").read_text())["methods"]
        for m, k in PROBES.items():
            M[f"{m}{arm}"] = {"P": np.array([[float(r[f"{k}_seed{s}"]) for r in Tr] for s in SEEDS]), "job": S[k]["test_auroc"]["mean"]}
    sig = json.loads((cache / f"{P}__nq26_sealed" / DS / "plus" / "signals.json").read_text())["signals"]
    lp = np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in ids])
    M["certainty-only"] = {"P": np.nan_to_num(-lp, nan=np.nanmax(-lp))[None, :], "job": None}
    return {"ids": ids, "y": y, "M": M, "len": np.array([float(sig[i]["n_answer"]) for i in ids])[None, :]}


def cell(out: Path, cache: Path) -> dict:
    L = load(out, cache)
    y, n = L["y"], len(L["ids"])
    D = FT.draws([n])
    subs = T7.subsets(L["ids"], DS)
    res = {"n": n, "hallucination_rate": float(y.mean()), "draws_sha16": FT.draws_sha(D), "methods": {}, "claims": {}}
    boot = {}
    for m, x in L["M"].items():
        Pm = x["P"]
        A = FT.stat_auc([(y, Pm)])
        if x["job"] is not None:
            assert abs(A - x["job"]) < 1e-6, (m, A, x["job"])
        boot[m] = np.array([FT.stat_auc([(y, Pm)], d) for d in D])
        sb = [float(np.mean([FT.auc(y[ii], p[ii]) for p in Pm])) for ii in subs]
        res["methods"][m] = {"auroc": A, "auroc_seed_std": float(np.std([FT.auc(y, p) for p in Pm])), "auroc_ci95": FT.q(boot[m]),
                             "cwse_style_auroc": float(np.mean(sb)), "cwse_style_std": float(np.std(sb)), "cwse_style_subsets": sb}
    res["length_only_auroc"] = FT.stat_auc([(y, L["len"])])
    res["length_only_ci95"] = FT.q([FT.stat_auc([(y, L["len"])], d) for d in D])
    g = res["methods"]["G5k"]
    res["claims"]["C1"] = {"G5k_cwse_style": g["cwse_style_auroc"], "cwse_reported": CWSE7, "holds": bool(g["cwse_style_auroc"] > CWSE7),
                           "note": "indicative: reported CWSE value (LLaMA-2 7B), different questions / labels"}
    for c, other in (("C2", "SAPLMA5k"), ("C3", "G1.2k")):
        ci = FT.q(boot["G5k"] - boot[other])
        res["claims"][c] = {"vs": other, "G5k_minus": g["auroc"] - res["methods"][other]["auroc"], "ci95": ci, "holds": bool(ci[0] > 0)}
    return res


def markdown(c: dict) -> str:
    L = ["# §26 NQ-Open: 5k vs 1.2k training on the FRESH sealed NQ-Open test (llama2-7b-chat, scored once)", "",
         "§26 was decided AFTER the §25c NQ-Open result (G (b) 0.7203 vs CWSE 0.722); everything was fixed before this test was opened",
         "(docs/beat_plan.md §26). Protocol = §25c (§20 decoding, §25b.4 cleaning, fuzzy_match labels). 5k = the §25 train 1,200 + 3,800",
         "new; 1.2k = the EXISTING §25c models (no retraining). Both on the same 1,200 fresh questions (disjoint from the §25 sealed test).",
         "(a) AUROC seed mean ± std [paired bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style: mean ± std over 3 random 400-question",
         "subsets. The CWSE value is REPORTED (LLaMA-2 7B, Table 2) on other questions with entailment labels: C1 is indicative.", "",
         f"n {c['n']}; hallucination rate {c['hallucination_rate']:.3f}; length-only AUROC {T7.f(c['length_only_auroc'], c['length_only_ci95'])}; "
         f"CWSE 7B reported {CWSE7:.3f}", "",
         "| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC |", "|---|---|---|"]
    for m, e in c["methods"].items():
        L.append(f"| {m} | {e['auroc']:.4f} ± {e['auroc_seed_std']:.4f} [{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] | "
                 f"{e['cwse_style_auroc']:.4f} ± {e['cwse_style_std']:.4f} |")
    c1 = c["claims"]["C1"]
    L += ["", "## Claims (§26.5; 3 claims, no multiplicity correction)", "",
          f"- **C1** G5k (b) {c1['G5k_cwse_style']:.4f} vs CWSE 7B {c1['cwse_reported']:.3f} → {'holds' if c1['holds'] else 'does not hold'} (indicative)"]
    for k in ("C2", "C3"):
        x = c["claims"][k]
        L.append(f"- **{k}** G5k − {x['vs']} {x['G5k_minus']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] → {'holds' if x['holds'] else 'does not hold'}")
    return "\n".join(L) + "\n"


def main(out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs"):
    c = cell(out, cache)
    (docs / "nq26_comparison.json").write_text(json.dumps({"rules": __doc__, "result": c}, indent=1) + "\n")
    (docs / "nq26_comparison.md").write_text(markdown(c))
    print((docs / "nq26_comparison.md").read_text())
    return c


if __name__ == "__main__":
    main()
