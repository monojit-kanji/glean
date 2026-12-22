"""Declared POST-HOC robustness check, part 2 (2026-11-24; docs/beat_plan.md §25b.4): lead-in answers ending with ":" (the real answer
was on the next line and was lost by the first-line rule) in the MAIN results and in the §25 7B CWSE results. CPU; saved answers
(generations.jsonl) and saved predictions only; no refit; no seal opened (no protocol call, no access-log line). Headline numbers
are unchanged. Appends / replaces the section "Part 2" of docs/filler_robustness.md and writes docs/colon_robustness.json.

    python scripts/colon_robustness.py

Per run: n_colon = saved answers ending with ':' (rule (a) of §25b.4 could only act there); n_clause = saved answers that rule (b)
(drop a leading clause ending with ': ') would change; AUROC of G / SAPLMA / linear_last / linear_mean on all questions and with the
n_colon questions excluded (TruthfulQA: mean over folds, as final_tables_mllm.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import cwse_table as CT  # noqa: E402
import final_tables_mllm as FT  # noqa: E402
from filler_robustness import answers  # noqa: E402
from src.plus.cwse13b import drop_colon_clause  # noqa: E402

METHODS = ["G", "SAPLMA", "linear_last", "linear_mean"]
MARK = "## Part 2: lead-in answers ending with ':'"


def colon(a: str) -> bool:
    return str(a).rstrip().endswith(":")


def main_run(out, cache, P, ds, arm):
    groups = list(range(5)) if ds == "truthfulqa" else [None]
    ans = answers(cache, P, ds)
    r = {"methods": {}}
    for m in METHODS:
        gl = [FT.load(out, P, ds, m, arm, k) for k in groups]
        keep = [np.array([not colon(ans[i]) for i in x["ids"]]) for x in gl]
        A = FT.stat_auc([(x["y"], x["P"]) for x in gl])
        Ax = FT.stat_auc([(x["y"][k], x["P"][:, k]) for x, k in zip(gl, keep)])
        r["methods"][m] = {"auroc": A, "auroc_excl_colon": Ax, "diff": Ax - A}
        ids = [i for x in gl for i in x["ids"]]
        y = np.concatenate([x["y"] for x in gl])
    c = np.array([colon(ans[i]) for i in ids])
    r.update({"n": len(ids), "n_colon": int(c.sum()), "colon_halluc": int(y[c].sum()),
              "n_clause": int(sum(drop_colon_clause(ans[i]) != ans[i] for i in ids)), "examples": sorted({ans[i] for i in np.array(ids)[c]})[:4]})
    return r


def cwse_run(out, cache, ds):
    L = CT.load(out, cache, ds)
    g = {r["id"]: r["answer"] for r in map(json.loads, open(cache / "llama2-7b-chat__cwse_sealed" / ds / "generations.jsonl")) if r}
    keep = np.array([not colon(g[i]) for i in L["ids"]])
    y = L["y"]
    r = {"methods": {}}
    for m in METHODS + ["certainty-only"]:
        Pm = L["M"][m]["P"]
        A, Ax = FT.stat_auc([(y, Pm)]), FT.stat_auc([(y[keep], Pm[:, keep])])
        r["methods"][m] = {"auroc": A, "auroc_excl_colon": Ax, "diff": Ax - A}
    c = ~keep
    r.update({"n": len(y), "n_colon": int(c.sum()), "colon_halluc": int(y[c].sum()), "halluc_rate": float(y.mean()),
              "halluc_rate_excl_colon": float(y[keep].mean()), "n_clause": int(sum(drop_colon_clause(g[i]) != g[i] for i in L["ids"])),
              "examples": sorted({g[i] for i in np.array(L["ids"])[c]})[:4]})
    return r


def table(res, methods):
    L = ["| run | n | ':'-ending (halluc.) | rule (b) would change | " + " | ".join(f"{m}: orig → excl (Δ)" for m in methods) + " |",
         "|---|---|---|---|" + "---|" * len(methods)]
    for k, r in res.items():
        L.append(f"| {k} | {r['n']} | {r['n_colon']} ({r['colon_halluc']}) | {r['n_clause']} | " + " | ".join(
            f"{e['auroc']:.4f} → {e['auroc_excl_colon']:.4f} ({e['diff']:+.4f})" for e in (r["methods"][m] for m in methods)) + " |")
    return L


def main(out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs"):
    presets = json.loads((docs / "final_config_mllm.json").read_text())["presets"]
    r21 = json.loads((docs / "final_results_mllm.json").read_text())["results"]
    r22 = json.loads((docs / "final_results_mllm5k.json").read_text())["results"]["trivia5k"]
    r25 = json.loads((docs / "cwse_comparison.json").read_text())["results"]
    main_res, cw = {}, {}
    for P in presets:
        for ds in ["triviaqa", "sciq", "halueval", "truthfulqa"]:
            r = main_run(out, cache, P, ds, "")
            assert all(abs(r["methods"][m]["auroc"] - r21[P][ds]["methods"][m]["auroc"]) < 1e-9 for m in METHODS)
            main_res[f"{P} / {ds} / §21 1.2k"] = r
        r = main_run(out, cache, P, "triviaqa", "5k")
        assert all(abs(r["methods"][m]["auroc"] - r22[P]["methods"][f"{m}5k"]["auroc"]) < 1e-9 for m in METHODS)
        main_res[f"{P} / triviaqa / §22 5k"] = r
    for ds in ["squad", "nq_open", "svamp"]:
        r = cwse_run(out, cache, ds)
        assert all(abs(r["methods"][m]["auroc"] - r25[ds]["methods"][m]["auroc"]) < 1e-9 for m in METHODS)
        cw[f"llama2-7b-chat / {ds} / §25 sealed"] = r
    L = [MARK + " (DECLARED POST-HOC, added 2026-11-24 after the §25b smoke test; headline numbers unchanged)", "",
         "Saved sealed-test answers that END with ':' are lead-in lines (e.g. 'The answer to the problem is:') whose real answer, on the",
         "next line, was dropped by the first-line rule. AUROC with those questions excluded (same saved predictions, no refit, no seal",
         "opened); 'rule (b)' = answers a leading ': ' clause drop would change (§25b.4). Originals cross-checked with the result files.", "",
         "### Main results (§21 1.2k, §22 5k)", ""] + table(main_res, METHODS) + [
         "", "### §25 7B CWSE results (docs/cwse_comparison.json)", ""] + table(cw, METHODS + ["certainty-only"]) + [
         "", "Hallucination rate of the §25 sealed tests, all → excluding ':'-ending answers: " + "; ".join(
             f"{k.split(' / ')[1]} {r['halluc_rate']:.3f} → {r['halluc_rate_excl_colon']:.3f}" for k, r in cw.items()) + ".",
         "", "Largest |Δ|: main results " + f"{max(abs(e['diff']) for r in main_res.values() for e in r['methods'].values()):.4f}; §25 7B "
         + f"{max(abs(e['diff']) for r in cw.values() for e in r['methods'].values()):.4f}.", ""]
    md = docs / "filler_robustness.md"
    old = md.read_text()
    old = old[: old.index(MARK)].rstrip() + "\n" if MARK in old else old.rstrip() + "\n"
    md.write_text(old + "\n" + "\n".join(L))
    (docs / "colon_robustness.json").write_text(json.dumps({"rule": __doc__, "main": main_res, "cwse7b": cw}, indent=1) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
