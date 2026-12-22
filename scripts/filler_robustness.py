"""Declared POST-HOC robustness check (2026-11-24; docs/beat_plan.md §25.2 amendment 2): how many SAVED answers of the main sealed
results are filler-only ("Sure!", "Of course.", ...), and do G / SAPLMA / linear AUROCs move when those questions are excluded?
CPU; saved answers (generations.jsonl) and saved predictions only; no refit; no seal is opened (no protocol call, no access-log line).
The headline numbers (docs/final_results_mllm*.md) stay as they are.

    python scripts/filler_robustness.py          # -> docs/filler_robustness.md / .json

Rule: src.plus.cwse.is_filler_line applied to the saved (already cleaned) answer, after the §25.2 amendment-3 step
(src.plus.cwse.skip_filler_sentences: leading filler-only sentences dropped while content remains). Runs: §21 (1.2k train, full arm; TriviaQA, SciQ,
HaluEval sealed tests, TruthfulQA out-of-fold CV tests) for Qwen2, Llama-2, Mistral; §22 (5k train) on the TriviaQA sealed test.
AUROC = mean over groups (TruthfulQA folds) of the seed-mean AUROC, as scripts/final_tables_mllm.py; the original is cross-checked
against docs/final_results_mllm*.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables_mllm as FT  # noqa: E402
from src.plus.cwse import is_filler_line, skip_filler_sentences  # noqa: E402


def clean(a: str) -> str:
    return skip_filler_sentences(a)

DATASETS = ["triviaqa", "sciq", "halueval", "truthfulqa"]
METHODS = ["G", "SAPLMA", "linear_last", "linear_mean"]


def answers(cache: Path, P: str, ds: str) -> dict:
    f = cache / f"{P}__{'mllm' if ds == 'truthfulqa' else 'mllm_sealed'}" / ds / "generations.jsonl"
    return {r["id"]: r["answer"] for r in (json.loads(l) for l in open(f, encoding="utf-8") if l.strip())}


def run(out: Path, cache: Path, P: str, ds: str, arm: str) -> dict:
    groups = list(range(5)) if ds == "truthfulqa" else [None]
    ans = answers(cache, P, ds)
    res = {"methods": {}}
    for m in METHODS:
        gl = [FT.load(out, P, ds, m, arm, k) for k in groups]
        A = FT.stat_auc([(x["y"], x["P"]) for x in gl])
        keep = [np.array([not is_filler_line(clean(ans[i])) for i in x["ids"]]) for x in gl]
        Ax = FT.stat_auc([(x["y"][k], x["P"][:, k]) for x, k in zip(gl, keep)])
        res["methods"][m] = {"auroc": A, "auroc_excl_filler": Ax, "diff": Ax - A}
        ids = [i for x in gl for i in x["ids"]]
        y = np.concatenate([x["y"] for x in gl])
    fl = np.array([is_filler_line(clean(ans[i])) for i in ids])
    res.update({"n": int(len(ids)), "n_filler": int(fl.sum()), "filler_share": float(fl.mean()),
                "filler_hallucination_rate": float(y[fl].mean()) if fl.any() else None,
                "examples": sorted({ans[i] for i in np.array(ids)[fl]})[:6]})
    return res


def main(out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs"):
    presets = json.loads((docs / "final_config_mllm.json").read_text())["presets"]
    r21 = json.loads((docs / "final_results_mllm.json").read_text())["results"]
    r22 = json.loads((docs / "final_results_mllm5k.json").read_text())["results"]["trivia5k"]
    res = {}
    for P in presets:
        for ds in DATASETS:
            r = run(out, cache, P, ds, "")
            for m in METHODS:
                assert abs(r["methods"][m]["auroc"] - r21[P][ds]["methods"][m]["auroc"]) < 1e-9, (P, ds, m)
            res[f"{P} | {ds} | §21 1.2k"] = r
        r = run(out, cache, P, "triviaqa", "5k")
        for m in METHODS:
            assert abs(r["methods"][m]["auroc"] - r22[P]["methods"][f"{m}5k"]["auroc"]) < 1e-9, (P, m, "5k")
        res[f"{P} | triviaqa | §22 5k"] = r
    L = ["# Filler-answer robustness check of the main sealed results (DECLARED POST-HOC; headline numbers unchanged)", "",
         "Filler-only saved answers (src.plus.cwse.is_filler_line, the §25.2 amendment-2 rule) per run, and the sealed-test AUROC",
         "with those questions excluded (same saved predictions, no refit, no seal opened). Original AUROCs = docs/final_results_mllm*.json.", "",
         "| LLM | dataset | run | n | filler answers (share; halluc. rate) | " + " | ".join(f"{m}: orig → excl (Δ)" for m in METHODS) + " |",
         "|---|---|---|---|---|" + "---|" * len(METHODS)]
    for k, r in res.items():
        P, ds, run_ = k.split(" | ")
        fr = f"{r['n_filler']} ({r['filler_share']:.1%}" + (f"; {r['filler_hallucination_rate']:.2f})" if r["n_filler"] else ")")
        L.append(f"| {P} | {ds} | {run_} | {r['n']} | {fr} | " + " | ".join(
            f"{e['auroc']:.4f} → {e['auroc_excl_filler']:.4f} ({e['diff']:+.4f})" for e in (r["methods"][m] for m in METHODS)) + " |")
    ex = {k: r["examples"] for k, r in res.items() if r["examples"]}
    if ex:
        L += ["", "Filler answers seen (up to 6 distinct per run):", ""] + [f"- {k}: " + ", ".join(repr(e) for e in v) for k, v in ex.items()]
    L += ["", f"Largest |Δ| over all runs and methods: {max(abs(e['diff']) for r in res.values() for e in r['methods'].values()):.4f}."]
    (docs / "filler_robustness.json").write_text(json.dumps({"rule": __doc__, "results": res}, indent=1) + "\n")
    (docs / "filler_robustness.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
