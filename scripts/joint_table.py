"""§24.5 (2026-11-23): KILL-TEST table and PASS rule (CPU; stored validation JSONs only). Writes docs/joint_killtest.md / .json.

    python scripts/joint_table.py

Per LLM and dataset: JOINT and joint SAPLMA validation AUROC (TriviaQA / SciQ / HaluEval: mean over the 5 fold runs of the
seed-mean AUROC, std = mean of the seed stds; TruthfulQA: mean over folds of the fold-k val AUROC), next to the per-dataset
G and SAPLMA of docs/mllm_validation_<preset>.json (full-train arm).
PASS rule (§24.5, fixed before any result): base = max(per-dataset G, per-dataset SAPLMA); an LLM passes if JOINT >= base + 0.02
on SciQ OR TruthfulQA; overall PASS if >= 2 of 3 LLMs pass AND JOINT TriviaQA >= per-dataset G − 0.01 in EVERY LLM.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ["qwen2-7b-instruct", "llama2-7b-chat", "mistral-7b-instruct"]
DATASETS = ["triviaqa", "sciq", "halueval", "truthfulqa"]
MARGIN, TRIVIA_TOL, MIN_LLMS = 0.02, 0.01, 2


def joint_val(out: Path, P: str, sub: str = "") -> dict:
    """ds -> {mean, std} over the 5 fold runs (sub '' = JOINT, 'saplma' = joint SAPLMA)."""
    S = [json.loads((out / P / "joint" / f"joint_g_f{k}" / sub / "summary_val.json").read_text())["datasets"] for k in range(5)]
    for s in S:
        for ds in DATASETS:
            v = s[ds]["val_auroc"]["values"]
            if len(v) != 5 or not all(np.isfinite(v)):
                raise SystemExit(f"REFUSED: {P} {sub or 'JOINT'} {ds}: not 5 finite seed values")
    return {ds: {"mean": float(np.mean([s[ds]["val_auroc"]["mean"] for s in S])),
                 "std": float(np.mean([s[ds]["val_auroc"]["std"] for s in S]))} for ds in DATASETS}


def decide(J: dict, base: dict) -> dict:
    """J[P][ds] JOINT mean; base[P][ds] = {'G': .., 'SAPLMA': ..} per-dataset means -> the §24.5 decision."""
    per = {}
    for P in J:
        b = {ds: max(base[P][ds]["G"], base[P][ds]["SAPLMA"]) for ds in DATASETS}
        gain = {ds: J[P][ds] - b[ds] for ds in ("sciq", "truthfulqa")}
        trivia = J[P]["triviaqa"] - base[P]["triviaqa"]["G"]
        per[P] = {"base": b, "gain_sciq": gain["sciq"], "gain_truthfulqa": gain["truthfulqa"],
                  "pass": bool(gain["sciq"] >= MARGIN or gain["truthfulqa"] >= MARGIN),
                  "triviaqa_minus_G": trivia, "triviaqa_ok": bool(trivia >= -TRIVIA_TOL)}
    n = sum(v["pass"] for v in per.values())
    overall = bool(n >= MIN_LLMS and all(v["triviaqa_ok"] for v in per.values()))
    return {"per_llm": per, "n_llms_pass": n, "all_triviaqa_ok": all(v["triviaqa_ok"] for v in per.values()),
            "overall": "PASS" if overall else "FAIL"}


def main(argv=None, out: Path = ROOT / "outputs", docs: Path = ROOT / "docs", presets=PRESETS, write: bool = True):
    J, JS, base, ref = {}, {}, {}, {}
    for P in presets:
        v = json.loads((docs / f"mllm_validation_{P}.json").read_text())
        ref[P] = {ds: {m: v[ds]["full"][m] for m in ("G", "SAPLMA")} for ds in DATASETS}
        base[P] = {ds: {m: ref[P][ds][m]["mean"] for m in ("G", "SAPLMA")} for ds in DATASETS}
        jv, js = joint_val(out, P), joint_val(out, P, "saplma")
        J[P], JS[P] = {ds: jv[ds]["mean"] for ds in DATASETS}, (jv, js)
    dec = decide(J, base)
    L = ["# §24 KILL TEST: one joint detector per LLM on all four datasets (VALIDATION ONLY; exploratory, after §21 / §22)", "",
         "JOINT = §20 G + a dataset embedding, trained on the union of the §20 1.2k-arm training sets (5 TruthfulQA-fold runs x 5",
         "seeds). Per-dataset G / SAPLMA from docs/mllm_validation_<preset>.json. No sealed set was opened.", ""]
    for P in presets:
        jv, js = JS[P]
        d = dec["per_llm"][P]
        L += [f"## {P}: **{'PASS' if d['pass'] else 'FAIL'}** (SciQ gain {d['gain_sciq']:+.4f}, TruthfulQA gain "
              f"{d['gain_truthfulqa']:+.4f}; TriviaQA JOINT − G {d['triviaqa_minus_G']:+.4f} {'ok' if d['triviaqa_ok'] else 'BELOW −0.01'})", "",
              "| dataset | JOINT | joint SAPLMA | per-dataset G | per-dataset SAPLMA | base = max |", "|---|---|---|---|---|---|"]
        for ds in DATASETS:
            r = ref[P][ds]
            L.append(f"| {ds} | {jv[ds]['mean']:.4f} ± {jv[ds]['std']:.4f} | {js[ds]['mean']:.4f} ± {js[ds]['std']:.4f} | "
                     f"{r['G']['mean']:.4f} ± {r['G']['std']:.4f} | {r['SAPLMA']['mean']:.4f} ± {r['SAPLMA']['std']:.4f} | {d['base'][ds]:.4f} |")
        L.append("")
    L += [f"## Overall: **{dec['overall']}** ({dec['n_llms_pass']} of {len(presets)} LLMs pass, need {MIN_LLMS}; TriviaQA "
          f"within −{TRIVIA_TOL} of G in every LLM: {'yes' if dec['all_triviaqa_ok'] else 'no'})", ""]
    text = "\n".join(L) + "\n"
    for P in presets:
        print(f"{P}: {'PASS' if dec['per_llm'][P]['pass'] else 'FAIL'}")
    print(f"OVERALL: {dec['overall']}")
    if write:
        (docs / "joint_killtest.json").write_text(json.dumps({"rule": __doc__, "joint": {P: JS[P][0] for P in presets},
                                                              "joint_saplma": {P: JS[P][1] for P in presets},
                                                              "per_dataset": ref, "decision": dec}, indent=1) + "\n")
        (docs / "joint_killtest.md").write_text(text)
    return dec


if __name__ == "__main__":
    sys.exit(main() and 0)
