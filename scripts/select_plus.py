"""TrackLGD+ (CPU): compare candidate runs with the reference on VALIDATION only.

    python scripts/select_plus.py --runs hs plus_side plus_ansro plus_cw            # TriviaQA, SciQ, HaluEval
    python scripts/select_plus.py --datasets truthfulqa --runs plus_ref plus_side   # CV: runs <run>_f0..f4
    python scripts/select_plus.py --probes plus_baselines                            # baseline table

The FIRST run is the reference (docs/improvement_plan.md §1). A candidate "wins" on a dataset when
its mean val AUROC exceeds the reference's by more than one validation std (the larger of the two),
"loses" when it is lower by more than that, else "tie".
Gate (amended 2026-11-04 before any candidate result, improvement_plan.md §1 rule 3): only TriviaQA
and SciQ decide. KEEP = wins on both. FLAG = wins on one, ties on the other (may be chosen for that
dataset only, flagged; never combined or transferred). HaluEval, saturated on every metric, is a
no-loss check only: val AUROC and length-controlled val AUROC may not drop by more than
max(one std, 0.005). TruthfulQA never votes (rule 4).
--f1 applies the class-weight rule instead (rule 3b): F1@0.5 wins on both TriviaQA and SciQ, and val
AUROC does not lose on any of the three.
Reads only summary_val.json files; never a test file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GATE_SETS = ("triviaqa", "sciq", "halueval")
DECIDE = ("triviaqa", "sciq")
HALU_TOL = 0.005
# "ref" resolves per dataset to the reference trained with the SAME batch settings as the candidates
# (amendment A6, 2026-11-05): TriviaQA 8 x 2 = the reproduction's hs; SciQ / HaluEval / TruthfulQA
# 4 x 4 = plus_ref. "hs" keeps its old meaning (HaluEval: tracklgd) for the record.
REF_RUN = {"halueval": "tracklgd"}
REF_ALIAS = {"triviaqa": "hs", "sciq": "plus_ref", "halueval": "plus_ref", "truthfulqa": "plus_ref"}


def compare(s, ref, k):
    d = s[k]["mean"] - ref[k]["mean"]
    m = max(s[k]["std"], ref[k]["std"])
    return d, m, ("win" if d > m else ("loss" if d < -m else "tie"))


def load_run(llm: str, ds: str, run: str):
    if run == "ref":
        run = REF_ALIAS[ds]
    if ds == "truthfulqa":
        folds = [ROOT / "outputs" / llm / ds / f"{run}_f{k}" / "eval" / ds / "summary_val.json" for k in range(5)]
        if not all(f.exists() for f in folds):
            return None
        S = [json.loads(f.read_text()) for f in folds]
        out = {}
        for k in ("val_auroc", "val_f1", "val_f1_maxf1_insample", "val_aupr", "val_length_controlled_auroc"):
            means = [s[k]["mean"] for s in S if k in s]
            if means:
                out[k] = {"mean": float(np.mean(means)), "std": float(np.std(means)), "folds": means}
        out["val_auroc_ensemble"] = float(np.mean([s.get("val_auroc_ensemble", np.nan) for s in S]))
        return out
    r = REF_RUN.get(ds, run) if run == "hs" else run
    f = ROOT / "outputs" / llm / ds / r / "eval" / ds / "summary_val.json"
    return json.loads(f.read_text()) if f.exists() else None


def fmt(d, k):
    v = d.get(k) if d else None
    return f"{v['mean']:.4f} ± {v['std']:.4f}" if isinstance(v, dict) else ("–" if v is None else f"{v:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(GATE_SETS))
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--probes", default=None, help="run name of the src.plus.probes outputs")
    ap.add_argument("--llm", default="mistral-7b-instruct")
    ap.add_argument("--f1", action="store_true", help="class-weight rule 3b (F1@0.5)")
    a = ap.parse_args()
    beats = {r: {} for r in a.runs[1:]}
    auc_loss = {r: [] for r in a.runs[1:]}
    for ds in a.datasets:
        role = ("decides (val AUROC)" if ds in DECIDE else
                "no-loss check (val AUROC and length-controlled)" if ds == "halueval" else "reported only")
        print(f"\n## {ds}  ({role})")
        print("| run | val AUROC | seed ensemble | F1@0.5 | F1 at val max-F1 (in-sample) | AUPR | length-controlled |")
        print("|---|---|---|---|---|---|---|")
        res = {r: load_run(a.llm, ds, r) for r in a.runs}
        for r, s in res.items():
            if s is None:
                print(f"| {r} | missing | | | | | |")
                continue
            print(f"| {r} | {fmt(s, 'val_auroc')} | {fmt(s, 'val_auroc_ensemble')} | {fmt(s, 'val_f1')} | "
                  f"{fmt(s, 'val_f1_maxf1_insample')} | {fmt(s, 'val_aupr')} | {fmt(s, 'val_length_controlled_auroc')} |")
        ref = res.get(a.runs[0]) if a.runs else None
        if ref is not None:
            for r in a.runs[1:]:
                s = res.get(r)
                if s is None:
                    continue
                if ds == "halueval":
                    ok = True
                    for k in ("val_auroc", "val_length_controlled_auroc"):
                        d, m, _ = compare(s, ref, k)
                        ok &= d >= -max(m, HALU_TOL)
                        print(f"  {r}: {k} {d:+.4f} vs {a.runs[0]} (tolerance {max(m, HALU_TOL):.4f})")
                    beats[r][ds] = "pass" if ok else "loss"
                    print(f"  {r}: HaluEval no-loss check -> {beats[r][ds]}")
                    continue
                k = "val_f1" if a.f1 else "val_auroc"
                d, m, v = compare(s, ref, k)
                if ds in DECIDE:
                    beats[r][ds] = v
                    if a.f1 and compare(s, ref, "val_auroc")[2] == "loss":
                        auc_loss[r].append(ds)
                print(f"  {r}: {k} {d:+.4f} vs {a.runs[0]} (one std {m:.4f}) -> {v}")
        if a.probes:
            f = ROOT / "outputs" / a.llm / ds / a.probes / "plus_probes" / "summary_val.json"
            files = ([ROOT / "outputs" / a.llm / ds / f"{a.probes}_f{k}" / "plus_probes" / "summary_val.json" for k in range(5)]
                     if ds == "truthfulqa" else [f])
            if all(x.exists() for x in files):
                S = [json.loads(x.read_text()) for x in files]
                print(f"\nbaselines ({a.probes}{', mean over 5 folds' if ds == 'truthfulqa' else ''}):")
                print("| method | val AUROC | F1@0.5 | F1 at val max-F1 (in-sample) | length-controlled | chosen on val |")
                print("|---|---|---|---|---|---|")
                for meth in S[0]["methods"]:
                    g = lambda k: np.mean([s["methods"][meth][k]["mean"] for s in S])
                    ch = S[0]["chosen_on_val"].get(meth, "") if len(S) == 1 else "per fold"
                    print(f"| {meth} | {g('val_auroc'):.4f} | {g('val_f1'):.4f} | {g('val_f1_maxf1_insample'):.4f} | "
                          f"{g('val_length_controlled_auroc'):.4f} | {ch} |")
            else:
                print(f"\nbaselines: missing {files[0]}")
    if beats and set(a.datasets) >= set(GATE_SETS):
        print(f"\n## gate ({'rule 3b, F1@0.5' if a.f1 else 'rule 3, val AUROC'}): TriviaQA + SciQ decide, "
              "HaluEval no-loss check")
        for r, b in beats.items():
            if len(b) < 3:
                print(f"  {r}: incomplete {b}")
                continue
            dec = [b[d] for d in DECIDE]
            halu_ok = b["halueval"] == "pass" and not auc_loss[r]
            if dec == ["win", "win"] and halu_ok:
                verdict = "KEEP (combination, transfers to TruthfulQA/HaluEval)"
            elif sorted(dec) == ["tie", "win"] and halu_ok:
                verdict = (f"FLAG: wins on {DECIDE[dec.index('win')]} only; candidate for that dataset only, "
                           "flagged; not combined or transferred")
            else:
                verdict = "drop"
            print(f"  {r}: {b}{' AUROC loss on ' + str(auc_loss[r]) if auc_loss[r] else ''} -> {verdict}")


if __name__ == "__main__":
    sys.exit(main())
