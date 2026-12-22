"""Pick the best of several runs on VALIDATION AUROC only (mean over the same 5 seeds).

    python scripts/select_on_val.py --dataset sciq --exps baseline lam01 lam001 lam0 entnorm

Reads outputs/<llm>/<dataset>/<run>/eval/<dataset>/summary_val.json (written by eval_val).
Refuses to compare runs whose labels or answers differ: their validation AUROCs measure
different tasks, so choosing between them by score would be choosing the easiest labels.
Prints the single qsub command that evaluates the winner on test.

Tie rule (docs/final_config.md §2): the FIRST run listed is the reference (architecture A, the paper's
equations as written). Another run wins only if its mean beats the reference by more than one
validation std (the larger of the two stds); otherwise the reference is kept.
The printed command carries the winner's model and label overrides, rebuilt from its saved
seed0/config.json, because evaluation rebuilds the model from the config.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--exps", nargs="+", required=True, help="experiment yaml names (configs/experiments)")
    ap.add_argument("--runs", nargs="*", default=None, help="run names if they differ from the yaml run_name "
                                                          "(same order as --exps)")
    ap.add_argument("--llm", default="mistral-7b-instruct")
    args = ap.parse_args()
    rows = []
    for i, exp in enumerate(args.exps):
        ov = [f"llm.preset={args.llm}"] + ([f"train.run_name={args.runs[i]}"] if args.runs else [])
        cfg = load_config(f"configs/experiments/{exp}.yaml", args.dataset, ov)
        run = cfg["train"]["run_name"]
        f = Path(cfg["paths"]["output_dir"]) / args.llm / args.dataset / run / "eval" / args.dataset / "summary_val.json"
        if not f.exists() and (f.parent / "summary.json").exists():
            f = f.parent / "summary.json"  # final summaries also hold the validation numbers
        if not f.exists():
            print(f"  {exp:14s} {run:16s} missing {f} (run STAGES=eval_val first)")
            continue
        s = json.loads(f.read_text())
        if "val_auroc" not in s:
            print(f"  {exp:14s} {run:16s} {f} predates validation reporting: re-run it with STAGES=eval_test "
                  "(Phase A) or STAGES=eval_val")
            continue
        rows.append((exp, run, s["val_auroc"]["mean"], s["val_auroc"]["std"], s.get("cache_tag"), s.get("label_set"),
                     f.parents[2] / "seed0" / "config.json"))
    if not rows:
        sys.exit("nothing to compare")
    tasks = {(r[4], r[5]) for r in rows}
    if len(tasks) > 1:
        sys.exit(f"refusing: runs use different answers/labels {tasks}; compare runs within one setting only")
    print(f"\n{args.dataset}: validation AUROC (mean ± std over 5 seeds), setting cache_tag/labels = {tasks.pop()}")
    for exp, run, m, sd, *_ in sorted(rows, key=lambda r: -r[2]):
        print(f"  {exp:14s} {run:16s} {m:.4f} ± {sd:.4f}")
    ref = rows[0]
    best = max(rows, key=lambda r: r[2])
    margin = max(best[3], ref[3])
    if best is not ref and best[2] - ref[2] <= margin:
        print(f"\n{best[1]} beats the reference {ref[1]} by {best[2] - ref[2]:.4f} <= one std ({margin:.4f}): "
              f"tie, the reference is kept")
        best = ref
    ov = []
    if best[6].exists():
        bc = json.loads(best[6].read_text())
        rc = json.loads(ref[6].read_text()) if ref[6].exists() else {}
        ov += [f"model.{k}={str(v).lower() if isinstance(v, bool) else v}"
               for k, v in bc.get("model", {}).items() if rc.get("model", {}).get(k) != v]
        # memory-only settings (micro-batch + accumulation, same effective batch): evaluation
        # loaders use train.batch_size, so keep the winner's value
        ov += [f"train.{k}={bc['train'][k]}" for k in ("batch_size", "grad_accum_steps")
               if k in bc.get("train", {}) and rc.get("train", {}).get(k) != bc["train"][k]]
        lab = bc.get("labels") or {}
        if lab.get("set"):
            ov += [f"labels.set={lab['set']}", f"labels.method={lab['method']}"]
    else:
        print(f"warning: {best[6]} missing; add the run's EXTRA_OVERRIDES by hand")
    run_arg = f",RUN={best[1]}" if args.runs else ""
    ov_arg = f",EXTRA_OVERRIDES=\"{' '.join(ov)}\"" if ov else ""
    print(f"\nselected on validation: {best[0]} ({best[1]})\nfinal test evaluation (run once):\n"
          f"  qsub -v DATASET={args.dataset},EXP={best[0]}{run_arg}{ov_arg},STAGES=eval_test run_experiment.pbs")

if __name__ == "__main__":
    main()
