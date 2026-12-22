"""Collect every experiment's results into tables (CSV + Markdown). CPU only, reads saved files.

    python scripts/aggregate_results.py
      -> results/all_results.csv / .md   every run (final, val-only, extra test pool)
      -> results/final_table.md          baseline | previous final | new final | paper | gap | 95% CI |
                                         length-only | length-controlled   (one row per dataset)
                                         + a separate "SENSITIVITY" table for the pre-declared
                                         sensitivity runs in final_runs.yaml (never the main result)

Scans outputs/<llm>/<dataset>/<run>/eval/<eval_dataset>/
  summary.json        final (val + test, ~150 test questions)
  summary_val.json    tuning only (test columns stay empty)
  summary_xtest.json  extra held-out test pool (src.eval_xtest, up to 1,000 questions)

95% CI = bootstrap over test questions of the seed-mean AUROC (same resample for all 5 seeds). It
is read from the summary when present, else computed here from the saved seed<k>_predictions.csv.
Which run is "baseline / previous final / new final" for each dataset is fixed in
configs/final_runs.yaml (written before the final test run, docs/final_config.md).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.metrics import bootstrap_mean_auroc_ci  # noqa: E402

# TrackLGD Table 2 (AUROC) per LLM preset
PAPER = {"mistral-7b-instruct": {"truthfulqa": 0.9105, "triviaqa": 0.9308, "sciq": 0.9086, "halueval": 0.9448},
         "llama3-8b-instruct": {"truthfulqa": 0.8897, "triviaqa": 0.9010, "sciq": 0.9030, "halueval": 0.9395},
         "gemma2-9b": {"truthfulqa": 0.9068, "triviaqa": 0.9271, "sciq": 0.9684, "halueval": 0.9311}}
DATASETS = ("truthfulqa", "triviaqa", "sciq", "halueval")


def ms(d, k, nd=3):
    v = d.get(k)
    return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}" if isinstance(v, dict) else ""


def ci_str(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci and not any(np.isnan(ci)) else ""


def ci_from_predictions(eval_dir: Path, seeds: list[int], prefix: str = "") -> list[float] | None:
    files = [eval_dir / f"seed{s}_{prefix}predictions.csv" for s in seeds]
    if not files or not all(f.exists() for f in files):
        return None
    per = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            per.append({r["id"]: (int(r["label"]), float(r["p"])) for r in csv.DictReader(fh)})
    ids = sorted(per[0])
    y = np.array([per[0][i][0] for i in ids])
    P = np.stack([[d[i][1] for i in ids] for d in per])
    return bootstrap_mean_auroc_ci(y, P, 1000, seed=0)


def collect() -> list[dict]:
    rows = []
    for f in sorted((ROOT / "outputs").glob("*/*/*/eval/*/summary*.json")):
        llm, train_ds, run, _, eval_ds = f.parts[-6:-1]
        s = json.loads(f.read_text())
        kind = {"summary.json": "final (test)", "summary_val.json": "val only",
                "summary_xtest.json": "extra test pool"}.get(f.name)
        if kind is None:
            continue
        if kind == "val only" and (f.parent / "summary.json").exists():
            continue  # the final file already holds the val numbers
        paper = PAPER.get(llm, {}).get(eval_ds) if train_ds == eval_ds else None
        if kind == "extra test pool":
            auroc_d, n, pos = s.get("xtest_auroc"), s.get("n_xtest"), s.get("xtest_pos_rate")
            ci = s.get("xtest_auroc_ci95_seedmean")
            lo = s.get("xtest_length_only_auroc")
            lc = ms(s, "xtest_length_controlled_auroc")
        else:
            auroc_d, n, pos = s.get("test_auroc"), s.get("n_test", ""), s.get("test_pos_rate")
            ci = s.get("test_auroc_ci95_seedmean")
            if ci is None and kind == "final (test)":
                ci = ci_from_predictions(f.parent, s.get("seeds", [0, 1, 2, 3, 4]))
            lo = s.get("length_baseline_auroc_answer_tokens")
            lc = ms(s, "length_controlled_auroc")
        auroc = auroc_d.get("mean") if isinstance(auroc_d, dict) else None
        rows.append({
            "llm": llm, "dataset": eval_ds, "train_dataset": train_ds, "experiment": run,
            "answers": s.get("cache_tag") or "baseline", "labels": s.get("label_set") or "generation",
            "status": kind,
            "val_auroc": ms(s, "val_auroc"),
            "test_auroc": f"{auroc_d['mean']:.3f} ± {auroc_d['std']:.3f}" if isinstance(auroc_d, dict) else "",
            "ci95": ci_str(ci),
            "f1@0.5": ms(s, "test_f1"), "f1@val_thr": ms(s, "test_f1_valthr_maxf1") or ms(s, "xtest_f1_valthr_maxf1"),
            "ece_before": ms(s, "test_ece"), "ece_after_beta": ms(s, "test_ece_beta"),
            "length_only_auroc": f"{lo:.3f}" if lo is not None else "",
            "length_controlled_auroc": lc,
            "gain_over_length": ms(s, "tracklgd_gain_over_length"),
            "paper_auroc": f"{paper:.3f}" if paper else "",
            "gap": f"{auroc - paper:+.3f}" if (paper and auroc is not None) else "",
            "n_test": n, "test_pos_rate": f"{pos:.2f}" if pos is not None else "",
        })
    return rows


def write_table(path: Path, rows: list[dict]):
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md


def final_table(rows: list[dict], llm: str = "mistral-7b-instruct") -> list[dict]:
    spec_file = ROOT / "configs" / "final_runs.yaml"
    spec = yaml.safe_load(spec_file.read_text()) if spec_file.exists() else {}
    idx = {(r["dataset"], r["experiment"], r["status"]): r for r in rows
           if r["llm"] == llm and r["dataset"] == r["train_dataset"]}
    out = []
    for ds in DATASETS:
        sp = (spec or {}).get(ds) or {}
        get = lambda run, st="final (test)": idx.get((ds, run, st), {}) if run else {}
        base, prev, new = get(sp.get("baseline")), get(sp.get("previous_final")), get(sp.get("new_final"))
        newx = get(sp.get("new_final"), "extra test pool")
        main = new or prev or base
        out.append({
            "dataset": ds,
            "baseline": base.get("test_auroc", ""),
            "previous final": prev.get("test_auroc", ""),
            "new final": (new.get("test_auroc", "") or ("(not run yet)" if sp.get("new_final") else ""))
                         + (" †" if sp.get("notes") else ""),
            "paper": main.get("paper_auroc", ""),
            "gap": main.get("gap", ""),
            "95% CI (test, ~150)": main.get("ci95", ""),
            "new final, extra test (n)": (f"{newx['test_auroc']} {newx['ci95']} (n={newx['n_test']})" if newx else ""),
            "length-only": main.get("length_only_auroc", ""),
            "length-controlled": main.get("length_controlled_auroc", ""),
            "runs (baseline / prev / new)": " / ".join(str(sp.get(k) or "-") for k in ("baseline", "previous_final", "new_final")),
        })
    return out


def final_notes(rows: list[dict], llm: str = "mistral-7b-instruct") -> list[str]:
    """Notes under the final table (final_runs.yaml: <dataset>.notes), with {placeholders} filled
    from that dataset's new-final test row, so the numbers always match the table. Reporting only."""
    spec_file = ROOT / "configs" / "final_runs.yaml"
    spec = yaml.safe_load(spec_file.read_text()) if spec_file.exists() else {}
    idx = {(r["dataset"], r["experiment"], r["status"]): r for r in rows
           if r["llm"] == llm and r["dataset"] == r["train_dataset"]}
    out = []
    for ds in DATASETS:
        sp = (spec or {}).get(ds) or {}
        notes = sp.get("notes") or []
        if not notes:
            continue
        r = idx.get((ds, sp.get("new_final"), "final (test)"), {})
        sens = (sp.get("sensitivity") or [{}])[0].get("run")
        rs = idx.get((ds, sens, "final (test)"), {}) if sens else {}
        vals = {k: r.get(k, "?") for k in ("n_test", "test_auroc", "length_only_auroc", "length_controlled_auroc")}
        # exact positive count from the run's own summary (the table row rounds the rate)
        sf = ROOT / "outputs" / llm / ds / str(sp.get("new_final")) / "eval" / ds / "summary.json"
        try:
            sj = json.loads(sf.read_text())
            vals["n_test_pos"] = round(sj["test_pos_rate"] * sj["n_test"])
        except (OSError, KeyError, TypeError, ValueError):
            vals["n_test_pos"] = "?"
        vals["sens_test_auroc"] = rs.get("test_auroc", "(not run yet)")
        for i, n in enumerate(notes):
            out.append(f"- † **{ds}**{f' ({i + 1})' if len(notes) > 1 else ''}: {n.format(**vals)}")
    return out


def sensitivity_table(rows: list[dict], llm: str = "mistral-7b-instruct") -> list[dict]:
    """Pre-declared sensitivity runs (final_runs.yaml: <dataset>.sensitivity), shown next to the
    primary new final. Reporting only: no decision reads this table."""
    spec_file = ROOT / "configs" / "final_runs.yaml"
    spec = yaml.safe_load(spec_file.read_text()) if spec_file.exists() else {}
    idx = {(r["dataset"], r["experiment"], r["status"]): r for r in rows
           if r["llm"] == llm and r["dataset"] == r["train_dataset"]}
    out = []
    for ds in DATASETS:
        sp = (spec or {}).get(ds) or {}
        prim = idx.get((ds, sp.get("new_final"), "final (test)"), {}) if sp.get("new_final") else {}
        for item in sp.get("sensitivity") or []:
            r = idx.get((ds, item["run"], "final (test)"), {})
            v = idx.get((ds, item["run"], "val only"), {})
            out.append({
                "dataset": ds,
                "run (SENSITIVITY)": item["run"],
                "what changes": item.get("what", ""),
                "labels": (r or v).get("labels", ""),
                "val AUROC": (r or v).get("val_auroc", ""),
                "test AUROC": r.get("test_auroc", "") or "(not run yet)",
                "95% CI (test)": r.get("ci95", ""),
                "test pos rate": r.get("test_pos_rate", ""),
                "primary new final (labels, test AUROC)": (f"{prim['labels']}, {prim['test_auroc']}"
                                                           if prim else "(not run yet)"),
            })
    return out


def main():
    rows = collect()
    if not rows:
        sys.exit("no summaries under outputs/")
    rows.sort(key=lambda r: (r["llm"], r["dataset"], r["train_dataset"] != r["dataset"], r["status"], r["experiment"]))
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    with open(res / "all_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    write_table(res / "all_results.md", rows)
    ft = final_table(rows)
    md = write_table(res / "final_table.md", ft)
    notes = final_notes(rows)
    if notes:
        block = "\n**Notes (†)** (configs/final_runs.yaml; flags fixed before or at selection, see docs/final_config.md §3):\n\n"
        with open(res / "final_table.md", "a", encoding="utf-8") as fh:
            fh.write(block + "\n".join(notes) + "\n")
        md += [block] + notes
    sens = sensitivity_table(rows)
    if sens:
        note = ("\n## SENSITIVITY ANALYSIS (pre-declared 2026-10-31; not the main result)\n\n"
                "Same answers and setup as the primary run; only the TruthfulQA label set changes. "
                "The primary result is the `new final` column above (pre-registered strict_judge labels). "
                "These runs were never used to choose anything.\n\n")
        tmp = res / "_sens.md"
        smd = write_table(tmp, sens)
        tmp.unlink()
        with open(res / "final_table.md", "a", encoding="utf-8") as fh:
            fh.write(note + "\n".join(smd) + "\n")
        md += [note] + smd
    print("\n".join(md))
    print(f"\nwrote {res / 'all_results.csv'}, {res / 'all_results.md'} and {res / 'final_table.md'}")


if __name__ == "__main__":
    main()
