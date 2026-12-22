"""§30 (2026-12-11): LA2 entropy sweep table, VALIDATION ONLY (CPU; saved files only; refits nothing). Writes docs/la2_sweep.md / .json.

    python scripts/la2sweep_table.py

Per (LLM, dataset, graph) cell: the λ = 1 reference (existing mllm_g / mllm_r, read-only) and the 5 §30 conditions. Val is also the
early-stopping set: every val AUROC is optimistic, equally for all conditions. Decision rule (docs/beat_plan.md §30): Δ = seed-mean val
AUROC − reference, paired question bootstrap 95% CI (final_tables_mllm.draws, 1,000 draws, seed 0); "better" if CI low > 0, "worse" if CI
high < 0; "consistent validation evidence" only if better in >= 4 of the 6 G cells and worse in none. Each condition is labelled
complete / incomplete (k/5 seeds) / failed / not run; only complete conditions enter the comparisons and the decision.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables_mllm as FT  # noqa: E402
from src.plus import la2sweep as S  # noqa: E402

CONDS = ["ref", *S.CONDS]
LABEL = {"ref": "λ 1, none (reference)", "lam0": "λ 0", "lam0p001": "λ 0.001", "lam0p01": "λ 0.01", "lam0p1": "λ 0.1", "ln1": "λ 1, log_nodes"}
SHORT = {"qwen2-7b-instruct": "Qwen2-7B", "llama2-7b-chat": "Llama-2-7B", "mistral-7b-instruct": "Mistral-7B"}


def run_path(out: Path, new: Path, llm: str, ds: str, gr: str, c: str) -> Path:
    return (out / llm / ds / f"mllm_{gr}") if c == "ref" else (new / llm / ds / S.run_name(gr, c))


def status_of(d: Path, ds: str) -> dict:
    """complete | failed | incomplete (k/5 seeds) | not run. complete = 5 seeds with done.json AND summary_val.json with 5 values.
    failed = not complete and the LAST recorded invocation (train or eval_val) has status failed. Anything else that exists = incomplete."""
    d = Path(d)
    if not d.exists():
        return {"status": "not run", "seeds_done": 0}
    k = S.seeds_done(d)
    sv = d / "eval" / ds / "summary_val.json"
    n_val = len(json.loads(sv.read_text())["val_auroc"]["values"]) if sv.exists() else 0
    if k == len(S.SEEDS) and n_val == len(S.SEEDS):
        return {"status": "complete", "seeds_done": k}
    recs = sorted(S.read_records(d / "resources_train.json") + S.read_records(d / "resources_eval_val.json"), key=lambda r: r.get("t", 0.0))   # epoch seconds (sub-second); records without it sort first
    if recs and recs[-1].get("status") == "failed":
        return {"status": "failed", "seeds_done": k, "error": recs[-1].get("error"), "stage": recs[-1].get("stage")}
    note = "" if k < len(S.SEEDS) else ", not evaluated"
    return {"status": f"incomplete ({k}/{len(S.SEEDS)} seeds{note})", "seeds_done": k}


def peak_gib(d: Path) -> float | None:
    p = [r["peak_allocated_gib"] for r in S.read_records(Path(d) / "resources_train.json") if r.get("peak_allocated_gib") is not None]
    return max(p) if p else None


def load_run(d: Path, ds: str) -> dict | None:
    if status_of(d, ds)["status"] != "complete":
        return None
    sv = d / "eval" / ds / "summary_val.json"
    s = json.loads(sv.read_text())
    H = [list(csv.DictReader(open(d / f"seed{k}" / "history.csv"))) for k in S.SEEDS]
    best = [int(np.argmax([float(h["val_auroc"]) for h in hh])) for hh in H]
    ent = lambda e: float(np.median([float(hh[min(e, len(hh) - 1)]["entropy"]) for hh in H]))  # noqa: E731
    P = list(csv.DictReader(open(d / "eval" / ds / "val_predictions.csv")))
    return {"auroc": s["val_auroc"]["mean"], "auroc_std": s["val_auroc"]["std"], "auroc_seeds": s["val_auroc"]["values"],
            "aupr": s["val_aupr"]["mean"], "f1_05": s["val_f1"]["mean"], "f1_valthr_insample": s["val_f1_maxf1_insample"]["mean"],
            "ece": s["val_ece"]["mean"], "brier": s["val_brier"]["mean"], "best_epoch": float(np.mean(best)),
            "epochs": float(np.mean([len(hh) for hh in H])),
            "train_H_median_ep0": ent(0), "train_H_median_ep1": ent(1), "train_H_median_ep2": ent(2),
            "train_H_median_best": float(np.median([float(hh[b]["entropy"]) for hh, b in zip(H, best)])),
            "train_ce_median_best": float(np.median([float(hh[b]["ce"]) for hh, b in zip(H, best)])),
            "train_s_per_seed": float(np.mean([sum(float(h["time_s"]) for h in hh) for hh in H])),
            "peak_alloc_gib": peak_gib(d),
            "ids": [r["id"] for r in P], "y": np.array([int(r["label"]) for r in P]),
            "P": np.array([[float(r[f"p_seed{k}"]) for r in P] for k in S.SEEDS])}


def cell(out: Path, new: Path, llm: str, ds: str, gr: str) -> dict:
    runs = {c: load_run(run_path(out, new, llm, ds, gr, c), ds) for c in CONDS}
    stat = {c: status_of(run_path(out, new, llm, ds, gr, c), ds) for c in CONDS}
    dg_f = new / llm / ds / f"diag_{gr}.json"
    dg = json.loads(dg_f.read_text()) if dg_f.exists() else {}
    ref = runs["ref"]
    assert ref is not None, (llm, ds, gr, "reference missing")
    D = FT.draws([len(ref["ids"])])
    bref = np.array([FT.stat_auc([(ref["y"], ref["P"])], d) for d in D])
    res = {}
    for c, r in runs.items():
        if r is None:
            res[c] = stat[c]
            continue
        e = {"status": "complete", **{k: v for k, v in r.items() if k not in ("ids", "y", "P")}}
        if c != "ref":
            pos = {i: j for j, i in enumerate(r["ids"])}
            assert set(pos) == set(ref["ids"]), (llm, ds, gr, c, "val ids differ")
            ix = np.array([pos[i] for i in ref["ids"]])
            y, Pm = r["y"][ix], r["P"][:, ix]
            assert np.array_equal(y, ref["y"]), (llm, ds, gr, c, "val labels differ")
            A = FT.stat_auc([(y, Pm)])
            assert abs(A - r["auroc"]) < 1e-6, (llm, ds, gr, c, A, r["auroc"])
            b = np.array([FT.stat_auc([(y, Pm)], d) for d in D])
            ci = FT.q(b - bref)
            e.update({"delta": A - ref["auroc"], "delta_ci95": ci, "better": bool(ci[0] > 0), "worse": bool(ci[1] < 0),
                      "seeds_higher": int(sum(a > b_ for a, b_ in zip(r["auroc_seeds"], ref["auroc_seeds"])))})
        if c in dg:
            sd = dg[c]["seeds"]
            for k in ("H_norm", "H_nats", "top1_mass", "layer_H_norm", "top_layer_mass", "token_H_norm", "top_token_mass", "val_ce"):
                e[f"val_{k}" if not k.startswith("val_") else k] = float(np.mean([sd[f"seed{s}"][k] for s in S.SEEDS]))
            e["val_H_norm_seeds"] = [sd[f"seed{s}"]["H_norm"] for s in S.SEEDS]
            e["top_layers_seeds"] = [int(np.argmax(sd[f"seed{s}"]["top_layer_hist"])) for s in S.SEEDS]
        res[c] = e
    xs = [(a, h) for c in CONDS if "val_H_norm_seeds" in res[c] for a, h in zip(res[c]["auroc_seeds"], res[c]["val_H_norm_seeds"])]
    if len(xs) >= 10:
        rho, p = spearmanr([a for a, _ in xs], [h for _, h in xs])
        res["_collapse_assoc"] = {"n_runs": len(xs), "spearman_valAUROC_vs_valHnorm": float(rho), "p": float(p)}
    return res


def decide(R: dict) -> dict:
    out = {}
    for c in S.CONDS:
        g = [R[k][c] for k in R if k.endswith(" G") and "delta" in R[k][c]]
        out[c] = {"G_cells_run": len(g), "better": sum(x["better"] for x in g), "worse": sum(x["worse"] for x in g),
                  "consistent_validation_evidence": bool(len(g) == 6 and sum(x["better"] for x in g) >= 4 and not any(x["worse"] for x in g))}
    return out


def f(x, d=4):
    return "–" if x is None else f"{x:.{d}f}"


def markdown(R: dict, dec: dict) -> str:
    L = ["# §30 LA2 entropy-regularisation sweep — VALIDATION ONLY", "",
         "Reference = the existing §20 runs (λ 1, H unnormalised). Each condition changes only train.entropy_lambda / entropy_norm (guarded",
         "against the reference's saved config). Val (300 answers) is also the early-stopping set, so every val AUROC is optimistic, equally for",
         "all conditions. Δ = seed-mean val AUROC − reference [paired question bootstrap 95% CI]; 'seeds ↑' = seeds (paired by index) above the",
         "reference. F1 @ val thr is IN-SAMPLE (threshold chosen on the same val answers). H(ω): train epoch medians over seeds (history.csv);",
         "val H_norm = H/ln(L·N) at the best checkpoint (diagnostics). No sealed test was read.", ""]
    for key, res in R.items():
        L += [f"## {key}", "", "| condition | val AUROC ± std | Δ [95% CI] | seeds ↑ | AUPRC | F1@0.5 | F1@val thr | ECE | Brier | best ep | "
              "train H ep0→ep1→best | val H_norm | top-1 ω | layer H | token H | val CE | s/seed | peak GiB |",
              "|" + "---|" * 18]
        for c in CONDS:
            e = res[c]
            if e.get("status") != "complete":
                L.append(f"| {LABEL[c]} | {e['status']}{' (' + e['stage'] + ')' if e.get('stage') else ''} |" + " |" * 16)
                continue
            dl = f"{e['delta']:+.4f} [{e['delta_ci95'][0]:+.4f}, {e['delta_ci95'][1]:+.4f}]" if "delta" in e else "–"
            L.append(f"| {LABEL[c]} | {e['auroc']:.4f} ± {e['auroc_std']:.4f} | {dl} | {e.get('seeds_higher', '–')} | {e['aupr']:.4f} | "
                     f"{e['f1_05']:.3f} | {e['f1_valthr_insample']:.3f} | {e['ece']:.3f} | {e['brier']:.3f} | {e['best_epoch']:.1f} | "
                     f"{e['train_H_median_ep0']:.2f}→{e['train_H_median_ep1']:.3f}→{e['train_H_median_best']:.3f} | {f(e.get('val_H_norm'), 3)} | "
                     f"{f(e.get('val_top1_mass'), 3)} | {f(e.get('val_layer_H_norm'), 3)} | {f(e.get('val_token_H_norm'), 3)} | "
                     f"{f(e.get('val_ce'), 3)} | {e['train_s_per_seed']:.0f} | {f(e['peak_alloc_gib'], 2) if e['peak_alloc_gib'] else 'not recorded'} |")
        if "_collapse_assoc" in res:
            a = res["_collapse_assoc"]
            L += ["", f"Collapse vs performance (descriptive): Spearman(val AUROC, val H_norm) over {a['n_runs']} runs = {a['spearman_valAUROC_vs_valHnorm']:+.2f} (p {a['p']:.3f})."]
        L.append("")
    L += ["## Decision (rule fixed in §30)", "", "| condition | G cells run | better | worse | consistent validation evidence |", "|---|---|---|---|---|"]
    for c, d in dec.items():
        L.append(f"| {LABEL[c]} | {d['G_cells_run']} | {d['better']} | {d['worse']} | {'YES' if d['consistent_validation_evidence'] else 'no'} |")
    return "\n".join(L) + "\n"


def main(out: Path = ROOT / "outputs", new: Path = ROOT / S.OUT_ROOT, docs: Path = ROOT / "docs") -> dict:
    R = {}
    for gr in ("g", "r"):
        for llm in S.LLMS:
            for ds in S.DATASETS:
                R[f"{SHORT[llm]} / {ds} / {gr.upper()}"] = cell(out, new, llm, ds, gr)
    dec = decide(R)
    (docs / "la2_sweep.json").write_text(json.dumps({"section": "§30", "validation_only": True, "results": R, "decision": dec}, indent=1) + "\n")
    md = markdown(R, dec)
    (docs / "la2_sweep.md").write_text(md)
    print(md)
    return {"results": R, "decision": dec}


if __name__ == "__main__":
    main()
