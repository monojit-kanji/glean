"""§28.B / §28.14 (2026-11-30): SVAMP post-hoc table, Llama-2 13B and 7B (CPU; saved predictions, labels and signals only; refits nothing).
Writes docs/svamp_posthoc.md and .json. EVERY number: "post-hoc (number_eq relabelling; test results under the first-number rule were
already seen)".

Per LLM (13B: cwse_g / cwse_probes on fresh set cwse13b; 7B: cwse7r_g / cwse7r_probes on cwse7r; the number_eq models: *_eq on
cwse13b_eq28 / cwse7r_eq28; the same 300 sealed SVAMP answers) and method (G, SAPLMA, linear_last, linear_mean, certainty-only):
  three configurations: OLD models + OLD (first-number) labels = the reported numbers (cross-checked against docs/cwse13b_comparison.json /
  docs/cwse7r_comparison.json); OLD models + number_eq labels (saved predictions re-scored); number_eq models + number_eq labels (the §28.14
  scoring jobs, cross-checked against their summaries).
  (a) AUROC seed mean ± std [paired question bootstrap 95% CI, 1,000 draws, seed 0: scripts/final_tables_mllm.draws, the SAME draws for
  every row]; (b) CWSE-style (SVAMP: all 300, scripts/cwse_table.subsets); G − SAPLMA with its paired 95% CI; length-only AUROC;
  hallucination rates under both rules; label changes per split. CWSE reported values (13B 0.879, 7B 0.843) are descriptive only; no claim.

    python scripts/svamp28_table.py            # needs the §28.14 scoring outputs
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
import src.plus.svamp28 as S  # noqa: E402

LABEL = "post-hoc (number_eq relabelling; test results under the first-number rule were already seen)"
SEEDS, PROBES = T7.SEEDS, T7.PROBES
METHODS = ["G", "SAPLMA", "linear_last", "linear_mean", "certainty-only"]
LL = {"13B": {"P": "llama2-13b-chat", "g": "cwse_g", "p": "cwse_probes", "fs": "cwse13b", "eq": "cwse13b_eq28", "cwse": 0.879,
              "reported": "docs/cwse13b_comparison.json", "dev": "cwse13b", "sealed": "cwse13b_sealed"},
      "7B": {"P": "llama2-7b-chat", "g": "cwse7r_g", "p": "cwse7r_probes", "fs": "cwse7r", "eq": "cwse7r_eq28", "cwse": 0.843,
             "reported": "docs/cwse7r_comparison.json", "dev": "cwse7r", "sealed": "cwse7r_sealed"}}
CONFIGS = [("old_models_old_labels", "old models, first-number labels (REPORTED)"),
           ("old_models_eq_labels", "old models, number_eq test labels"),
           ("eq_models_eq_labels", "number_eq models, number_eq test labels")]


def load_preds(out: Path, preset: str, g: str, p: str, fs: str) -> dict:
    d = out / preset / "svamp" / g / "eval" / f"svamp_{fs}"
    R = [FT.rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
    ids = [r["id"] for r in R[0]]
    assert all([r["id"] for r in x] == ids for x in R)
    y = np.array([int(r["label"]) for r in R[0]])
    M = {"G": {"P": np.array([[float(r["p"]) for r in x] for x in R]), "job": json.loads((d / "summary.json").read_text())["test_auroc"]["mean"]}}
    pb = out / preset / "svamp" / p / "plus_probes" / fs
    T = FT.rows(pb / "test_predictions.csv")
    pos = {r["id"]: j for j, r in enumerate(T)}
    assert set(pos) == set(ids)
    T = [T[pos[i]] for i in ids]
    assert [int(r["label"]) for r in T] == list(y), "G and probe files hold different labels"
    Sm = json.loads((pb / "summary_test.json").read_text())["methods"]
    for m, k in PROBES.items():
        M[m] = {"P": np.array([[float(r[f"{k}_seed{s}"]) for r in T] for s in SEEDS]), "job": Sm[k]["test_auroc"]["mean"]}
    return {"ids": ids, "y": y, "M": M}


def stats(y: np.ndarray, M: dict, ids: list[str], D, lens: np.ndarray, check_job: bool) -> dict:
    subs = T7.subsets(ids, "svamp")
    res, boot = {"n": int(len(y)), "hallucination_rate": float(y.mean()), "methods": {}}, {}
    for m in METHODS:
        Pm = M[m]["P"]
        A = FT.stat_auc([(y, Pm)])
        if check_job and M[m].get("job") is not None:
            assert abs(A - M[m]["job"]) < 1e-6, (m, A, M[m]["job"])
        boot[m] = np.array([FT.stat_auc([(y, Pm)], d) for d in D])
        sb = [float(np.mean([FT.auc(y[ii], q) for q in Pm])) for ii in subs]
        res["methods"][m] = {"auroc": A, "auroc_seed_std": float(np.std([FT.auc(y, q) for q in Pm])), "auroc_ci95": FT.q(boot[m]),
                             "cwse_style_auroc": float(np.mean(sb)), "n_seeds": int(Pm.shape[0])}
    res["G_minus_SAPLMA"] = {"diff": res["methods"]["G"]["auroc"] - res["methods"]["SAPLMA"]["auroc"], "ci95": FT.q(boot["G"] - boot["SAPLMA"])}
    res["length_only_auroc"] = FT.stat_auc([(y, lens)])
    res["length_only_ci95"] = FT.q([FT.stat_auc([(y, lens)], d) for d in D])
    return res


def cell(llm: str, out: Path, cache: Path, proc: Path, docs: Path) -> dict:
    c = LL[llm]
    old = load_preds(out, c["P"], c["g"], c["p"], c["fs"])
    new = load_preds(out, c["P"], c["g"] + "_eq", c["p"] + "_eq", c["eq"])
    ids = new["ids"]
    po = {i: j for j, i in enumerate(old["ids"])}
    assert set(po) == set(ids), "old and new scorings hold different ids"
    ix = np.array([po[i] for i in ids])
    old = {"ids": ids, "y": old["y"][ix], "M": {m: {"P": v["P"][:, ix], "job": v["job"]} for m, v in old["M"].items()}}
    sd = cache / f"{c['P']}__{c['sealed']}" / "svamp"
    lab_eq = json.loads((sd / "labels" / f"{S.RULE}.json").read_text())["labels"]
    lab_old = json.loads((sd / "labels" / "number.json").read_text())["labels"]
    y_eq = np.array([int(lab_eq[i]) for i in ids]); y_old = np.array([int(lab_old[i]) for i in ids])
    assert (old["y"] == y_old).all(), "old predictions do not carry the old labels"
    assert (new["y"] == y_eq).all(), "number_eq scoring does not carry the number_eq labels"
    sig = json.loads((sd / "plus" / "signals.json").read_text())["signals"]
    lp = np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in ids])
    cert = {"P": np.nan_to_num(-lp, nan=np.nanmax(-lp))[None, :], "job": None}
    lens = np.array([float(sig[i]["n_answer"]) for i in ids])[None, :]
    for X in (old, new):
        X["M"]["certainty-only"] = cert
    D = FT.draws([len(ids)])
    res = {"n": len(ids), "draws_sha16": FT.draws_sha(D), "cwse_reported": c["cwse"], "configs": {}}
    res["configs"]["old_models_old_labels"] = stats(y_old, old["M"], ids, D, lens, True)
    res["configs"]["old_models_eq_labels"] = stats(y_eq, old["M"], ids, D, lens, False)
    res["configs"]["eq_models_eq_labels"] = stats(y_eq, new["M"], ids, D, lens, True)
    rf = docs / Path(c["reported"]).name
    rep = json.loads(rf.read_text()) if rf.exists() else None
    if rep is not None:
        R = rep["results"]["svamp"]
        for m in METHODS:
            assert abs(R["methods"][m]["auroc"] - res["configs"]["old_models_old_labels"]["methods"][m]["auroc"]) < 1e-9, (llm, m)
        assert abs(R["hallucination_rate"] - res["configs"]["old_models_old_labels"]["hallucination_rate"]) < 1e-12
        res["reported_crosscheck"] = f"old-label AUROCs and hallucination rate = {c['reported']} (identical)"
    res["label_changes"] = {}
    for tag in (c["dev"], c["sealed"]):
        r = S.relabel_tag(c["P"], tag, write=False, cache=cache, proc=proc)
        res["label_changes"][tag] = r["per_split"]
    for name, rn in (("val_eq_models", c["g"] + "_eq"), ("val_old_models", c["g"])):
        v = json.loads((out / c["P"] / "svamp" / rn / "eval" / "svamp" / "summary_val.json").read_text())["val_auroc"]
        res[name] = {"G_val_auroc": v["mean"], "std": v["std"]}
    return res


def fm(x: dict) -> str:
    return f"{x['auroc']:.4f} ± {x['auroc_seed_std']:.4f} [{x['auroc_ci95'][0]:.4f}, {x['auroc_ci95'][1]:.4f}]"


def markdown(res: dict) -> str:
    L = [f"# SVAMP post-hoc relabelling (§28 Part B): Llama-2 13B and 7B", "", f"**{LABEL}.**", "",
         "The first-number rule mislabelled equation-style answers; this was found AFTER the 7B and 13B SVAMP sealed results were seen",
         "(docs/filler_robustness.md Part 3). The rule number_eq (§28.B) takes the first number after the LAST '='. It was accepted by the",
         "user's blind check of 50 13B test answers (48/50 agree, threshold >= 45; §28.13 / §28.14). The reported first-number results are NOT",
         "replaced; 13B SVAMP stays excluded from the paper's claims (§25b.7) unless the user decides otherwise. No claim is attached here.", "",
         "(a) AUROC seed mean ± std [paired question bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style AUROC (SVAMP: all 300 answers, so",
         "(b) equals the seed mean of (a)). CWSE values are REPORTED (Wang, Liao & Zhang 2026) on other answers with other labels: descriptive only.", ""]
    for llm, r in res.items():
        c = r["configs"]
        L += [f"## Llama-2 {llm} (n {r['n']}; CWSE reported {r['cwse_reported']:.3f})", "",
              "| Method | " + " | ".join(t for _, t in CONFIGS) + " |", "|---|" + "---|" * len(CONFIGS)]
        for m in METHODS:
            L.append(f"| {m} | " + " | ".join(fm(c[k]["methods"][m]) for k, _ in CONFIGS) + " |")
        L.append("| (b) CWSE-style, G | " + " | ".join(f"{c[k]['methods']['G']['cwse_style_auroc']:.4f}" for k, _ in CONFIGS) + " |")
        L.append("| G − SAPLMA [95% CI] | " + " | ".join(
            f"{c[k]['G_minus_SAPLMA']['diff']:+.4f} [{c[k]['G_minus_SAPLMA']['ci95'][0]:+.4f}, {c[k]['G_minus_SAPLMA']['ci95'][1]:+.4f}]"
            for k, _ in CONFIGS) + " |")
        L.append("| length-only AUROC | " + " | ".join(f"{c[k]['length_only_auroc']:.4f}" for k, _ in CONFIGS) + " |")
        L.append("| hallucination rate | " + " | ".join(f"{c[k]['hallucination_rate']:.3f}" for k, _ in CONFIGS) + " |")
        L += ["", f"Validation AUROC of G (validation only): first-number models {r['val_old_models']['G_val_auroc']:.4f}; number_eq models "
              f"{r['val_eq_models']['G_val_auroc']:.4f} (on their own labels). {r.get('reported_crosscheck', '')}", "",
              "Label changes (first-number -> number_eq):", "", "| cache | split | n | changed | 0->1 | 1->0 | hallucinations old -> new |",
              "|---|---|---|---|---|---|---|"]
        for tag, per in r["label_changes"].items():
            for b, s in per.items():
                L.append(f"| {tag} | {b} | {s['n']} | {s['changed']} | {s['0->1']} | {s['1->0']} | {s['halluc_old']} -> {s['halluc_new']} |")
        L.append("")
    L += ["Reading guide: column 1 = the reported numbers; column 2 isolates the TEST-label effect (same models); column 3 adds the",
          "TRAIN-label effect (models retrained on number_eq train / val labels, same settings and seeds, no tuning).", ""]
    return "\n".join(L)


def main(argv=None, out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", proc: Path = ROOT / "data" / "processed",
         docs: Path = ROOT / "docs") -> dict:
    res = {llm: cell(llm, out, cache, proc, docs) for llm in LL}
    (docs / "svamp_posthoc.json").write_text(json.dumps({"label": LABEL, "rule": S.RULE, "blind_check": "48/50 (>= 45), §28.14",
                                                         "results": res}, indent=1) + "\n")
    md = markdown(res)
    (docs / "svamp_posthoc.md").write_text(md)
    print(md)
    return res


if __name__ == "__main__":
    main()
