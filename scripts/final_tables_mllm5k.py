"""§22.5 / §22.6 (2026-11-22): the 5k-train TriviaQA arm on the §20 TriviaQA sealed test, and the extended confident-
hallucination table (CPU; saved predictions, job summaries and certainty signals only; refits nothing).
Writes docs/final_results_mllm5k.md and .json.

    python scripts/final_tables_mllm5k.py

Uses scripts/final_tables_mllm.py's loaders, statistics and bootstrap draws (imported, not changed):
  * per LLM, TriviaQA: the cell's draws = final_tables_mllm.draws(sizes) in G (full train)'s question order, i.e. the SAME
    draws §21 used for that cell; their hash must equal docs/final_results_mllm.json's draws_sha16 for the cell, or nothing is
    written;
  * 5k methods: G5k (mllm_g5k), SAPLMA5k, linear_last5k, linear_mean5k (mllm_probes5k): AUROC + CI (cross-checked against the
    scoring job), F1 at the validation max-F1 threshold, length-controlled AUROC (the job's), validation AUROC (summary_val);
  * claims (§22.5): G5k − SAPLMA5k and G5k − G1.2k; each holds if the 95% CI lower end > 0; all 6 reported, no correction;
  * extended confident table (§22.6, descriptive): every LLM x dataset, the most-certain mean_logprob tercile (§21.4: the
    cell's own signals; TruthfulQA pooled over the 5 folds), AUROC + CI of G, R, SAPLMA, linear_last (full train) and
    certainty-only (−mean_logprob); TriviaQA also G5k and SAPLMA5k. G and certainty-only are cross-checked against §21's
    confident check.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables_mllm as FT  # noqa: E402

DATASETS = FT.DATASETS
M5K = ["G", "SAPLMA", "linear_last", "linear_mean"]
CONF = [("G", ""), ("R", ""), ("SAPLMA", ""), ("linear_last", "")]


def aligned(out: Path, P: str, ds: str, keys: list[tuple[str, str]]) -> tuple[list[dict], dict]:
    """Every (method, arm) loaded per group and aligned to G (full train)'s question order, as final_tables_mllm.cell does."""
    groups = list(range(5)) if ds == "truthfulqa" else [None]
    ref = [FT.load(out, P, ds, "G", "", k) for k in groups]
    data = {}
    for key in keys:
        gl = ref if key == ("G", "") else [FT.load(out, P, ds, key[0], key[1], k) for k in groups]
        for g, x in enumerate(gl):
            pos = {i: j for j, i in enumerate(x["ids"])}
            assert set(pos) == set(ref[g]["ids"]), (P, ds, key)
            idx = np.array([pos[i] for i in ref[g]["ids"]])
            x["y"], x["P"], x["ids"] = x["y"][idx], x["P"][:, idx], ref[g]["ids"]
            assert np.array_equal(x["y"], ref[g]["y"]), (P, ds, key, "labels differ")
        data[key] = gl
    return ref, data


def val_auroc(out: Path, P: str, m: str, arm: str) -> dict:
    if m in FT.RUN:
        s = json.loads((out / P / "triviaqa" / f"{FT.RUN[m]}{arm}" / "eval" / "triviaqa" / "summary_val.json").read_text())["val_auroc"]
    else:
        s = json.loads((out / P / "triviaqa" / f"mllm_probes{arm}" / "plus_probes" / "summary_val.json").read_text())
        s = s["methods"][FT.PROBE[m]]["val_auroc"]
    return {"mean": s["mean"], "std": s["std"]}


def trivia5k(out: Path, P: str, sha21: str) -> dict:
    keys = [(m, "5k") for m in M5K] + [(m, "") for m in M5K]
    ref, data = aligned(out, P, "triviaqa", keys)
    sizes = [len(x["ids"]) for x in ref]
    D = FT.draws(sizes)
    sha = FT.draws_sha(D)
    if sha != sha21:
        raise SystemExit(f"REFUSED: {P} triviaqa draws {sha} differ from §21's {sha21}")
    res = {"n": int(sum(sizes)), "draws_sha16": sha, "methods": {}, "claims": {}}
    bA = {}
    for (m, a), gl in data.items():
        G_ = [(x["y"], x["P"]) for x in gl]
        A = FT.stat_auc(G_)
        job = float(np.mean([x["job_auroc"] for x in gl]))
        assert abs(A - job) < 1e-6, (P, m, a, A, job)
        bA[(m, a)] = np.array([FT.stat_auc(G_, d) for d in D])
        if a != "5k":
            continue
        thr = [x["thr"] for x in gl]
        res["methods"][f"{m}5k"] = {"auroc": A, "auroc_ci95": FT.q(bA[(m, a)]), "f1_valthr": FT.stat_f1(G_, thr),
                                    "f1_ci95": FT.q([FT.stat_f1(G_, thr, d) for d in D]),
                                    "length_controlled_auroc": float(np.mean([x["lc"] for x in gl])),
                                    "val_auroc": val_auroc(out, P, m, "5k"), "val_auroc_1k2": val_auroc(out, P, m, ""),
                                    "auroc_1k2": FT.stat_auc([(x["y"], x["P"]) for x in data[(m, "")]])}
    for name, a, b in (("G5k - SAPLMA5k", ("G", "5k"), ("SAPLMA", "5k")), ("G5k - G1.2k", ("G", "5k"), ("G", ""))):
        d = bA[a] - bA[b]
        ci = FT.q(d)
        res["claims"][name] = {"auroc_diff": float(FT.stat_auc([(x["y"], x["P"]) for x in data[a]])
                                                   - FT.stat_auc([(x["y"], x["P"]) for x in data[b]])),
                               "ci95": ci, "holds": bool(ci[0] > 0)}
    return res


def confident(out: Path, cache: Path, P: str, ds: str, with5k: bool) -> dict:
    keys = CONF + ([("G", "5k"), ("SAPLMA", "5k")] if with5k else [])
    ref, data = aligned(out, P, ds, keys)
    sizes = [len(x["ids"]) for x in ref]
    D = FT.draws(sizes)
    sigf = cache / f"{P}__{'mllm' if ds == 'truthfulqa' else 'mllm_sealed'}" / ds / "plus" / "signals.json"
    sig = json.loads(sigf.read_text())["signals"]
    ids = [i for x in ref for i in x["ids"]]
    off = np.cumsum([0] + sizes[:-1])
    y = np.concatenate([x["y"] for x in ref])
    lp = np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in ids])
    ok = np.isfinite(lp)
    top = np.zeros(len(y), bool)
    top[ok] = np.digitize(lp[ok], np.quantile(lp[ok], [1 / 3, 2 / 3])) == 2
    scores = {f"{m}{' (5k)' if a else ''}": np.concatenate([x["P"] for x in data[(m, a)]], axis=1) for m, a in keys}

    def stats(ii):
        ii = ii[top[ii]]
        r = {k: float(np.mean([FT.auc(y[ii], p[ii]) for p in Pm])) for k, Pm in scores.items()}
        r["certainty-only"] = FT.auc(y[ii], -lp[ii])
        return r
    full = stats(np.arange(len(y)))
    bs = [stats(np.concatenate([off[g] + d[g] for g in range(len(sizes))])) for d in D]
    return {"n_top_tercile": int(top.sum()), "pos_rate": float(y[top].mean()), "draws_sha16": FT.draws_sha(D),
            "auroc": {k: {"auroc": v, "ci95": FT.q([b[k] for b in bs])} for k, v in full.items()}}


def f(x, ci=None):
    return "–" if x is None else f"{x:.4f}" + (f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "")


def markdown(res: dict) -> str:
    L = ["# MLLM 5k-train TriviaQA arm and extended confident-hallucination table (§22; sealed tests, scored once)", "",
         "AUROC = seed mean; 95% CIs from the paired question bootstrap of docs/final_results_mllm.json (the same 1,000 draws,",
         "seed 0, per LLM x dataset; hashes checked). 5k = §20 train 1,200 + 3,800 new questions; validation set unchanged.", ""]
    for P, r in res["trivia5k"].items():
        L += [f"## {P} / TriviaQA sealed test (n {r['n']}; draws {r['draws_sha16']})", "",
              "| Method | 5k: sealed AUROC | F1 @ val thr | length-controlled | 5k val AUROC | 1.2k val AUROC | 1.2k sealed AUROC |",
              "|---|---|---|---|---|---|---|"]
        for m, e in r["methods"].items():
            L.append(f"| {m} | {f(e['auroc'], e['auroc_ci95'])} | {f(e['f1_valthr'], e['f1_ci95'])} | {e['length_controlled_auroc']:.4f} | "
                     f"{e['val_auroc']['mean']:.4f} ± {e['val_auroc']['std']:.4f} | {e['val_auroc_1k2']['mean']:.4f} ± "
                     f"{e['val_auroc_1k2']['std']:.4f} | {f(e['auroc_1k2'])} |")
        L += [""] + [f"- **{k}:** {v['auroc_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] → "
                     f"{'holds' if v['holds'] else 'does not hold'}" for k, v in r["claims"].items()] + [""]
    L += ["## Claims summary (§22.5; 6 claims, no multiplicity correction)", "", "| LLM | G5k − SAPLMA5k | G5k − G1.2k |", "|---|---|---|"]
    for P, r in res["trivia5k"].items():
        c = r["claims"]
        L.append(f"| {P} | " + " | ".join(f"{c[k]['auroc_diff']:+.4f} [{c[k]['ci95'][0]:+.4f}, {c[k]['ci95'][1]:+.4f}] "
                                          f"{'✓' if c[k]['holds'] else '✗'}" for k in ("G5k - SAPLMA5k", "G5k - G1.2k")) + " |")
    cols = ["G", "R", "SAPLMA", "linear_last", "certainty-only", "G (5k)", "SAPLMA (5k)"]
    L += ["", "## Extended confident-hallucination table (§22.6; descriptive)", "",
          "Most-certain mean_logprob tercile of each sealed test (TruthfulQA: out-of-fold, pooled). AUROC [95% CI].", "",
          "| LLM | dataset | n (rate) | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for P, cells in res["confident"].items():
        for ds, c in cells.items():
            a = c["auroc"]
            L.append(f"| {P} | {ds} | {c['n_top_tercile']} ({c['pos_rate']:.3f}) | "
                     + " | ".join(f(a[k]["auroc"], a[k]["ci95"]) if k in a else "–" for k in cols) + " |")
    return "\n".join(L) + "\n"


def main(argv=None, out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", fc_path: Path = ROOT / "docs" / "final_config_mllm.json",
         r21_path: Path = ROOT / "docs" / "final_results_mllm.json", out_json: Path = ROOT / "docs" / "final_results_mllm5k.json",
         datasets=DATASETS):
    fc = json.loads(Path(fc_path).read_text())
    r21 = json.loads(Path(r21_path).read_text())["results"]
    res = {"trivia5k": {}, "confident": {}}
    for P in fc["presets"]:
        res["trivia5k"][P] = trivia5k(out, P, r21[P]["triviaqa"]["draws_sha16"])
        res["confident"][P] = {}
        for ds in datasets:
            c = confident(out, cache, P, ds, ds == "triviaqa")
            ref = r21[P][ds]["confident_check"]
            assert c["n_top_tercile"] == ref["n_top_tercile"] and abs(c["auroc"]["G"]["auroc"] - ref["G_auroc"]) < 1e-9 \
                and abs(c["auroc"]["certainty-only"]["auroc"] - ref["certainty_only_auroc"]) < 1e-9, (P, ds, "differs from §21")
            assert c["draws_sha16"] == r21[P][ds]["draws_sha16"], (P, ds, "draws")
            res["confident"][P][ds] = c
    out_json.write_text(json.dumps({"rules": __doc__, "final_config": str(fc_path), "results_21": str(r21_path), "results": res},
                                   indent=1) + "\n")
    out_json.with_suffix(".md").write_text(markdown(res))
    print(out_json.with_suffix(".md").read_text())
    return res


if __name__ == "__main__":
    main()
