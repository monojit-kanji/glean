"""§29 (2026-12-02): selective answering (risk–coverage), DESCRIPTIVE, CPU only. Saved sealed-test predictions only: no seal is opened, no
model is run, no claim. Writes docs/selective_answering.md and .json.

    python scripts/selective_answering.py

Definitions (docs/beat_plan.md §29): score = seed-mean hallucination probability (certainty-only: −mean token log-probability, missing =
the largest score); answers ranked by score ascending (most likely correct first; ties keep the G-aligned order, stable sort); coverage c:
the first k = floor(c·n + 0.5) answers are answered, accuracy = 1 − their hallucination rate; AURC = (1/n) Σ_{k=1..n} (hallucinations among
the first k) / k (lower is better). TruthfulQA: per CV fold, averaged over the 5 folds. GLEAN − SAPLMA in AURC and in accuracy at 80%
coverage with a paired question bootstrap 95% CI (scripts/final_tables_mllm.draws: 1,000 draws, seed 0; the set's reported draws).
Loaders: the reported tables' own (final_tables_mllm, cwse13b_table, cwse7r_table, svamp28_table), with their AUROC cross-checks.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables_mllm as FT  # noqa: E402

COVS = [1.0, 0.9, 0.8, 0.7, 0.5]
METHODS = ["G", "SAPLMA", "linear_last", "linear_mean", "certainty-only"]
NAMES = {"G": "GLEAN"}
POSTHOC = "post-hoc (number_eq relabelling; test results under the first-number rule were already seen)"
LLM_NAME = {"qwen2-7b-instruct": "Qwen2-7B", "llama2-7b-chat": "Llama-2-7B", "mistral-7b-instruct": "Mistral-7B", "llama2-13b-chat": "Llama-2-13B"}
ACCESS = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
ACCESS_LINES = 245


# ---------------------------------------------------------------- statistics
def k_of(c: float, n: int) -> int:
    return max(1, min(n, int(math.floor(c * n + 0.5))))


def risk_coverage(y: np.ndarray, s: np.ndarray) -> dict:
    """y: 1 = hallucination; s: hallucination score (higher = less likely correct)."""
    ys = np.asarray(y, float)[np.argsort(np.asarray(s, float), kind="stable")]
    n = len(ys)
    cum = np.cumsum(ys)
    risk = cum / np.arange(1, n + 1)
    return {"aurc": float(risk.mean()), "acc": {c: float(1.0 - cum[k_of(c, n) - 1] / k_of(c, n)) for c in COVS}}


def group_stat(groups: list[tuple[np.ndarray, np.ndarray]], D=None) -> dict:
    """Mean over groups (TruthfulQA folds; one group otherwise); D = one draw (index array per group) or None."""
    R = []
    for g, (y, s) in enumerate(groups):
        ii = np.arange(len(y)) if D is None else D[g]
        R.append(risk_coverage(y[ii], s[ii]))
    return {"aurc": float(np.mean([r["aurc"] for r in R])), "acc": {c: float(np.mean([r["acc"][c] for r in R])) for c in COVS}}


def analyse(groups: dict, D) -> dict:
    """groups: method -> list of (y, score) per group, the same y for every method."""
    res = {"methods": {m: group_stat(G) for m, G in groups.items()}}
    bG = [group_stat(groups["G"], d) for d in D]
    bS = [group_stat(groups["SAPLMA"], d) for d in D]
    dA = np.array([a["aurc"] - b["aurc"] for a, b in zip(bG, bS)])
    d8 = np.array([a["acc"][0.8] - b["acc"][0.8] for a, b in zip(bG, bS)])
    g, s = res["methods"]["G"], res["methods"]["SAPLMA"]
    res["G_minus_SAPLMA"] = {"aurc": g["aurc"] - s["aurc"], "aurc_ci95": FT.q(dA),
                             "acc80": g["acc"][0.8] - s["acc"][0.8], "acc80_ci95": FT.q(d8)}
    return res


# ---------------------------------------------------------------- loaders (the reported tables' own)
def _cert(sig: dict, ids: list[str], big: float | None = None) -> np.ndarray:
    lp = np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in ids])
    s = -lp
    return np.nan_to_num(s, nan=np.nanmax(s) if big is None else big)


def main_set(out: Path, cache: Path, P: str, ds: str, arm: str) -> dict:
    """§21 main (arm "") or §22 5k (arm "5k") set, aligned to G's question order per group, as final_tables_mllm.cell."""
    gk = list(range(5)) if ds == "truthfulqa" else [None]
    ref = [FT.load(out, P, ds, "G", arm, k) for k in gk]
    data = {"G": ref}
    for m in ("SAPLMA", "linear_last", "linear_mean"):
        gl = [FT.load(out, P, ds, m, arm, k) for k in gk]
        for g, x in enumerate(gl):
            pos = {i: j for j, i in enumerate(x["ids"])}
            assert set(pos) == set(ref[g]["ids"]), (P, ds, m)
            idx = np.array([pos[i] for i in ref[g]["ids"]])
            x["y"], x["P"], x["ids"] = x["y"][idx], x["P"][:, idx], ref[g]["ids"]
            assert np.array_equal(x["y"], ref[g]["y"]), (P, ds, m, "labels differ")
        data[m] = gl
    for m, gl in data.items():                                     # AUROC = the scoring jobs' (the reported numbers' data)
        A, job = FT.stat_auc([(x["y"], x["P"]) for x in gl]), float(np.mean([x["job_auroc"] for x in gl]))
        assert abs(A - job) < 1e-6, (P, ds, m, arm, A, job)
    sig = json.loads((cache / f"{P}__{'mllm' if ds == 'truthfulqa' else 'mllm_sealed'}" / ds / "plus" / "signals.json").read_text())["signals"]
    allids = [i for x in ref for i in x["ids"]]
    big = float(np.nanmax(-np.array([np.nan if sig[i].get("mean_logprob") is None else float(sig[i]["mean_logprob"]) for i in allids])))
    groups = {m: [(x["y"], x["P"].mean(0)) for x in gl] for m, gl in data.items()}
    groups["certainty-only"] = [(x["y"], _cert(sig, x["ids"], big)) for x in ref]
    return {"sizes": [len(x["ids"]) for x in ref], "groups": groups, "y_all": np.concatenate([x["y"] for x in ref])}


def single_set(L: dict) -> dict:
    """A CWSE-arm loader's output (ids, y, M{method: {P, job}}) -> one group; the AUROC cross-check as the CWSE tables."""
    y = L["y"]
    for m, x in L["M"].items():
        if x.get("job") is not None:
            A = FT.stat_auc([(y, x["P"])])
            assert abs(A - x["job"]) < 1e-6, (m, A, x["job"])
    return {"sizes": [len(y)], "groups": {m: [(y, L["M"][m]["P"].mean(0))] for m in METHODS}, "y_all": y}


def sets(out: Path, cache: Path) -> list[dict]:
    import cwse13b_table as T13
    import cwse7r_table as T7R
    import svamp28_table as SV
    S = []
    presets = json.loads((ROOT / "docs" / "final_config_mllm.json").read_text())["presets"]
    for P in presets:
        for ds in ("triviaqa", "sciq", "truthfulqa"):
            S.append({"llm": P, "set": f"{ds} (§21, 1.2k train)" if ds == "triviaqa" else f"{ds} (§21)", "kind": "main", "ds": ds,
                      **main_set(out, cache, P, ds, "")})
        S.append({"llm": P, "set": "triviaqa (§22, 5k train)", "kind": "5k", "ds": "triviaqa", **main_set(out, cache, P, "triviaqa", "5k")})
    for ds in ("squad", "nq_open"):
        S.append({"llm": "llama2-7b-chat", "set": f"{ds} (CWSE arm, §25c)", "kind": "cwse", "ds": ds, **single_set(T7R.load(out, cache, ds))})
    for ds, sec in (("triviaqa", "§25b"), ("squad", "§28 Part A"), ("nq_open", "§25b")):
        S.append({"llm": "llama2-13b-chat", "set": f"{ds} (CWSE arm, {sec})", "kind": "cwse", "ds": ds, **single_set(T13.load(out, cache, ds))})
    L = SV.load_preds(out, "llama2-13b-chat", "cwse_g_eq", "cwse_probes_eq", "cwse13b_eq28")
    sig = json.loads((cache / "llama2-13b-chat__cwse13b_sealed" / "svamp" / "plus" / "signals.json").read_text())["signals"]
    lab = json.loads((cache / "llama2-13b-chat__cwse13b_sealed" / "svamp" / "labels" / "number_eq.json").read_text())["labels"]
    assert [int(lab[i]) for i in L["ids"]] == list(L["y"]), "SVAMP predictions do not carry the number_eq labels"
    L["M"]["certainty-only"] = {"P": _cert(sig, L["ids"])[None, :], "job": None}
    S.append({"llm": "llama2-13b-chat", "set": "svamp, number_eq labels (§28.14; POST-HOC)", "kind": "posthoc", "ds": "svamp",
              "post_hoc": POSTHOC, **single_set(L)})
    return S


def run(out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs", check_access: bool = True) -> dict:
    n0 = sum(1 for _ in open(ACCESS)) if check_access else None
    if check_access and n0 != ACCESS_LINES:
        raise SystemExit(f"REFUSED: the access log holds {n0} lines, not {ACCESS_LINES} (§29)")
    r21 = json.loads((docs / "final_results_mllm.json").read_text())["results"]
    res = []
    for s in sets(out, cache):
        D = FT.draws(s["sizes"])
        sha = FT.draws_sha(D)
        if s["kind"] in ("main", "5k"):
            assert sha == r21[s["llm"]][s["ds"]]["draws_sha16"], (s["llm"], s["ds"], "draws differ from §21")
        a = analyse(s["groups"], D)
        res.append({"llm": s["llm"], "set": s["set"], "kind": s["kind"], "n": int(sum(s["sizes"])), "groups": len(s["sizes"]),
                    "hallucination_rate": float(s["y_all"].mean()), "draws_sha16": sha, **({"label": s["post_hoc"]} if "post_hoc" in s else {}), **a})
    if check_access:
        n1 = sum(1 for _ in open(ACCESS))
        if n1 != n0:
            raise SystemExit(f"the access log changed ({n0} -> {n1}): STOP")
    rec = {"section": "§29", "descriptive": True, "claims": None, "definitions": __doc__, "coverages": COVS,
           "access_log_lines": ACCESS_LINES, "results": [{**r, "methods": {m: {"aurc": v["aurc"], "acc": {str(c): x for c, x in v["acc"].items()}}
                                                                      for m, v in r["methods"].items()}} for r in res]}
    (docs / "selective_answering.json").write_text(json.dumps(rec, indent=1) + "\n")
    md = markdown(res)
    (docs / "selective_answering.md").write_text(md)
    return {"results": res, "md": md}


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def ci(v, k, scale=100.0, d=1) -> str:
    return f"{scale * v[k]:+.{d}f} [{scale * v[k + '_ci95'][0]:+.{d}f}, {scale * v[k + '_ci95'][1]:+.{d}f}]"


def summary(res: list[dict]) -> list[str]:
    L = ["| LLM | set | n | acc @100% | GLEAN acc @80% | SAPLMA acc @80% | Δ acc @80% (pp) [95% CI] | GLEAN AURC | SAPLMA AURC | Δ AURC (pp) [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        g, s, d = r["methods"]["G"], r["methods"]["SAPLMA"], r["G_minus_SAPLMA"]
        L.append(f"| {LLM_NAME[r['llm']]} | {r['set']} | {r['n']} | {pct(g['acc'][1.0])} | {pct(g['acc'][0.8])} | {pct(s['acc'][0.8])} | "
                 f"{ci(d, 'acc80')} | {100 * g['aurc']:.1f} | {100 * s['aurc']:.1f} | {ci(d, 'aurc')} |")
    return L


def markdown(res: list[dict]) -> str:
    L = ["# Selective answering (risk–coverage), §29 — DESCRIPTIVE", "",
         "Saved sealed-test predictions only (no seal opened, no model run; access log unchanged at 245 lines). No claim. Answers are ranked by the",
         "seed-mean hallucination score (most likely correct first); at coverage c the first floor(c·n + 0.5) answers are answered and the table gives",
         "their accuracy (%). AURC = mean risk over k = 1..n answered (%, lower is better). TruthfulQA: mean over the 5 CV folds. Δ = GLEAN − SAPLMA",
         "(the 5k sets: G5k − SAPLMA5k) with a paired question bootstrap 95% CI (1,000 draws, seed 0; the reported tables' draws). Accuracy at 100%",
         "coverage is the same for every method (1 − hallucination rate).", "",
         f"The SVAMP row is {POSTHOC}.", "", "## Summary (all sets)", ""] + summary(res) + [""]
    for P in LLM_NAME:
        rs = [r for r in res if r["llm"] == P]
        if not rs:
            continue
        L += [f"## {LLM_NAME[P]}", "", "| set | method | AURC | acc @100% | @90% | @80% | @70% | @50% |", "|---|---|---|---|---|---|---|---|"]
        for r in rs:
            for m in METHODS:
                v = r["methods"][m]
                L.append(f"| {r['set'] if m == 'G' else ''} | {NAMES.get(m, m)}{'5k' if r['kind'] == '5k' and m != 'certainty-only' else ''} | "
                         f"{100 * v['aurc']:.1f} | " + " | ".join(pct(v["acc"][c]) for c in COVS) + " |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    print(run()["md"])
