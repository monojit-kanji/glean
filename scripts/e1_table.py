"""§32.5 / §32.6 E1 tables (docs/beat_plan.md §32, §32.1a, §32.3a). CPU. Written BEFORE any §32 score (2026-12-23); frozen in
docs/final_config_e1.md. Reads only what `src.plus.e1 score` wrote (it opens nothing and refuses unless all three methods are
scored), then the efficiency records.

    python scripts/e1_table.py          # -> docs/e1_results.md / .json

Two-level bootstrap (§32.5), B = 10,000, everything from seed 0:
  question draws: Generator(PCG64(SeedSequence([0, 32, 0]))).integers(0, 1000, (B, 1000)), the SAME for every method;
  seed draws of method k (1 GLEAN-5k, 2 R-5k, 3 SAPLMA-5k): Generator(PCG64(SeedSequence([0, 32, k]))).integers(0, 5, (B, 5)),
    independently per method, the same draws in every comparison of that method;
  statistic per draw: mean over the drawn seeds of the AUROC on the drawn questions, method minus method.
PRIMARY (confirmatory, the only claim): GLEAN-5k is non-inferior to R-5k at margin 0.015 AUROC iff the lower end of the 90%
two-level interval of (GLEAN - R) is > -0.015 (one-sided alpha = 0.05, TOST lower test): reported "holds" / "does not hold".
Secondary, descriptive (no claim): GLEAN - SAPLMA and R - SAPLMA, 95% two-level; GLEAN - R and GLEAN - SAPLMA also with 95%
question-level intervals (seed means fixed, questions resampled: the same question draws).
Also: AUROC per method (seed mean, 95% question-bootstrap interval), per-seed AUROC, length-only AUROC (n_answer), length-controlled
AUROC (validation length bins, from the scorers' outputs), hallucination rate, number of empty answers; §32.6 efficiency.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
B, MARGIN, N_SEEDS = 10_000, 0.015, 5
METHODS = ["GLEAN-5k", "R-5k", "SAPLMA-5k"]


def auroc_rows(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """AUROC of every row of P [m, n] against labels y [n] (average ranks for ties; = sklearn roc_auc_score)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    r = rankdata(P, axis=1)
    return (r[:, y].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def rng(k: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([0, 32, k])))


def draws_sha(D) -> str:
    return hashlib.sha256(np.asarray(D, np.int64).tobytes()).hexdigest()[:16]


def boot_aurocs(y, P, qd) -> np.ndarray:
    """[B, seeds]: AUROC of every seed on every question draw."""
    return np.stack([auroc_rows(y[q], P[:, q]) for q in qd])


def two_level(A: dict, sd: dict, a: str, b: str, level: float) -> dict:
    r = np.arange(len(sd[a]))[:, None]
    v = A[a][r, sd[a]].mean(1) - A[b][r, sd[b]].mean(1)
    lo = (1 - level) / 2
    return {"ci": [float(np.quantile(v, lo)), float(np.quantile(v, 1 - lo))], "level": level}


def question_level(A: dict, a: str, b: str, level: float = 0.95) -> dict:
    v = A[a].mean(1) - A[b].mean(1)
    lo = (1 - level) / 2
    return {"ci": [float(np.quantile(v, lo)), float(np.quantile(v, 1 - lo))], "level": level}


def _csv(p: Path) -> list[dict]:
    with open(p) as f:
        return list(csv.DictReader(f))


def load_scores(e1) -> tuple[list[str], np.ndarray, np.ndarray, dict, dict]:
    outs = e1.score_outputs()
    miss = [k for k, p in outs.items() if not p.exists()]
    if miss:
        raise SystemExit(f"not scored yet: {miss} (the tables run only after the single scoring step)")
    P, lab, nans = {}, {}, {}
    for m in ("GLEAN-5k", "R-5k"):
        d = outs[m].parent
        rows = [sorted(_csv(d / f"seed{s}_predictions.csv"), key=lambda r: r["id"]) for s in range(N_SEEDS)]
        ids = [r["id"] for r in rows[0]]
        if any([r["id"] for r in rs] != ids for rs in rows):
            raise SystemExit(f"{m}: seed prediction files differ in ids")
        P[m] = np.array([[float(r["p"]) for r in rs] for rs in rows])
        lab[m] = np.array([int(r["label"]) for r in rows[0]])
        nans[m] = np.array([int(r["n_answer"]) for r in rows[0]])
        P.setdefault("_ids", {})[m] = ids
    rows = sorted(_csv(outs["SAPLMA-5k"].parent / "test_predictions.csv"), key=lambda r: r["id"])
    P["_ids"]["SAPLMA-5k"] = [r["id"] for r in rows]
    P["SAPLMA-5k"] = np.array([[float(r[f"saplma_seed{s}"]) for r in rows] for s in range(N_SEEDS)])
    lab["SAPLMA-5k"] = np.array([int(r["label"]) for r in rows])
    nans["SAPLMA-5k"] = np.array([int(r["n_answer"]) for r in rows])
    ids = P["_ids"]["GLEAN-5k"]
    if any(P["_ids"][m] != ids for m in METHODS) or any(not np.array_equal(lab[m], lab["GLEAN-5k"]) for m in METHODS):
        raise SystemExit("the three methods were not scored on the same ids / labels")
    if ids != json.loads(e1.SEAL.read_text())["ids"]:
        raise SystemExit("scored ids != the sealed ids")
    return ids, lab["GLEAN-5k"], nans["GLEAN-5k"], {m: P[m] for m in METHODS}, nans


def length_controlled(e1) -> dict:
    outs = e1.score_outputs()
    out = {}
    for m in ("GLEAN-5k", "R-5k"):
        s = json.loads(outs[m].read_text())
        out[m] = s.get("length_controlled_auroc")
    s = json.loads(outs["SAPLMA-5k"].read_text())["methods"]["saplma"]
    out["SAPLMA-5k"] = s.get("test_length_controlled_auroc")
    return out


def efficiency(e1) -> dict:
    eff = {}
    f = e1.OUT / "efficiency.json"
    if f.exists():
        eff["measured"] = json.loads(f.read_text())
    steps = [json.loads(l) for l in open(e1.STEPS)] if e1.STEPS.exists() else []
    build = list(e1._build_steps().values())
    for r in steps + build:
        if r["step"].startswith("extract_") and not r["step"].endswith("_run"):
            eff[r["step"]] = {k: r.get(k) for k in ("n", "store_scope", "du_bytes", "wall_s", "s_per_answer")}
        if r["step"] == "du_train":
            eff["du_train"] = {k: r.get(k) for k in ("n", "du_bytes", "gb_per_1000", "du20_bytes")}
    rt = e1._resources(e1.RUN_R, "train")
    if rt.exists():
        inv = [r for r in json.loads(rt.read_text())["invocations"] if r["status"] == "ok"]
        eff["R-5k_training"] = {"total_s_5_seeds": sum(r["wall_s"] for r in inv),
                                "peak_allocated_gib_max": max((r.get("peak_allocated_gib", 0) for r in inv), default=None),
                                "per_seed_s": [r["wall_s"] for r in inv]}
    g = ROOT / "outputs_e3_20261223" / "armA" / "mistral-7b-instruct" / "triviaqa" / "e3_v1" / "resources_train.json"
    if g.exists():   # §31-A V1 = an exact re-run of mllm_g5k (gate: every seed equal), with resources recorded
        inv = [r for r in json.loads(g.read_text())["invocations"] if r["status"] == "ok"]
        eff["GLEAN-5k_training_(E3_V1_rerun)"] = {"total_s_5_seeds": sum(r["wall_s"] for r in inv),
                                                 "peak_allocated_gib_max": max((r.get("peak_allocated_gib", 0) for r in inv), default=None)}
    return eff


def main():
    from src.plus import e1
    ids, y, nans, P, _ = load_scores(e1)
    n = len(ids)
    qd = rng(0).integers(0, n, size=(B, n))
    sd = {m: rng(k + 1).integers(0, N_SEEDS, size=(B, N_SEEDS)) for k, m in enumerate(METHODS)}
    A = {m: boot_aurocs(y, P[m], qd) for m in METHODS}
    full = {m: auroc_rows(y, P[m]) for m in METHODS}
    res = {"B": B, "n_test": n, "question_draws_sha16": draws_sha(qd), "seed_draws_sha16": {m: draws_sha(sd[m]) for m in METHODS},
           "hallucination_rate": float(y.mean()), "methods": {}}
    for m in METHODS:
        res["methods"][m] = {"auroc_seed_mean": float(full[m].mean()), "auroc_per_seed": full[m].tolist(),
                             "auroc_sd_ddof1": float(full[m].std(ddof=1)),
                             "auroc_ci95_question": [float(np.quantile(A[m].mean(1), .025)), float(np.quantile(A[m].mean(1), .975))]}
    d = float(full["GLEAN-5k"].mean() - full["R-5k"].mean())
    t = two_level(A, sd, "GLEAN-5k", "R-5k", 0.90)
    res["primary"] = {"comparison": "GLEAN-5k - R-5k", "delta": d, "ci90_two_level": t["ci"], "margin": -MARGIN,
                      "non_inferiority": "holds" if t["ci"][0] > -MARGIN else "does not hold"}
    res["secondary"] = {}
    for a, b in (("GLEAN-5k", "SAPLMA-5k"), ("R-5k", "SAPLMA-5k"), ("GLEAN-5k", "R-5k")):
        k = f"{a} - {b}"
        res["secondary"][k] = {"delta": float(full[a].mean() - full[b].mean()), "ci95_two_level": two_level(A, sd, a, b, 0.95)["ci"]}
        if (a, b) in (("GLEAN-5k", "R-5k"), ("GLEAN-5k", "SAPLMA-5k")):
            res["secondary"][k]["ci95_question_level"] = question_level(A, a, b)["ci"]
    res["length_only_auroc"] = float(auroc_rows(y, nans[None, :].astype(float))[0])
    res["length_controlled_auroc"] = length_controlled(e1)
    b = e1._build_steps()
    res["n_empty_answers"] = b.get("test_gen", {}).get("n_empty")
    res["efficiency"] = efficiency(e1)
    (ROOT / "docs" / "e1_results.json").write_text(json.dumps(res, indent=1) + "\n")
    pr = res["primary"]
    L = ["# E1: GLEAN-5k vs R-5k on the sealed TriviaQA test triviaqa_e1 (docs/beat_plan.md §32)", "",
         f"Mistral-7B-Instruct-v0.2, n = {n} test questions (hallucination rate {res['hallucination_rate']:.3f}; empty answers "
         f"{res['n_empty_answers']}). Each method scored once (§32.5). Two-level bootstrap, B = {B:,}, seed 0.", "",
         f"**Primary (confirmatory):** GLEAN-5k − R-5k = {pr['delta']:+.4f}, 90% two-level interval "
         f"[{pr['ci90_two_level'][0]:+.4f}, {pr['ci90_two_level'][1]:+.4f}]; margin −{MARGIN}: non-inferiority **{pr['non_inferiority']}**.", "",
         "| Method | Test AUROC, seed mean ± SD | 95% question-bootstrap interval | Per seed (0–4) | Length-controlled AUROC |", "|---|---|---|---|---|"]
    for m in METHODS:
        r = res["methods"][m]
        lc = res["length_controlled_auroc"].get(m)
        lcs = f"{lc['mean']:.4f}" if isinstance(lc, dict) else "—"
        L.append(f"| {m} | {r['auroc_seed_mean']:.4f} ± {r['auroc_sd_ddof1']:.4f} | [{r['auroc_ci95_question'][0]:.4f}, "
                 f"{r['auroc_ci95_question'][1]:.4f}] | {', '.join(f'{v:.4f}' for v in r['auroc_per_seed'])} | {lcs} |")
    L += ["", f"Length-only AUROC (answer tokens): {res['length_only_auroc']:.4f}.", "",
          "**Secondary (descriptive, no claim):**", "", "| Difference | Δ | 95% two-level | 95% question-level |", "|---|---|---|---|"]
    for k, v in res["secondary"].items():
        ql = v.get("ci95_question_level")
        L.append(f"| {k} | {v['delta']:+.4f} | [{v['ci95_two_level'][0]:+.4f}, {v['ci95_two_level'][1]:+.4f}] | "
                 + (f"[{ql[0]:+.4f}, {ql[1]:+.4f}]" if ql else "—") + " |")
    L += ["", f"Draws: questions {res['question_draws_sha16']}; seeds " + ", ".join(f"{m} {s}" for m, s in res["seed_draws_sha16"].items()) + ".",
          "", "Efficiency (§32.6): see docs/e1_results.json, key `efficiency`."]
    (ROOT / "docs" / "e1_results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
