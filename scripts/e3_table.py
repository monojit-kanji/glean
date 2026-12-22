"""§31 E3 table (docs/beat_plan.md §31.4, §31.1a): validation only, exploratory. CPU. Written BEFORE any §31 result (2026-12-23).

Per arm (A = 5k, B = 1.2k) and variant: parameters, val AUROC seed mean ± SD (ddof 1), Δ vs V1 with a 95% TWO-LEVEL bootstrap interval,
median final H(ω) (val, best checkpoint), epochs to best (median, range), wall time; the V1 reproducibility check; edges per node.
Two-level bootstrap (B = 10,000, everything derived from seed 0):
  question draws of arm a: Generator(PCG64(SeedSequence(0).spawn(2)[a])), a = 0 (A) / 1 (B): B x n indices with replacement, the SAME
    for every variant of the arm (paired at the question level);
  seed draws of variant k in arm a: Generator(PCG64(SeedSequence([0, a, k]))), k = 1..8: per draw 5 seeds from {0..4} with replacement,
    INDEPENDENTLY per model (not paired by seed; user's amendment of §31.4); V1's seed draws are therefore identical in every comparison;
  statistic per draw: mean over the drawn seeds of the AUROC on the drawn questions, variant minus V1; 95% percentile interval.
Size dependence (§31-B, descriptive): (Δ_A − Δ_B) per draw from the two arms' independent bootstraps; 95% percentile interval.
A contribution is "detected" only if the interval excludes 0; absence of a difference is NOT evidence of no contribution.

    python scripts/e3_table.py            # -> docs/e3_results.md / .json, outputs_e3_20261223/e3_per_seed.csv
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
B = 10_000
ARM_INDEX = {"A": 0, "B": 1}
VARS = ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"]
LABEL = {"v1": "Full GLEAN", "v2": "No intra-layer edges", "v3": "No inter-layer edges", "v4": "No message passing (node-wise)",
         "v5": "γ fixed at 1", "v6": "λ = 0 (no entropy term)", "v7": "Uniform [mean ∥ max] read-out (no LA2)",
         "v8": "Node set + last prompt token P"}


def auroc_rows(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """AUROC of every row of P [m, n] against labels y [n] (average ranks for ties; = sklearn roc_auc_score)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    r = rankdata(P, axis=1)
    return (r[:, y].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def question_draws(n: int, b: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, n, size=(b, n))


def draws_sha(D: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(D, np.int64).tobytes()).hexdigest()[:16]


def boot_vector(y, Pv, Pr, qd, rng_v, rng_r) -> np.ndarray:
    S = Pv.shape[0]
    out = np.empty(len(qd))
    for b, q in enumerate(qd):
        av = auroc_rows(y[q], Pv[:, q])
        ar = auroc_rows(y[q], Pr[:, q])
        out[b] = av[rng_v.integers(0, S, S)].mean() - ar[rng_r.integers(0, S, S)].mean()
    return out


def two_level_diff(y, Pv, Pr, qd, rng_v, rng_r, level: float = 0.95) -> dict:
    v = boot_vector(y, Pv, Pr, qd, rng_v, rng_r)
    a = (1 - level) / 2
    return {"delta": float(auroc_rows(y, Pv).mean() - auroc_rows(y, Pr).mean()),
            "ci": [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))], "boot": v}


def seed_rng(arm: str, var: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([0, ARM_INDEX[arm], VARS.index(var) + 1])))


def q_rng(arm: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(0).spawn(2)[ARM_INDEX[arm]]))


def load_preds(d: Path):
    with open(d / "eval" / "triviaqa" / "val_predictions.csv") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["id"])
    ids = [r["id"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    P = np.array([[float(r[f"p_seed{s}"]) for r in rows] for s in range(5)])
    return ids, y, P


def main():
    from src.plus import e3
    out_rows, res = [], {"B": B, "arms": {}}
    boots = {}
    for arm in e3.ARMS:
        root = e3.out_root(arm) / e3.LLM / e3.DS
        have = [v for v in VARS if e3.done(arm, v)]
        A = {"variants": {}, "complete": have}
        if "v1" not in have:
            res["arms"][arm] = {**A, "note": "V1 not complete"}
            continue
        ids1, y, P1 = load_preds(root / "e3_v1")
        qd = question_draws(len(y), B, q_rng(arm))
        A["question_draws_sha16"] = draws_sha(qd)
        for v in have:
            d = root / e3.run_name(v)
            ids, yv, P = load_preds(d)
            if ids != ids1 or not np.array_equal(yv, y):
                raise SystemExit(f"{arm} {v}: validation ids / labels differ from V1")
            dg = json.loads((d / "diag_val.json").read_text())
            rec_t = json.loads((d / "resources_train.json").read_text())["invocations"]
            ok_t = [r for r in rec_t if r["status"] == "ok"]
            auc = auroc_rows(y, P)
            H = [dg["seeds"][f"seed{s}"]["H_nats"] for s in range(5)]
            Hn = [dg["seeds"][f"seed{s}"]["H_norm"] for s in range(5)]
            ep = [dg["best_epochs"][f"seed{s}"] for s in range(5)]
            e = {"label": LABEL[v], "params": dg["params"]["total"], "auroc_values": auc.tolist(), "mean": float(auc.mean()),
                 "sd": float(auc.std(ddof=1)), "median_H_nats": float(np.median(H)), "median_H_norm": float(np.median(Hn)),
                 "epochs_to_best": {"median": float(np.median(ep)), "min": int(min(ep)), "max": int(max(ep))},
                 "train_wall_s": float(sum(r["wall_s"] for r in ok_t)),
                 "peak_allocated_gib_max": max((r.get("peak_allocated_gib", 0) for r in ok_t), default=None),
                 "commits": sorted({r["commit"] for r in rec_t})}
            if v != "v1":
                t = two_level_diff(y, P, P1, qd, seed_rng(arm, v), seed_rng(arm, "v1"))
                boots[(arm, v)] = t.pop("boot")
                e["delta_vs_v1"] = t
                e["detected"] = not (t["ci"][0] <= 0 <= t["ci"][1])
            A["variants"][v] = e
            for s in range(5):
                tr = [r for r in ok_t if r["seed"] == s]
                out_rows.append({"arm": arm, "variant": v, "seed": s, "val_auroc": auc[s], "best_epoch": ep[s], "H_nats": H[s],
                                 "H_norm": Hn[s], "train_wall_s": sum(r["wall_s"] for r in tr),
                                 "peak_allocated_gib": max((r.get("peak_allocated_gib", 0) for r in tr), default=""),
                                 "commit": ";".join(sorted({r["commit"] for r in tr}))})
        for f in ("gate_v1.json", "edges_v1.json"):
            p = e3.out_root(arm) / f
            if p.exists():
                A[f.split(".")[0]] = json.loads(p.read_text())
        res["arms"][arm] = A
    size = {}
    for v in VARS[1:]:
        if ("A", v) in boots and ("B", v) in boots:
            dv = boots[("A", v)] - boots[("B", v)]
            dA = res["arms"]["A"]["variants"][v]["delta_vs_v1"]["delta"]; dB = res["arms"]["B"]["variants"][v]["delta_vs_v1"]["delta"]
            size[v] = {"delta_A_minus_delta_B": dA - dB, "ci": [float(np.quantile(dv, .025)), float(np.quantile(dv, .975))]}
            size[v]["detected"] = not (size[v]["ci"][0] <= 0 <= size[v]["ci"][1])
    res["size_dependence"] = size
    (ROOT / "docs" / "e3_results.json").write_text(json.dumps(res, indent=1) + "\n")
    pcsv = ROOT / e3.OUT_ROOT / "e3_per_seed.csv"
    pcsv.parent.mkdir(parents=True, exist_ok=True)
    if out_rows:
        with open(pcsv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    L = ["# E3 graph-component ablations of GLEAN (validation set; exploratory)", "",
         "docs/beat_plan.md §31, §31.1a. Mistral-7B-Instruct, TriviaQA, the 300 validation questions (also the early-stopping set, so every",
         f"AUROC is optimistic, equally for all variants). Δ = seed-mean val AUROC minus V1's; 95% two-level bootstrap interval, B = {B:,}",
         "(questions shared within an arm, seeds resampled independently per model; seed 0). \"Detected\" = the interval excludes 0;",
         "an interval containing 0 means the component's contribution was NOT DETECTED (not that it is useless).", ""]
    for arm, A in res["arms"].items():
        L += [f"## Arm {arm} ({'§31-A, 5,000 training questions' if arm == 'A' else '§31-B, 1,200 training questions'})", ""]
        g = A.get("gate_v1")
        if g:
            L += [f"V1 reproducibility vs {g['reference']}: mean diff {g['mean_diff']:+.4f}; per seed "
                  + ", ".join(f"{x:+.4f}" for x in g["per_seed_diff"]) + f"; rule {g['rule']}: **{g['result']}**"
                  + ("" if g["binding"] else " (reported; the rule binds §31-A only)"), ""]
        L += ["| Variant | Parameters | Val AUROC mean ± SD | Δ vs full GLEAN [95% two-level CI] | Median final H(ω) (nats) | Epochs to best, median (range) | Train wall time (5 seeds) |",
              "|---|---|---|---|---|---|---|"]
        for v, e in A["variants"].items():
            dl = "—" if v == "v1" else f"{e['delta_vs_v1']['delta']:+.4f} [{e['delta_vs_v1']['ci'][0]:+.4f}, {e['delta_vs_v1']['ci'][1]:+.4f}]" + (" detected" if e["detected"] else "")
            L.append(f"| {v.upper()} {e['label']} | {e['params']:,} | {e['mean']:.4f} ± {e['sd']:.4f} | {dl} | {e['median_H_nats']:.3f} | "
                     f"{e['epochs_to_best']['median']:.0f} ({e['epochs_to_best']['min']}–{e['epochs_to_best']['max']}) | {e['train_wall_s'] / 60:.1f} min |")
        if A.get("edges_v1"):
            ed = A["edges_v1"]
            L += ["", "Retained intra-layer in-edges per node, V1 graphs (k = 10): " + "; ".join(
                f"{p}: mean {x['mean_all_layers']:.2f} (layer 1 {x['mean_layer1']:.2f}, layers 2+ {x['mean_layers2plus']:.2f}; per-layer "
                f"{x['per_layer_min']:.2f}–{x['per_layer_max']:.2f})" for p, x in ed.items())]
        L.append("")
    if size:
        L += ["## Size dependence (descriptive): Δ at 5k minus Δ at 1.2k, 95% two-level interval (independent bootstraps per arm)", "",
              "| Variant | Δ_A − Δ_B [95% CI] |", "|---|---|"]
        L += [f"| {v.upper()} | {s['delta_A_minus_delta_B']:+.4f} [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}]{' detected' if s['detected'] else ''} |" for v, s in size.items()]
        L += ["", "The two arms share the same 300 validation questions; they are not independent evidence about the components."]
    (ROOT / "docs" / "e3_results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
