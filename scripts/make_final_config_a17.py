"""A17/A18 (SciQ): apply decision rule 1 on VALIDATION and write docs/final_config_a17.md (+ .json) with the UNSEAL line
for the new sealed SciQ set (sciq fresh_a17). CPU; reads validation summaries only; nothing of fresh_a17 is read here.

    python scripts/make_final_config_a17.py            # preview: refuses until every candidate's validation result exists
    python scripts/make_final_config_a17.py --write    # writes docs/final_config_a17.md and .json (once; refuses to overwrite)
    python scripts/make_final_config_a17.py --selftest # rule-1 logic on synthetic numbers

Rules (beat_plan.md §17, A17/A18, fixed 2026-11-20 before any A17/A18 result):
  rule 1  candidates: G5k, G7k5 (A17, trained on SciQ only), FT7k5 (A18b: G40k fine-tuned on the 7k5 block), ZS (A18a: G40k
          zero-shot). The highest seed-mean AUROC on the A17 validation set (1,000 questions) leads; every candidate whose mean
          is within ONE seed std of the leader's (the leader's std as summary_val.json reports it) is tied; among tied, the
          preference is G (largest N first) > FT > ENS > ZS (A17b). SAPLMA is never final; its best size on validation is the
          comparator.
  A17b    ENS (declared 2026-11-20 before any A17 validation result): per seed s, the equal-weight mean of the G7k5 and SP7k5
          seed-s scores, each standardised with the mean and std of its own validation scores. Derived from saved
          predictions (no GPU job); listed under "derived" in final_config_a17.json, NOT under "configs" (the waiter submits
          one scoring job per "configs"/"refs" entry).
  rule 3  tested once on fresh_a17: every candidate, SP5k and SP7k5, and (descriptive, never final) the 13 Nov SciQ
          configurations R, TrackLGD+ (sce) and Proposed (sce + fam), whose thresholds come from their own old validation.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs" / "mistral-7b-instruct" / "sciq"
C = ROOT / "cache"
MD, JS = ROOT / "docs" / "final_config_a17.md", ROOT / "docs" / "final_config_a17.json"
SEALED, SHA16, KEY = ROOT / "docs" / "fresh_test_ids" / "sciq_fresh_a17.json", "f75f640dee4e65b6", "sciq_fresh_a17"
A17 = "graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a17"
SCE = "train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
# name: (type, N in thousands, kind, run, EXTRA_OVERRIDES); kind t = TrackLGD run (eval_fresh), l = SAPLMA (fresh_linear)
CONF = {
    "G5k": ("G", 5.0, "t", "a17_g5k", f"cache_tag=short_a17_5k {A17}"),
    "G7k5": ("G", 7.5, "t", "a17_g7k5", f"cache_tag=short_a17_7k5 {A17}"),
    "FT7k5": ("FT", 7.5, "t", "a18_ft_g40k_7k5", f"cache_tag=short_a17_7k5 {A17}"),
    "ZS": ("ZS", 0.0, "t", "a18_zs_g40k", f"cache_tag=short_a17_7k5 {A17}"),
    "SP5k": ("SP", 5.0, "l", "a17_baselines5k", f"cache_tag=short_a17_5k {A17}"),
    "SP7k5": ("SP", 7.5, "l", "a17_baselines7k5", f"cache_tag=short_a17_7k5 {A17}"),
}
REFS = {  # 13 Nov SciQ final configurations (700 training questions, full graph), re-scored descriptively
    "R0.7k": ("R", 0.7, "t", "plus_short_ref", "dataset.fresh_set=fresh_a17"),
    "SCE0.7k": ("T+", 0.7, "t", "plus_short_sce", f"{SCE} dataset.fresh_set=fresh_a17"),
    "PROP0.7k": ("P", 0.7, "t", "plus_short_sce_nsrfam", f"{SCE} nsr.noise=fam dataset.fresh_set=fresh_a17"),
}
PREF = {"G": 0, "FT": 1, "ENS": 2, "ZS": 3}                 # A17b: ENS between FT and ZS; it must win outright
ENS_PARTS = ("a17_g7k5", "a17_baselines7k5")                 # (G7k5 run, SP7k5 run)
DERIVED = {"ENS": ["ENS", 7.5, "e", "a17_g7k5+a17_baselines7k5",
                   "per seed: mean of the validation-standardised G7k5 and SP7k5 scores (A17b); no GPU job"]}


def _csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def zstd(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Standardise x with the mean and (population) std of the reference (validation) scores."""
    sd = float(ref.std())
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("ENS: a validation score vector is constant; cannot standardise")
    return (x - float(ref.mean())) / sd


def ens_validation(o: Path = None) -> dict | None:
    """A17b ENS on validation from the saved predictions: ids, y, n_answer, per-seed G / SP / ENS scores, AUROCs."""
    from sklearn.metrics import roc_auc_score
    o = o or O
    gf = o / ENS_PARTS[0] / "eval" / "sciq" / "val_predictions.csv"
    sf = o / ENS_PARTS[1] / "plus_probes" / "val_predictions.csv"
    if not (gf.exists() and sf.exists()):
        return None
    G, S = _csv(gf), {r["id"]: r for r in _csv(sf)}
    ids = [r["id"] for r in G]
    if set(ids) != set(S) or len(ids) != len(S):
        raise ValueError("ENS: G7k5 and SP7k5 validation predictions cover different questions")
    y = np.array([int(r["label"]) for r in G])
    if any(int(S[i]["label"]) != int(v) for i, v in zip(ids, y)):
        raise ValueError("ENS: G7k5 and SP7k5 validation labels differ")
    seeds = sorted(int(k[len("p_seed"):]) for k in G[0] if k.startswith("p_seed"))
    g = {s: np.array([float(r[f"p_seed{s}"]) for r in G]) for s in seeds}
    p = {s: np.array([float(S[i][f"saplma_seed{s}"]) for i in ids]) for s in seeds}
    e = {s: (zstd(g[s], g[s]) + zstd(p[s], p[s])) / 2 for s in seeds}
    vals = [float(roc_auc_score(y, e[s])) for s in seeds]
    return {"ids": ids, "y": y, "n_answer": np.array([int(r["n_answer"]) for r in G]), "seeds": seeds, "g": g, "p": p, "e": e,
            "summary": {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals, "n_val": len(ids),
                        "file": f"derived from {gf.relative_to(ROOT) if gf.is_relative_to(ROOT) else gf} + "
                                f"{sf.relative_to(ROOT) if sf.is_relative_to(ROOT) else sf}"}}


def val_summary(kind, run):
    if kind == "t":
        f = O / run / "eval" / "sciq" / "summary_val.json"
        if not f.exists():
            return None
        s = json.load(open(f))
        v = s["val_auroc"]
        return {"mean": v["mean"], "std": v["std"], "values": v["values"], "n_val": s["n_val"], "file": str(f.relative_to(ROOT))}
    f = O / run / "plus_probes" / "summary_val.json"
    if not f.exists():
        return None
    s = json.load(open(f))
    m = s["methods"]["saplma"]
    return {"mean": m["val_auroc"]["mean"], "std": m["val_auroc"]["std"], "values": None, "n_val": s["n_val"],
            "layer": s["chosen_on_val"]["saplma"]["layer"], "file": str(f.relative_to(ROOT))}


def rule1(v: dict) -> dict:
    lead = max(v, key=lambda k: v[k]["mean"])
    tol = v[lead]["std"]
    tied = sorted(k for k in v if v[lead]["mean"] - v[k]["mean"] <= tol)
    final = min(tied, key=lambda k: (PREF[v[k]["type"]], -v[k]["N"]))
    tie_txt = ", ".join("%s (%.4f, gap %.4f)" % (k, v[k]["mean"], v[lead]["mean"] - v[k]["mean"]) for k in tied)
    return {"leader": lead, "tolerance_leader_std": tol, "tied": tied, "final": final,
            "why": "%s leads (%.4f ± %.4f); tied within one std of the leader: %s; preference G (largest N) > FT > ENS > ZS -> %s"
                   % (lead, v[lead]["mean"], tol, tie_txt, final)}


def selftest():
    def V(**kw):
        return {k: {"type": t, "N": n, "mean": m, "std": s} for k, (t, n, m, s) in kw.items()}
    cases = [
        (V(G5k=("G", 5, .78, .01), G7k5=("G", 7.5, .80, .01), FT7k5=("FT", 7.5, .83, .01), ZS=("ZS", 0, .75, .01)), "FT7k5"),
        (V(G5k=("G", 5, .78, .01), G7k5=("G", 7.5, .80, .01), FT7k5=("FT", 7.5, .805, .01), ZS=("ZS", 0, .75, .01)), "G7k5"),
        (V(G5k=("G", 5, .80, .02), G7k5=("G", 7.5, .79, .01), FT7k5=("FT", 7.5, .78, .01), ZS=("ZS", 0, .70, .01)), "G7k5"),
        (V(G5k=("G", 5, .70, .01), G7k5=("G", 7.5, .71, .01), FT7k5=("FT", 7.5, .72, .01), ZS=("ZS", 0, .80, .01)), "ZS"),
        (V(G5k=("G", 5, .70, .01), G7k5=("G", 7.5, .71, .01), FT7k5=("FT", 7.5, .795, .01), ZS=("ZS", 0, .80, .01)), "FT7k5"),
        # A17b: ENS must win outright; it beats ZS in a tie, loses to G and FT in a tie
        (V(G5k=("G", 5, .78, .01), G7k5=("G", 7.5, .79, .01), FT7k5=("FT", 7.5, .78, .01), ZS=("ZS", 0, .70, .01), ENS=("ENS", 7.5, .82, .01)), "ENS"),
        (V(G5k=("G", 5, .78, .01), G7k5=("G", 7.5, .80, .01), FT7k5=("FT", 7.5, .78, .01), ZS=("ZS", 0, .70, .01), ENS=("ENS", 7.5, .805, .01)), "G7k5"),
        (V(G5k=("G", 5, .70, .01), G7k5=("G", 7.5, .71, .01), FT7k5=("FT", 7.5, .80, .01), ZS=("ZS", 0, .70, .01), ENS=("ENS", 7.5, .805, .01)), "FT7k5"),
        (V(G5k=("G", 5, .70, .01), G7k5=("G", 7.5, .71, .01), FT7k5=("FT", 7.5, .72, .01), ZS=("ZS", 0, .81, .01), ENS=("ENS", 7.5, .805, .01)), "ENS"),
    ]
    bad = [(exp, rule1(c)["final"]) for c, exp in cases if rule1(c)["final"] != exp]
    print("selftest:", "all", len(cases), "cases pass" if not bad else f"FAILED {bad}")
    sys.exit(1 if bad else 0)


def main():
    if "--selftest" in sys.argv:
        selftest()
    write = "--write" in sys.argv
    sums = {k: val_summary(c[2], c[3]) for k, c in CONF.items()}
    missing = [k for k in CONF if sums[k] is None or (CONF[k][2] == "t" and len(sums[k]["values"]) != 5)]
    ens = None if missing else ens_validation()
    if not missing and (ens is None or len(ens["summary"]["values"]) != 5):
        missing.append("ENS")
    if ens is not None:
        sums["ENS"] = ens["summary"]
    if missing:
        sys.exit(f"REFUSED: no complete validation result yet for {missing}; fresh_a17 stays sealed")
    if MD.exists() or JS.exists():
        sys.exit(f"REFUSED: {MD.name} already exists; written once")
    if (C / "mistral-7b-instruct__short_fresh_a17").exists():
        sys.exit("REFUSED: a fresh_a17 cache already exists; something read the sealed set before the decision")
    acc = [json.loads(l) for l in open(ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl") if l.strip()]
    if any(a.get("fresh_set") == "fresh_a17" for a in acc):
        sys.exit("REFUSED: the access log already has a fresh_a17 line")
    if json.load(open(SEALED))["ids_sha256"][:16] != SHA16:
        sys.exit("REFUSED: the fresh_a17 seal key differs from the one recorded on 2026-11-20")
    cand = {k: {"type": c[0], "N": c[1], "mean": sums[k]["mean"], "std": sums[k]["std"]} for k, c in {**CONF, **DERIVED}.items()
            if c[0] != "SP"}
    d = rule1(cand)
    sp = max((k for k in CONF if CONF[k][0] == "SP"), key=lambda k: sums[k]["mean"])
    views = {s: json.load(open(C / f"mistral-7b-instruct__short_a17_{s}" / "sciq" / "split.json"))["label_counts"] for s in ("5k", "7k5")}
    pos = lambda lc: f"{lc['hallucination'] / (lc['hallucination'] + lc['fact']):.3f}"
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = "\n".join(f"| {k}{' (final)' if k == d['final'] else ''}{' (comparator)' if k == sp else ''} | `{c[3]}` | "
                     f"{sums[k]['mean']:.4f} ± {sums[k]['std']:.4f} | {sums[k]['n_val']} | `{sums[k]['file']}` |"
                     for k, c in {**CONF, **DERIVED}.items())
    conf_rows = "\n".join("| %s | `%s%s` | `%s` |" % (k, c[3], "/plus_probes" if c[2] == "l" else "", c[4])
                          for k, c in {**CONF, **REFS}.items())
    md = f"""# Final configuration A17/A18: SciQ, new sealed test set fresh_a17 (fixed {now}, validation only)

Written by scripts/make_final_config_a17.py from validation summaries only, before any fresh_a17 question, answer or label
was read (no fresh_a17 cache existed and the access log had no fresh_a17 line). Rules: docs/beat_plan.md §17 (A17, A18,
fixed 2026-11-20). All earlier results (13 Nov SciQ fresh set included) stay exactly as reported.

## 1. Data and labels
- **Sealed test:** `docs/fresh_test_ids/sciq_fresh_a17.json`, 1,000 never-used SciQ train questions (seed 2050; ids sha256
  prefix {SHA16}). Opened only by the line in §5; each configuration in §3 is scored on it once.
- **Training data** (data/plus/sciq_a17_ids.json, nested): 5k = t5k, 7k5 = t5k + t7k5_add; one validation set of 1,000.
  Hallucination rate: 5k train {pos(views['5k']['train'])}, 7k5 train {pos(views['7k5']['train'])}, validation {pos(views['5k']['val'])}.
- **Answers:** Mistral-7B-Instruct-v0.2 short answers (same prompt and sampling as every short setup), CPU offload, batch 64;
  labels: fuzzy at generation time (SciQ's TrackLGD+ primary labels; rule D unchanged). Label accuracy (dev eval half):
  3/50 = 6% [2.1%, 16.2%]; first SciQ fresh set vs the user: 3/50.

## 2. Validation (A17 validation set, 1,000 questions; mean ± std over 5 seeds; SAPLMA: its validation-chosen layer)

| Config | Run | Val AUROC | n val | Source |
|---|---|---|---|---|
{rows}

## 3. Decisions (rule 1, applied mechanically by the script)
- **Final configuration: {d['final']}.** {d['why']}.
- **SAPLMA comparator: {sp}.**
- **Tested once on fresh_a17:** {', '.join(CONF)}, and ENS (A17b; computed from the saved G7k5 and SP7k5 fresh predictions,
  standardised with their validation statistics, F1 threshold from ENS's own validation scores; no GPU job); descriptive references (never final, thresholds from their own 150-question
  validation set of 13 Nov): {', '.join(REFS)}.
- **Thresholds for F1:** each seed's validation max-F1 threshold from the run's own validation set.

| Config | Run / folder | EXTRA_OVERRIDES |
|---|---|---|
{conf_rows}

## 4. Claims on fresh_a17 (beat_plan.md §17, repeated)
Paired question bootstrap, 1,000 draws (seed 0), the same draws for every configuration (scripts/final_tables_a17.py).
- **"Beats the paper" (single primary claim):** {d['final']}'s AUROC 95% CI lower end > 0.9086 (TrackLGD paper, SciQ, Mistral-7B).
  F1 reported against 0.8312, descriptively.
- **"Improves on our 13 Nov SciQ method":** the 95% CI of ({d['final']} − PROP0.7k) lies above 0 (same questions).
- **"Beats SAPLMA":** the 95% CI of ({d['final']} − {sp}) lies above 0.
- **Descriptive:** data size (G5k, G7k5; R0.7k) and transfer (ZS, FT7k5 vs G7k5).

## 5. Unseal

UNSEAL {KEY} {SHA16}
"""
    rec = {"written": now, "rule1": d, "candidates": cand, "saplma_comparator": sp, "final": d["final"],
           "validation": sums, "configs": {k: list(c) for k, c in CONF.items()}, "refs": {k: list(c) for k, c in REFS.items()},
           "derived": DERIVED}
    print(md)
    if not write:
        print("preview only: nothing written (add --write; that writes the UNSEAL line and opens fresh_a17 for scoring)")
        return
    JS.write_text(json.dumps(rec, indent=1) + "\n")
    MD.write_text(md)
    print(f"wrote {MD.relative_to(ROOT)} and {JS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
