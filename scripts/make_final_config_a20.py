"""A20 (SciQ, docs/beat_plan.md §19): apply Rule 1 on VALIDATION and write docs/final_config_a20.md (+ .json) with the UNSEAL
line for the sealed set sciq fresh_a20. CPU; reads validation summaries, run configs and split files only; nothing of
fresh_a20 is read here except its ids (to check the HARD RULE for every configuration that will be scored).

    python scripts/make_final_config_a20.py            # preview: refuses until B, V2 and V1 all have validation results
    python scripts/make_final_config_a20.py --write    # writes docs/final_config_a20.md and .json (once; refuses to overwrite)
    python scripts/make_final_config_a20.py --selftest # Rule 1 on synthetic numbers

Rule 1 (§19.3, fixed 2026-11-21 before any A20 result): candidates B, V2, V1 (5 seeds each, A17 validation set of 1,000).
The highest seed-mean validation AUROC leads; every candidate whose mean is within the LEADER's seed std of the leader's mean
is tied; among tied, B wins (a variant must win outright); otherwise V2 > V1.
Scored ONCE on fresh_a20 (§19.4): B, V2, V1, and the descriptive references G5k, SP5k, ZS, R0.7k, SCE0.7k, PROP0.7k. Every
one of them passes the HARD RULE (src.plus.a20.check_*) here, before the UNSEAL line exists, and again when it is scored.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
O = ROOT / "outputs" / "mistral-7b-instruct" / "sciq"
C = ROOT / "cache"
MD, JS = ROOT / "docs" / "final_config_a20.md", ROOT / "docs" / "final_config_a20.json"
SEAL = ROOT / "docs" / "fresh_test_ids" / "sciq_fresh_a20.json"
POOL = ROOT / "data" / "plus" / "sciq_a20_ids.json"
ACC = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
CFG = str(ROOT / "configs" / "experiments" / "plus_short.yaml")
KEY = "sciq_fresh_a20"
SEEDS = [0, 1, 2, 3, 4]
ANS = "graph.token_scope=answer features.store_scope=answer"
FS = "dataset.fresh_set=fresh_a20"
SCE = "train.loss=sce train.sce_alpha=0.1 train.sce_beta=1.0"
INIT = "train.init_from=outputs/mistral-7b-instruct/triviaqa/a16_g40k/seed{seed}/best.pt"
# name: (type, kind, run, scoring EXTRA_OVERRIDES); kind t = TrackLGD run (eval_fresh), l = SAPLMA folder (fresh_linear).
# Training adds INIT (all three start from TriviaQA G40k, exactly as FT7k5).
CONF = {
    "B": ("B", "t", "a20_b", f"cache_tag=short_a20_6k5 {ANS} {FS}"),
    "V2": ("V2", "t", "a20_v2", f"cache_tag=short_a20_6k5v2 {ANS} {FS}"),
    "V1": ("V1", "t", "a20_v1", f"cache_tag=short_a20_6k5full graph.token_scope=all {FS}"),
}
REFS = {  # descriptive, never final; none of them trained on a t7k5_add question
    "G5k": ("G", "t", "a17_g5k", f"cache_tag=short_a17_5k {ANS} {FS}"),
    "SP5k": ("SP", "l", "a17_baselines5k", f"cache_tag=short_a17_5k {ANS} {FS}"),
    "ZS": ("ZS", "t", "a18_zs_g40k", f"cache_tag=short_a20_6k5 {ANS} {FS}"),
    "R0.7k": ("R", "t", "plus_short_ref", FS),
    "SCE0.7k": ("T+", "t", "plus_short_sce", f"{SCE} {FS}"),
    "PROP0.7k": ("P", "t", "plus_short_sce_nsrfam", f"{SCE} nsr.noise=fam {FS}"),
}
PREF = {"B": 0, "V2": 1, "V1": 2}
NEVER = ["G7k5 (a17_g7k5)", "FT7k5 (a18_ft_g40k_7k5)", "SP7k5 (a17_baselines7k5)", "ENS (A17b, from G7k5 + SP7k5)"]


def _csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def val_summary(o: Path, kind: str, run: str):
    if kind == "t":
        f = o / run / "eval" / "sciq" / "summary_val.json"
        if not f.exists():
            return None
        s = json.load(open(f))
        v = s["val_auroc"]
        return {"mean": v["mean"], "std": v["std"], "values": v["values"], "n_val": s["n_val"], "file": str(f)}
    f = o / run / "plus_probes" / "summary_val.json"
    if not f.exists():
        return None
    s = json.load(open(f))
    m = s["methods"]["saplma"]
    return {"mean": m["val_auroc"]["mean"], "std": m["val_auroc"]["std"], "values": None, "n_val": s["n_val"],
            "layer": s["chosen_on_val"]["saplma"]["layer"], "file": str(f)}


def rule1(v: dict) -> dict:
    lead = max(v, key=lambda k: v[k]["mean"])
    tol = v[lead]["std"]
    tied = sorted((k for k in v if v[lead]["mean"] - v[k]["mean"] <= tol), key=lambda k: PREF[k])
    final = tied[0]
    tie_txt = ", ".join("%s (%.4f, gap %.4f)" % (k, v[k]["mean"], v[lead]["mean"] - v[k]["mean"]) for k in tied)
    return {"leader": lead, "tolerance_leader_std": tol, "tied": tied, "final": final,
            "why": "%s leads (%.4f ± %.4f); tied within the leader's std: %s; among tied B wins, otherwise V2 > V1 -> %s"
                   % (lead, v[lead]["mean"], tol, tie_txt, final)}


def selftest():
    def V(b, v2, v1):
        return {"B": {"mean": b[0], "std": b[1]}, "V2": {"mean": v2[0], "std": v2[1]}, "V1": {"mean": v1[0], "std": v1[1]}}
    cases = [
        (V((.80, .002), (.79, .002), (.78, .002)), "B"),     # B leads
        (V((.79, .002), (.80, .002), (.78, .002)), "V2"),    # V2 wins outright
        (V((.79, .002), (.78, .002), (.80, .002)), "V1"),    # V1 wins outright
        (V((.79, .002), (.799, .002), (.80, .002)), "V2"),   # V1 leads, V2 tied (within V1's std), B not: V2 > V1
        (V((.799, .002), (.80, .002), (.78, .002)), "B"),    # V2 leads, B tied: B wins
        (V((.799, .002), (.78, .002), (.80, .002)), "B"),    # V1 leads, B tied: B wins
        (V((.797, .010), (.80, .002), (.79, .002)), "V2"),   # B's own large std does not matter: the LEADER's std counts
        (V((.79, .002), (.80, .005), (.797, .002)), "V2"),   # V2 leads with std .005, V1 tied, B not: V2
        (V((.796, .002), (.80, .005), (.70, .002)), "B"),    # B within the leader's std .005: B
    ]
    bad = [(i, exp, rule1(c)["final"]) for i, (c, exp) in enumerate(cases) if rule1(c)["final"] != exp]
    print("selftest:", "all", len(cases), "cases pass" if not bad else f"FAILED {bad}")
    return 1 if bad else 0


def run_cfg(name: str, extra=()):
    from src.utils.config import load_config
    t, kind, run, ov = {**CONF, **REFS}[name]
    return load_config(CFG, "sciq", ov.split() + [f"train.run_name={run}"] + list(extra))


def hard_rule_audit(o: Path, sealed: set, extra=()) -> dict:
    """Every configuration that will be scored must pass the HARD RULE now (src.plus.a20 raises HardRuleError otherwise)."""
    from src.plus import a20
    from src.utils.config import run_dir
    out = {}
    for name, (t, kind, run, ov) in {**CONF, **REFS}.items():
        cfg = run_cfg(name, extra)
        prov = (a20.check_tracklgd(cfg, SEEDS, sealed, name) if kind == "t"
                else a20.check_linear(cfg, run_dir(cfg) / "plus_probes", "probe", sealed))
        out[name] = [{"run": str(Path(p["run"]).relative_to(ROOT)) if Path(p["run"]).is_relative_to(ROOT) else p["run"],
                      "seed": p["seed"], "cache_tag": p["cache_tag"], "n_ids": len(p["ids"]), "fresh_a20_overlap": len(p["ids"] & sealed)}
                     for p in prov]
    return out


def guards(o: Path, c: Path, md: Path, js: Path, acc: Path) -> list[str]:
    bad = []
    if md.exists() or js.exists():
        bad.append(f"{md.name} already exists; written once")
    if (c / "mistral-7b-instruct__short_fresh_a20").exists():
        bad.append("a fresh_a20 cache already exists; something opened the sealed set before the decision")
    if acc.exists() and any(json.loads(l).get("fresh_set") == "fresh_a20" for l in open(acc) if l.strip()):
        bad.append("the access log already has a fresh_a20 line")
    for name, (t, kind, run, ov) in {**CONF, **REFS}.items():
        f = o / run / ("eval/sciq_fresh_a20" if kind == "t" else "plus_probes/fresh_a20")
        if f.exists():
            bad.append(f"{name} was already scored on fresh_a20 ({f})")
    return bad


def make(o: Path, c: Path, seal: Path, pool: Path, extra=()) -> tuple[str, dict]:
    sums = {k: val_summary(o, v[1], v[2]) for k, v in {**CONF, **REFS}.items()}
    miss = [k for k in CONF if sums[k] is None or len(sums[k]["values"]) != len(SEEDS)
            or not all(math.isfinite(x) for x in sums[k]["values"])]
    miss += [k for k in REFS if sums[k] is None]
    if miss:
        sys.exit(f"REFUSED: no complete, finite validation result yet for {miss}; fresh_a20 stays sealed")
    pr = json.load(open(pool))
    sr = json.load(open(seal))
    from src.plus.a20 import ids_sha256
    if ids_sha256(sr["ids"]) != sr["ids_sha256"] or sr["ids_sha256"] != pr["fresh_a20_ids_sha256"]:
        sys.exit("REFUSED: the fresh_a20 seal differs from the one recorded in data/plus/sciq_a20_ids.json")
    sealed = set(sr["ids"])
    vids = {}
    for k in CONF:
        r = _csv(o / CONF[k][2] / "eval" / "sciq" / "val_predictions.csv")
        vids[k] = sorted(x["id"] for x in r)
    if any(v != sorted(pr["blocks"]["val"]) for v in vids.values()):
        sys.exit("REFUSED: B / V2 / V1 were not all validated on the A17 validation set (the pool's val block)")
    audit = hard_rule_audit(o, sealed, extra)
    cand = {k: {"type": CONF[k][0], "mean": sums[k]["mean"], "std": sums[k]["std"]} for k in CONF}
    d = rule1(cand)
    sha16 = sr["ids_sha256"][:16]
    lc = {k: json.load(open(c / f"mistral-7b-instruct__short_{t}" / "sciq" / "split.json"))
          for k, t in (("B", "a20_6k5"), ("V2", "a20_6k5v2"), ("V2s", "a20_v2s"))}
    pos = lambda x: f"{x['hallucination'] / (x['hallucination'] + x['fact']):.3f}"
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    rel = lambda f: str(Path(f).relative_to(ROOT)) if Path(f).is_relative_to(ROOT) else str(f)
    rows = "\n".join(f"| {k}{' (final)' if k == d['final'] else ''} | `{v[2]}` | {sums[k]['mean']:.4f} ± {sums[k]['std']:.4f} | "
                     f"{sums[k]['n_val']} | `{rel(sums[k]['file'])}` |" for k, v in {**CONF, **REFS}.items())
    conf_rows = "\n".join("| %s | `%s%s` | `%s` |" % (k, v[2], "/plus_probes" if v[1] == "l" else "", v[3])
                          for k, v in {**CONF, **REFS}.items())
    aud_rows = "\n".join(f"| {k} | " + "; ".join(sorted({f"{p['run']} ({p['cache_tag']})" for p in v})) + " | "
                         f"{sum(p['fresh_a20_overlap'] for p in v)} |" for k, v in audit.items())
    md = f"""# Final configuration A20: SciQ, sealed set fresh_a20 (fixed {now}, validation only)

Written by scripts/make_final_config_a20.py from validation summaries, run configs and split files only, before any fresh_a20
answer or label was read through the seal (no fresh_a20 cache existed and the access log had no fresh_a20 line). Rules:
docs/beat_plan.md §19 (A20, fixed 2026-11-21 01:21 IST). All earlier results stay exactly as reported; fresh_a17 and the first
SciQ sealed set are closed and were not read.

## 1. Data
- **Sealed test fresh_a20:** `docs/fresh_test_ids/sciq_fresh_a20.json`, 1,000 questions drawn (seed {sr['seed']}) from the A17
  training block t7k5_add (ids sha256 prefix {sha16}). **fresh_a20 was carved from former training data**: G7k5, FT7k5, SP7k5
  and ENS trained on it and are never scored on it. **No model evaluated in A20 trained on any fresh_a20 question, and these
  questions were never scored before.** Their answers were generated in A17 (same prompt and sampling as every short setup) and
  are read only through the seal (`src.plus.a20.build_fresh`).
- **Training data (6k5):** t5k (5,000) + the 1,500 t7k5_add questions not in fresh_a20; hallucination rate {pos(lc['B']['label_counts']['train'])}.
  **Validation:** the A17 validation set (1,000; rate {pos(lc['B']['label_counts']['val'])}), the same for every candidate.
- **V2 samples:** {lc['V2s']['label_counts']['train']['hallucination'] + lc['V2s']['label_counts']['train']['fact']:,} sampled answers (3 per training question; T 0.6, top-k 50, top-p 0.9, first line +
  first sentence; fuzzy labels at generation time; rate {pos(lc['V2s']['label_counts']['train'])}). V2 trains on {lc['V2']['label_counts']['train']['hallucination'] + lc['V2']['label_counts']['train']['fact']:,} answers.

## 2. Validation (A17 validation set, 1,000 questions; mean ± std over 5 seeds; 13 Nov references: their own 150-question validation)

| Config | Run | Val AUROC | n val | Source |
|---|---|---|---|---|
{rows}

## 3. Decision (Rule 1, applied mechanically by the script)
- **Final configuration: {d['final']}.** {d['why']}.
- **Scored once on fresh_a20:** {', '.join(CONF)} (candidates) and {', '.join(REFS)} (descriptive references; thresholds from
  their own validation sets). F1 uses each seed's validation max-F1 threshold.
- **Never scored on fresh_a20 (HARD RULE, §19.1):** {', '.join(NEVER)}.

| Config | Run / folder | EXTRA_OVERRIDES (scoring) |
|---|---|---|
{conf_rows}

Training (B, V2, V1) used the same overrides plus `{INIT}`.

## 4. HARD RULE check (src.plus.a20; repeated by every scoring job before the seal opens)

| Config | Runs and caches it trained / validated on (init chain included) | fresh_a20 questions among them |
|---|---|---|
{aud_rows}

## 5. Claims on fresh_a20 (beat_plan.md §19.5, repeated)
Paired question bootstrap, 1,000 draws (seed 0), the same draws for every configuration (scripts/final_tables_a20.py).
- **Primary, "the variant improves SciQ":** the 95% CI of ({d['final']} − B) lies above 0.{' B is final: no improvement, reported as such.' if d['final'] == 'B' else ''}
- **Also reported:** every variant − B (V2 − B, V1 − B), B − G5k, {d['final']} − PROP0.7k, {d['final']} − SP5k; the paper's 0.9086
  (descriptive only).

## 6. Unseal

UNSEAL {KEY} {sha16}
"""
    rec = {"written": now, "rule1": d, "candidates": cand, "final": d["final"], "validation": sums,
           "configs": {k: list(v) for k, v in CONF.items()}, "refs": {k: list(v) for k, v in REFS.items()},
           "train_init": INIT, "hard_rule_audit": audit, "never_scored": NEVER, "seal_sha16": sha16}
    return md, rec


def main(argv=None, o: Path = O, c: Path = C, md: Path = MD, js: Path = JS, seal: Path = SEAL, pool: Path = POOL,
         acc: Path = ACC, extra=()):
    argv = sys.argv[1:] if argv is None else argv
    if "--selftest" in argv:
        sys.exit(selftest())
    bad = guards(o, c, md, js, acc)
    if bad:
        sys.exit("REFUSED: " + "; ".join(bad))
    text, rec = make(o, c, seal, pool, extra)
    print(text)
    if "--write" not in argv:
        print("preview only: nothing written (add --write; that writes the UNSEAL line and opens fresh_a20 for scoring)")
        return rec
    js.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    md.write_text(text)
    print(f"wrote {md} and {js}")
    return rec


if __name__ == "__main__":
    main()
