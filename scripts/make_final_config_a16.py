"""A16: apply decision rule 1 on VALIDATION and write docs/final_config_a16.md (+ .json) with the UNSEAL line for fresh3.
CPU; reads validation summaries only. Run by the user after chain X; nothing of fresh3 is read here.

    python scripts/make_final_config_a16.py            # preview: refuses until chain X's validation results exist
    python scripts/make_final_config_a16.py --write    # writes docs/final_config_a16.md and .json (once; refuses to overwrite)
    python scripts/make_final_config_a16.py --selftest # rule-1 logic on synthetic numbers

Rules (beat_plan.md §16 A16.4, fixed 2026-11-17; A16d and A16e of 2026-11-19, before any 20k or 40k result):
  rule 1  among the trained A16 G_N / F_N (G10k, F10k, G20k, G40k; F20k and F40k not trained: A16d, A16e), the highest seed-mean
          validation AUROC (2,000 questions) leads; every configuration whose mean is within ONE seed std of the
          leader's (the leader's std as summary_val.json reports it: population std over the 5 seeds, as in A15)
          is tied; among tied, G beats F; within a type, the largest N. SAPLMA is never final; its best size on
          validation (SP10k / SP20k / SP40k) is the comparator.
  rule 3  tested once on fresh3: every trained A16 model (G10k, F10k, G20k, G40k, SP10k, SP20k, SP40k) + A15's G5k,
          F5k, SP5k.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs" / "mistral-7b-instruct" / "triviaqa"
C = ROOT / "cache"
MD, JS = ROOT / "docs" / "final_config_a16.md", ROOT / "docs" / "final_config_a16.json"
SEALED, SHA16 = ROOT / "docs" / "fresh_test_ids" / "triviaqa_fresh3.json", "0c3d5b03cad1d7c3"
A16 = "graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
A15 = "cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh3 graph.token_scope=answer"
# name: (type, N, kind, run, overrides); kind t = TrackLGD run (eval_fresh), l = SAPLMA (fresh_linear)
CONF = {
    "G10k": ("G", 10, "t", "a16_g10k", f"cache_tag=short_a16_10k {A16}"),
    "F10k": ("F", 10, "t", "a16_f10k", f"cache_tag=short_a16_10k {A16} nsr.noise=fam"),
    "G20k": ("G", 20, "t", "a16_g20k", f"cache_tag=short_a16_20k {A16}"),
    "G40k": ("G", 40, "t", "a16_g40k", f"cache_tag=short_a16_40k {A16}"),
    "SP10k": ("SP", 10, "l", "a16_baselines10k", f"cache_tag=short_a16_10k {A16}"),
    "SP20k": ("SP", 20, "l", "a16_baselines20k", f"cache_tag=short_a16_20k {A16}"),
    "SP40k": ("SP", 40, "l", "a16_baselines40k", f"cache_tag=short_a16_40k {A16}"),
}
REFS = {"G5k": ("G", 5, "t", "a15_g5k", A15), "F5k": ("F", 5, "t", "a15_g5k_fam", f"{A15} nsr.noise=fam"),
        "SP5k": ("SP", 5, "l", "a15_baselines", "cache_tag=short_a15 nsr.anchor_setup=short dataset.fresh_set=fresh3")}


def val_summary(kind, run):
    if kind == "t":
        f = O / run / "eval" / "triviaqa" / "summary_val.json"
        if not f.exists():
            return None
        s = json.load(open(f))
        v = s["val_auroc"]
        return {"mean": v["mean"], "std": v["std"], "values": v["values"], "n_val": s["n_val"], "file": str(f.relative_to(ROOT)),
                "lc": None}
    f = O / run / "plus_probes" / "summary_val.json"
    if not f.exists():
        return None
    s = json.load(open(f))
    m = s["methods"]["saplma"]
    return {"mean": m["val_auroc"]["mean"], "std": m["val_auroc"]["std"], "values": None, "n_val": s["n_val"],
            "layer": s["chosen_on_val"]["saplma"]["layer"], "file": str(f.relative_to(ROOT)),
            "lc": m.get("val_length_controlled_auroc", {}).get("mean")}


def rule1(v: dict) -> dict:
    """v: name -> {"type", "N", "mean", "std"} for the G/F candidates. Returns the decision record."""
    lead = max(v, key=lambda k: v[k]["mean"])
    tol = v[lead]["std"]
    tied = sorted(k for k in v if v[lead]["mean"] - v[k]["mean"] <= tol)
    pool = [k for k in tied if v[k]["type"] == "G"] or tied
    final = max(pool, key=lambda k: v[k]["N"])
    tie_txt = ", ".join("%s (%.4f, gap %.4f)" % (k, v[k]["mean"], v[lead]["mean"] - v[k]["mean"]) for k in tied)
    pref = "G preferred over F" if any(v[k]["type"] == "G" for k in tied) else "no G tied"
    return {"leader": lead, "tolerance_leader_std": tol, "tied": tied, "final": final,
            "why": ("%s leads (%.4f ± %.4f); tied within one std of the leader: %s; %s%s -> %s"
                    % (lead, v[lead]["mean"], tol, tie_txt, pref, ", largest N" if len(pool) > 1 else "", final))}


def selftest():
    def V(**kw):
        return {k: {"type": k[0], "N": int(k[1:-1]), "mean": m, "std": s} for k, (m, s) in kw.items()}
    cases = [
        (V(G10k=(.9035, .0018), F10k=(.9038, .0022), G20k=(.9100, .0020)), "G20k"),   # G20k leads clearly
        (V(G10k=(.9035, .0018), F10k=(.9038, .0022), G20k=(.9020, .0020)), "G20k"),   # all tied -> G, largest N
        (V(G10k=(.9035, .0018), F10k=(.9100, .0022), G20k=(.9070, .0020)), "F10k"),   # F leads, no G within 0.0022
        (V(G10k=(.9035, .0018), F10k=(.9100, .0022), G20k=(.9080, .0020)), "G20k"),   # G20k tied with F leader
        (V(G10k=(.9035, .0018), F10k=(.9038, .0022), G20k=(.8990, .0020)), "G10k"),   # G20k worse; G10k/F10k tie -> G10k
        (V(G10k=(.9035, .0018), F10k=(.9038, .0022), G20k=(.9080, .0020), G40k=(.9120, .0015)), "G40k"),  # G40k leads
        (V(G10k=(.9035, .0018), F10k=(.9038, .0022), G20k=(.9100, .0025), G40k=(.9080, .0015)), "G40k"),  # tied, largest N
        (V(G10k=(.9035, .0018), F10k=(.9038, .0022), G20k=(.9110, .0015), G40k=(.9080, .0020)), "G20k"),  # gap .003 > .0015
        (V(G10k=(.9035, .0018), F10k=(.9150, .0010), G20k=(.9100, .0020), G40k=(.9130, .0020)), "F10k"),  # no G within .0010
    ]
    bad = [(c, exp, rule1(c)["final"]) for c, exp in cases if rule1(c)["final"] != exp]
    print("selftest:", "all", len(cases), "cases pass" if not bad else f"FAILED {bad}")
    sys.exit(1 if bad else 0)


def main():
    if "--selftest" in sys.argv:
        selftest()
    write = "--write" in sys.argv
    # A16f/A16g (2026-11-19): configurations declared NOT TRAINED for time, before their validation result exists
    #   --excluded G20k[,SP40k...] --reason "<decision id and reason>"   (only G20k, G40k, SP40k may be excluded;
    #   --not-trained is accepted as the same option). A16g: --excluded G20k --reason "A16g: time; trained afterwards for
    #   validation only" -> G20k is no rule-1 candidate, is not scored on fresh3, and never eligible as final.
    dropped = []
    flag = "--excluded" if "--excluded" in sys.argv else "--not-trained" if "--not-trained" in sys.argv else None
    if flag:
        dropped = sys.argv[sys.argv.index(flag) + 1].split(",")
        reason = sys.argv[sys.argv.index("--reason") + 1] if "--reason" in sys.argv else ""
        if not set(dropped) <= {"G20k", "G40k", "SP40k"} or not reason:
            sys.exit("REFUSED: --excluded takes G20k, G40k and/or SP40k, with --reason \"<decision, reason>\"")
        done = [k for k in dropped if val_summary(CONF[k][2], CONF[k][3]) is not None]
        if done:
            sys.exit(f"REFUSED: {done} already have a validation result; a configuration is never excluded after its result")
        for k in dropped:
            CONF.pop(k)
    sums = {k: val_summary(c[2], c[3]) for k, c in {**CONF, **REFS}.items()}
    missing = [k for k in CONF if sums[k] is None or (CONF[k][2] == "t" and len(sums[k]["values"]) != 5)]
    if missing:
        sys.exit(f"REFUSED: no complete validation result yet for {missing} (chains X and Z not finished); fresh3 stays sealed")
    if MD.exists() or JS.exists():
        sys.exit(f"REFUSED: {MD.name} already exists; written once")
    if (C / "mistral-7b-instruct__short_fresh3").exists():
        sys.exit("REFUSED: a fresh3 cache already exists; something read fresh3 before the decision")
    acc = [json.loads(l) for l in open(ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl") if l.strip()]
    if any(a.get("fresh_set") == "fresh3" for a in acc):
        sys.exit("REFUSED: the access log already has a fresh3 line")
    if json.load(open(SEALED))["ids_sha256"][:16] != SHA16:
        sys.exit("REFUSED: fresh3 seal key differs from the one recorded on 2026-11-17")
    gf = {k: {"type": c[0], "N": c[1], "mean": sums[k]["mean"], "std": sums[k]["std"]} for k, c in CONF.items() if c[0] in "GF"}
    d = rule1(gf)
    sp = max((k for k in CONF if CONF[k][0] == "SP"), key=lambda k: sums[k]["mean"])
    views = {s: json.load(open(C / f"mistral-7b-instruct__short_a16_{s}" / "triviaqa" / "split.json"))["label_counts"]
             for s in ("10k", "20k", "40k")}
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    gsizes = " / ".join(k for k in ("G5k", "G10k", "G20k", "G40k") if k in CONF or k in REFS)
    g20k_val_txt = (" G20k enters only the VALIDATION scaling curve (10k / 20k / 40k on the same 2,000 questions), trained "
                    "after the fresh3 scoring (A16g)." if "G20k" in dropped else "")
    not_trained_txt = (f" **{', '.join(dropped)}: excluded from rule 1 and fresh3 ({reason})**, declared before any "
                       f"validation result of {'it' if len(dropped) == 1 else 'them'}; never eligible as final." if dropped else "")
    sp_txt = ", ".join("%s %.4f" % (k, sums[k]["mean"]) for k in CONF if CONF[k][0] == "SP")
    conf_rows = "\n".join("| %s | `%s%s` | `%s` |" % (k, c[3], "/plus_probes" if c[2] == "l" else "", c[4])
                          for k, c in {**CONF, **REFS}.items())
    rows = []
    for k in list(CONF) + list(REFS):
        s, c = sums[k], {**CONF, **REFS}[k]
        rows.append(f"| {k}{' (final)' if k == d['final'] else ''}{' (comparator)' if k == sp else ''} | `{c[3]}` | "
                    f"{s['mean']:.4f} ± {s['std']:.4f} | {s['n_val']}{' (A15 set, not comparable)' if k in REFS else ''} | "
                    f"`{s['file']}` |")
    pos = lambda lc: f"{lc['hallucination'] / (lc['hallucination'] + lc['fact']):.3f}"
    md = f"""# Final configuration A16: TriviaQA, fresh test set 3 (fixed {now}, validation only)

Written by scripts/make_final_config_a16.py after chain X, from validation summaries only, before any fresh3 question,
answer or label was read (no fresh3 cache existed and the access log had no fresh3 line). Rules: docs/beat_plan.md §16
A16.4 (fixed 2026-11-17), A16b (2026-11-18), A16c (engineering), A16d (2026-11-19: 40k cut, F20k not trained, the
tie tolerance is the leader's reported std), A16e (2026-11-19: 40k reinstated, F40k not trained). All earlier results
stay exactly as reported.

## 1. Data and labels
- **Sealed test:** `docs/fresh_test_ids/triviaqa_fresh3.json`, 1,000 never-used TriviaQA questions from the rc train files
  (seed 2040; ids sha256 prefix {SHA16}). Opened only by the line in §5; each configuration in §3 is scored on it once.
- **Training data** (data/plus/triviaqa_a16_ids.json, nested): 10k = t10k, 20k = + t20k_add, 40k = + t40k_add; one
  validation set of 2,000 questions for all. Hallucination rate: 10k train {pos(views['10k']['train'])}, 20k train
  {pos(views['20k']['train'])}, 40k train {pos(views['40k']['train'])}, validation {pos(views['10k']['val'])}.
- **Answers:** Mistral-7B-Instruct-v0.2 short answers, sampled (T 0.6, top-k 50, top-p 0.9), labelled by fuzzy match at
  generation time. A16c: answers 1–720 all-GPU, 721–4,512 CPU offload (both batch 16), 4,513–22,000 CPU offload at
  batch 64 (t40k_add included); fresh3 answers are generated with CPU offload at batch 64.
- **Label accuracy** (printed next to every result): fuzzy 1/50 = 2% [0.4%, 10.5%] on the dev evaluation half;
  2/50 on the first fresh set.

## 2. Validation (mean ± std over 5 seeds; SAPLMA: its validation-chosen layer)

| Config | Run | Val AUROC | n val | Source |
|---|---|---|---|---|
{chr(10).join(rows)}

## 3. Decisions (rule 1, applied mechanically by the script)
- **Final configuration: {d['final']}.** {d['why']}.
- **SAPLMA comparator: {sp}** (best SAPLMA size on validation: {sp_txt}).
- **Tested once on fresh3 (rule 3, A16d, A16e):** {', '.join(CONF)} and the A15 references {', '.join(REFS)}.
  F20k and F40k were not trained (A16d, A16e: time).{not_trained_txt} R5k (full graph) cannot run on compact features.
- **Thresholds for F1:** each seed's validation max-F1 threshold from the run's own validation set.

| Config | Run / folder | EXTRA_OVERRIDES |
|---|---|---|
{conf_rows}

## 4. Claims on fresh3 (A16.4 rule 4 and A16b, repeated)
Paired question bootstrap, 1,000 draws (seed 0), the same draws for every configuration (scripts/final_tables_a16.py).
- **"Beats the paper" (single primary claim):** {d['final']}'s fresh3 AUROC 95% CI lower end > 0.9308. F1 reported against 0.8338, descriptively.
- **"Beats SAPLMA":** the 95% CI of ({d['final']} − {sp}) lies above 0.
- **Data size:** {gsizes} and F5k / F10k against N on fresh3, descriptive.{g20k_val_txt}
- **A16b (secondary, descriptive):** {d['final']}'s fresh3 seed-mean AUROC against the paper's 0.931, with its 95% CI and the
  share of the same bootstrap draws above 0.931 (also shown above 0.9308).

## 5. Unseal

UNSEAL triviaqa_fresh3 {SHA16}
"""
    rec = {"written": now, "rule1": d, "candidates": gf, "saplma_comparator": sp, "final": d["final"],
           "excluded_from_rule1_and_fresh3": {"configs": dropped, "reason": reason if dropped else None},
           "validation": sums, "configs": {k: list(c) for k, c in {**CONF, **REFS}.items()}}
    print(md)
    if not write:
        print("preview only: nothing written (add --write; that writes the UNSEAL line and opens fresh3 for scoring)")
        return
    JS.write_text(json.dumps(rec, indent=1) + "\n")
    MD.write_text(md)
    print(f"wrote {MD.relative_to(ROOT)} and {JS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
