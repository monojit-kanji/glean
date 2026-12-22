"""§21.2 (2026-11-22): write docs/final_config_mllm.md (+ .json) from VALIDATION summaries only, with one UNSEAL line per MLLM
sealed set. CPU. Nothing of a sealed test is read: the sha16 of each sealed set comes from its POOL file
(data/plus/<ds>_mllm_ids.json, "sealed_test_ids_sha256"), never from the seal file (which holds the ids).

    python scripts/make_final_config_mllm.py            # preview; refuses until every validation summary exists
    python scripts/make_final_config_mllm.py --write    # writes once; refuses to overwrite

LLMs: qwen2-7b-instruct, the stage-2 model (logs/mllm_stage2_choice.txt), mistral-7b-instruct. Per LLM x dataset (TriviaQA,
SciQ, HaluEval, TruthfulQA): every method (G, R, SAPLMA, linear_mean, linear_last) with its validation AUROC (mean ± std over
5 seeds; TruthfulQA: fold means), the 400-train arm (TriviaQA, SciQ), and Rule 1 (§20.4: the highest full-train mean leads;
within the leader's std tied; tie order G > R > SAPLMA > linear_mean > linear_last). Every method is scored once anyway.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plus.mllm import PREF, rule1  # noqa: E402

DATASETS = ["triviaqa", "sciq", "halueval", "truthfulqa"]
SEALED = ["triviaqa", "sciq", "halueval"]
RUN = {"G": "mllm_g", "R": "mllm_r"}
PROBE = {"SAPLMA": "saplma", "linear_mean": "linear_mean", "linear_last": "linear_last"}
READ: list[str] = []          # every file this script reads (tests: validation files, pool files, choice file, access log)


def _rd(p: Path):
    READ.append(str(p))
    return json.loads(Path(p).read_text())


def presets(choice: Path) -> list[str]:
    READ.append(str(choice))
    s2 = Path(choice).read_text().strip()
    if s2 not in ("llama2-7b-chat", "gemma2-9b-it"):
        raise SystemExit(f"REFUSED: {choice} names {s2!r}")
    return ["qwen2-7b-instruct", s2, "mistral-7b-instruct"]


def val(out: Path, P: str, ds: str, m: str, arm: str = "") -> dict | None:
    folds = [f"_f{k}" for k in range(5)] if ds == "truthfulqa" else [""]
    v = []
    for f in folds:
        if m in RUN:
            p = out / P / ds / f"{RUN[m]}{arm}{f}" / "eval" / ds / "summary_val.json"
            if not p.exists():
                return None
            s = _rd(p)
            v.append((s["val_auroc"]["mean"], s["val_auroc"]["std"], len(s["val_auroc"]["values"]), s["n_val"]))
        else:
            p = out / P / ds / f"mllm_probes{arm}{f}" / "plus_probes" / "summary_val.json"
            if not p.exists():
                return None
            s = _rd(p)
            a = s["methods"][PROBE[m]]["val_auroc"]
            v.append((a["mean"], a["std"], len(s["seeds"]), s["n_val"]))
    if not all(math.isfinite(x[0]) and math.isfinite(x[1]) and x[2] == 5 for x in v):
        raise SystemExit(f"REFUSED: {P} {ds} {m}{arm}: non-finite validation AUROC or not 5 seeds")
    return {"mean": sum(x[0] for x in v) / len(v), "std": sum(x[1] for x in v) / len(v), "n_val": sum(x[3] for x in v), "folds": len(v)}


def guards(out: Path, cache: Path, md: Path, js: Path, acc: Path) -> list[str]:
    bad = []
    if md.exists() or js.exists():
        bad.append(f"{md.name} exists: written once")
    if list(cache.glob("*__mllm_sealed")):
        bad.append("a sealed MLLM cache exists: the sealed sets were opened before the declaration")
    if acc.exists() and any(json.loads(l).get("fresh_set") == "mllm" for l in acc.read_text().splitlines() if l.strip()):
        bad.append("the access log already has an mllm line")
    hits = (list(out.glob("*/*/mllm_*/eval/*_mllm")) + list(out.glob("*/*/mllm_probes*/plus_probes/mllm"))
            + list(out.glob("*/truthfulqa/mllm_*_f*/eval/truthfulqa/summary.json"))
            + list(out.glob("*/truthfulqa/mllm_probes*_f*/plus_probes/fresh")))
    if hits:
        bad.append(f"MLLM sealed scoring outputs exist (e.g. {hits[0]})")
    return bad


def make(out: Path, pool_dir: Path, choice: Path) -> tuple[str, dict]:
    Ps = presets(choice)
    res, miss = {}, []
    for P in Ps:
        for ds in DATASETS:
            full = {m: val(out, P, ds, m) for m in PREF}
            arms = {"full": full}
            if ds in ("triviaqa", "sciq"):
                arms["400"] = {m: val(out, P, ds, m, "400") for m in PREF}
            miss += [f"{P}/{ds}/{m}{'' if a == 'full' else a}" for a, d in arms.items() for m, x in d.items() if x is None]
            res.setdefault(P, {})[ds] = {"arms": arms}
    if miss:
        raise SystemExit(f"REFUSED: no complete validation result yet for {miss[:6]}{' ...' if len(miss) > 6 else ''} ({len(miss)})")
    for P in Ps:
        for ds in DATASETS:
            res[P][ds]["rule1"] = rule1(res[P][ds]["arms"]["full"])
    sha = {}
    for ds in SEALED:
        pr = _rd(pool_dir / f"{ds}_mllm_ids.json")
        sha[ds] = pr["sealed_test_ids_sha256"][:16]
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    L = [f"# Final configuration MLLM (§21): three LLMs on the §20 pools (fixed {now}, validation only)", "",
         "Written by scripts/make_final_config_mllm.py from validation summaries only (eval/<ds>/summary_val.json,",
         "plus_probes/summary_val.json); no sealed answer, label, feature or id was read (the UNSEAL keys come from the pool files).",
         "Rules: docs/beat_plan.md §20.4 (Rule 1) and §21. Every method below (full and 400 arms) is scored ONCE on its sealed test;",
         "TruthfulQA: the 5 CV fold tests (out-of-fold, opened by the existing UNSEAL truthfulqa line in docs/final_config_plus.md).", ""]
    for P in Ps:
        for ds in DATASETS:
            r = res[P][ds]
            L += [f"## {P} / {ds}: Rule 1 -> **{r['rule1']['final']}** (leader {r['rule1']['leader']}, tolerance "
                  f"{r['rule1']['tolerance']:.4f}, tied {r['rule1']['tied']})", "",
                  "| Method | full train: val AUROC | 400 train: val AUROC | n val |", "|---|---|---|---|"]
            for m in PREF:
                f_, f4 = r["arms"]["full"][m], r["arms"].get("400", {}).get(m)
                L.append(f"| {m}{' (final)' if m == r['rule1']['final'] else ''} | {f_['mean']:.4f} ± {f_['std']:.4f} | "
                         + (f"{f4['mean']:.4f} ± {f4['std']:.4f}" if f4 else "–") + f" | {f_['n_val']} |")
            L.append("")
    L += ["## Claims on the sealed tests (§21.3, repeated)",
          "- Per LLM x dataset, full train: G − SAPLMA and G − R AUROC; each holds if its 95% CI lower end > 0 (paired question",
          "  bootstrap, 1,000 draws, seed 0, the same draws for every method; TruthfulQA resampled within folds). All 24 reported.",
          "- Confident-hallucination check (§21.4): most-certain mean_logprob tercile, G vs −mean_logprob.", "",
          "## Unseal", ""] + [f"UNSEAL {ds}_mllm {sha[ds]}" for ds in SEALED]
    rec = {"written": now, "presets": Ps, "results": res, "unseal": {f"{ds}_mllm": sha[ds] for ds in SEALED}, "files_read": list(READ)}
    return "\n".join(L) + "\n", rec


def main(argv=None, out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", md: Path = ROOT / "docs" / "final_config_mllm.md",
         js: Path = ROOT / "docs" / "final_config_mllm.json", acc: Path = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl",
         pool_dir: Path = ROOT / "data" / "plus", choice: Path = ROOT / "logs" / "mllm_stage2_choice.txt"):
    argv = sys.argv[1:] if argv is None else argv
    READ.append(str(acc))
    bad = guards(out, cache, md, js, acc)
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    text, rec = make(out, pool_dir, choice)
    print(text)
    if "--write" not in argv:
        print("preview only (add --write: that writes the UNSEAL lines)")
        return rec
    js.write_text(json.dumps(rec, indent=1) + "\n")
    md.write_text(text)
    print(f"wrote {md} and {js}")
    return rec


if __name__ == "__main__":
    main()
