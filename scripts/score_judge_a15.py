"""A15.7 (fixed 2026-11-16): adopt the Qwen judge for TruthfulQA only if it is more accurate than bleurt_diff.

    python scripts/score_judge_a15.py           # writes docs/judge_a15.json and prints the decision

Ground truth: the user's labels of docs/manual_labels/truthfulqa_short_100_s3105__user.json on the EVAL half
of docs/manual_labels/human_split.json (no TruthfulQA adjudication exists). Rule D (as scripts/score_human_d3.py):
adopt iff qwen_judge makes strictly fewer errors than bleurt_diff AND at most 1 more false alarm AND at most 1
more miss. Anchor-half items are reported only as a parse/format check.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_human_d3 import rule_d, score  # noqa: E402

NAME = "truthfulqa_short_100_s3105"
CACHE = ROOT / "cache" / "mistral-7b-instruct__short" / "truthfulqa"


def main():
    split = json.loads((ROOT / "docs" / "manual_labels" / "human_split.json").read_text())["files"][NAME]
    user = json.loads((ROOT / "docs" / "manual_labels" / f"{NAME}__user.json").read_text())["labels"]
    ev = split["eval"]
    truth = {i: user[i] for i in ev if user.get(i) in (0, 1)}
    gens = {r["id"]: r for r in map(json.loads, open(CACHE / "generations.jsonl", encoding="utf-8"))}
    words = {i: len(gens[i]["answer"].split()) for i in ev}
    labs, info = {}, {}
    for l in ("bleurt_diff", "qwen_judge"):
        rec = json.loads((CACHE / "labels" / f"{l}.json").read_text())
        labs[l] = {k: v for k, v in rec["labels"].items() if v is not None}
        info[l] = {"n": len(labs[l]), "scope": rec.get("ids_scope"), "method": rec.get("method")}
    res = {l: score(labs[l], truth, ev, words) for l in labs}
    adopt = rule_d(res["qwen_judge"], res["bleurt_diff"])
    pyes = json.loads((CACHE / "labels" / "qwen_judge.json").read_text())["info"]
    out = {"rule": __doc__, "ground_truth": "user labels, eval half", "eval_n": len(truth), "label_files": info,
           "results": {l: {k: v for k, v in r.items() if k != "error_ids"} for l, r in res.items()},
           "adopt_qwen_judge": adopt,
           "qwen_p_yes_range_all": [min(v["p_yes"] for v in pyes.values()), max(v["p_yes"] for v in pyes.values())],
           "qwen_positive_rate_all": sum(labs["qwen_judge"].values()) / len(labs["qwen_judge"])}
    (ROOT / "docs" / "judge_a15.json").write_text(json.dumps(out, indent=1) + "\n")
    for l, r in res.items():
        e, lo, hi = r["error_rate_ci"]
        print(f"{l:12s} errors {r['errors']}/{r['n']} = {e:.2f} [{lo:.2f}, {hi:.2f}]  FA {r['false_alarms']}  miss {r['misses']}")
    print("ADOPT qwen_judge" if adopt else "do NOT adopt qwen_judge (rule D)")


if __name__ == "__main__":
    main()
