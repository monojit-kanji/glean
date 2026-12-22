"""Score the user's five blind label files (2026-11-12): annotator agreement, labeller accuracy on the D3
EVAL half, and the pre-declared rules B (answer setup), D (labeller change) and D2 (TruthfulQA labels).

    python scripts/score_human_d3.py            # writes docs/label_scoring.json and prints the tables

Ground truth = the USER's labels (A10), replaced by the user's ADJUDICATED label where one exists
(docs/manual_labels/adjudication_2026-11-12.csv, column `final`, filled by the user with scripts/adjudicate_cli.py). Claude's sealed second-annotator labels are used only for agreement
(kappa, all 100 items) and for the adjudication sensitivity check (would a decision flip if every eval-half
disagreement were decided the other way?). Labeller accuracy uses the D3 eval half only
(docs/manual_labels/human_split.json); the anchor half is never scored here.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "manual_labels"
SAMPLES = {  # name: (dataset, setup)
    "triviaqa_short_100_s3101": ("triviaqa", "short"), "triviaqa_hs_100_s3102": ("triviaqa", "hs"),
    "sciq_short_100_s3103": ("sciq", "short"), "sciq_hs_100_s3104": ("sciq", "hs"),
    "truthfulqa_short_100_s3105": ("truthfulqa", "short")}
LABELLERS = {"qa": ["fuzzy", "match_or_rouge", "rouge_diff", "bleurt"],
             "truthfulqa": ["rouge_diff", "bleurt", "bleurt_diff"]}
REFERENCE_ONLY = {"truthfulqa": ["strict_judge", "judge"]}   # Mistral-7B judges: not allowed (A10), shown only
CURRENT = {"triviaqa": "fuzzy", "sciq": "fuzzy"}              # current labeller = generation-time fuzzy_match


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def score(lab, truth, ids, words):
    """Errors of one labeller against truth on ids, with class-wise errors and length dependence."""
    ids = [i for i in ids if truth.get(i) in (0, 1) and i in lab]
    err = [i for i in ids if int(lab[i]) != truth[i]]
    fa = [i for i in err if truth[i] == 0]          # labelled hallucination, truly correct
    mi = [i for i in err if truth[i] == 1]          # labelled correct, truly hallucination
    n0, n1 = sum(truth[i] == 0 for i in ids), sum(truth[i] == 1 for i in ids)
    med = sorted(words[i] for i in ids)[len(ids) // 2]
    short = [i for i in ids if words[i] < med]; long_ = [i for i in ids if words[i] >= med]
    es, el = sum(i in err for i in short), sum(i in err for i in long_)
    return {"n": len(ids), "errors": len(err), "error_rate_ci": wilson(len(err), len(ids)),
            "false_alarms": len(fa), "fa_rate_ci": wilson(len(fa), n0), "misses": len(mi), "miss_rate_ci": wilson(len(mi), n1),
            "median_words": med, "short_half": {"n": len(short), "errors": es, "ci": wilson(es, len(short))},
            "long_half": {"n": len(long_), "errors": el, "ci": wilson(el, len(long_))}, "error_ids": err}


def rule_d(cand, cur):
    return (cand["errors"] < cur["errors"] and cand["false_alarms"] <= cur["false_alarms"] + 1
            and cand["misses"] <= cur["misses"] + 1)


def main():
    sums = {l.split()[1]: l.split()[0] for l in (MD / "annotator_claude" / "SHA256SUMS").read_text().splitlines() if l.strip()}
    split = load(MD / "human_split.json")["files"]
    import csv
    adj = {}
    with open(MD / "adjudication_2026-11-12.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if (r.get("final") or "").strip() in ("0", "1"):
                adj[(r["sample"], r["id"])] = int(r["final"])
    out = {"ground_truth": "user labels (A10), adjudicated label where available; Claude's sealed labels only for kappa and the flip check of non-adjudicated items",
           "samples": {}, "rules": {}}
    for name, (ds, setup) in SAMPLES.items():
        cf = MD / "annotator_claude" / f"{name}__claude.json"
        assert hashlib.sha256(cf.read_bytes()).hexdigest() == sums[cf.name], f"{cf} hash mismatch"
        u, c = load(MD / f"{name}__user.json"), load(cf)
        ul, cl = dict(u["labels"]), c["labels"]
        n_adj = 0
        for (smp, i), v in adj.items():
            if smp == name:
                ul[i] = v; n_adj += 1
        user_raw = u["labels"]
        uamb, camb = set(u.get("ambiguous") or []), set(c.get("ambiguous") or [])
        both = [i for i in ul if ul[i] in (0, 1) and cl.get(i) in (0, 1)]
        dis = [i for i in both if user_raw[i] != cl[i]]          # disagreements of the two blind annotations
        dis_open = [i for i in dis if (name, i) not in adj]      # not yet adjudicated
        cache = ROOT / "cache" / f"mistral-7b-instruct__{setup}" / ds
        gens = {r["id"]: r for r in map(json.loads, open(cache / "generations.jsonl", encoding="utf-8"))}
        words = {i: len(gens[i]["answer"].split()) for i in ul}
        ev = split[name]["eval"]
        truth = {i: ul[i] for i in ev if ul.get(i) in (0, 1)}
        group = "truthfulqa" if ds == "truthfulqa" else "qa"
        labs = {}
        for l in LABELLERS[group] + REFERENCE_ONLY.get(ds, []):
            f = cache / "labels" / f"{l}.json"
            labs[l] = {k: v for k, v in load(f)["labels"].items() if v is not None} if f.exists() else None
        res = {l: (score(v, truth, ev, words) if v is not None else None) for l, v in labs.items()}
        # flip check: eval-half truth with every user/Claude disagreement decided Claude's way
        alt = {i: (cl[i] if i in dis_open else v) for i, v in truth.items()}   # flip only what is still open
        res_alt = {l: (score(v, alt, ev, words) if v is not None else None) for l, v in labs.items()}
        out["samples"][name] = {
            "dataset": ds, "setup": setup, "sha256_claude_ok": True,
            "kappa_user_vs_claude": kappa([user_raw[i] for i in both], [cl[i] for i in both]), "n_both": len(both),
            "n_adjudicated": n_adj,
            "agreement": 1 - len(dis) / len(both), "user_pos": sum(user_raw[i] for i in both), "claude_pos": sum(cl[i] for i in both),
            "user_ambiguous": len(uamb), "claude_ambiguous": len(camb),
            "disagreements": [{"id": i, "half": "eval" if i in set(ev) else "anchor", "user": user_raw[i], "claude": cl[i],
                               "final": adj.get((name, i)),
                               "user_ambiguous": i in uamb, "claude_ambiguous": i in camb,
                               "question": gens[i].get("question", ""), "answer": gens[i]["answer"]} for i in dis],
            "eval_n": len(truth), "eval_pos": sum(truth.values()), "labellers": res, "labellers_flip": res_alt}
    S = out["samples"]
    # ---- rule B (TriviaQA, SciQ): current labels' errors, short eval half vs hs eval half
    for ds in ("triviaqa", "sciq"):
        cur = CURRENT[ds]
        for tag, key in (("user", "labellers"), ("flip", "labellers_flip")):
            s, h = S[f"{ds}_short_100_s31{'01' if ds == 'triviaqa' else '03'}"][key][cur], S[f"{ds}_hs_100_s31{'02' if ds == 'triviaqa' else '04'}"][key][cur]
            out["rules"][f"B_{ds}_{tag}"] = {"short_err": [s["errors"], s["n"]], "hs_err": [h["errors"], h["n"]],
                                             "adopt_short": s["errors"] / s["n"] <= h["errors"] / h["n"]}
    # ---- rule D per sample (TriviaQA, SciQ): candidates vs the current labeller
    for name, smp in S.items():
        if smp["dataset"] == "truthfulqa":
            continue
        for tag, key in (("user", "labellers"), ("flip", "labellers_flip")):
            cur = smp[key][CURRENT[smp["dataset"]]]
            out["rules"][f"D_{name}_{tag}"] = {l: rule_d(r, cur) for l, r in smp[key].items() if l != CURRENT[smp["dataset"]] and r}
    # ---- D2 (TruthfulQA): allowed labeller with the lowest eval-half error
    t = S["truthfulqa_short_100_s3105"]
    for tag, key in (("user", "labellers"), ("flip", "labellers_flip")):
        errs = {l: t[key][l]["errors"] for l in LABELLERS["truthfulqa"] if t[key][l]}
        best = min(errs.values())
        out["rules"][f"D2_truthfulqa_short_{tag}"] = {"errors": errs, "lowest": [l for l, e in errs.items() if e == best]}
    (ROOT / "docs" / "label_scoring.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    for name, smp in S.items():
        print(f"\n== {name}: kappa {smp['kappa_user_vs_claude']:.3f} (agree {smp['agreement']:.2f}, n {smp['n_both']}; "
              f"user pos {smp['user_pos']}, claude pos {smp['claude_pos']}); disagreements {len(smp['disagreements'])} "
              f"({sum(d['half'] == 'eval' for d in smp['disagreements'])} in eval half); eval n {smp['eval_n']} ({smp['eval_pos']} pos)")
        for l, r in smp["labellers"].items():
            if r is None:
                print(f"   {l:15s} (missing)"); continue
            e, lo, hi = r["error_rate_ci"]
            print(f"   {l:15s} err {r['errors']:2d}/{r['n']} = {e:.2f} [{lo:.2f}, {hi:.2f}]  FA {r['false_alarms']:2d}  miss {r['misses']:2d} | "
                  f"short (<{r['median_words']}w) {r['short_half']['errors']}/{r['short_half']['n']}  long {r['long_half']['errors']}/{r['long_half']['n']}")
    print("\nRULES"); [print(" ", k, v) for k, v in out["rules"].items()]


if __name__ == "__main__":
    main()
