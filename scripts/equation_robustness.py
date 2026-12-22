"""Declared POST-HOC robustness check, part 3 (2026-11-26; docs/beat_plan.md §25b.7 / §25c.4): equation-style SVAMP answers
(containing "="). The SVAMP label rule (src.plus.cwse.svamp_label: the FIRST number vs the gold) takes the first operand, not
the result, so a correct answer such as "20 - 5 = 15" can be labelled hallucination. CPU; saved answers (generations.jsonl),
the saved first-number labels and saved predictions only; no refit; no seal opened (the sealed tests were already scored; no
protocol call, no access-log line). No original number or label changes. Appends / replaces "Part 3" of
docs/filler_robustness.md and writes docs/equation_robustness.json.

    python scripts/equation_robustness.py

Per run (§25c 7B SVAMP sealed, §25b 13B SVAMP sealed):
  (1) n_eq = answers containing "="; how many are labelled hallucination; how many of those would be CORRECT with the number
      after the LAST "=" (same number regex and 1e-6 tolerance as the label rule);
  (2) G / SAPLMA / linear_last / linear_mean / certainty-only: (a) AUROC seed mean [paired bootstrap 95% CI, 1,000 draws, seed 0]
      and (b) CWSE-style AUROC (SVAMP: all questions, so (b) = (a) point value), on all questions and with the "=" answers
      excluded. Originals are cross-checked with docs/cwse7r_comparison.json / docs/cwse13b_comparison.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import cwse13b_table as T13  # noqa: E402
import cwse7r_table as T7R  # noqa: E402
import cwse_table as T7  # noqa: E402
import final_tables_mllm as FT  # noqa: E402
from src.plus.cwse import NUM, first_number, svamp_label  # noqa: E402

METHODS = ["G", "SAPLMA", "linear_last", "linear_mean", "certainty-only"]
MARK = "## Part 3: equation-style SVAMP answers containing '='"
RUNS = {"§25c 7B (llama2-7b-chat)": (T7R, "llama2-7b-chat__cwse7r_sealed", "svamp__cwse7r_sealed", "cwse7r_comparison.json"),
        "§25b 13B (llama2-13b-chat)": (T13, "llama2-13b-chat__cwse13b_sealed", "svamp__cwse13b_sealed", "cwse13b_comparison.json")}


def last_eq_number(a: str):
    tail = str(a).rsplit("=", 1)[1]
    m = NUM.search(tail)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def stats(y, Pm, D):
    A = FT.stat_auc([(y, Pm)])
    ci = FT.q([FT.stat_auc([(y, Pm)], d) for d in D])
    b = float(np.mean([FT.auc(y, p) for p in Pm]))          # CWSE-style, SVAMP: the one subset = all questions
    return {"auroc": A, "ci95": ci, "cwse_style": b}


def run(mod, ctag, ptag, ref_name, docs, out, cache):
    L = mod.load(out, cache, "svamp")
    ids, y = L["ids"], L["y"]
    gen = {g["id"]: g["answer"] for g in map(json.loads, open(cache / ctag / "svamp" / "generations.jsonl", encoding="utf-8")) if g}
    gold = {r["id"]: float(r["gold_answers"][0]) for r in map(json.loads, open(ROOT / "data" / "processed" / ptag / "questions.jsonl", encoding="utf-8")) if r}
    saved = json.loads((cache / ctag / "svamp" / "labels" / "number.json").read_text())["labels"]
    assert [int(saved[i]) for i in ids] == list(y), "predictions' labels != saved labels"
    assert [svamp_label(gen[i], gold[i]) for i in ids] == list(y), "first-number rule does not reproduce the saved labels"
    eq = np.array(["=" in gen[i] for i in ids])
    fixed = np.array([bool(eq[j] and y[j] == 1 and (v := last_eq_number(gen[i])) is not None and abs(v - gold[i]) < 1e-6) for j, i in enumerate(ids)])
    eq_wrong_last = np.array([bool(eq[j] and y[j] == 0 and not ((v := last_eq_number(gen[i])) is not None and abs(v - gold[i]) < 1e-6))
                              for j, i in enumerate(ids)])
    keep = ~eq
    D, Dx = FT.draws([len(y)]), FT.draws([int(keep.sum())])
    ref = json.loads((docs / ref_name).read_text())["results"]["svamp"]["methods"]
    r = {"n": len(y), "n_eq": int(eq.sum()), "eq_labelled_halluc": int(y[eq].sum()), "eq_halluc_correct_by_last_eq": int(fixed.sum()),
         "eq_correct_but_wrong_by_last_eq": int(eq_wrong_last.sum()),
         "halluc_rate": float(y.mean()), "halluc_rate_excl_eq": float(y[keep].mean()), "n_excl": int(keep.sum()),
         "halluc_rate_if_last_eq_rule_on_eq": float((y.sum() - fixed.sum()) / len(y)), "methods": {},
         "examples_mislabelled": [{"id": i, "answer": gen[i], "gold": gold[i], "first_number": first_number(gen[i])}
                                  for i in np.array(ids)[fixed][:5]]}
    for m in METHODS:
        Pm = L["M"][m]["P"]
        o, x = stats(y, Pm, D), stats(y[keep], Pm[:, keep], Dx)
        assert abs(o["auroc"] - ref[m]["auroc"]) < 1e-9 and abs(o["cwse_style"] - ref[m]["cwse_style_auroc"]) < 1e-9, (m, o, ref[m])
        r["methods"][m] = {"orig": o, "excl_eq": x, "diff_a": x["auroc"] - o["auroc"], "diff_b": x["cwse_style"] - o["cwse_style"]}
    return r



def main(out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs"):
    res = {k: run(mod, ctag, ptag, ref, docs, out, cache) for k, (mod, ctag, ptag, ref) in RUNS.items()}
    L = [MARK + " (DECLARED POST-HOC, added 2026-11-26; headline numbers unchanged)", "",
         "SVAMP answers containing '=' (e.g. '20 - 5 = 15'): the label rule (first number vs gold) takes the first operand, not the",
         "result, so correct answers can be labelled hallucination. Decided BEFORE these numbers (docs/beat_plan.md §25b.7 / §25c.4):",
         "13B SVAMP is EXCLUDED from the paper's claims (label-rule failure); 7B SVAMP is reported with this check as a footnote.",
         "Same saved answers and predictions, no refit, no seal opened, no label changed; originals cross-checked with the result files.", "",
         "### (1) '=' answers and their labels", "",
         "| run | n | '=' answers | labelled hallucination | of these, correct by the number after the LAST '=' | labelled correct but wrong by the last '=' | halluc. rate: all → excl. '=' | halluc. rate if last-'=' used on '=' answers |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        L.append(f"| {k} | {r['n']} | {r['n_eq']} | {r['eq_labelled_halluc']} | {r['eq_halluc_correct_by_last_eq']} | "
                 f"{r['eq_correct_but_wrong_by_last_eq']} | {r['halluc_rate']:.3f} → {r['halluc_rate_excl_eq']:.3f} (n {r['n_excl']}) | "
                 f"{r['halluc_rate_if_last_eq_rule_on_eq']:.3f} |")
    L += ["", "### (2) AUROC: all questions vs '=' answers excluded", "",
          "(a) AUROC seed mean [paired bootstrap 95% CI, 1,000 draws, seed 0]; (b) CWSE-style (SVAMP: all questions of the set, so",
          "(b) equals the (a) point value).", "",
          "| run | method | (a) orig [95% CI] | (a) excl. '=' [95% CI] | Δ(a) | (b) orig → excl. '=' (Δ) |", "|---|---|---|---|---|---|"]
    for k, r in res.items():
        for m, e in r["methods"].items():
            o, x = e["orig"], e["excl_eq"]
            L.append(f"| {k} | {m} | {o['auroc']:.4f} [{o['ci95'][0]:.4f}, {o['ci95'][1]:.4f}] | {x['auroc']:.4f} [{x['ci95'][0]:.4f}, "
                     f"{x['ci95'][1]:.4f}] | {e['diff_a']:+.4f} | {o['cwse_style']:.4f} → {x['cwse_style']:.4f} ({e['diff_b']:+.4f}) |")
    L += ["", "Mislabelled examples (labelled hallucination, correct by the last '='; up to 5 per run):", ""]
    for k, r in res.items():
        for e in r["examples_mislabelled"]:
            L.append(f"- {k} | {e['id']} | {e['answer']!r} | gold {e['gold']:g} | first number {e['first_number']}")
    L.append("")
    md = docs / "filler_robustness.md"
    old = md.read_text()
    old = old[: old.index(MARK)].rstrip() + "\n" if MARK in old else old.rstrip() + "\n"
    md.write_text(old + "\n" + "\n".join(L))
    (docs / "equation_robustness.json").write_text(json.dumps({"rule": __doc__, "results": res}, indent=1) + "\n")
    print("\n".join(L))
    return res


if __name__ == "__main__":
    main()
