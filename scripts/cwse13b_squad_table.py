"""§28 Part A (2026-11-29): Llama-2-13B SQuAD table (CPU; saved sealed-test predictions and signals only; refits nothing). Writes
docs/cwse13b_squad_comparison.md and .json. The statistics are those of scripts/cwse13b_table.py (cell(): imported, unchanged):
  (a) AUROC seed mean ± std [paired question bootstrap 95% CI, 1,000 draws, seed 0; the same draws for every method];
  (b) CWSE-style: mean ± std over 3 random 400-question subsets (sorted ids, default_rng(s), s = 0, 1, 2);
  (c) length-only AUROC; (d) hallucination rate.
Claims (docs/beat_plan.md §28.A): C1 GLEAN − SAPLMA > 0 with the paired 95% CI lower end > 0; C2 (descriptive) GLEAN (b) vs the CWSE value
for LLaMA-2 13B SQuAD as CONFIRMED by the user in §28 (line CWSE13B_SQUAD_CONFIRMED; recorded value 0.754).

    python scripts/cwse13b_squad_table.py              # after the sealed scoring
    python scripts/cwse13b_squad_table.py --dropped    # deadline missed: "not run (compute)"
    python scripts/cwse13b_squad_table.py --dropped-2811   # §28.11: dropped by the user's stopping rule after the §28.10 gate timed out
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import cwse13b_table as T13  # noqa: E402
import cwse_table as T7  # noqa: E402

DS = "squad"
NOT_RUN = "not run (compute): the 13B SQuAD sealed result did not exist by the §28.A deadline 2026-12-02 23:59 IST; its seal stays closed"
NOT_RUN_2811 = ("not run (compute): §28 Part A was DROPPED on 2026-11-29 (beat_plan §28.11) by the user's stopping rule after the §28.10 "
                "free-memory gate timed out (job 45946; the shared slice stayed below 11 GiB free). 568 of the 1,200 sealed answers were "
                "generated (no features, nothing scored); the seal squad_cwse13b was opened only by the sealed-generation prepare step "
                "(7 access-log lines, jobs 45888-45936). No 13B SQuAD AUROC exists or will be computed; the 568 answers are never scored")


def cell(out: Path, cache: Path, cwse: float) -> dict:
    c = T13.cell(out, cache, DS)                      # (a)-(d) and the bootstrap, as §25b
    g = c["methods"]["G"]
    old = c.pop("claims")
    c["claims"] = {
        "C1": {"G_minus_SAPLMA": old["C2"]["G_minus_SAPLMA"], "ci95": old["C2"]["ci95"], "holds": old["C2"]["holds"]},
        "C2": {"G_cwse_style": g["cwse_style_auroc"], "cwse_reported": cwse, "holds": bool(g["cwse_style_auroc"] > cwse),
               "note": "descriptive: reported CWSE value (LLaMA-2 13B, SQuAD), different questions / labels"}}
    return c


def markdown(c: dict | None, cwse) -> str:
    L = ["# §28 Part A: Llama-2-13B SQuAD, GLEAN vs SAPLMA vs CWSE (sealed test, scored once)", "",
         "Protocol = §25c 7B SQuAD except the LLM (same 1,200 train / 300 val, the same 1,200 sealed ids, passage in the prompt, §20 decoding,",
         "max_new_tokens 64, §25b.4 cleaning, fuzzy_match vs all gold answers). 13B SQuAD was dropped by amendment 6 and resumed by §28 after",
         "the other 13B and §26 results were seen; the seal was closed until this run. (a) AUROC seed mean ± std [paired bootstrap 95% CI,",
         "1,000 draws, seed 0]; (b) CWSE-style: mean ± std over 3 random 400-question subsets. The CWSE value is REPORTED (Wang, Liao & Zhang",
         "2026) on other questions with entailment labels: C2 is descriptive.", ""]
    if c is None:
        return "\n".join(L + [f"**{NOT_RUN}.**", ""])
    if isinstance(c, str):                                    # §28.11: the dropped status given as text
        L = [x.replace("the seal was closed until this run.", "the seal was opened only by the sealed-generation prepare step (§28.11).") for x in L]
        return "\n".join(L + [f"**{c}.**", ""])
    L += [f"n {c['n']}; hallucination rate {c['hallucination_rate']:.3f}; length-only AUROC {T7.f(c['length_only_auroc'], c['length_only_ci95'])}; "
          f"CWSE 13B SQuAD reported {cwse:.3f}", "",
          "| Method | (a) AUROC ± std [95% CI] | (b) CWSE-style AUROC |", "|---|---|---|",
          f"| CWSE (reported) | – | {cwse:.3f} |"]
    for m, e in c["methods"].items():
        L.append(f"| {'GLEAN (G)' if m == 'G' else m} | {e['auroc']:.4f} ± {e['auroc_seed_std']:.4f} [{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] | "
                 f"{e['cwse_style_auroc']:.4f} ± {e['cwse_style_std']:.4f} |")
    c1, c2 = c["claims"]["C1"], c["claims"]["C2"]
    L += ["", "## Claims (§28.A; 2 claims, no multiplicity correction)", "",
          f"- **C1** GLEAN − SAPLMA {c1['G_minus_SAPLMA']:+.4f} [{c1['ci95'][0]:+.4f}, {c1['ci95'][1]:+.4f}] → {'holds' if c1['holds'] else 'does not hold'}",
          f"- **C2** GLEAN (b) {c2['G_cwse_style']:.4f} vs CWSE 13B {c2['cwse_reported']:.3f} → {'holds' if c2['holds'] else 'does not hold'} (descriptive)", ""]
    return "\n".join(L)


def main(argv=None, out: Path = ROOT / "outputs", cache: Path = ROOT / "cache", docs: Path = ROOT / "docs", plan: Path | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dropped", action="store_true")
    ap.add_argument("--dropped-2811", action="store_true")
    a = ap.parse_args(argv or [])
    from src.plus.cwse13b_squad import cwse_value
    cwse = cwse_value(plan) if plan else cwse_value()
    if a.dropped_2811:
        res = {"status": NOT_RUN_2811}
        (docs / "cwse13b_squad_comparison.json").write_text(json.dumps({"rules": __doc__, **res}, indent=1) + "\n")
        md = markdown(NOT_RUN_2811, cwse)
        (docs / "cwse13b_squad_comparison.md").write_text(md)
        print(md)
        return None
    if a.dropped:
        c, res = None, {"status": NOT_RUN}
    else:
        if cwse is None:
            raise SystemExit("the CWSE 13B SQuAD value is not confirmed in §28 (line CWSE13B_SQUAD_CONFIRMED 0.xxx)")
        c = cell(out, cache, cwse); res = {"status": "scored", "result": c}
    (docs / "cwse13b_squad_comparison.json").write_text(json.dumps({"rules": __doc__, **res}, indent=1) + "\n")
    md = markdown(c, cwse)
    (docs / "cwse13b_squad_comparison.md").write_text(md)
    print(md)
    return c


if __name__ == "__main__":
    main(sys.argv[1:])
