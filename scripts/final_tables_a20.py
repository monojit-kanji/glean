"""A20 final tables: SciQ, sealed set fresh_a20 (CPU; reads saved predictions and summaries only, refits nothing).

    python scripts/final_tables_a20.py      # writes docs/final_results_a20.json and .md; prints the tables

Same core as A15-A17 (scripts/final_tables_a16.tables), with ds=sciq, fset=fresh_a20:
  * AUROC = mean over the 5 seeds; 95% CI = question bootstrap, 1,000 draws (seed 0), the same draws for every configuration
    (paired); cross-checked against each scoring job's own numbers.
  * F1 = each seed's validation max-F1 threshold applied to fresh_a20; seed mean; CI from the same draws.
  * Claims (beat_plan.md §19.5): primary "the variant improves SciQ" = 95% CI of (final - B) > 0 (if B is final: no
    improvement, reported as such); every variant - B; B - G5k; final - PROP0.7k; final - SP5k; paper 0.9086 descriptive.
  * Before anything is loaded, the HARD RULE audit is repeated for every configuration (src.plus.a20).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables_a16 as FT  # noqa: E402
import make_final_config_a20 as MF  # noqa: E402

PAPER = (0.9086, 0.8312)
FSET = "fresh_a20"
STATEMENT = ("fresh_a20 (1,000 SciQ questions) was carved from the A17 training block t7k5_add, i.e. from former training data. "
             "The models that trained on it (G7k5, FT7k5, SP7k5, ENS) were not scored on it, and the code refuses to score them "
             "(src.plus.a20 HARD RULE). No model evaluated here trained on any fresh_a20 question, and these questions had never "
             "been scored before A20.")


def conf_of(fc: dict) -> dict:
    allc = {**fc["configs"], **fc["refs"]}
    return {k: (("t", c[2]) if c[1] == "t" else ("l", c[2], "plus_probes", "saplma")) for k, c in allc.items()}


def pairs_of(final: str, conf: dict) -> list:
    p = []
    if final != "B":
        p.append((final, "B"))
    p += [(v, "B") for v in ("V2", "V1") if v != final]
    p += [("B", "G5k"), (final, "PROP0.7k"), (final, "SP5k")]
    p += [(final, k) for k in conf if k != final and (final, k) not in p]
    p += [x for x in (("V2", "V1"), ("G5k", "R0.7k"), ("PROP0.7k", "R0.7k"), ("B", "ZS")) if x not in p and x[0] != x[1]]
    return [x for x in p if x[0] in conf and x[1] in conf]


def claims_of(final: str, tab: dict, paired: dict) -> dict:
    t = tab[final]
    if final == "B":
        primary = "B is final: no improvement (Rule 1 kept the baseline); reported as such"
    else:
        primary = paired[f"{final} - B"]["auroc_ci95"][0] > 0
    return {
        f"variant_improves_sciq (primary: 95% CI of {final} - B AUROC > 0)": primary,
        "every variant - B": {f"{v} - B": paired[f"{v} - B"] for v in ("V2", "V1") if f"{v} - B" in paired},
        "B - G5k": paired["B - G5k"],
        f"{final} - PROP0.7k": paired[f"{final} - PROP0.7k"],
        f"{final} - SP5k": paired[f"{final} - SP5k"],
        f"vs_paper_descriptive ({final} AUROC vs {PAPER[0]}; F1 vs {PAPER[1]})": {
            "auroc": t["auroc"], "ci95": t["auroc_ci95"], "ci_low_above_paper": t["auroc_ci95"][0] > PAPER[0],
            "f1": t["f1_valthr"], "f1_ci95": t["f1_ci95"]},
    }


def markdown(fc, y, tab, paired, claims) -> str:
    final = fc["final"]
    lines = [f"# A20 results: SciQ, sealed set fresh_a20 (final configuration {final})", "",
             f"**About this test set.** {STATEMENT}", "",
             f"n = {len(y)}, hallucination rate {y.mean():.3f}. Final configuration (Rule 1, validation only, "
             f"docs/final_config_a20.md): **{final}**. Paired question bootstrap, 1,000 draws (seed 0).", "",
             "| Config | AUROC (seed mean ± std) | 95% CI | Length-controlled AUROC | F1 @ val threshold | F1 95% CI |",
             "|---|---|---|---|---|---|"]
    for k, e in tab.items():
        lines.append(f"| {k}{' (final)' if k == final else ''} | {e['auroc']:.4f} ± {e['auroc_seed_std']:.4f} | "
                     f"[{e['auroc_ci95'][0]:.4f}, {e['auroc_ci95'][1]:.4f}] | {e['length_controlled_auroc']:.4f} | "
                     f"{e['f1_valthr']:.4f} | [{e['f1_ci95'][0]:.4f}, {e['f1_ci95'][1]:.4f}] |")
    lines += ["", "| Paired difference | ΔAUROC | 95% CI | ΔF1 | 95% CI |", "|---|---|---|---|---|"]
    for k, e in paired.items():
        lines.append(f"| {k} | {e['auroc_diff']:+.4f} | [{e['auroc_ci95'][0]:+.4f}, {e['auroc_ci95'][1]:+.4f}] | "
                     f"{e['f1_diff']:+.4f} | [{e['f1_ci95'][0]:+.4f}, {e['f1_ci95'][1]:+.4f}] |")
    pk = next(k for k in claims if k.startswith("variant_improves_sciq"))
    lines += ["", "## Claims (beat_plan.md §19.5)", f"- **Primary — {pk}:** {claims[pk]}"]
    for k, v in claims.items():
        if k != pk:
            lines.append(f"- {k}: `{json.dumps(v)}`")
    lines += ["", "The paper's 0.9086 is a descriptive comparison only (different labels and test questions)."]
    return "\n".join(lines) + "\n"


def main(argv=None, fc_path: Path = MF.JS, out_json: Path = ROOT / "docs" / "final_results_a20.json", extra=()):
    fc = json.load(open(fc_path))
    MF.hard_rule_audit(MF.O, set(json.load(open(MF.SEAL))["ids"]), extra)   # raises HardRuleError on any violation
    conf = conf_of(fc)
    final = fc["final"]
    pairs = pairs_of(final, conf)
    y, tab, paired, _ = FT.tables(conf, FSET, final, pairs, ds="sciq")
    claims = claims_of(final, tab, paired)
    out = {"rules": __doc__, "statement": STATEMENT, "n_test": int(len(y)), "pos_rate": float(y.mean()), "paper": PAPER,
           "final": final, "final_config": "docs/final_config_a20.md", "table": tab, "paired": paired, "claims": claims}
    out_json.write_text(json.dumps(out, indent=1, default=str) + "\n")
    out_json.with_suffix(".md").write_text(markdown(fc, y, tab, paired, claims))
    FT.show("SciQ fresh_a20", y, tab, paired, label_acc="fuzzy (generation time), as A17")
    print(json.dumps(claims, indent=1, default=str))
    return out


if __name__ == "__main__":
    main()
