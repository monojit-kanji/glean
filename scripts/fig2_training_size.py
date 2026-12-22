"""Figure 2 (manuscript): TriviaQA sealed-test AUROC vs training size, GLEAN (G) and SAPLMA, one panel per LLM.
CPU; reads ONLY saved sealed-test predictions / summaries (refits and re-scores nothing; opens no seal).

    conda run -n tracklgd python scripts/fig2_training_size.py compute   # -> docs/figures/fig2_training_size.json (+ table)
    python3 scripts/fig2_training_size.py plot                          # (any Python with matplotlib) -> .pdf / .png

Two test sets, never joined into one curve:
  (A) §20/§22 multi-LLM sealed test, 500 TriviaQA questions (cache <LLM>__mllm_sealed): 400 / 1,200 / 5,000 training
      questions (runs mllm_g400 / mllm_g / mllm_g5k; mllm_probes400 / mllm_probes / mllm_probes5k, SAPLMA column).
      Statistics exactly as scripts/final_tables_mllm.py / final_tables_mllm5k.py: every method aligned to G (1.2k)'s question
      order, ONE set of 1,000 bootstrap draws per LLM (final_tables_mllm.draws, default_rng(0)), AUROC = seed mean (5 seeds),
      95% CI = 2.5 / 97.5 % quantiles of the seed-mean AUROC over the draws (the same draws for every method: paired).
  (B) Mistral-7B only: the separate A16 "fresh3" sealed test, 1,000 questions (A15/A16 short-answer setup): G 5k (a15_g5k),
      10k, 40k; SAPLMA 5k (a15_baselines), 10k, 20k, 40k. Statistics exactly as scripts/final_tables_a16.py (tables(): aligned to
      G40k, 1,000 draws default_rng(0)). G20k has NO fresh3 score (docs/final_config_a16.json: excluded, "A16g: time; trained
      afterwards for validation only"), so it is not plotted and is not computed here.
Every recomputed value is checked against the stored result files (docs/final_results_mllm.json, final_results_mllm5k.json,
final_results_a16.json) and against the manuscript values below; mismatches are printed, never hidden.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "docs" / "figures" / "fig2_training_size.json"
LLMS = [("qwen2-7b-instruct", "Qwen2-7B"), ("llama2-7b-chat", "Llama-2-7B"), ("mistral-7b-instruct", "Mistral-7B")]
ARMS = [("400", 400), ("", 1200), ("5k", 5000)]
# manuscript values (3 decimals) to check: (LLM short name, method, size, test) -> value
MS = {}
for i, (_, nm) in enumerate(LLMS):
    for meth, size, vals in (("GLEAN", 1200, (0.858, 0.842, 0.863)), ("GLEAN", 5000, (0.890, 0.883, 0.894)),
                             ("SAPLMA", 1200, (0.844, 0.836, 0.842)), ("SAPLMA", 5000, (0.871, 0.859, 0.874)),
                             ("GLEAN", 400, (0.807, 0.809, 0.836)), ("SAPLMA", 400, (0.836, 0.809, 0.833))):
        MS[(nm, meth, size, "multi500")] = vals[i]
MS[("Mistral-7B", "GLEAN", 5000, "fresh3")] = 0.887
MS[("Mistral-7B", "GLEAN", 40000, "fresh3")] = 0.914


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def compute():
    import numpy as np
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
    import final_tables_mllm as FT
    import final_tables_a16 as FA
    out = ROOT / "outputs"
    rows, issues = [], []
    stored21 = json.loads((ROOT / "docs" / "final_results_mllm.json").read_text())["results"]
    stored22 = json.loads((ROOT / "docs" / "final_results_mllm5k.json").read_text())["results"]["trivia5k"]
    for P, nm in LLMS:
        keys = [(m, a) for a, _ in ARMS for m in ("G", "SAPLMA")]
        data = {k: FT.load(out, P, "triviaqa", k[0], k[1], None) for k in keys}
        ref = data[("G", "")]
        for k, x in data.items():                                   # align to G (1.2k), as final_tables_mllm.cell
            pos = {i: j for j, i in enumerate(x["ids"])}
            assert set(pos) == set(ref["ids"]), (P, k)
            idx = np.array([pos[i] for i in ref["ids"]])
            x["y"], x["P"], x["ids"] = x["y"][idx], x["P"][:, idx], ref["ids"]
            assert np.array_equal(x["y"], ref["y"]), (P, k, "labels differ")
        D = FT.draws([len(ref["ids"])])
        sha = FT.draws_sha(D)
        for (m, a), x in data.items():
            G_ = [(x["y"], x["P"])]
            A = FT.stat_auc(G_)
            assert abs(A - x["job_auroc"]) < 1e-6, (P, m, a, A, x["job_auroc"])
            ci = FT.q(np.array([FT.stat_auc(G_, d) for d in D]))
            size = dict(ARMS)[a]
            if m == "G":
                src = out / P / "triviaqa" / f"mllm_g{a}" / "eval" / "triviaqa_mllm"
                files = [rel(src / f"seed{s}_predictions.csv") for s in FT.SEEDS] + [rel(src / "summary.json")]
            else:
                src = out / P / "triviaqa" / f"mllm_probes{a}" / "plus_probes" / "mllm"
                files = [rel(src / "test_predictions.csv"), rel(src / "summary_test.json")]
            if a == "5k":
                st = stored22[P]["methods"][f"{'G' if m == 'G' else 'SAPLMA'}5k"]; stf = "docs/final_results_mllm5k.json"
            else:
                st = stored21[P]["triviaqa"]["methods"][f"{m}{' (400)' if a else ''}"]; stf = "docs/final_results_mllm.json"
            rows.append({"llm": nm, "preset": P, "method": "GLEAN" if m == "G" else "SAPLMA", "size": size, "test": "multi500",
                         "n_test": len(ref["ids"]), "auroc": A, "ci95": ci, "draws_sha16": sha, "files": files,
                         "stored_file": stf, "stored_auroc": st["auroc"], "stored_ci95": st["auroc_ci95"]})
    # (B) Mistral fresh3: final_tables_a16 configuration (G20k has no fresh3 score)
    fc = json.loads((ROOT / "docs" / "final_config_a16.json").read_text())
    want = ["G5k", "G10k", "G40k", "SP5k", "SP10k", "SP20k", "SP40k"]
    conf = {k: (("t", c[3]) if c[2] == "t" else ("l", c[3], "plus_probes", "saplma")) for k, c in fc["configs"].items() if k in want}
    assert set(conf) == set(want), conf
    y, tab, _, _ = FA.tables(conf, "fresh3", "G40k", [])
    st16 = json.loads((ROOT / "docs" / "final_results_a16.json").read_text())["table"]
    for k in want:
        c = fc["configs"][k]
        if c[2] == "t":
            d = out / "mistral-7b-instruct" / "triviaqa" / c[3] / "eval" / "triviaqa_fresh3"
            files = [rel(d / f"seed{s}_predictions.csv") for s in FA.SEEDS] + [rel(d / "summary.json")]
        else:
            d = out / "mistral-7b-instruct" / "triviaqa" / c[3] / "plus_probes"
            files = [rel(d / "fresh3" / "test_predictions.csv"), rel(d / "fresh3" / "summary_test.json")]
        rows.append({"llm": "Mistral-7B", "preset": "mistral-7b-instruct", "method": "GLEAN" if c[0] == "G" else "SAPLMA",
                     "size": int(c[1]) * 1000, "test": "fresh3", "n_test": int(len(y)), "auroc": tab[k]["auroc"],
                     "ci95": tab[k]["auroc_ci95"], "run": c[3], "files": files, "stored_file": "docs/final_results_a16.json",
                     "stored_auroc": st16[k]["auroc"], "stored_ci95": st16[k]["auroc_ci95"]})
    # checks
    for r in rows:
        d_st = max(abs(r["auroc"] - r["stored_auroc"]), *(abs(a - b) for a, b in zip(r["ci95"], r["stored_ci95"])))
        r["matches_stored"] = bool(d_st < 1e-9)
        if not r["matches_stored"]:
            issues.append(f"{r['llm']} {r['method']} {r['size']} {r['test']}: recomputed differs from {r['stored_file']} by {d_st:.2e}")
        k = (r["llm"], r["method"], r["size"], r["test"])
        r["manuscript"] = MS.get(k)
        r["matches_manuscript"] = None if r["manuscript"] is None else bool(round(r["auroc"], 3) == r["manuscript"])
        if r["matches_manuscript"] is False:
            issues.append(f"{k}: plotted {r['auroc']:.4f} (rounds to {round(r['auroc'], 3):.3f}) vs manuscript {r['manuscript']:.3f}")
    used = {k for k in MS if any((r["llm"], r["method"], r["size"], r["test"]) == k for r in rows)}
    issues += [f"manuscript value {k} = {v} has no plotted counterpart" for k, v in MS.items() if k not in used]
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"rules": __doc__, "rows": rows, "issues": issues}, indent=1) + "\n")
    print("| LLM | method | train size | test (n) | AUROC (seed mean) | 95% CI | stored | manuscript | source |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["llm"], r["test"], r["method"], r["size"])):
        ms = "–" if r["manuscript"] is None else f"{r['manuscript']:.3f} {'OK' if r['matches_manuscript'] else 'MISMATCH'}"
        print(f"| {r['llm']} | {r['method']} | {r['size']:,} | {r['test']} ({r['n_test']}) | {r['auroc']:.4f} | "
              f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {'same' if r['matches_stored'] else 'DIFFERS'} | {ms} | {r['files'][0]} (+{len(r['files']) - 1}) |")
    print("\nissues:", issues if issues else "none")
    print("wrote", rel(OUT_JSON))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R = json.loads(OUT_JSON.read_text())["rows"]
    col = {"GLEAN": "#0072B2", "SAPLMA": "#D55E00"}            # Okabe-Ito blue / vermillion (colour-blind safe)
    mk = {"GLEAN": "o", "SAPLMA": "s"}
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 6.4), sharex=True, sharey=True)
    for ax, (_, nm) in zip(axes, LLMS):
        for meth in ("GLEAN", "SAPLMA"):
            for test, ls, fill in (("multi500", "-", True), ("fresh3", "--", False)):
                pts = sorted((r for r in R if r["llm"] == nm and r["method"] == meth and r["test"] == test), key=lambda r: r["size"])
                if not pts:
                    continue
                # horizontal offsets for legibility only: GLEAN left / SAPLMA right; at 5k (both tests, Mistral) the 500-q point left
                # and the fresh3 point right
                x = [r["size"] * (0.965 if meth == "GLEAN" else 1.035)
                     * ((0.89 if test == "multi500" else 1.12) if (nm == "Mistral-7B" and r["size"] == 5000) else 1.0) for r in pts]
                yv = [r["auroc"] for r in pts]
                yerr = [[r["auroc"] - r["ci95"][0] for r in pts], [r["ci95"][1] - r["auroc"] for r in pts]]
                ax.errorbar(x, yv, yerr=yerr, color=col[meth], ls=ls, lw=1.1, marker=mk[meth], ms=4,
                            mfc=col[meth] if fill else "white", mec=col[meth], mew=1.0, capsize=2, elinewidth=0.8)
        ax.set_xscale("log")
        ax.set_title(nm, loc="left", pad=3)
        ax.set_ylabel("Sealed-test AUROC")
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
    axes[-1].set_xticks([400, 1200, 5000, 10000, 20000, 40000])
    axes[-1].set_xticklabels(["400", "1.2k", "5k", "10k", "20k", "40k"])
    axes[-1].minorticks_off()
    axes[-1].set_xlim(300, 55000)
    axes[-1].set_xlabel("Training questions (log scale)")
    h = [Line2D([], [], color=col["GLEAN"], marker="o", ls="-", ms=4, label="GLEAN"),
         Line2D([], [], color=col["SAPLMA"], marker="s", ls="-", ms=4, label="SAPLMA"),
         Line2D([], [], color="0.3", marker="o", ls="-", ms=4, label="multi-LLM test (500 q)"),
         Line2D([], [], color="0.3", marker="o", mfc="white", ls="--", ms=4, label="fresh3 test (1,000 q; Mistral)")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=2.2)
    fig.text(0.02, 0.004, "Seed mean of 5 runs; error bars: 95% paired question-bootstrap CI (1,000 draws).\n"
             "Solid and dashed segments are different sealed test sets, not one curve; markers\n"
             "offset slightly in x for legibility. GLEAN 20k was not scored on fresh3.", fontsize=5.6, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.955), h_pad=0.6)
    d = OUT_JSON.parent
    fig.savefig(d / "fig2_training_size.pdf")
    fig.savefig(d / "fig2_training_size.png", dpi=300)
    print("wrote", rel(d / "fig2_training_size.pdf"), "and", rel(d / "fig2_training_size.png"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"compute": compute, "plot": plot}.get(cmd, lambda: sys.exit(__doc__))()
