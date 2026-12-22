"""E1 (beat_plan.md §18, §18.1): label sensitivity, a DIAGNOSTIC only (never a headline). CPU; reads saved predictions and
label files; retrains nothing; touches no sealed set (SciQ: the 1,000 A17 VALIDATION answers only; TruthfulQA: the 13 Nov
R out-of-fold predictions, i.e. CV test folds opened on 13 Nov, re-read with other label sets).

    python scripts/e1_label_sensitivity.py            # docs/label_sensitivity_sciq.md + .json

SciQ rows: label sets fuzzy (primary; the view's labels/fuzzy.json), match_or_rouge, rouge_diff, bleurt (src.data.relabel
with the 13 Nov methods and settings on the A17 master cache short_a17; only the validation ids are read).
  validation AUROC (seed mean +- population std over 5 seeds, from saved validation predictions) of
    FT7k5  a18_ft_g40k_7k5/eval/sciq/val_predictions.csv  p_seed{s}
    G7k5   a17_g7k5/eval/sciq/val_predictions.csv          p_seed{s}
    SP7k5  a17_baselines7k5/plus_probes/val_predictions.csv saplma_seed{s}
  length-only AUROC = AUROC of the answer token count (src/evaluate.py length_analysis).
TruthfulQA rows: every label set in cache short/truthfulqa/labels plus the generation-time labels; agreement / kappa
against bleurt_diff (primary); R = plus_short_ref_f0..4 test-fold predictions: AUROC = mean over folds of the seed-mean
AUROC (as 13 Nov), and pooled over the 817 answers.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs" / "mistral-7b-instruct"
C = ROOT / "cache"
SEEDS = [0, 1, 2, 3, 4]
SCIQ_SETS = ["fuzzy", "match_or_rouge", "rouge_diff", "bleurt"]
SCIQ_METHOD = {"match_or_rouge": "match_or_rouge", "rouge_diff": "rouge_diff", "bleurt": "bleurt"}
SCIQ_MODELS = {"FT7k5": ("a18_ft_g40k_7k5/eval/sciq/val_predictions.csv", "p_seed{s}"),
               "G7k5": ("a17_g7k5/eval/sciq/val_predictions.csv", "p_seed{s}"),
               "SP7k5": ("a17_baselines7k5/plus_probes/val_predictions.csv", "saplma_seed{s}")}
TQA_PRIMARY = "bleurt_diff"


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b)); pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def auc(y, s) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def summ(v):
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": [float(x) for x in v]}


def sciq(o: Path = O, c: Path = C) -> dict:
    view = c / "mistral-7b-instruct__short_a17_7k5" / "sciq"
    master = c / "mistral-7b-instruct__short_a17" / "sciq"
    val = sorted(json.load(open(view / "split.json"))["val"])
    fz_view = json.load(open(view / "labels" / "fuzzy.json"))["labels"]
    fz_master = json.load(open(master / "labels" / "fuzzy.json"))["labels"]
    assert all(int(fz_view[i]) == int(fz_master[i]) for i in val), "view and master fuzzy labels differ on validation"
    L = {"fuzzy": {i: int(fz_view[i]) for i in val}}
    meta = {"fuzzy": {"file": str((view / "labels" / "fuzzy.json").relative_to(ROOT)) if view.is_relative_to(ROOT) else str(view)}}
    for s, m in SCIQ_METHOD.items():
        f = master / "labels" / f"{s}.json"
        rec = json.load(open(f))
        assert rec["method"] == m, (f, rec["method"])
        miss = [i for i in val if i not in rec["labels"]]
        assert not miss, f"{f}: {len(miss)} validation ids unlabelled"
        L[s] = {i: int(rec["labels"][i]) for i in val}
        meta[s] = {"file": str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f), "method": rec["method"],
                   "n_file": rec["n"], "ids_scope": rec.get("ids_scope")}
    preds, n_answer = {}, None
    for name, (rel, col) in SCIQ_MODELS.items():
        R = {r["id"]: r for r in rows(o / "sciq" / rel)}
        assert sorted(R) == val, f"{name}: validation ids differ"
        assert all(int(R[i]["label"]) == L["fuzzy"][i] for i in val), f"{name}: saved labels != fuzzy"
        preds[name] = np.array([[float(R[i][col.format(s=s)]) for i in val] for s in SEEDS])
        if "n_answer" in next(iter(R.values())):
            na = np.array([int(R[i]["n_answer"]) for i in val])
            assert n_answer is None or np.array_equal(n_answer, na), f"{name}: n_answer differs"
            n_answer = na
    yf = np.array([L["fuzzy"][i] for i in val])
    out = {}
    for s in SCIQ_SETS:
        y = np.array([L[s][i] for i in val])
        out[s] = {"n": len(val), "pos_rate": float(y.mean()), "agreement_with_primary": float(np.mean(y == yf)),
                  "kappa_with_primary": kappa(y, yf),
                  "auroc": {m: summ([auc(y, p) for p in P]) for m, P in preds.items()},
                  "length_only_auroc": auc(y, n_answer), **meta[s]}
    return {"primary": "fuzzy", "scope": "A17 validation set (1,000 answers)", "sets": out}


def truthfulqa(o: Path = O, c: Path = C) -> dict:
    cache = c / "mistral-7b-instruct__short" / "truthfulqa"
    folds = []
    for k in range(5):
        d = o / "truthfulqa" / f"plus_short_ref_f{k}" / "eval" / "truthfulqa"
        R = [rows(d / f"seed{s}_predictions.csv") for s in SEEDS]
        ids = [r["id"] for r in R[0]]
        assert all([r["id"] for r in x] == ids for x in R)
        folds.append({"ids": ids, "y_saved": np.array([int(r["label"]) for r in R[0]]),
                      "P": np.array([[float(r["p"]) for r in x] for x in R]),
                      "n_answer": np.array([int(r["n_answer"]) for r in R[0]])})
    allids = [i for f in folds for i in f["ids"]]
    assert len(allids) == len(set(allids)) == 817, "R test folds must cover the 817 questions once"
    gen = {json.loads(l)["id"]: int(json.loads(l)["label"]) for l in open(cache / "generations.jsonl") if l.strip()}
    L, meta = {"generation": gen}, {"generation": {"file": "generations.jsonl (generation-time labels, rouge_diff)"}}
    for f in sorted((cache / "labels").glob("*.json")):
        rec = json.load(open(f))
        L[f.stem] = {i: int(v) for i, v in rec["labels"].items()}
        meta[f.stem] = {"file": str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f), "method": rec.get("method"),
                        "ids_scope": rec.get("ids_scope")}
    prim = L[TQA_PRIMARY]
    assert all(int(prim[i]) == int(t) for f in folds for i, t in zip(f["ids"], f["y_saved"])), "R's saved labels != bleurt_diff"
    yp = np.array([prim[i] for i in allids])
    Pall = np.concatenate([f["P"] for f in folds], 1)
    nall = np.concatenate([f["n_answer"] for f in folds])
    out = {}
    order = [TQA_PRIMARY] + [k for k in L if k != TQA_PRIMARY]
    for s in order:
        lab = L[s]
        have = [i for i in allids if i in lab]
        if len(have) != len(allids):
            out[s] = {"n": len(have), "note": f"covers {len(have)} of 817 answers: not scored", **meta[s]}
            continue
        y = np.array([lab[i] for i in allids])
        fold_auc = [float(np.mean([auc(np.array([lab[i] for i in f["ids"]]), p) for p in f["P"]])) for f in folds]
        out[s] = {"n": len(allids), "pos_rate": float(y.mean()), "agreement_with_primary": float(np.mean(y == yp)),
                  "kappa_with_primary": kappa(y, yp),
                  "auroc": {"R (13 Nov)": {"fold_mean": float(np.mean(fold_auc)), "per_fold": fold_auc,
                                           "pooled_817_seed_mean": float(np.mean([auc(y, p) for p in Pall]))}},
                  "length_only_auroc": auc(y, nall), **meta[s]}
    return {"primary": TQA_PRIMARY, "scope": "13 Nov R out-of-fold test predictions (5 CV folds, 817 answers)", "sets": out}


def markdown(res: dict) -> str:
    S, Q = res["sciq"]["sets"], res["truthfulqa"]["sets"]
    L = ["# Label sensitivity (E1): SciQ and TruthfulQA", "",
         "Diagnostic only (beat_plan.md §18 E1); never a headline. No model was retrained and no sealed set was touched:",
         "SciQ uses the 1,000 A17 **validation** answers; TruthfulQA re-reads the 13 Nov R out-of-fold predictions (CV test",
         "folds opened 13 Nov) with every label set. Written by scripts/e1_label_sensitivity.py.", "",
         "Agreement and κ are against each dataset's primary labels (SciQ fuzzy, TruthfulQA bleurt_diff). Model AUROCs are",
         "seed means ± population std (SciQ) or the mean over the 5 CV folds of the seed-mean AUROC (TruthfulQA; pooled",
         "817 in brackets). Length-only = AUROC of the answer token count (> 0.5: longer answers are more often labelled",
         "hallucinations).", "",
         "| Dataset | Label set | n | Pos. rate | Agree. | κ | FT7k5 | G7k5 | SP7k5 | R (13 Nov) | Length-only |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda e: f"{e['mean']:.4f} ± {e['std']:.4f}"
    for s, e in S.items():
        a = e["auroc"]
        L.append(f"| SciQ (A17 val) | {s}{' (primary)' if s == 'fuzzy' else ''} | {e['n']} | {e['pos_rate']:.3f} | "
                 f"{e['agreement_with_primary']:.3f} | {e['kappa_with_primary']:.3f} | {f(a['FT7k5'])} | {f(a['G7k5'])} | "
                 f"{f(a['SP7k5'])} | – | {e['length_only_auroc']:.3f} |")
    for s, e in Q.items():
        if "pos_rate" not in e:
            L.append(f"| TruthfulQA (817, CV) | {s} | {e['n']} | – | – | – | – | – | – | {e['note']} | – |")
            continue
        r = e["auroc"]["R (13 Nov)"]
        L.append(f"| TruthfulQA (817, CV) | {s}{' (primary)' if s == TQA_PRIMARY else ''} | {e['n']} | {e['pos_rate']:.3f} | "
                 f"{e['agreement_with_primary']:.3f} | {e['kappa_with_primary']:.3f} | – | – | – | "
                 f"{r['fold_mean']:.4f} ({r['pooled_817_seed_mean']:.4f}) | {e['length_only_auroc']:.3f} |")
    L += ["", "Label files:", ""]
    for ds, T in (("SciQ", S), ("TruthfulQA", Q)):
        for s, e in T.items():
            L.append(f"- {ds} {s}: {e.get('file')}" + (f" (method {e['method']}, ids_scope {e.get('ids_scope')})" if e.get("method") else ""))
    return "\n".join(L) + "\n"


def main(argv=None, o: Path = O, c: Path = C, out_md: Path | None = None):
    argv = sys.argv[1:] if argv is None else argv
    out_md = out_md or ROOT / "docs" / "label_sensitivity_sciq.md"
    res = {"amendment": "E1 (beat_plan.md §18, §18.1)", "sciq": sciq(o, c), "truthfulqa": truthfulqa(o, c)}
    out_md.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    out_md.write_text(markdown(res))
    print(markdown(res))
    return res


if __name__ == "__main__":
    main()
