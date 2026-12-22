"""TrackLGD+ phase, step 0 (CPU, raw data only): draw and SEAL the fresh held-out test sets.

    python scripts/make_fresh_pools.py            # writes nothing if the files already exist
    python scripts/make_fresh_pools.py --check    # only verify the sealed files against the raw data

For TriviaQA, SciQ and HaluEval it draws 1,000 questions that no earlier step used:
  * not in the main pool (train/val/test), not in the extra test pool,
  * not in any question pool under data/processed/ (every answer variant ever generated),
  * not a SciQ few-shot exemplar (the first rows of SciQ train, configs/experiments/sciq_fewshot.yaml),
matched by id AND by normalised question text. It also draws a separate, disjoint pool of up to
1,000 unused questions per dataset for the optional "more training data" experiment (item 7).

TruthfulQA has no spare questions, so its 817 questions get 5 cross-validation folds instead,
stratified on the primary strict_judge labels of the hs answers, plus a fixed inner validation
part of each fold's training portion.

Outputs (written once; refuses to overwrite):
  docs/fresh_test_ids/<dataset>.json          sealed fresh test ids + sha256 of the id list
  docs/fresh_test_ids/truthfulqa_cv_folds.json
  data/plus/<dataset>_train_extra_ids.json    optional extra training questions (not sealed)
Nothing here looks at answers, features or any score.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.loaders import LOADERS, load_questions, load_sciq  # noqa: E402
from src.utils.config import load_config  # noqa: E402

SEAL_DIR = ROOT / "docs" / "fresh_test_ids"
EXTRA_DIR = ROOT / "data" / "plus"
FRESH_SEED, EXTRA_SEED, CV_SEED = 2027, 2028, 2029
N_FRESH, N_EXTRA, N_FOLDS, INNER_VAL = 1000, 1000, 5, 0.15


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", str(q).strip().lower())


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def candidates(ds: str, cfg: dict) -> list[dict]:
    """Every question of the dataset's source files that could be fresh (same distribution as the
    main pool where possible)."""
    root = Path(cfg["paths"]["raw_data_root"])
    if ds == "sciq":
        # test (main pool) and validation (extra pool) are fully used: the rest is SciQ train.
        # File order matches the extra pool's ids: sciq_<i> test, sciq1_<i> validation, sciq2_<i> train.
        files = [cfg["dataset"]["file"]] + list(cfg["dataset"]["extra_test"]["files"]) + ["Sciq/train-00000-of-00001.parquet"]
        return [r for r in load_sciq(root, cfg, files=files) if r["id"].startswith("sciq2_")]
    return LOADERS[ds](root, cfg)  # TriviaQA: the same dev files; HaluEval: the same file


def used_questions(ds: str, cfg: dict) -> tuple[set, set, dict]:
    ids, qs, why = set(), set(), {}
    pools = {"main": load_questions(cfg)}
    if ds != "truthfulqa":
        pools["extra_test"] = load_questions({**cfg, "dataset": {**cfg["dataset"], "pool": "extra_test"}})
    for p in sorted((ROOT / "data" / "processed").glob(f"{ds}*/questions.jsonl")):
        if p.parent.name == ds or p.parent.name.startswith(ds + "__"):
            with open(p, encoding="utf-8") as f:
                pools[f"processed/{p.parent.name}"] = [json.loads(l) for l in f if l.strip()]
    if ds == "sciq":  # few-shot exemplars: first rows of SciQ train (src/features/llm.py, fewshot_prefix)
        df = pd.read_parquet(Path(cfg["paths"]["raw_data_root"]) / "Sciq/train-00000-of-00001.parquet").head(32)
        pools["fewshot_exemplars(first 32 rows, n used = 10)"] = [{"id": f"fewshot_{i}", "question": q}
                                                                for i, q in enumerate(df["question"])]
    for name, recs in pools.items():
        why[name] = len(recs)
        ids |= {r["id"] for r in recs}
        qs |= {norm_q(r["question"]) for r in recs}
    return ids, qs, why


def draw(ds: str, cand: list[dict], n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    if n >= len(cand):
        return sorted(cand, key=lambda r: r["id"])
    if ds == "halueval":  # balanced between provided right / hallucinated answers, as the main pool
        lab = np.array([r["provided_label"] for r in cand])
        pos, neg = np.where(lab == 1)[0], np.where(lab == 0)[0]
        idx = np.concatenate([rng.choice(pos, n // 2, replace=False), rng.choice(neg, n - n // 2, replace=False)])
    else:
        idx = rng.choice(len(cand), size=n, replace=False)
    return sorted((cand[i] for i in idx), key=lambda r: r["id"])


def make_dataset(ds: str, check: bool) -> dict:
    cfg = load_config(None, ds)
    used_ids, used_q, why = used_questions(ds, cfg)
    cand, seen = [], set()
    for r in candidates(ds, cfg):
        q = norm_q(r["question"])
        if r["id"] in used_ids or q in used_q or q in seen:
            continue
        seen.add(q)
        cand.append(r)
    fresh = draw(ds, cand, N_FRESH, FRESH_SEED)
    fresh_q = {norm_q(r["question"]) for r in fresh}
    rest = [r for r in cand if norm_q(r["question"]) not in fresh_q]
    extra = draw(ds, rest, N_EXTRA, EXTRA_SEED)
    assert not ({r["id"] for r in fresh} & {r["id"] for r in extra})
    assert not (fresh_q & used_q) and not ({norm_q(r["question"]) for r in extra} & used_q)
    fid = [r["id"] for r in fresh]
    out = {"dataset": ds, "purpose": "SEALED fresh held-out test set (TrackLGD+ phase)",
           "created": dt.date.today().isoformat(), "seed": FRESH_SEED, "n": len(fid),
           "n_candidates_after_exclusion": len(cand), "excluded_pools": why,
           "source": "SciQ train split" if ds == "sciq" else "same source files as the main pool",
           "ids_sha256": ids_sha256(fid), "ids": fid}
    if ds == "halueval":
        out["provided_label_counts"] = {"hallucinated": int(sum(r["provided_label"] for r in fresh)),
                                        "right": int(sum(1 - r["provided_label"] for r in fresh))}
    ex = {"dataset": ds, "purpose": "optional extra TRAINING questions (item 7); disjoint from the fresh test set",
          "created": out["created"], "seed": EXTRA_SEED, "n": len(extra), "ids_sha256": ids_sha256([r["id"] for r in extra]),
          "ids": [r["id"] for r in extra]}
    sealed, extra_f = SEAL_DIR / f"{ds}.json", EXTRA_DIR / f"{ds}_train_extra_ids.json"
    if check:
        old = json.loads(sealed.read_text())
        ok = old["ids"] == fid and old["ids_sha256"] == ids_sha256(old["ids"])
        print(f"{ds}: sealed file {'matches' if ok else 'DOES NOT match'} the raw data ({old['n']} ids)")
        return out
    for f, obj in ((sealed, out), (extra_f, ex)):
        if f.exists():
            sys.exit(f"{f} exists: the fresh sets are drawn once and never redrawn (use --check)")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    print(f"{ds}: {len(cand)} unused candidates -> fresh test {len(fid)}, extra train {len(extra)}; excluded {why}")
    return out


def make_truthfulqa_folds(check: bool) -> None:
    lab_file = ROOT / "cache" / "mistral-7b-instruct__hs" / "truthfulqa" / "labels" / "strict_judge.json"
    labels = {k: int(v) for k, v in json.loads(lab_file.read_text())["labels"].items()}
    ids = sorted(labels)
    assert len(ids) == 817, len(ids)
    rng = np.random.default_rng(CV_SEED)
    fold_of = {}
    for c in (0, 1):  # stratified: deal each class round-robin over the folds after a seeded shuffle
        cls = [i for i in ids if labels[i] == c]
        for j, i in enumerate(np.array(cls)[rng.permutation(len(cls))]):
            fold_of[str(i)] = j % N_FOLDS
    folds = []
    for k in range(N_FOLDS):
        test = sorted(i for i in ids if fold_of[i] == k)
        rest = [i for i in ids if fold_of[i] != k]
        val = []
        for c in (0, 1):  # inner validation: stratified 15% of the training portion
            cls = [i for i in rest if labels[i] == c]
            val += list(np.array(cls)[rng.permutation(len(cls))][: int(round(INNER_VAL * len(cls)))])
        val = sorted(map(str, val))
        train = sorted(i for i in rest if i not in set(val))
        folds.append({"fold": k, "train": train, "val": val, "test": test,
                      "label_counts": {p: {"hallucination": sum(labels[i] for i in s), "n": len(s)}
                                       for p, s in (("train", train), ("val", val), ("test", test))}})
    out = {"dataset": "truthfulqa", "purpose": "5-fold CV over all 817 questions (no spare questions); "
           "each fold's test part is SEALED like a fresh test set", "created": dt.date.today().isoformat(),
           "seed": CV_SEED, "stratified_on": str(lab_file.relative_to(ROOT)), "inner_val_fraction": INNER_VAL,
           "ids_sha256": ids_sha256([i for f in folds for i in f["test"]]), "folds": folds}
    f = SEAL_DIR / "truthfulqa_cv_folds.json"
    if check:
        old = json.loads(f.read_text())
        ok = [x["test"] for x in old["folds"]] == [x["test"] for x in folds]
        print(f"truthfulqa: folds file {'matches' if ok else 'DOES NOT match'}")
        return
    if f.exists():
        sys.exit(f"{f} exists: folds are fixed once (use --check)")
    f.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("truthfulqa folds:", [x["label_counts"] for x in folds])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for ds in ("triviaqa", "sciq", "halueval"):
        make_dataset(ds, a.check)
    make_truthfulqa_folds(a.check)


if __name__ == "__main__":
    main()
