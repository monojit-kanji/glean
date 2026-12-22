"""§20 MLLM (2026-11-22): draw the multi-LLM question pools and SEAL their test parts (CPU, ids only; no answer, label or
feature is read). The same question ids serve every LLM (Qwen2, then Llama-2 or Gemma-2).

    python scripts/make_mllm_pools.py            # writes once; refuses to overwrite
    python scripts/make_mllm_pools.py --check    # re-derive and compare with the written files (writes nothing)

Per dataset (docs/beat_plan.md §20.2):
  TriviaQA 2,000 (rc dev files, as Mistral's main pool), seed 3101: 500 sealed test / 300 val / 1,200 train
  SciQ     2,000 (SciQ train rows, ids sciq2_*),          seed 3102: 500 / 300 / 1,200
  HaluEval 1,000 (balanced provided answers, as Mistral), seed 3103: 250 / 150 / 600
  train400 (TriviaQA, SciQ): the first 400 of default_rng(3104).permutation(sorted train ids).
Draw: make_fresh_pools.draw(ds, candidates, n, seed) (sorted by id); split: default_rng(seed).permutation(n): test first,
then val, then train. Excluded (by id, and by normalised question text within the candidates): every earlier Mistral
sealed or scored test question: docs/fresh_test_ids/<ds>*.json (ids), every cache/*/<ds>/split.json "test" list, and the
extra-test pool. TruthfulQA uses all 817 with A18's CV folds (nothing drawn here).
Outputs: data/plus/<ds>_mllm_ids.json (blocks train / val / train400) and docs/fresh_test_ids/<ds>_mllm.json (SEALED).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import make_fresh_pools as MF  # noqa: E402
from src.data.loaders import load_questions  # noqa: E402
from src.utils.config import load_config  # noqa: E402

SPEC = {"triviaqa": {"n": 2000, "seed": 3101, "test": 500, "val": 300},
        "sciq": {"n": 2000, "seed": 3102, "test": 500, "val": 300},
        "halueval": {"n": 1000, "seed": 3103, "test": 250, "val": 150}}
SUB_SEED, N_SUB = 3104, 400
SEAL_DIR = ROOT / "docs" / "fresh_test_ids"
POOL_DIR = ROOT / "data" / "plus"


def excluded_ids(ds: str, cfg: dict, root: Path = ROOT) -> tuple[set, dict]:
    """Every earlier Mistral sealed / scored-test question id of `ds` (ids only)."""
    ids, why = set(), {}
    for f in sorted((root / "docs" / "fresh_test_ids").glob(f"{ds}*.json")):
        if f.stem.endswith("_mllm"):
            continue
        rec = json.loads(f.read_text())
        x = rec.get("ids") or [i for fo in rec.get("folds", []) for i in fo.get("test", [])]
        ids |= set(x); why[f"seal {f.name}"] = len(x)
    for f in sorted((root / "cache").glob(f"*/{ds}/split.json")):
        t = json.loads(f.read_text()).get("test") or []
        if t:
            ids |= set(t); why[f"test of {f.parent.parent.name}"] = len(t)
    if ds != "truthfulqa":
        x = [r["id"] for r in load_questions({**cfg, "dataset": {**cfg["dataset"], "pool": "extra_test"}})]
        ids |= set(x); why["extra_test pool"] = len(x)
    return ids, why


def source_files(ds: str, cfg: dict) -> list[str]:
    if ds == "sciq":
        return [cfg["dataset"]["file"]] + list(cfg["dataset"]["extra_test"]["files"]) + ["Sciq/train-00000-of-00001.parquet"]
    if ds == "triviaqa":
        return list(cfg["dataset"]["files"])
    return [cfg["dataset"]["file"]]


def derive(ds: str, cfg: dict, root: Path = ROOT) -> tuple[dict, dict, dict]:
    sp = SPEC[ds]
    excl, why = excluded_ids(ds, cfg, root)
    allc = MF.candidates(ds, cfg)
    bad_q = {MF.norm_q(r["question"]) for r in allc if r["id"] in excl}
    cand, seen = [], set()
    for r in allc:
        q = MF.norm_q(r["question"])
        if r["id"] not in excl and q not in bad_q and q not in seen:
            seen.add(q); cand.append(r)
    drawn = MF.draw(ds, cand, sp["n"], sp["seed"])
    if len(drawn) != sp["n"]:
        raise ValueError(f"{ds}: only {len(cand)} candidates")
    ids = [r["id"] for r in drawn]
    perm = np.random.default_rng(sp["seed"]).permutation(sp["n"])
    test = sorted(ids[i] for i in perm[: sp["test"]])
    val = sorted(ids[i] for i in perm[sp["test"]: sp["test"] + sp["val"]])
    train = sorted(ids[i] for i in perm[sp["test"] + sp["val"]:])
    blocks = {"train": train, "val": val}
    if ds in ("triviaqa", "sciq"):
        blocks["train400"] = sorted(train[i] for i in np.random.default_rng(SUB_SEED).permutation(len(train))[:N_SUB])
    assert not (set(test) & set(val)) and not (set(test) & set(train)) and not (set(val) & set(train))
    assert not (set(ids) & excl) and set(blocks.get("train400", [])) <= set(train)
    info = {"n_candidates_after_exclusion": len(cand), "excluded": why, "n_excluded_ids": len(excl)}
    if ds == "halueval":
        lab = {r["id"]: r["provided_label"] for r in drawn}
        info["provided_hallucination_rate"] = {k: float(np.mean([lab[i] for i in v])) for k, v in
                                               {"train": train, "val": val, "test": test}.items()}
    return blocks, {"test": test}, info


def records(ds: str, cfg: dict, today: str | None = None, root: Path = ROOT) -> tuple[dict, dict]:
    blocks, sealed, info = derive(ds, cfg, root)
    today = today or dt.date.today().isoformat()
    sp = SPEC[ds]
    allb = sorted(i for b in blocks.values() for i in b)
    seal = {"dataset": ds, "set": "mllm", "purpose": f"SEALED multi-LLM test set (§20, {today}); opened only by an UNSEAL "
            "line in docs/final_config_mllm.md, by the later sealed-test waiter", "created": today, "seed": sp["seed"],
            "n": len(sealed["test"]), "source_files": source_files(ds, cfg), "ids_sha256": MF.ids_sha256(sealed["test"]),
            "ids": sealed["test"]}
    pool = {"dataset": ds, "purpose": "multi-LLM train / val pool (§20.2); the same ids for every LLM", "created": today,
            "seed": sp["seed"], "train400_seed": SUB_SEED if "train400" in blocks else None,
            "source_files": source_files(ds, cfg), "n": {k: len(v) for k, v in blocks.items()},
            "sealed_test_ids_sha256": seal["ids_sha256"], "ids_sha256": MF.ids_sha256(allb), "blocks": blocks, **info}
    return seal, pool


def main(argv=None, seal_dir: Path = SEAL_DIR, pool_dir: Path = POOL_DIR):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out, bad = {}, []
    for ds in SPEC:
        cfg = load_config(None, ds)
        seal, pool = records(ds, cfg)
        sf, pf = Path(seal_dir) / f"{ds}_mllm.json", Path(pool_dir) / f"{ds}_mllm_ids.json"
        if a.check:
            ok = json.loads(sf.read_text())["ids"] == seal["ids"] and json.loads(pf.read_text())["blocks"] == pool["blocks"]
            print(ds, "matches" if ok else "DOES NOT match"); bad += [] if ok else [ds]
            continue
        if sf.exists() or pf.exists():
            sys.exit(f"{sf.name} or {pf.name} exists: drawn once, never redrawn (use --check)")
        out[ds] = (sf, seal, pf, pool)
    if a.check:
        return 1 if bad else 0
    for ds, (sf, seal, pf, pool) in out.items():
        sf.write_text(json.dumps(seal, indent=1) + "\n"); pf.write_text(json.dumps(pool, indent=1) + "\n")
        print(f"{ds}: sealed test {seal['n']} (sha16 {seal['ids_sha256'][:16]}); " + ", ".join(f"{k} {v}" for k, v in pool["n"].items())
              + f"; {pool['n_candidates_after_exclusion']} candidates after excluding {pool['n_excluded_ids']} Mistral test ids")
    return 0


if __name__ == "__main__":
    sys.exit(main())
