"""TrackLGD+ protocol: which questions a run may train, validate and test on.

Rules (docs/improvement_plan.md, "Protocol"):
  * The old test splits and the 1,000-question extra pools were scored in the reproduction. In
    this phase they are never loaded: a `protocol: plus` run gets split["test"] = [].
  * Development uses the reproduction's train (700) and validation (150) questions only
    (TruthfulQA: the train / inner-val parts of one fixed CV fold).
  * The fresh test sets (docs/fresh_test_ids/) and TruthfulQA's CV test folds are SEALED. Only
    `require_unsealed()` opens them, and it does so only when docs/final_config_plus.md holds the
    line `UNSEAL <dataset> <first 16 hex of ids_sha256>` written after the final configuration is
    fixed. Each opening is appended to docs/fresh_test_ids/access_log.jsonl.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path

from src.utils.config import PROJECT_ROOT

SEAL_DIR = PROJECT_ROOT / "docs" / "fresh_test_ids"
FINAL_FILE = PROJECT_ROOT / "docs" / "final_config_plus.md"
# A15 (2026-11-16): a second sealed TriviaQA set "fresh2" (docs/fresh_test_ids/triviaqa_fresh2.json), opened by
# the line `UNSEAL triviaqa_fresh2 <sha16>` in its own final-config file. The first sets are unchanged.
FINAL_FILES = {"fresh": FINAL_FILE, "fresh2": PROJECT_ROOT / "docs" / "final_config_a15.md",
               # A16 (2026-11-17): third sealed TriviaQA set, drawn from the rc TRAIN files (see its "source_files")
               "fresh3": PROJECT_ROOT / "docs" / "final_config_a16.md",
               # A17 (2026-11-20): new sealed SciQ set, drawn from SciQ train (scripts/make_sciq_a17_pools.py)
               "fresh_a17": PROJECT_ROOT / "docs" / "final_config_a17.md",
               # A20 (2026-11-21): sealed SciQ set carved from the A17 block t7k5_add (scripts/make_sciq_a20_pools.py); every
               # scoring of it also passes the A20 HARD RULE (src.plus.a20.hard_rule_*), checked before this seal is opened
               "fresh_a20": PROJECT_ROOT / "docs" / "final_config_a20.md"}
FRESH_SET_DATASET = {"fresh2": "triviaqa", "fresh3": "triviaqa", "fresh_a17": "sciq",
                     "fresh_a20": "sciq"}   # sets beyond the first: one dataset each
EXTRA_DIR = PROJECT_ROOT / "data" / "plus"


class SealedError(RuntimeError):
    pass


def is_plus(cfg: dict) -> bool:
    return cfg.get("protocol") == "plus"


def _ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _seal_key(dataset: str, fresh_set: str) -> str:
    if fresh_set not in FINAL_FILES:
        raise ValueError(f"unknown fresh set {fresh_set!r}")
    if fresh_set != "fresh" and dataset != FRESH_SET_DATASET[fresh_set]:
        raise ValueError(f"fresh set {fresh_set} exists for {FRESH_SET_DATASET[fresh_set]} only")
    return dataset if fresh_set == "fresh" else f"{dataset}_{fresh_set}"


def seal_record(dataset: str, fresh_set: str = "fresh") -> dict:
    key = _seal_key(dataset, fresh_set)
    f = SEAL_DIR / ("truthfulqa_cv_folds.json" if dataset == "truthfulqa" else f"{key}.json")
    rec = json.loads(f.read_text())
    ids = ([i for fo in rec["folds"] for i in fo["test"]] if dataset == "truthfulqa" else rec["ids"])
    if _ids_sha256(ids) != rec["ids_sha256"]:
        raise SealedError(f"{f}: id list does not match its sha256: the sealed file was edited")
    return rec


def unsealed(dataset: str, fresh_set: str = "fresh") -> bool:
    ff = FINAL_FILES[fresh_set]
    if not ff.exists():
        return False
    name = _seal_key(dataset, fresh_set)
    key = seal_record(dataset, fresh_set)["ids_sha256"][:16]
    pat = re.compile(rf"^UNSEAL\s+{name}\s+{key}\s*$", re.M)
    return bool(pat.search(ff.read_text(encoding="utf-8")))


def require_unsealed(dataset: str, purpose: str, fresh_set: str = "fresh") -> dict:
    """Raise unless the final configuration for `dataset` is fixed (see module doc). Logs access."""
    rec = seal_record(dataset, fresh_set)
    if not unsealed(dataset, fresh_set):
        raise SealedError(
            f"the {fresh_set} test set of {dataset} is SEALED ({purpose}). It opens only after the final "
            f"configuration is fixed: {FINAL_FILES[fresh_set].relative_to(PROJECT_ROOT)} must contain the line "
            f"'UNSEAL {_seal_key(dataset, fresh_set)} {rec['ids_sha256'][:16]}'.")
    entry = {"time": dt.datetime.now().isoformat(timespec="seconds"), "dataset": dataset,
             "purpose": purpose, "job": os.environ.get("PBS_JOBID", "local")}
    if fresh_set != "fresh":
        entry["fresh_set"] = fresh_set
    with open(SEAL_DIR / "access_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return rec


# Settings every run of a dataset must share in this phase, so candidates are trained identically.
# TruthfulQA: micro-batches of 4 x 4 accumulation steps (= 16 per optimizer step, as the paper's
# batch of 16; loss weighting verified equal for arch G, run_log.md row 22r). Introduced after job
# 41391 ran out of memory at batch 16 on the shared fixed slice (2026-11-04).
# SciQ and HaluEval: pinned to the same 4 x 4 on 2026-11-05 after chain 2 jobs 41457 / 41459 / 41480
# ran out of memory (another process held ~25.6 GB of the fixed slice); their references are
# retrained at 4 x 4 (run plus_ref). TriviaQA keeps 8 x 2 (its reference hs and chain 2 runs used it).
PINNED = {"truthfulqa": {"batch_size": 4, "grad_accum_steps": 4},
          "sciq": {"batch_size": 4, "grad_accum_steps": 4},
          "halueval": {"batch_size": 4, "grad_accum_steps": 4}}


# Named side-feature sets (qsub -v splits values on commas, so lists can't be passed there)
SIDE_PRESETS = {"signals5": ["log_n_answer", "mean_logprob", "min_logprob", "mean_entropy", "max_entropy"]}


def side_feature_names(model_cfg: dict) -> list[str]:
    v = model_cfg.get("side_features") or []
    if isinstance(v, str):
        if v not in SIDE_PRESETS:
            raise ValueError(f"unknown model.side_features preset {v!r}; known: {list(SIDE_PRESETS)}")
        return list(SIDE_PRESETS[v])
    return list(v)


def check_pinned(cfg: dict, dataset: str | None = None) -> None:
    ds = dataset or cfg["dataset"]["name"]
    if not is_plus(cfg):
        return
    bad = {k: cfg["train"].get(k) for k, v in PINNED.get(ds, {}).items() if cfg["train"].get(k) != v}
    if bad:
        raise ValueError(f"{ds} runs in the TrackLGD+ phase are pinned to {PINNED[ds]} (got {bad}); "
                         "all candidates must be trained identically")


def oof_folds(train_ids: list[str], labels: dict, k: int, seed: int) -> list[list[str]]:
    """Fixed, label-stratified folds of the TRAIN ids, for out-of-fold predictions (stacking, lever A).
    The same (ids, labels, k, seed) always give the same folds, so TrackLGD's fold runs and the
    stacking script's cheap base detectors use identical folds. Validation and test ids never enter."""
    import numpy as np

    ids = sorted(train_ids)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in (0, 1):
        cls = [i for i in ids if int(labels[i]) == c]
        for j, i in enumerate(rng.permutation(len(cls))):
            folds[j % k].append(cls[i])
    return [sorted(f) for f in folds]


def plus_split(cfg: dict, base_split: dict, dataset: str | None = None, labels: dict | None = None) -> dict:
    """The split a `protocol: plus` run uses. base_split is the cache's split.json.

    dataset.split.oof_k / oof_fold (stacking): train = train minus fold `oof_fold` of
    oof_folds(train, labels, oof_k, oof_seed), and the held-out fold is returned as "oof". Validation
    is unchanged (it still picks the checkpoint, as in every run), so the fold is never used for any
    choice and its predictions are out-of-fold."""
    ds = dataset or cfg["dataset"]["name"]
    sp = cfg["dataset"]["split"]
    if sp.get("oof_k"):
        if sp.get("mode") == "cv":
            raise ValueError("out-of-fold runs inside TruthfulQA's CV folds are not implemented "
                             "(5 x 5 x 5 trainings per configuration; docs/beat_plan.md §9)")
        if labels is None:
            raise ValueError("plus_split with oof_k needs the labels (stratified folds)")
        if int(sp.get("extra_train") or 0) > 0:
            raise ValueError("oof_k cannot be combined with extra_train")
        base = plus_split({**cfg, "dataset": {**cfg["dataset"], "split": {**sp, "oof_k": None}}}, base_split, ds)
        k, f = int(sp["oof_k"]), int(sp["oof_fold"])
        folds = oof_folds(base["train"], labels, k, int(sp.get("oof_seed", 7)))
        hold = set(folds[f])
        return {**base, "train": [i for i in base["train"] if i not in hold], "oof": folds[f],
                "oof_fold": f, "oof_k": k}
    if sp.get("mode") == "cv":
        if ds != "truthfulqa":
            raise ValueError("dataset.split.mode=cv is only defined for TruthfulQA")
        k = int(sp["cv_fold"])
        fold = seal_record("truthfulqa")["folds"][k]
        test = fold["test"] if cfg.get("_open_test") else []
        return {"train": list(fold["train"]), "val": list(fold["val"]), "test": test, "cv_fold": k}
    if ds == "truthfulqa":
        raise ValueError("TruthfulQA under protocol: plus uses the fixed CV folds only: add "
                         "dataset.split.mode=cv dataset.split.cv_fold=<0-4> (PBS: FOLDS=\"0 1 2 3 4\")")
    out = {"train": list(base_split["train"]), "val": list(base_split["val"]), "test": []}
    return out


def extra_train_ids(dataset: str) -> list[str]:
    f = EXTRA_DIR / f"{dataset}_train_extra_ids.json"
    rec = json.loads(f.read_text())
    if _ids_sha256(rec["ids"]) != rec["ids_sha256"]:
        raise ValueError(f"{f} was edited")
    return rec["ids"]


def open_cv_test(cfg: dict, purpose: str) -> dict:
    """TruthfulQA: a copy of cfg whose plus_split includes the fold's (sealed) test part."""
    require_unsealed("truthfulqa", purpose)
    return {**cfg, "_open_test": True}
