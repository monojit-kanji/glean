"""Seeded, label-stratified train/val/test split (one answer per question => no leakage)."""
from __future__ import annotations

import numpy as np


def _sizes(n: int, cfg_split: dict) -> tuple[int, int, int]:
    if cfg_split["mode"] == "counts":
        tr, va = int(cfg_split["train"]), int(cfg_split["val"])
        if tr + va >= n:
            raise ValueError(f"split counts {tr}+{va} leave no test data for n={n}; use mode: ratios")
        return tr, va, n - tr - va
    r = np.asarray(cfg_split["ratios"], dtype=float)
    r = r / r.sum()
    tr, va = int(round(r[0] * n)), int(round(r[1] * n))
    return tr, va, n - tr - va


def make_split(ids: list[str], labels: list[int], cfg_split: dict) -> dict:
    ids = np.asarray(ids)
    labels = np.asarray(labels).astype(int)
    if cfg_split["mode"] == "all_train":  # TrackLGD+ extra training pool: every question is train
        return {"train": sorted(ids.tolist()), "val": [], "test": [],
                "label_counts": {"train": {"hallucination": int(labels.sum()), "fact": int((1 - labels).sum())},
                                 "val": {"hallucination": 0, "fact": 0}, "test": {"hallucination": 0, "fact": 0}}}
    if cfg_split["mode"] == "all_test":  # extra held-out test pool: every question is test
        out = {"train": [], "val": [], "test": sorted(ids.tolist())}
        out["label_counts"] = {"train": {"hallucination": 0, "fact": 0}, "val": {"hallucination": 0, "fact": 0},
                               "test": {"hallucination": int(labels.sum()), "fact": int((1 - labels).sum())}}
        return out
    n_tr, n_va, n_te = _sizes(len(ids), cfg_split)
    rng = np.random.default_rng(cfg_split["seed"])
    if not cfg_split.get("stratify", True) or len(np.unique(labels)) < 2:
        perm = rng.permutation(len(ids))
        tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    else:
        tr, va, te = [], [], []
        for c in np.unique(labels):
            idx = rng.permutation(np.where(labels == c)[0])
            frac = len(idx) / len(ids)
            a, b = int(round(n_tr * frac)), int(round(n_va * frac))
            tr += list(idx[:a]); va += list(idx[a:a + b]); te += list(idx[a + b:])
        # fix rounding so the sizes match exactly
        pool = rng.permutation(np.array(te))
        te = list(pool)
        while len(tr) < n_tr: tr.append(te.pop())
        while len(va) < n_va: va.append(te.pop())
        while len(tr) > n_tr: te.append(tr.pop())
        while len(va) > n_va: te.append(va.pop())
    out = {k: sorted(ids[np.asarray(v, dtype=int)].tolist()) for k, v in (("train", tr), ("val", va), ("test", te))}
    out["label_counts"] = {k: {"hallucination": int(labels[np.isin(ids, out[k])].sum()),
                               "fact": int((1 - labels[np.isin(ids, out[k])]).sum())}
                           for k in ("train", "val", "test")}
    return out
