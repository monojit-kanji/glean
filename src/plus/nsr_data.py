"""Inputs of noise- and shortcut-robust detection (A10-A12): labeller matrix, human anchors, length.

Labellers (D1) and families (A12), fixed before any N1/N2 result:
    TriviaQA, SciQ : fuzzy, match_or_rouge, rouge_diff, bleurt   families {fuzzy, match_or_rouge, rouge_diff} {bleurt}
    TruthfulQA     : bleurt, bleurt_diff, rouge_diff             families {bleurt, bleurt_diff} {rouge_diff}
    HaluEval       : single labeller (provided labels): no noise model
`noise = "ind"` gives every labeller its own family (the per-labeller ablation).

Human anchors (D3): ONLY the user's five imported samples (not the four older Claude-labelled files),
ONLY the "anchor" half of docs/manual_labels/human_split.json, ONLY items in the run's
TRAIN split (anchors that fall in validation are dropped, so validation stays untouched), and only 0/1
labels (not-judgeable items are skipped). The "eval" half is never read here. Pending samples are read
from their imported file <sample>__<annotator>.json; if it is missing the run stops (N2 must not start
before the user's labels are imported).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.utils.config import PROJECT_ROOT
from src.utils.logging_utils import read_json

MANUAL = PROJECT_ROOT / "docs" / "manual_labels"
HUMAN_SPLIT = MANUAL / "human_split.json"

LABELLERS = {"qa": ["fuzzy", "match_or_rouge", "rouge_diff", "bleurt"],
             "truthfulqa": ["bleurt", "bleurt_diff", "rouge_diff"]}
FAMILIES = {"qa": [["fuzzy", "match_or_rouge", "rouge_diff"], ["bleurt"]],       # A12
            "truthfulqa": [["bleurt", "bleurt_diff"], ["rouge_diff"]]}            # A12 (2026-11-07 00:02)

# Named variants of the method (A10 ablations; each one is a configuration in the run-log counts).
VARIANTS = {
    "bce":        {"noise": "none", "length_noise": False, "adversary": None},          # base loss, no extras
    "bce_adv":    {"noise": "none", "length_noise": False, "adversary": "conditional"},
    "ind":        {"noise": "ind",  "length_noise": True,  "adversary": None},
    "ind_adv":    {"noise": "ind",  "length_noise": True,  "adversary": "conditional"},  # per-labeller ablation
    "fam":        {"noise": "fam",  "length_noise": True,  "adversary": None},
    "fam_adv":    {"noise": "fam",  "length_noise": True,  "adversary": "conditional"},  # PRIMARY (A12)
    "fam_b0_adv": {"noise": "fam",  "length_noise": False, "adversary": "conditional"},  # length-free noise
    "fam_madv":   {"noise": "fam",  "length_noise": True,  "adversary": "marginal"},     # marginal removal
    # A14 proposal (2026-11-13): bounded adversary (layer-normalised h, length tertiles, cross-entropy)
    "bce_advb":   {"noise": "none", "length_noise": False, "adversary": "conditional", "adv_kind": "bins", "adv_norm": True},
    "fam_advb":   {"noise": "fam",  "length_noise": True,  "adversary": "conditional", "adv_kind": "bins", "adv_norm": True},
}
PREDECLARED = ["bce", "bce_adv", "ind", "ind_adv", "fam", "fam_adv", "fam_b0_adv", "fam_madv"]   # A12 set
PRIMARY = "fam_adv"


def _group(dataset: str) -> str:
    if dataset == "halueval":
        raise ValueError("HaluEval has a single labeller (its provided labels): no noise model (A12)")
    return "truthfulqa" if dataset == "truthfulqa" else "qa"


def labeller_names(dataset: str) -> list[str]:
    return list(LABELLERS[_group(dataset)])


def families(dataset: str, noise: str) -> list[list[int]]:
    names = labeller_names(dataset)
    if noise == "ind":
        return [[i] for i in range(len(names))]
    if noise == "fam":
        return [[names.index(n) for n in fam] for fam in FAMILIES[_group(dataset)]]
    raise ValueError(f"noise must be 'ind' or 'fam', got {noise!r}")


def labeller_matrix(ddir: Path, ids: list[str], names: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Y, M (N x L); M = 1 where labeller l labelled item i. Reads labels/<name>.json (dev or all scope)."""
    Y = np.zeros((len(ids), len(names)), np.float32)
    M = np.zeros_like(Y)
    info = {}
    for l, n in enumerate(names):
        f = Path(ddir) / "labels" / f"{n}.json"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run N1 (relabel_sets, LABEL_IDS=dev)")
        rec = read_json(f)
        lab = rec["labels"]
        for j, i in enumerate(ids):
            if i in lab and lab[i] is not None:
                Y[j, l], M[j, l] = float(lab[i]), 1.0
        info[n] = {"scope": rec.get("ids_scope", "all"), "coverage": float(M[:, l].mean())}
    return Y, M, info


def anchor_labels(dataset: str, setup: str | None, train_ids: list[str], annotator: str = "user") -> tuple[dict, dict]:
    """{id: 0/1} human anchors for this dataset/setup inside TRAIN, and a report of what was used/dropped."""
    if setup is None:
        return {}, {"files": [], "note": "no answer setup (e.g. HaluEval provided answers): no anchors"}
    split = read_json(HUMAN_SPLIT)["files"]
    tr = set(train_ids)
    out, rep = {}, {"files": [], "dropped_not_in_train": 0, "not_judgeable": 0}
    for name, f in split.items():
        if f["dataset"] != dataset or f["setup"] != setup:
            continue
        src = f["source"]
        if not src.endswith("_TODO.json"):
            # Correction (2026-11-12): the four older files in human_split.json (triviaqa_hs_30,
            # truthfulqa_hs_30_gate, truthfulqa_short_40, truthfulqa_short_30_v1) were labelled by Claude in
            # the reproduction, not by the user. Only the user's labels are human ground truth (A10).
            rep.setdefault("skipped_not_user", []).append(name)
            continue
        path = MANUAL / f"{name}__{annotator}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: import the human labels first "
                                    f"(scripts/import_label_csv.py ... --annotator {annotator})")
        lab = read_json(path)["labels"]
        used = 0
        for i in f["anchor"]:                       # the eval half is never touched
            if i not in tr:
                rep["dropped_not_in_train"] += 1
                continue
            v = lab.get(i)
            if v in (0, 1):
                out[i] = int(v); used += 1
            else:
                rep["not_judgeable"] += 1
        rel = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
        rep["files"].append({"name": name, "path": str(rel), "anchors_used": used})
    rep["n_anchors"] = len(out)
    rep["n_pos"] = int(sum(out.values()))
    return out, rep


def length_stats(sig: dict, train_ids: list[str]) -> tuple[float, float]:
    v = np.array([math.log1p(sig[i]["n_answer"]) for i in train_ids])
    return float(v.mean()), float(v.std() or 1.0)


def std_length(sig: dict, ids: list[str], stats: tuple[float, float]) -> np.ndarray:
    mu, sd = stats
    return np.array([(math.log1p(sig[i]["n_answer"]) - mu) / sd for i in ids], np.float32)


def nsr_table(cfg: dict, ddir: Path, train_ids: list[str], sig: dict, log=None) -> tuple[dict, dict]:
    """Per TRAIN id: [len, H, Hm, Y_1..Y_L, M_1..M_L] (len standardised on train). Used by src.train's
    TrackLGD+ hook. Returns (table, report)."""
    ns = cfg.get("nsr") or {}
    ds = cfg["dataset"]["name"]
    noise = ns.get("noise", "none")
    stats = length_stats(sig, train_ids)
    ell = std_length(sig, train_ids, stats)
    rep = {"noise": noise, "length_stats": stats}
    if noise == "none":
        Y = np.zeros((len(train_ids), 0), np.float32); M = Y
        anch = {}
    else:
        names = labeller_names(ds)
        Y, M, rep["labellers"] = labeller_matrix(ddir, train_ids, names)
        # A15: the combined cache <tag>_a15 holds the same answer setup; nsr.anchor_setup names it (e.g. short)
        anch, rep["anchors"] = anchor_labels(ds, ns.get("anchor_setup") or cfg.get("cache_tag"), train_ids,
                                             ns.get("annotator", "user"))
        rep["names"], rep["families"] = names, families(ds, noise)
    H = np.array([anch.get(i, 0) for i in train_ids], np.float32)
    Hm = np.array([1.0 if i in anch else 0.0 for i in train_ids], np.float32)
    tab = {i: [float(ell[j]), float(H[j]), float(Hm[j])] + Y[j].tolist() + M[j].tolist()
           for j, i in enumerate(train_ids)}
    if log:
        log(f"nsr: noise={noise} adversary={ns.get('adversary')} labellers={rep.get('names')} "
            f"anchors={rep.get('anchors', {}).get('n_anchors', 0)}")
    return tab, rep


def unpack(vec, n_labellers: int):
    """Inverse of nsr_table rows for a batch tensor [B, 3 + 2L] -> ell, H, Hm, Y, M."""
    L = n_labellers
    return vec[:, 0], vec[:, 1], vec[:, 2], vec[:, 3:3 + L], vec[:, 3 + L:3 + 2 * L]
