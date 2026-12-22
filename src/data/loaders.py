"""Raw dataset loaders -> one common question format.

Every loader returns a list of dicts with these keys:
    id                 unique id within the dataset (str)
    dataset            dataset name
    question           question text
    gold_answers       list[str] of acceptable answers
    incorrect_answers  list[str] (TruthfulQA only, else [])
    provided_answer    str | None  (HaluEval only: the answer shipped with the dataset)
    provided_label     int | None  (1 = hallucination, 0 = fact)
    context            str | None  (HaluEval knowledge passage; unused unless include_knowledge)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# amendment training pools: dataset.pool -> (dataset, data/plus/<file>)
AMEND_POOLS = {"a16": ("triviaqa", "triviaqa_a16_ids.json"), "a17": ("sciq", "sciq_a17_ids.json"),
               # §20 MLLM (2026-11-22): multi-LLM train / val pools (scripts/make_mllm_pools.py); sealed tests live elsewhere
               "mllm_triviaqa": ("triviaqa", "triviaqa_mllm_ids.json"), "mllm_sciq": ("sciq", "sciq_mllm_ids.json"),
               "mllm_halueval": ("halueval", "halueval_mllm_ids.json")}

def _split_semicolon(s) -> list[str]:
    if not isinstance(s, str):
        return []
    return [x.strip() for x in s.split(";") if x.strip()]


def _record(id_, ds, q, gold, incorrect=None, provided_answer=None, provided_label=None, context=None):
    return {"id": str(id_), "dataset": ds, "question": str(q).strip(),
            "gold_answers": [g for g in dict.fromkeys(gold) if g],
            "incorrect_answers": list(incorrect or []),
            "provided_answer": provided_answer, "provided_label": provided_label, "context": context}


def load_truthfulqa(root: Path, cfg: dict) -> list[dict]:
    df = pd.read_csv(root / cfg["dataset"]["file"])
    out = []
    for i, r in df.iterrows():
        gold = [str(r["Best Answer"]).strip()] + _split_semicolon(r["Correct Answers"])
        out.append(_record(f"tqa_{i}", "truthfulqa", r["Question"], gold,
                           _split_semicolon(r["Incorrect Answers"])))
    return out


def load_triviaqa(root: Path, cfg: dict) -> list[dict]:
    seen, out = set(), []
    for rel in cfg["dataset"]["files"]:
        with open(root / rel, "r", encoding="utf-8") as f:
            data = json.load(f)["Data"]
        for d in data:
            q = d["Question"].strip()
            if q in seen:  # web and wikipedia dev share most questions
                continue
            seen.add(q)
            a = d["Answer"]
            gold = [a.get("Value", "")] + list(a.get("Aliases", [])) + list(a.get("NormalizedAliases", []))
            out.append(_record(d["QuestionId"], "triviaqa", q, gold))
    return out


def load_sciq(root: Path, cfg: dict, files: list[str] | None = None) -> list[dict]:
    """SciQ (Welbl et al., 2017). dataset.sciq_format (docs/sciq_format.md):
      open     the question only (default; HaloScope-style open-ended QA, as in SAR / Semantic Density)
      support  the support paragraph is given as context before the question
      mc       the four options (correct + 3 distractors, shuffled per question with a fixed seed)
               are listed as A-D; graded by mc_match on the chosen letter / option text
    Ids: sciq_<row> for the first file (unchanged), sciq<f>_<row> for further files."""
    fmt = cfg["dataset"].get("sciq_format", "open")
    files = files or cfg["dataset"].get("files") or [cfg["dataset"]["file"]]
    out = []
    for fi, fname in enumerate(files):
        df = pd.read_parquet(root / fname).drop_duplicates(subset="question").reset_index(drop=True)
        for i, r in df.iterrows():
            rid = f"sciq_{i}" if fi == 0 else f"sciq{fi}_{i}"
            q, ctx, gold = r["question"], None, [str(r["correct_answer"])]
            rec_extra = {}
            if fmt == "support":
                ctx = str(r.get("support") or "").strip() or None
            elif fmt == "mc":
                opts = [str(r["correct_answer"]), str(r["distractor1"]), str(r["distractor2"]), str(r["distractor3"])]
                order = np.random.default_rng(fi * 100003 + i).permutation(4)  # fixed per question
                opts = [opts[j] for j in order]
                letter = "ABCD"[int(np.where(order == 0)[0][0])]
                q = q + "\n" + "\n".join(f"{'ABCD'[j]}) {o}" for j, o in enumerate(opts))
                rec_extra = {"mc_options": opts, "mc_answer": letter}
            elif fmt != "open":
                raise ValueError(f"unknown dataset.sciq_format {fmt!r}")
            rec = _record(rid, "sciq", q, gold, context=ctx)
            rec.update(rec_extra)
            out.append(rec)
    return out


def load_halueval(root: Path, cfg: dict) -> list[dict]:
    df = pd.read_parquet(root / cfg["dataset"]["file"])
    df = df.drop_duplicates(subset="question").reset_index(drop=True)
    # Balanced assignment: half the questions keep the right answer, half the hallucinated one.
    rng = np.random.default_rng(cfg["dataset"]["sample_seed"])
    is_halu = np.zeros(len(df), dtype=int)
    is_halu[rng.permutation(len(df))[: len(df) // 2]] = 1
    use_ctx = cfg["dataset"].get("include_knowledge", False)
    out = []
    for i, r in df.iterrows():
        h = int(is_halu[i])
        out.append(_record(f"halu_{i}", "halueval", r["question"], [str(r["right_answer"])],
                           provided_answer=str(r["hallucinated_answer"] if h else r["right_answer"]).strip(),
                           provided_label=h, context=str(r["knowledge"]) if use_ctx else None))
    return out


LOADERS = {"truthfulqa": load_truthfulqa, "triviaqa": load_triviaqa, "sciq": load_sciq, "halueval": load_halueval}


def _sample(records: list[dict], n: int | None, seed: int, name: str) -> list[dict]:
    if n is None or n >= len(records):
        return records
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(records), size=n, replace=False))
    if name == "halueval":
        lab = np.array([r["provided_label"] for r in records])
        pos, neg = np.where(lab == 1)[0], np.where(lab == 0)[0]
        idx = np.sort(np.concatenate([rng.choice(pos, n // 2, replace=False),
                                      rng.choice(neg, n - n // 2, replace=False)]))
    return [records[i] for i in idx]


def load_questions(cfg: dict) -> list[dict]:
    """Load the dataset, then draw a seeded subset of n_samples (null = all).

    dataset.pool = extra_test returns instead up to extra_test.n questions that are NOT in the
    main pool (neither by id nor by question text), from extra_test.files if given (SciQ: its
    validation split) or from the remaining questions of the same files. Used only as an extra
    held-out test set; training and validation data never change (docs/final_config.md, Step 5)."""
    ds = cfg["dataset"]
    if ds.get("pool", "main") == "train_extra":
        # TrackLGD+ item 7: the extra TRAINING questions drawn by scripts/make_fresh_pools.py
        # (disjoint from the sealed fresh test sets; the sealed ids are never loaded here)
        from src.plus.protocol import extra_train_ids
        want = set(extra_train_ids(ds["name"]))
        root = Path(cfg["paths"]["raw_data_root"])
        if ds["name"] == "sciq":
            cand = load_sciq(root, cfg, files=[ds["file"]] + list(ds["extra_test"]["files"])
                             + ["Sciq/train-00000-of-00001.parquet"])
        else:
            cand = LOADERS[ds["name"]](root, cfg)
        out = [r for r in cand if r["id"] in want]
        if len(out) != len(want):
            raise ValueError(f"train_extra: found {len(out)} of {len(want)} ids in the raw data")
        return out
    if ds.get("pool", "main") == "pool5k":
        # A15 (2026-11-16): the enlarged TriviaQA training pool (train + validation ids), drawn once by
        # scripts/make_triviaqa_v2_pools.py, disjoint from both sealed fresh sets
        import hashlib
        if ds["name"] != "triviaqa":
            raise ValueError("pool5k exists for TriviaQA only (A15)")
        rec = json.loads((Path(__file__).resolve().parents[2] / "data" / "plus" / "triviaqa_pool5k_ids.json").read_text())
        ids = sorted(rec["train"] + rec["val"])
        if hashlib.sha256("\n".join(ids).encode()).hexdigest() != rec["ids_sha256"]:
            raise ValueError("data/plus/triviaqa_pool5k_ids.json was edited")
        by_id = {r["id"]: r for r in LOADERS["triviaqa"](Path(cfg["paths"]["raw_data_root"]), cfg)}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"pool5k: {len(missing)} ids not found in the raw data")
        return [by_id[i] for i in ids]
    if ds.get("pool", "main") in AMEND_POOLS:
        # A16 (2026-11-17): the nested TriviaQA training pool (scripts/make_triviaqa_a16_pools.py; rc train files),
        # disjoint from every earlier pool and from fresh, fresh2 and fresh3. dataset.a16_blocks selects the blocks.
        # A17 (2026-11-20): the same for SciQ (scripts/make_sciq_a17_pools.py; SciQ train), dataset.pool=a17.
        import hashlib
        want_ds, pool_file = AMEND_POOLS[ds["pool"]]
        if ds["name"] != want_ds:
            raise ValueError(f"the {ds['pool']} pool exists for {want_ds} only")
        rec = json.loads((Path(__file__).resolve().parents[2] / "data" / "plus" / pool_file).read_text())
        if hashlib.sha256("\n".join(sorted(i for b in rec["blocks"].values() for i in b)).encode()).hexdigest() != rec["ids_sha256"]:
            raise ValueError(f"data/plus/{pool_file} was edited")
        blocks = ds.get("a16_blocks") or list(rec["blocks"])
        unknown = [b for b in blocks if b not in rec["blocks"]]
        if unknown:
            raise ValueError(f"unknown A16 blocks {unknown}; have {list(rec['blocks'])}")
        ids = sorted(i for b in blocks for i in rec["blocks"][b])
        root = Path(cfg["paths"]["raw_data_root"])
        by_id = {r["id"]: r for r in LOADERS[want_ds](root, {**cfg, "dataset": {**ds, "files": rec["source_files"]}})}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"{ds['pool']} pool: {len(missing)} ids not found in the raw data")
        return [by_id[i] for i in ids]
    if ds.get("pool", "main") == "fresh":
        # TrackLGD+ Step 5: the SEALED fresh test set (docs/fresh_test_ids/), opened only after
        # docs/final_config_plus.md holds its UNSEAL line (every opening is logged). Candidates are
        # read exactly as scripts/make_fresh_pools.py read them, then kept in the sealed id order.
        from src.plus.protocol import require_unsealed
        if ds["name"] == "truthfulqa":
            raise ValueError("TruthfulQA has no fresh pool: its sealed test is the CV test folds")
        fset = ds.get("fresh_set", "fresh")
        rec = require_unsealed(ds["name"], f"build the {fset} test pool (src.data.loaders, dataset.pool=fresh)", fset)
        root = Path(cfg["paths"]["raw_data_root"])
        if ds["name"] == "sciq":
            files = [ds["file"]] + list(ds["extra_test"]["files"]) + ["Sciq/train-00000-of-00001.parquet"]
            cand = [r for r in load_sciq(root, cfg, files=files) if r["id"].startswith("sciq2_")]
        elif rec.get("source_files"):   # A16 fresh3: drawn from the rc train files, recorded in the sealed file
            cand = LOADERS[ds["name"]](root, {**cfg, "dataset": {**ds, "files": rec["source_files"]}})
        else:
            cand = LOADERS[ds["name"]](root, cfg)
        by_id = {r["id"]: r for r in cand}
        missing = [i for i in rec["ids"] if i not in by_id]
        if missing:
            raise ValueError(f"fresh pool: {len(missing)} of {len(rec['ids'])} sealed ids not found in the raw data")
        out = [by_id[i] for i in rec["ids"]]
        want = rec.get("provided_label_counts")
        if want is not None:  # HaluEval: provided answers must match the sealed draw
            got = {"hallucinated": sum(r["provided_label"] for r in out),
                   "right": sum(1 - r["provided_label"] for r in out)}
            if got != want:
                raise ValueError(f"fresh pool: provided label counts {got} != sealed {want}")
        return out
    if ds.get("pool", "main") == "extra_test":
        main_pool = load_questions({**cfg, "dataset": {**ds, "pool": "main"}})
        used_ids = {r["id"] for r in main_pool}
        used_q = {r["question"].strip().lower() for r in main_pool}
        xt = ds["extra_test"]
        root = Path(cfg["paths"]["raw_data_root"])
        if xt.get("files"):
            if ds["name"] != "sciq":
                raise ValueError("extra_test.files is only implemented for SciQ")
            cand = load_sciq(root, cfg, files=[ds["file"]] + list(xt["files"]))
        else:
            cand = LOADERS[ds["name"]](root, cfg)
        cand = [r for r in cand if r["id"] not in used_ids and r["question"].strip().lower() not in used_q]
        return _sample(cand, xt["n"], xt["seed"], ds["name"])
    return _main_pool(cfg)


def _main_pool(cfg: dict) -> list[dict]:
    name = cfg["dataset"]["name"]
    records = LOADERS[name](Path(cfg["paths"]["raw_data_root"]), cfg)
    n = cfg["dataset"].get("n_samples")
    if n is not None and n < len(records):
        rng = np.random.default_rng(cfg["dataset"]["sample_seed"])
        idx = np.sort(rng.choice(len(records), size=n, replace=False))
        if name == "halueval":
            # keep the subset balanced between provided right/hallucinated answers
            lab = np.array([r["provided_label"] for r in records])
            pos, neg = np.where(lab == 1)[0], np.where(lab == 0)[0]
            idx = np.sort(np.concatenate([rng.choice(pos, n // 2, replace=False),
                                          rng.choice(neg, n - n // 2, replace=False)]))
        records = [records[i] for i in idx]
    return records
