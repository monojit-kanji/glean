"""A20 (2026-11-21; docs/beat_plan.md §19): one final SciQ improvement round on a NEW sealed set fresh_a20, carved from the
A17 training block t7k5_add (scripts/make_sciq_a20_pools.py).

    python -m src.plus.a20 view --kind b|v2|v1 --dataset sciq --config configs/experiments/plus_short.yaml   (CPU)
    python -m src.plus.a20 v2gen --dataset sciq --config configs/experiments/plus_short.yaml [--override ...] (GPU, LLM)
    python -m src.plus.a20 fresh --dataset sciq --config configs/experiments/plus_short.yaml \\
        --override cache_tag=short_a20_6k5 dataset.fresh_set=fresh_a20                                       (CPU; opens the seal)

Pool (data/plus/sciq_a20_ids.json): val = the A17 validation set (1,000); train 6k5 = t5k (5,000) + t7k5_rest (1,500).
Every answer already exists in the A17 master cache <preset>__<tag>_a17 (generation-time fuzzy labels, compact features).
Caches written here (the A17 master is only READ):
  <tag>_a20_6k5      B view: train 6,500 + val 1,000; compact feature SYMLINKS to the master (no pooled states: not needed)
  <tag>_a20_v2s      V2 samples: 3 extra sampled answers per TRAINING question (ids <qid>__v2s1..3; the generation settings:
                     T 0.6, top-k 50, top-p 0.9, first line + first sentence, 32 new tokens), each labelled at generation time
                     by the same fuzzy labeller (label_answer, fuzzy_match); compact features by the PBS extract stage
  <tag>_a20_6k5v2    V2 view: train = the 6,500 answers + their 19,500 samples (all samples of a question in train);
                     val = the same 1,000 (one answer each)
  <tag>_a20_6k5full  V1 view: the same 7,500 answers WITHOUT features; the PBS extract stage writes FULL ones (store_scope=all)
  <tag>_fresh_a20    the sealed set: built ONLY by build_fresh, which first calls protocol.require_unsealed (logged), from
                     the master's rows of the sealed ids; then full features (extract) + pooled states (pool_features)
HARD RULE (§19.1): hard_rule_tracklgd / hard_rule_linear refuse to score on fresh_a20 any model whose training data, validation
data or init chain holds a fresh_a20 question (directly, as a V2 sample's base question, or through a 7k5 / master cache),
or whose run name is one of DENY_RUNS. src.evaluate --fresh and src.plus.fresh_linear call them BEFORE the seal is opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import zlib
from pathlib import Path

import numpy as np

from src.plus.protocol import SealedError, extra_train_ids, require_unsealed, seal_record
from src.utils.config import (PROJECT_ROOT, add_common_args, dataset_cache_dir, fresh_overrides, load_config,
                              processed_file, run_dir)
from src.utils.logging_utils import get_logger, read_json, write_json

POOL_FILE = PROJECT_ROOT / "data" / "plus" / "sciq_a20_ids.json"
FSET = "fresh_a20"
SAMPLE_TAG = "__v2s"
V2_K = 3
V2_SEED = 20261121
VIEWS = {"b": "a20_6k5", "v2": "a20_6k5v2", "v1": "a20_6k5full"}
SAMPLES = "a20_v2s"
# generation settings of every short setup (configs/default.yaml + plus_short.yaml); V2 samples must use exactly these
V2_SETTINGS = {"do_sample": True, "temperature": 0.6, "top_k": 50, "top_p": 0.9, "max_new_tokens": 32,
               "first_line_only": True, "first_sentence_only": True, "label_method": "fuzzy_match"}
# trained on t7k5_add (A17/A18); ENS (A17b) is derived from a17_g7k5 + a17_baselines7k5 and has no run folder of its own
DENY_RUNS = {"a17_g7k5", "a18_ft_g40k_7k5", "a17_baselines7k5"}


class HardRuleError(SealedError):
    pass


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def base_qid(i: str) -> str:
    return i.split(SAMPLE_TAG, 1)[0]


def base_tag(cfg: dict) -> str:
    tag = cfg.get("cache_tag")
    if not tag:
        raise ValueError("A20 needs the short-answer setup's cache_tag (e.g. short)")
    return re.sub(r"_a(1[67]|20)(_\w+)?$", "", tag)


def cdir(cfg: dict, name: str) -> Path:
    """cache dir <preset>__<base tag>_<name>/<dataset>."""
    return dataset_cache_dir({**cfg, "cache_tag": f"{base_tag(cfg)}_{name}"})


def load_pool(pool_file: Path | None = None) -> dict:
    pool_file = pool_file or POOL_FILE
    rec = read_json(pool_file)
    allp = sorted(i for v in rec["blocks"].values() for i in v)
    if ids_sha256(allp) != rec["ids_sha256"]:
        raise ValueError(f"{pool_file} was edited (ids_sha256 mismatch)")
    return rec


def train_ids(rec: dict) -> list[str]:
    return sorted(i for b in rec["sizes"]["6k5"] for i in rec["blocks"][b])


def sealed_ids() -> set[str]:
    """The fresh_a20 ids (seal_record: ids only, checked against their sha256; NOT logged: no answer is read)."""
    return set(seal_record("sciq", FSET)["ids"])


def _rows(path: Path, want: set) -> dict:
    """generations.jsonl rows whose id is in `want` (other rows are parsed for their id only and dropped)."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["id"] in want:
                    out[r["id"]] = r
    return out


def _master(cfg: dict, ids: set) -> tuple[Path, dict, dict, dict]:
    """A17 master: rows, index entries and fuzzy labels of `ids`, checked to agree (generation-time labels everywhere)."""
    m = cdir(cfg, "a17")
    idx = read_json(m / "index.json")
    if idx.get("store_scope") != "answer":
        raise ValueError(f"{m}/index.json: store_scope {idx.get('store_scope')!r}, expected 'answer'")
    ex = {e["id"]: e for e in idx["examples"] if e["id"] in ids}
    rows = _rows(m / "generations.jsonl", ids)
    fz = read_json(m / "labels" / "fuzzy.json")
    if fz.get("method") != "fuzzy_match":
        raise ValueError(f"{m}/labels/fuzzy.json: method {fz.get('method')!r}")
    lab = {i: int(fz["labels"][i]) for i in ids if i in fz["labels"]}
    miss = [i for i in ids if i not in ex or i not in rows or i not in lab]
    if miss:
        raise FileNotFoundError(f"{len(miss)} ids missing from the A17 master {m} (e.g. {sorted(miss)[:3]})")
    bad = [i for i in ids if not (int(rows[i]["label"]) == int(ex[i]["label"]) == lab[i])]
    if bad:
        raise ValueError(f"{len(bad)} ids: master generation / index / fuzzy labels disagree (e.g. {sorted(bad)[:3]})")
    return m, rows, ex, lab


def _write_labels(out: Path, lab: dict, src: str) -> None:
    write_json(out / "labels" / "fuzzy.json", {"set": "fuzzy", "method": "fuzzy_match", "n": len(lab), "ids_scope": "dev",
                                               "a20_view_of": src, "labels": lab})


def _counts(lab: dict, parts: dict) -> dict:
    return {k: {"hallucination": sum(lab[i] for i in v), "fact": sum(1 - lab[i] for i in v)} for k, v in parts.items()}


def build_view(cfg: dict, kind: str, pool_file: Path | None = None, sealed: set | None = None, log=print) -> Path:
    """B / V2 / V1 view (CPU, no model). Refuses to overwrite, and refuses if any id (or sample's base id) is sealed."""
    if kind not in VIEWS:
        raise ValueError(f"kind {kind!r}: b | v2 | v1")
    rec = load_pool(pool_file)
    tr, va = train_ids(rec), sorted(rec["blocks"]["val"])
    sealed = sealed_ids() if sealed is None else set(sealed)
    if (set(tr) | set(va)) & sealed or set(tr) & set(va):
        raise HardRuleError("A20 pool overlaps fresh_a20 (or train overlaps val): the pool file is wrong")
    out = cdir(cfg, VIEWS[kind])
    if (out / "split.json").exists():
        raise FileExistsError(f"{out}/split.json exists: a view is built once")
    m, rows, ex, lab = _master(cfg, set(tr) | set(va))
    smp_ids, srows, sex = [], {}, {}
    if kind == "v2":
        sd = cdir(cfg, SAMPLES)
        sidx = read_json(sd / "index.json")
        if sidx.get("store_scope") != "answer":
            raise ValueError(f"{sd}/index.json: store_scope {sidx.get('store_scope')!r}, expected 'answer'")
        srows = _rows(sd / "generations.jsonl", {f"{q}{SAMPLE_TAG}{j}" for q in tr for j in range(1, V2_K + 1)})
        sex = {e["id"]: e for e in sidx["examples"]}
        smp_ids = sorted(srows)
        per_q = {}
        for i in smp_ids:
            per_q[base_qid(i)] = per_q.get(base_qid(i), 0) + 1
        if len(smp_ids) != V2_K * len(tr) or set(per_q) != set(tr) or set(per_q.values()) != {V2_K}:
            raise ValueError(f"V2 samples: {len(smp_ids)} rows for {len(per_q)} questions; need {V2_K} for each of {len(tr)}")
        miss = [i for i in smp_ids if i not in sex or not (sd / "features" / sex[i]["file"]).exists()]
        if miss:
            raise FileNotFoundError(f"{len(miss)} V2 samples have no features in {sd} (e.g. {miss[:3]}): run its extract stage")
        if any(int(srows[i]["label"]) != int(sex[i]["label"]) for i in smp_ids):
            raise ValueError("V2 samples: generation and index labels disagree")
        if {base_qid(i) for i in smp_ids} & (sealed | set(va)):
            raise HardRuleError("V2 samples of a sealed or validation question")
        lab = {**lab, **{i: int(srows[i]["label"]) for i in smp_ids}}
    train = tr + smp_ids
    ids = train + va
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "plus").mkdir(exist_ok=True)
    (out / "features").mkdir(exist_ok=True)
    if kind in ("b", "v2"):
        for i in tr + va:
            (out / "features" / f"{i}.pt").symlink_to((m / "features" / ex[i]["file"]).resolve())
        for i in smp_ids:
            (out / "features" / f"{i}.pt").symlink_to((cdir(cfg, SAMPLES) / "features" / sex[i]["file"]).resolve())
        write_json(out / "index.json", {"n": len(ids), "top_k": read_json(m / "index.json").get("top_k"),
                                        "store_dtype": read_json(m / "index.json").get("store_dtype"), "store_scope": "answer",
                                        "a20_view": {"kind": kind, "master": str(m)},
                                        "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]})
    allrows = {**rows, **srows}
    with open(out / "generations.jsonl", "w", encoding="utf-8") as fh:
        for i in ids:
            fh.write(json.dumps(allrows[i], ensure_ascii=False) + "\n")
    _write_labels(out, {i: lab[i] for i in ids}, str(m))
    write_json(out / "split.json", {"train": train, "val": va, "test": [],
                                    "label_counts": _counts(lab, {"train": train, "val": va, "test": []}),
                                    "a20": {"kind": kind, "size": "6k5", "blocks": rec["sizes"]["6k5"],
                                            "pool_sha256": rec["ids_sha256"], "n_questions_train": len(tr),
                                            "n_samples_train": len(smp_ids),
                                            "features": "full: written by the extract stage (store_scope=all)" if kind == "v1"
                                            else "compact symlinks"}})
    log(f"A20 view {kind} {out}: train {len(train)} ({len(tr)} answers + {len(smp_ids)} samples; pos "
        f"{np.mean([lab[i] for i in train]):.3f}), val {len(va)} (pos {np.mean([lab[i] for i in va]):.3f})")
    return out


# ---------------------------------------------------------------------------------------------------------- V2 samples
def v2_settings(cfg: dict) -> dict:
    g = cfg["generation"]
    st = {k: g.get(k) for k in V2_SETTINGS}
    if st != V2_SETTINGS:
        raise ValueError(f"V2 samples must use the generation settings {V2_SETTINGS}; this config has {st}")
    return {**st, "k": V2_K, "seed_base": V2_SEED, "seed_rule": "per batch: seed_base + crc32(first question id)",
            "batch_questions": int(g["batch_size"]), "rouge_threshold": g["rouge_threshold"], "fuzzy_recall": g["fuzzy_recall"],
            "prompt": "the setup's prompt (src.features.llm.build_prompt_ids), left padding, num_return_sequences = k"}


def _llm_generate(cfg: dict):
    """The LLM sampler: (questions, seed) -> k raw decoded strings per question (same call as src.features.generate)."""
    import torch
    from src.features.llm import build_prompt_ids, load_llm
    model, tok = load_llm(cfg)
    g, dev, pad = cfg["generation"], model.device, tok.pad_token_id

    def gen(qs: list[dict], seed: int) -> list[list[str]]:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        prompts = [build_prompt_ids(tok, cfg, q["question"], q.get("context")) for q in qs]
        T = max(map(len, prompts))
        ids = torch.tensor([[pad] * (T - len(p)) + p for p in prompts], device=dev)
        att = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in prompts], device=dev)
        with torch.no_grad():
            outs = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=g["max_new_tokens"], do_sample=True,
                                  temperature=g["temperature"], top_k=g["top_k"], top_p=g["top_p"],
                                  num_return_sequences=V2_K, pad_token_id=pad, num_beams=1)
        dec = [tok.decode(o, skip_special_tokens=True) for o in outs[:, T:]]
        return [dec[j * V2_K:(j + 1) * V2_K] for j in range(len(qs))]   # generate repeats each prompt k times, in order
    return gen


def v2_generate(cfg: dict, log=print, pool_file: Path | None = None, sealed: set | None = None, generate_fn=None) -> Path:
    """V2: V2_K sampled answers per TRAINING question of the 6k5 pool, labelled at generation time (resumable)."""
    from src.data.labeling import label_answer
    from src.features.llm import clean_answer
    st = v2_settings(cfg)
    rec = load_pool(pool_file)
    tr = train_ids(rec)
    sealed = sealed_ids() if sealed is None else set(sealed)
    if set(tr) & (sealed | set(rec["blocks"]["val"])):
        raise HardRuleError("V2: a training id is sealed or in validation")
    out = cdir(cfg, SAMPLES)
    out.mkdir(parents=True, exist_ok=True)
    rf = out / "a20_v2.json"
    if rf.exists():
        if read_json(rf)["settings"] != st:
            raise ValueError(f"{rf}: earlier samples used other settings; refusing to mix")
    else:
        write_json(rf, {"settings": st, "pool_sha256": rec["ids_sha256"], "n_questions": len(tr)})
    qf = processed_file({**cfg, "cache_tag": f"{base_tag(cfg)}_a17"})
    trs = set(tr)
    Q = {}
    with open(qf, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["id"] in trs:        # only training questions are kept
                    Q[r["id"]] = r
    if set(Q) != trs:
        raise FileNotFoundError(f"{qf}: {len(trs - set(Q))} training questions missing")
    gpath = out / "generations.jsonl"
    have: dict[str, set] = {}
    if gpath.exists():
        for r in _rows(gpath, {f"{q}{SAMPLE_TAG}{j}" for q in tr for j in range(1, V2_K + 1)}).values():
            have.setdefault(r["question_id"], set()).add(r["sample"])
    todo = [q for q in tr if have.get(q) != set(range(1, V2_K + 1))]
    log(f"V2 samples: {len(tr)} training questions, {len(tr) - len(todo)} done, {len(todo)} to do; settings {st}")
    if todo:
        gen = generate_fn or _llm_generate(cfg)
        bs, t0, g = st["batch_questions"], time.time(), cfg["generation"]
        with open(gpath, "a", encoding="utf-8") as fh:
            for s in range(0, len(todo), bs):
                chunk = todo[s:s + bs]
                seed = V2_SEED + zlib.crc32(chunk[0].encode())
                raw = gen([Q[q] for q in chunk], seed)
                if len(raw) != len(chunk) or any(len(x) != V2_K for x in raw):
                    raise RuntimeError("V2: the sampler returned the wrong number of answers")
                for q, outs in zip(chunk, raw):
                    for j, txt in enumerate(outs, 1):
                        ans = clean_answer(txt, g["first_line_only"], g.get("first_sentence_only", False))
                        lab, info = label_answer(ans, Q[q], g["label_method"], g["rouge_threshold"], g["fuzzy_recall"])
                        fh.write(json.dumps({"id": f"{q}{SAMPLE_TAG}{j}", "question_id": q, "sample": j, "question": Q[q]["question"],
                                             "answer": ans, "label": int(lab), "label_info": info,
                                             "context": Q[q].get("context"), "seed": seed}, ensure_ascii=False) + "\n")
                fh.flush()
                log(f"  {min(s + bs, len(todo))}/{len(todo)} questions sampled ({time.time() - t0:.0f}s)")
    rows = _rows(gpath, {f"{q}{SAMPLE_TAG}{j}" for q in tr for j in range(1, V2_K + 1)})
    if len(rows) != V2_K * len(tr):
        raise RuntimeError(f"V2: {len(rows)} sample rows, expected {V2_K * len(tr)}")
    ids = sorted(rows)
    lab = {i: int(rows[i]["label"]) for i in ids}
    _write_labels(out, lab, "generation time (label_answer, fuzzy_match)")
    write_json(out / "split.json", {"train": ids, "val": [], "test": [], "label_counts": _counts(lab, {"train": ids, "val": [], "test": []}),
                                    "a20": {"kind": "v2_samples", "k": V2_K, "n_questions": len(tr)}})
    log(f"V2 samples complete: {len(ids)} answers for {len(tr)} questions; hallucination rate {np.mean(list(lab.values())):.3f}")
    return out


# ---------------------------------------------------------------------------------------------------------- the sealed set
def build_fresh(fcfg: dict, cfg: dict, log=print) -> Path:
    """fresh_a20 cache from the A17 master rows, opened ONLY through protocol.require_unsealed (logged). fcfg = the fresh
    config (fresh_overrides). Writes generations.jsonl (seal order), split.json (all test), labels/fuzzy.json; features
    come next from the extract stage (full) and pool_features."""
    if cfg["dataset"].get("fresh_set") != FSET or cfg["dataset"]["name"] != "sciq":
        raise ValueError("build_fresh is for sciq with dataset.fresh_set=fresh_a20")
    out = dataset_cache_dir(fcfg)
    if (out / "split.json").exists():
        raise FileExistsError(f"{out}/split.json exists: the fresh_a20 cache is built once")
    rec = require_unsealed("sciq", "A20: build the fresh_a20 cache from the A17 master rows (answers exist; src.plus.a20)", FSET)
    ids = list(rec["ids"])
    m, rows, ex, lab = _master(cfg, set(ids))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "generations.jsonl", "w", encoding="utf-8") as fh:
        for i in ids:
            fh.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    _write_labels(out, {i: lab[i] for i in ids}, str(m))
    write_json(out / "split.json", {"train": [], "val": [], "test": ids, "label_counts": _counts(lab, {"train": [], "val": [], "test": ids})})
    canon = hashlib.sha256(json.dumps([[i, rows[i]["question"], rows[i]["answer"], int(rows[i]["label"])] for i in ids],
                                      ensure_ascii=False).encode()).hexdigest()
    write_json(out / "a20_fresh.json", {"from_master": str(m), "seal_ids_sha256": rec["ids_sha256"], "n": len(ids),
                                        "rows_sha256": canon, "note": "rows copied unchanged from the A17 master"})
    log(f"fresh_a20 cache {out}: {len(ids)} answers copied from {m}; hallucination rate {np.mean([lab[i] for i in ids]):.3f}")
    return out


# ---------------------------------------------------------------------------------------------------------- HARD RULE
def _deny_tag(tag) -> bool:
    """A17 caches holding t7k5_add answers: the master (<tag>_a17) and the 7k5 view (<tag>_a17_7k5)."""
    return bool(tag) and (str(tag).endswith("_a17") or "_a17_7k5" in str(tag))


def _cache_ids(c: dict) -> tuple[str, set]:
    d = dataset_cache_dir(c)
    sp = read_json(d / "split.json")
    ids = set(sp.get("train", [])) | set(sp.get("val", []))
    if int((c.get("dataset", {}).get("split") or {}).get("extra_train") or 0) > 0:
        ids |= set(extra_train_ids(c["dataset"]["name"]))
    return str(d), {base_qid(i) for i in ids}


def run_provenance(run_root: Path, seeds, depth: int = 0) -> list[dict]:
    """What a TrackLGD run's seeds trained / validated on, following init_from and symlinked checkpoints."""
    if depth > 5:
        raise HardRuleError(f"{run_root}: init chain deeper than 5")
    out = []
    for s in seeds:
        sd = Path(run_root) / f"seed{s}"
        if (sd / "config.json").exists():
            c = read_json(sd / "config.json")
            d, ids = _cache_ids(c)
            out.append({"run": str(run_root), "seed": int(s), "cache": d, "cache_tag": c.get("cache_tag"), "ids": ids})
            init = (c.get("train") or {}).get("init_from")
            if init:
                p = Path(str(init).format(seed=s))
                p = p if p.is_absolute() else PROJECT_ROOT / p
                out += run_provenance(p.parent.parent, [int(p.parent.name[len("seed"):])], depth + 1)
        elif (sd / "best.pt").is_symlink():
            t = (sd / "best.pt").resolve()
            out += run_provenance(t.parent.parent, [int(t.parent.name[len("seed"):])], depth + 1)
        else:
            raise HardRuleError(f"{sd}: neither config.json nor a symlinked checkpoint: cannot prove what it trained on")
    return out


def _verdict(name: str, prov: list[dict], sealed: set) -> list[str]:
    bad = []
    for p in prov:
        why = []
        if Path(p["run"]).name in DENY_RUNS:
            why.append("run name is on the A20 deny list")
        if _deny_tag(p["cache_tag"]):
            why.append(f"cache {p['cache_tag']} holds t7k5_add answers")
        n = len(p["ids"] & sealed)
        if n:
            why.append(f"{n} fresh_a20 questions in its train/val split")
        if why:
            bad.append(f"{name}: run {Path(p['run']).name} (seed {p.get('seed')}): " + "; ".join(why))
    return bad


def _raise(bad: list[str]):
    if bad:
        raise HardRuleError("A20 HARD RULE (docs/beat_plan.md §19.1): a model that trained on fresh_a20 questions is never "
                            "scored on fresh_a20; refused before the seal was opened:\n  " + "\n  ".join(bad))


def check_tracklgd(cfg: dict, seeds, sealed: set | None = None, name: str | None = None) -> list[dict]:
    """Raise HardRuleError if the run (cfg's run_dir) or the job's own cache violates the rule; return the provenance."""
    sealed = sealed_ids() if sealed is None else set(sealed)
    root = run_dir(cfg)
    prov = run_provenance(root, seeds)
    d, ids = _cache_ids(cfg)
    prov.append({"run": str(root), "seed": "eval-time cache", "cache": d, "cache_tag": cfg.get("cache_tag"), "ids": ids})
    _raise(_verdict(name or root.name, prov, sealed))
    return prov


def check_linear(cfg: dict, fdir: Path, kind: str = "probe", sealed: set | None = None) -> list[dict]:
    """Linear-family folder (src.plus.probes): its training cache is the one its probes.log names first."""
    sealed = sealed_ids() if sealed is None else set(sealed)
    fdir = Path(fdir)
    if kind != "probe" or not (fdir / "probes.log").exists():
        raise HardRuleError(f"{fdir}: only src.plus.probes folders (with probes.log) can be scored on fresh_a20")
    first = (fdir / "probes.log").read_text(encoding="utf-8").splitlines()[0]
    mm = re.search(r"\| probes \| (.+?) \| train (\d+)", first)
    if not mm:
        raise HardRuleError(f"{fdir}/probes.log: cannot read its training cache")
    tdir, ntr = Path(mm.group(1)), int(mm.group(2))
    sp = read_json(tdir / "split.json")
    if len(sp["train"]) != ntr or read_json(fdir / "summary_val.json")["n_train"] != ntr:
        raise HardRuleError(f"{fdir}: training cache {tdir} does not match the probe's recorded training size")
    tag = tdir.parent.name.split("__", 1)[1] if "__" in tdir.parent.name else None
    prov = [{"run": str(fdir.parent), "seed": "probes", "cache": str(tdir), "cache_tag": tag,
             "ids": {base_qid(i) for i in set(sp["train"]) | set(sp["val"])}}]
    d, ids = _cache_ids(cfg)
    prov.append({"run": str(fdir.parent), "seed": "eval-time cache", "cache": d, "cache_tag": cfg.get("cache_tag"), "ids": ids})
    _raise(_verdict(fdir.parent.name, prov, sealed))
    return prov


def hard_rule_tracklgd(cfg: dict, seeds) -> None:
    if cfg["dataset"].get("fresh_set") == FSET:
        check_tracklgd(cfg, seeds)


def hard_rule_linear(cfg: dict, fdir: Path, kind: str) -> None:
    if cfg["dataset"].get("fresh_set") == FSET:
        check_linear(cfg, fdir, kind)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["view", "v2gen", "fresh"])
    ap.add_argument("--kind", choices=sorted(VIEWS), default=None)
    add_common_args(ap)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.dataset, a.override)
    if a.dataset != "sciq":
        raise SystemExit("A20 is SciQ only")
    if a.action == "view":
        if not a.kind:
            raise SystemExit("--kind b | v2 | v1")
        out = cdir(cfg, VIEWS[a.kind])
        out.mkdir(parents=True, exist_ok=True)
        build_view(cfg, a.kind, log=get_logger("a20_view", out / "a20_view.log").info)
    elif a.action == "v2gen":
        out = cdir(cfg, SAMPLES)
        out.mkdir(parents=True, exist_ok=True)
        v2_generate(cfg, log=get_logger("a20_v2gen", out / "a20_v2gen.log").info)
    else:
        fcfg = load_config(a.config, a.dataset, list(a.override or []) + fresh_overrides(cfg))
        build_fresh(fcfg, cfg, log=print)


if __name__ == "__main__":
    main()
