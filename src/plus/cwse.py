"""§25 (2026-11-24; docs/beat_plan.md §25): the CWSE-comparison arm (SQuAD, NQ-Open, SVAMP; llama2-7b-chat). NEW module: the
shared modules are not edited; the three datasets are registered IN-PROCESS and every step runs through this wrapper.

    python -m src.plus.cwse splits [--check]          # draw the splits once (seed 0): pools + SEALED tests; --check re-derives
    python -m src.plus.cwse devsplit --dataset <ds>   # cache/llama2-7b-chat__cwse/<ds>/split.json (train / val, test = [])
    python -m src.plus.cwse label --dataset svamp --tag cwse|cwse_sealed   # SVAMP number labels -> labels/number.json
    python -m src.plus.cwse export --dataset <ds>     # 50 random labelled DEV rows -> docs/manual_labels/cwse_check_<ds>.csv
    python -m src.plus.cwse fov --dataset <ds>        # the sealed-test overrides (printed)
    python -m src.plus.cwse run <module> <args...>    # registration, then the unchanged module

Registration (this process only): config.DATASETS += squad, nq_open, svamp; loaders.LOADERS for them; protocol fresh set "cwse"
(seal key <ds>_cwse, docs/fresh_test_ids/<ds>_cwse.json, UNSEAL lines in docs/beat_plan.md §25.6); fresh_overrides: fresh_set=cwse
with cache_tag cwse -> cache llama2-7b-chat__cwse_sealed (all test, protocol off).
The DEV loader reads only the official TRAIN source file and returns the pool's train + val ids; only the fresh (sealed) path reads
the test source. `run` refuses any step with dataset.fresh_set=cwse before that dataset's G (5 seeds, eval_val) and probes are done.
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import re
import runpy
import sys
from pathlib import Path

import numpy as np

from src.utils.config import PROJECT_ROOT

NEW = ("squad", "nq_open", "svamp")
FSET, TAG, SEALED_TAG, PRESET = "cwse", "cwse", "cwse_sealed", "llama2-7b-chat"
CFG = "configs/experiments/cwse.yaml"
RAW = PROJECT_ROOT / "data" / "cwse"
SRC = {"squad": {"dev": "squad/plain_text/train-00000-of-00001.parquet", "test": "squad/plain_text/validation-00000-of-00001.parquet"},
       "nq_open": {"dev": "nq_open/nq_open/train-00000-of-00001.parquet", "test": "nq_open/nq_open/validation-00000-of-00001.parquet"},
       "svamp": {"dev": "SVAMP/data/train-00000-of-00001.parquet", "test": "SVAMP/data/test-00000-of-00001.parquet"}}
SIZES = {"squad": (1200, 300, 1200), "nq_open": (1200, 300, 1200), "svamp": (560, None, 300)}
POOL_DIR, SEAL_DIR = PROJECT_ROOT / "data" / "plus", PROJECT_ROOT / "docs" / "fresh_test_ids"
FINAL = PROJECT_ROOT / "docs" / "beat_plan.md"
CWSE_REPORTED = {"triviaqa": 0.783, "squad": 0.748, "nq_open": 0.722, "svamp": 0.843}
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def norm_q(q: str) -> str:                          # = scripts/make_fresh_pools.norm_q (tested)
    return re.sub(r"\s+", " ", str(q).strip().lower())


def sha(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


# ---------------------------------------------------------------- raw records
def _arr(x):
    if isinstance(x, str):
        try:
            x = ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return [x]
    return [str(a) for a in list(x)]


def records(ds: str, part: str, raw: Path = RAW) -> list[dict]:
    """Every row of one source file (part dev | test) in the common format (src.data.loaders._record)."""
    import pandas as pd
    from src.data.loaders import _record
    df = pd.read_parquet(Path(raw) / SRC[ds][part])
    out = []
    if ds == "squad":
        for r in df.itertuples(index=False):
            ans = r.answers if isinstance(r.answers, dict) else ast.literal_eval(str(r.answers).replace("array(", "(").replace(", dtype=object)", ")").replace(", dtype=int32)", ")"))
            out.append(_record(f"squad_{r.id}", ds, r.question, _arr(ans["text"]), context=f"Passage: {str(r.context).strip()}"))
    elif ds == "nq_open":
        tag = "tr" if part == "dev" else "va"
        for i, r in enumerate(df.itertuples(index=False)):
            out.append(_record(f"nq_{tag}_{i}", ds, r.question, _arr(r.answer)))
    else:
        for r in df.itertuples(index=False):
            rec = _record(f"svamp_{r.ID}", ds, f"{str(r.Body).strip()} {str(r.Question).strip()}", [str(r.Answer).strip()])
            rec["gold_number"] = float(r.Answer)
            out.append(rec)
    return out


def source_rel(cfg: dict, ds: str, part: str) -> str:
    """A source file relative to paths.raw_data_root (what src.data.prepare hashes into its manifest); no whitespace, so it
    survives the unquoted $FOV of run_cwse.pbs."""
    import os
    r = os.path.relpath(RAW / SRC[ds][part], cfg["paths"]["raw_data_root"])
    if any(c.isspace() for c in r):
        raise ValueError(f"{r}: whitespace in a source path")
    return r


def dedupe(recs: list[dict], banned: set) -> list[dict]:
    seen, out = set(), []
    for r in sorted(recs, key=lambda r: r["id"]):
        q = norm_q(r["question"])
        if q not in banned and q not in seen:
            seen.add(q); out.append(r)
    return out


def derive(ds: str, raw: Path = RAW) -> tuple[dict, dict]:
    dev, test = records(ds, "dev", raw), records(ds, "test", raw)
    tq, dq = {norm_q(r["question"]) for r in test}, {norm_q(r["question"]) for r in dev}
    dcand = dedupe(dev, tq)
    ntr, nva, nte = SIZES[ds]
    if ds == "svamp":
        tcand = sorted(test, key=lambda r: r["id"])                   # the official test, kept whole
        perm = np.random.default_rng(0).permutation(len(dcand))
        ids = [dcand[i]["id"] for i in perm]
        train, val = ids[:ntr], ids[ntr:]
        tids = [r["id"] for r in tcand]
    else:
        tcand = dedupe(test, dq)
        pick = np.random.default_rng(0).choice(len(dcand), ntr + nva, replace=False)
        ids = [dcand[i]["id"] for i in pick]
        train, val = ids[:ntr], ids[ntr:]
        tids = sorted(tcand[i]["id"] for i in np.random.default_rng(0).choice(len(tcand), nte, replace=False))
    if len(tids) != nte or len(train) != ntr:
        raise ValueError(f"{ds}: too few candidates")
    train, val = sorted(train), sorted(val)
    assert not set(train) & set(val) and not (set(train) | set(val)) & set(tids)
    seal = {"dataset": ds, "set": FSET, "purpose": "§25 SEALED test (CWSE comparison); opened only by the waiter's final stage via "
            "the UNSEAL line in docs/beat_plan.md §25.6", "seed": 0, "n": len(tids), "source_files": [SRC[ds]["test"]],
            "ids_sha256": sha(tids), "ids": tids}
    pool = {"dataset": ds, "purpose": "§25 train / val pool (llama2-7b-chat)", "seed": 0, "source_files": [SRC[ds]["dev"]],
            "n": {"train": len(train), "val": len(val)}, "blocks": {"train": train, "val": val},
            "ids_sha256": sha(sorted(train + val)), "sealed_test_ids_sha256": seal["ids_sha256"],
            "n_dev_candidates": len(dcand), "n_test_candidates": len(tcand)}
    return pool, seal


def make_splits(check: bool = False, pool_dir: Path = POOL_DIR, seal_dir: Path = SEAL_DIR, raw: Path = RAW) -> dict:
    out = {}
    for ds in NEW:
        pool, seal = derive(ds, raw)
        pf, sf = Path(pool_dir) / f"{ds}_cwse_ids.json", Path(seal_dir) / f"{ds}_cwse.json"
        if check:
            old_p, old_s = json.loads(pf.read_text()), json.loads(sf.read_text())
            out[ds] = old_p["blocks"] == pool["blocks"] and old_s["ids"] == seal["ids"]
            continue
        if pf.exists() or sf.exists():
            raise SystemExit(f"{pf.name} or {sf.name} exists: drawn once (use --check)")
        today = dt.date.today().isoformat()
        pf.write_text(json.dumps({**pool, "created": today}, indent=1) + "\n")
        sf.write_text(json.dumps({**seal, "created": today}, indent=1) + "\n")
        out[ds] = {"train": len(pool["blocks"]["train"]), "val": len(pool["blocks"]["val"]), "test": seal["n"], "sha16": seal["ids_sha256"][:16]}
    return out


def pool(ds: str, pool_dir: Path = POOL_DIR) -> dict:
    rec = json.loads((Path(pool_dir) / f"{ds}_cwse_ids.json").read_text())
    if sha(sorted(rec["blocks"]["train"] + rec["blocks"]["val"])) != rec["ids_sha256"]:
        raise ValueError(f"{ds}_cwse_ids.json was edited")
    return rec


def loader(ds: str):
    def load(root, cfg):
        if cfg["dataset"].get("pool") == "fresh":        # the sealed path (loaders.load_questions -> require_unsealed first)
            return records(ds, "test")
        want = set(pool(ds)["blocks"]["train"]) | set(pool(ds)["blocks"]["val"])
        out = [r for r in records(ds, "dev") if r["id"] in want]
        if len(out) != len(want):
            raise ValueError(f"{ds}: {len(want) - len(out)} pool ids missing in the train source")
        return sorted(out, key=lambda r: r["id"])
    return load


# ---------------------------------------------------------------- answer cleaning (§25.2 amendment 2, 2026-11-24 17:54)
FILLERS = ["sure thing", "sure", "of course", "certainly", "okay", "ok", "absolutely", "great", "here is the answer",
           "heres the answer", "the answer is"]
LEADIN = {"here", "is", "are", "the", "my", "a", "an", "answer", "answers", "to", "your", "question"}


def _norm_line(line: str) -> str:
    t = line.lower().replace("'", "").replace("\u2019", "")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _strip_fillers(t: str) -> str:
    """Remove filler phrases (whole words, longest first) wherever they occur; return what remains."""
    for f in sorted(FILLERS, key=len, reverse=True):
        t = re.sub(rf"\b{re.escape(f)}\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_filler_line(line: str) -> bool:
    """(a) only filler phrases; or (b) ends with ':' and nothing remains after removing filler phrases and lead-in words."""
    t = _norm_line(line)
    if not t:
        return False
    rest = _strip_fillers(t)
    if not rest:
        return True
    if line.rstrip().endswith(":"):
        return not [w for w in rest.split() if w not in LEADIN]
    return False


def skip_filler_lines(text: str) -> str:
    """Drop leading filler-only lines when a later non-empty line exists; otherwise return the text unchanged."""
    lines = str(text).strip().split("\n")
    nz = [k for k, l in enumerate(lines) if l.strip()]
    k = 0
    while k < len(nz) - 1 and is_filler_line(lines[nz[k]]):
        k += 1
    return "\n".join(lines[nz[k]:]) if nz and k else str(text)


SENT_END = re.compile(r"(?<!\b[A-Z])(?<!\d)[.!?](\s|$)")   # = src.features.llm.clean_answer's sentence splitter (tested)


def skip_filler_sentences(text: str) -> str:
    """§25.2 amendment 3 (2026-11-24 17:59): inside the first non-empty line, drop LEADING filler-only sentences while content
    remains after them; other lines are left as they are."""
    lines = str(text).split("\n")
    k = next((j for j, l in enumerate(lines) if l.strip()), None)
    if k is None:
        return str(text)
    line = lines[k].strip()
    while True:
        m = SENT_END.search(line)
        if not m:
            break
        head, rest = line[: m.end()], line[m.end():].strip()
        if not rest or not is_filler_line(head):
            break
        line = rest
    lines[k] = line
    return "\n".join(lines)


def make_clean_answer(orig):
    def clean_answer(text: str, first_line_only: bool = True, first_sentence_only: bool = False) -> str:
        return orig(skip_filler_sentences(skip_filler_lines(text)), first_line_only, first_sentence_only)
    clean_answer._cwse_filler = True
    return clean_answer


# ---------------------------------------------------------------- registration
def register() -> None:
    import src.data.loaders as L
    import src.plus.protocol as P
    import src.utils.config as C
    if getattr(C, "_cwse_registered", False):
        return
    C.DATASETS = tuple(C.DATASETS) + tuple(d for d in NEW if d not in C.DATASETS)
    for ds in NEW:
        L.LOADERS[ds] = loader(ds)
    P.FINAL_FILES[FSET] = FINAL
    import src.features.llm as LL
    if not getattr(LL.clean_answer, "_cwse_filler", False):     # §25.2 amendment 2: skip filler lines first
        LL.clean_answer = make_clean_answer(LL.clean_answer)
    orig_key, orig_fo = P._seal_key, C.fresh_overrides

    def _seal_key(dataset, fresh_set):
        if fresh_set == FSET:
            if dataset not in NEW:
                raise ValueError(f"fresh set {FSET} exists for {NEW} only")
            return f"{dataset}_{FSET}"
        return orig_key(dataset, fresh_set)

    def fresh_overrides(cfg):
        if cfg["dataset"].get("fresh_set") == FSET:
            if cfg.get("cache_tag") != TAG or cfg["dataset"]["name"] not in NEW:
                raise ValueError(f"fresh_set={FSET} needs cache_tag {TAG} and one of {NEW}")
            return [f"cache_tag={SEALED_TAG}", "dataset.pool=fresh", "dataset.split.mode=all_test",
                    "dataset.split.reuse_default_split=false", "protocol=null",
                    f"dataset.files=[{source_rel(cfg, cfg['dataset']['name'], 'test')}]"]   # prepare's manifest: the TEST source
        return orig_fo(cfg)

    P._seal_key, C.fresh_overrides = _seal_key, fresh_overrides
    for name in ("src.evaluate", "src.plus.fresh_linear"):
        if name in sys.modules and hasattr(sys.modules[name], "fresh_overrides"):
            sys.modules[name].fresh_overrides = fresh_overrides
    C._cwse_registered = True


def training_done(ds: str, out: Path | None = None) -> bool:
    o = Path(out or PROJECT_ROOT / "outputs") / PRESET / ds
    try:
        g = json.loads((o / "cwse_g" / "eval" / ds / "summary_val.json").read_text())["val_auroc"]["values"]
        p = json.loads((o / "cwse_probes" / "plus_probes" / "summary_val.json").read_text())["methods"]
    except (FileNotFoundError, KeyError):
        return False
    return len(g) == 5 and all(np.isfinite(g)) and {"saplma", "linear_last", "linear_mean"} <= set(p) \
        and all((o / "cwse_g" / f"seed{s}" / "done.json").exists() for s in range(5))


def guard(args: list[str], out: Path | None = None) -> None:
    """Refuse any sealed step (dataset.fresh_set=cwse) before that dataset's G and probes are finished (§25: final stage only)."""
    if "dataset.fresh_set=cwse" not in args:
        return
    ds = args[args.index("--dataset") + 1] if "--dataset" in args else None
    if ds not in NEW or not training_done(ds, out):
        raise SystemExit(f"REFUSED: the {ds} sealed test opens only in the final stage, after G (5 seeds) and the probes are done")


# ---------------------------------------------------------------- dev split, SVAMP labels, spot-check export
def cfg_of(ds: str, tag: str = TAG) -> dict:
    from src.utils.config import load_config
    register()
    return load_config(str(PROJECT_ROOT / CFG), ds, [f"llm.preset={PRESET}", f"cache_tag={tag}"])


def write_devsplit(ds: str, cache_dir: Path | None = None, pool_dir: Path = POOL_DIR) -> Path:
    from src.utils.config import dataset_cache_dir
    rec = pool(ds, pool_dir)
    d = Path(cache_dir) / ds if cache_dir else dataset_cache_dir(cfg_of(ds))
    want = {"train": rec["blocks"]["train"], "val": rec["blocks"]["val"], "test": [], "cwse": {"pool_sha256": rec["ids_sha256"]}}
    f = d / "split.json"
    if f.exists():
        old = json.loads(f.read_text())
        if (old["train"], old["val"], old["test"]) != (want["train"], want["val"], []):
            raise ValueError(f"{f} exists with other ids")
        return f
    d.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(want, indent=1))
    return f


def first_number(text: str):
    m = NUM.search(str(text))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def svamp_label(answer: str, gold: float) -> int:
    """1 = hallucination: no number, or the FIRST number differs from the gold by >= 1e-6."""
    p = first_number(answer)
    return int(p is None or not abs(p - float(gold)) < 1e-6)


def label_svamp(tag: str, cache_dir: Path | None = None, processed: Path | None = None) -> Path:
    from src.utils.config import dataset_cache_dir, processed_file
    cfg = cfg_of("svamp", tag)
    d = Path(cache_dir) if cache_dir else dataset_cache_dir(cfg)
    qf = Path(processed) if processed else processed_file(cfg)
    gold = {}
    for line in open(qf, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); gold[r["id"]] = float(r["gold_answers"][0])
    lab, info = {}, {}
    for line in open(d / "generations.jsonl", encoding="utf-8"):
        if line.strip():
            g = json.loads(line)
            lab[g["id"]] = svamp_label(g["answer"], gold[g["id"]])
            info[g["id"]] = first_number(g["answer"])
    if set(lab) != set(gold):
        raise ValueError("SVAMP: generations and questions differ")
    (d / "labels").mkdir(exist_ok=True)
    f = d / "labels" / "number.json"
    f.write_text(json.dumps({"set": "number", "method": "svamp_first_number", "n": len(lab), "labels": lab, "first_number": info}))
    return f


def export_check(ds: str, n: int = 50, cache_dir: Path | None = None, processed: Path | None = None, out_dir: Path | None = None) -> Path:
    from src.utils.config import dataset_cache_dir, processed_file
    cfg = cfg_of(ds)
    d = Path(cache_dir) if cache_dir else dataset_cache_dir(cfg)
    qf = Path(processed) if processed else processed_file(cfg)
    q = {r["id"]: r for r in (json.loads(l) for l in open(qf, encoding="utf-8") if l.strip())}
    gens = [json.loads(l) for l in open(d / "generations.jsonl", encoding="utf-8") if l.strip()]
    lab = json.loads((d / "labels" / "number.json").read_text())["labels"] if ds == "svamp" else {g["id"]: g["label"] for g in gens}
    split = json.loads((d / "split.json").read_text())
    part = {i: "train" for i in split["train"]} | {i: "val" for i in split["val"]}
    gens = sorted(gens, key=lambda g: g["id"])
    pick = np.random.default_rng(0).choice(len(gens), min(n, len(gens)), replace=False)
    f = Path(out_dir or PROJECT_ROOT / "docs" / "manual_labels") / f"cwse_check_{ds}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "split", "question", "gold_answers", "model_answer", "label_1_is_hallucination", "user_check"])
        for i in sorted(pick):
            g = gens[i]
            w.writerow([g["id"], part.get(g["id"], "?"), q[g["id"]]["question"], " | ".join(q[g["id"]]["gold_answers"][:5]),
                        g["answer"], lab[g["id"]], ""])
    return f


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("splits", "devsplit", "label", "export", "fov", "run"):
        raise SystemExit(__doc__)
    register()
    if argv[0] == "run":
        mod, rest = argv[1], argv[2:]
        guard(rest)
        sys.argv = [mod] + rest
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=NEW)
    ap.add_argument("--tag", default=TAG, choices=[TAG, SEALED_TAG])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv[1:])
    if argv[0] == "splits":
        r = make_splits(a.check)
        print(json.dumps(r))
        if a.check and not all(r.values()):
            raise SystemExit("splits DO NOT match")
    elif argv[0] == "devsplit":
        print(write_devsplit(a.dataset))
    elif argv[0] == "label":
        print(label_svamp(a.tag))
    elif argv[0] == "export":
        print(export_check(a.dataset))
    else:
        from src.utils.config import fresh_overrides, load_config
        print(" ".join(fresh_overrides(load_config(str(PROJECT_ROOT / CFG), a.dataset,
                                                   [f"llm.preset={PRESET}", f"cache_tag={TAG}", "dataset.fresh_set=cwse"]))))


if __name__ == "__main__":
    main()
