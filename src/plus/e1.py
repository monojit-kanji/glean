"""§32 E1 (docs/beat_plan.md §32, §32.1a, §32.3a): R at 5,000 questions vs GLEAN-5k / SAPLMA-5k on the NEW sealed TriviaQA
test triviaqa_e1. A NEW module: the shared modules are not edited; two entries are registered in this process only
(protocol.FINAL_FILES["e1"] = docs/final_config_e1.md and protocol.FRESH_SET_DATASET["e1"] = "triviaqa", so the seal key is
triviaqa_e1 and the seal file docs/fresh_test_ids/triviaqa_e1.json). Without this module "e1" is an unknown fresh set and
every reader refuses before anything is opened or logged.

    python -m src.plus.e1 ids [--check [--expect SHA16]]   CPU  §32.1: draw the 1,000 test ids (seed 3301), write the seal files
    python -m src.plus.e1 test_questions                    CPU  the 1,000 question records (by id, NO require_unsealed)
    python -m src.plus.e1 test_gen                          GPU  §32.2 answers + generation-time labels (label lines suppressed)
    python -m src.plus.e1 train_full_prep                   CPU  cache __mllm5kaddfull: the 3,800 §22 generations, copied
    python -m src.plus.e1 extract {train_full|test_full|test_answer}   GPU  §32.3 features (disk gate of §32.3/§32.3a)
    python -m src.plus.e1 test_pooled                       GPU  pooled states + signals of the answer-only test cache (SAPLMA)
    python -m src.plus.e1 check_compact                     CPU  §32.3: compact_record(full) == answer-only record, every test id
    python -m src.plus.e1 view                              CPU  the 5k R view __mllm5kfull (§20 FULL 1,500 + the 3,800)
    python -m src.plus.e1 r5k {guard|train|eval_val} [--rerun-seed S --reason "nan: ..."]   GPU  §32.4 R-5k
    python -m src.plus.e1 freeze                            CPU  §32.4 docs/final_config_e1.md (sha256 of every checkpoint, UNSEAL)
    python -m src.plus.e1 du_train | manifest_train | delete_train    CPU  §32.6 du, manifest, §32.3a deletion
    python -m src.plus.e1 score --rehearse                  GPU  §32.1a the same scoring path on the 300 VALIDATION answers
    python -m src.plus.e1 score [--dry]                     GPU  §32.5 GLEAN-5k, R-5k, SAPLMA-5k, each scored ONCE (3 openings)
    python -m src.plus.e1 status                            CPU  what exists (no label, no score)

The test (§32.1a): the 1,000 question records are read BY ID from the TriviaQA rc files without protocol.require_unsealed;
every test-side step appends one line to docs/fresh_test_ids/e1_build_log.jsonl (time, job, step, commit, n, empty-answer count,
file sha256s) and NOTHING to access_log.jsonl. No step reads, prints or logs a label or a label rate of the test: the
generator's label-count lines are dropped from its log and the job log (label_silence), and the empty-answer count reads only
the answers. access_log.jsonl is touched only by `score`, once per method (245 -> 248). Every GPU step and every step after
`ids` refuses unless the §32.1a amendment with the two hashes is committed at HEAD and src/ and configs/ are clean.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import logging
import os
import re
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src.utils.config import PROJECT_ROOT

LLM, DS, CFG, FSET = "mistral-7b-instruct", "triviaqa", "configs/experiments/mllm.yaml", "e1"
SEED, N_TEST = 3301, 1000
RC_FILES = ["Trivia dataset/trivia rc/qa/web-train.json", "Trivia dataset/trivia rc/qa/wikipedia-train.json",
            "Trivia dataset/trivia rc/qa/web-dev.json", "Trivia dataset/trivia rc/qa/wikipedia-dev.json"]   # §32.1, in this order
SEAL_DIR = PROJECT_ROOT / "docs" / "fresh_test_ids"
SEAL, IDS_TXT = SEAL_DIR / "triviaqa_e1.json", SEAL_DIR / "triviaqa_e1_ids.txt"
BUILD_LOG, ACCESS_LOG = SEAL_DIR / "e1_build_log.jsonl", SEAL_DIR / "access_log.jsonl"
FINAL = PROJECT_ROOT / "docs" / "final_config_e1.md"
PLAN = "docs/beat_plan.md"
OUT = PROJECT_ROOT / "outputs_e1"                         # step records of the non-test steps, efficiency, du / manifests
STEPS = OUT / "steps.jsonl"
ACCESS_BEFORE = 245                                       # access_log.jsonl lines before §32 (unchanged through §31)
# §20 / §21 / §22 generation and extraction overrides (scripts/mllm5k_waiter.sh GENOV), with min_free_disk_gb = 10 (§32.3a.2)
GEN_OV = [f"llm.preset={LLM}", "generation.batch_size=64", "features.min_free_disk_gb=10",
          "llm.offload_gpu_gib=8", "llm.offload_skip_if_free_gib=1000"]
MIN_FREE_GB = 10.0
RATE_GB = {"all": 16.0, "answer": 4.3}                    # §32.3 / §32.3a.1, GB per 1,000 answers
# caches (cache/<LLM>__<tag>/triviaqa)
TEST_A, TEST_F = "mllm5k_e1", "mllm5kfull_e1"             # = config.fresh_overrides of cache_tag mllm5k / mllm5kfull, fresh_set e1
ADD, ADD_F, VIEW_G, VIEW_R, BASE20 = "mllm5kadd", "mllm5kaddfull", "mllm5k", "mllm5kfull", "mllm"
EXTRACT = {"train_full": (ADD_F, "all"), "test_full": (TEST_F, "all"), "test_answer": (TEST_A, "answer")}
# runs (outputs/<LLM>/triviaqa/<run>)
RUN_R, REF_R, RUN_G, RUN_P = "mllm_r5k", "mllm_r", "mllm_g5k", "mllm_probes5k"
R_OV = [f"llm.preset={LLM}", f"cache_tag={VIEW_R}", f"train.run_name={RUN_R}"]
G_OV = [f"llm.preset={LLM}", f"cache_tag={VIEW_G}", f"train.run_name={RUN_G}", "graph.token_scope=answer"]
SAPLMA_SPEC = f"{RUN_P}/plus_probes:saplma"
SEEDS = [0, 1, 2, 3, 4]
RERUN_REASONS = ("crash", "nan", "oom")                   # STOP 4 rule: a rerun only for a technical failure, reason logged
LABEL_LINE = re.compile(r"hallucination=|label counts|^labels:|pos rate|pos_rate|label_counts", re.I)


class Refused(SystemExit):
    pass


def _no(msg):
    raise Refused(f"REFUSED (§32): {msg}")


def sha_ids(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def register() -> None:
    import src.plus.protocol as P
    P.FINAL_FILES[FSET] = FINAL
    P.FRESH_SET_DATASET[FSET] = DS


# ---------------------------------------------------------------- git, logs
def git_state(require_clean: bool = True) -> dict:
    from src.plus.e3 import git_state as g
    return g(require_clean)


def _git_show(path: str) -> bytes | None:
    r = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"HEAD:{path}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def _append_jsonl(f: Path, rec: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def build_log(step: str, **fields) -> dict:
    """One line per test-side step. Never a label, a label rate or a score (asserted)."""
    bad = [k for k in fields if re.search(r"label|auroc|score|pos_rate|halluc", k, re.I)]
    if bad:
        raise ValueError(f"build log must not hold {bad}")
    rec = {"time": _now(), "step": step, "job": os.environ.get("PBS_JOBID", "local"), "host": os.uname().nodename, **fields}
    _append_jsonl(BUILD_LOG, rec)
    return rec


def step_log(step: str, **fields) -> dict:
    rec = {"time": _now(), "step": step, "job": os.environ.get("PBS_JOBID", "local"), "host": os.uname().nodename, **fields}
    _append_jsonl(STEPS, rec)
    return rec


def access_lines() -> int:
    return sum(1 for l in open(ACCESS_LOG, encoding="utf-8") if l.strip()) if ACCESS_LOG.exists() else 0


@contextlib.contextmanager
def label_silence():
    """Drop every log record that states labels or label rates (generate.py: 'labels: hallucination=... fact=...', split
    label counts), from the cache's log file AND the job log, for every logger created while this is active."""
    import src.utils.logging_utils as LU
    orig = LU.get_logger

    class _F(logging.Filter):
        def filter(self, r):
            return not LABEL_LINE.search(str(r.getMessage()))

    def get_logger(name, log_file=None):
        lg = orig(name, log_file)
        if not any(isinstance(f, _F) for f in lg.filters):
            lg.addFilter(_F())
        return lg
    LU.get_logger = get_logger
    try:
        yield
    finally:
        LU.get_logger = orig


def cfg_of(tag: str, extra: list[str] | None = None) -> dict:
    from src.utils.config import load_config
    return load_config(str(PROJECT_ROOT / CFG), DS, GEN_OV + [f"cache_tag={tag}"] + list(extra or []))


def cdir(tag: str) -> Path:
    from src.utils.config import dataset_cache_dir
    return dataset_cache_dir(cfg_of(tag))


def run_path(run: str) -> Path:
    return PROJECT_ROOT / "outputs" / LLM / DS / run


# ---------------------------------------------------------------- §32.1: the test ids
def rc_records(root: Path) -> list[dict]:
    """Every question of the four rc files (§32.1), WITHOUT the loader's text de-duplication (de-duplication is done below,
    by normalised text, first by id), with the loader's record format and gold answers (src.data.loaders.load_triviaqa)."""
    from src.data.loaders import _record
    out = []
    for rel in RC_FILES:
        with open(Path(root) / rel, encoding="utf-8") as f:
            data = json.load(f)["Data"]
        for d in data:
            a = d["Answer"]
            out.append(_record(d["QuestionId"], DS, d["Question"].strip(),
                               [a.get("Value", "")] + list(a.get("Aliases", [])) + list(a.get("NormalizedAliases", []))))
    return out


def _id_lists(obj: dict) -> list[str]:
    out = []
    if isinstance(obj.get("ids"), list):
        out += obj["ids"]
    if isinstance(obj.get("blocks"), dict):
        for v in obj["blocks"].values():
            out += list(v)
    for k in ("train", "val", "test"):
        if isinstance(obj.get(k), list):
            out += obj[k]
    return [str(i) for i in out]


def _verified(f: Path, obj: dict) -> list[str]:
    ids = _id_lists(obj)
    if "ids_sha256" in obj:
        ok = obj["ids_sha256"] in (sha_ids(obj.get("ids", [])), sha_ids(sorted(ids)), sha_ids(sorted(set(ids))))
        if not ok:
            raise ValueError(f"{f}: its ids do not match its ids_sha256 (edited?)")
    return ids


def _own(name: str) -> bool:
    """E1's own artefacts (test caches / question pool): never part of the exclusion set (so --check after the build works)."""
    return name.endswith("_" + FSET)


def _mf():
    if str(PROJECT_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import make_fresh_pools
    return make_fresh_pools


def exclusion_sources(root: Path = PROJECT_ROOT) -> tuple[dict, dict]:
    """{source: ids}, {source: normalised question texts}. Ids and question texts ONLY are kept; for sealed id lists and
    sealed caches nothing else is read into memory beyond each line's parse, and nothing is printed (§32.1)."""
    MF = _mf()
    ids, texts = {}, {}
    for f in sorted((root / "docs" / "fresh_test_ids").glob("triviaqa*.json")):
        if f.name == SEAL.name:
            continue
        ids[f"docs/fresh_test_ids/{f.name}"] = _verified(f, json.loads(f.read_text()))
    for f in sorted((root / "data" / "plus").glob("triviaqa*_ids.json")):
        ids[f"data/plus/{f.name}"] = _verified(f, json.loads(f.read_text()))
    for p in sorted((root / "data" / "processed").glob("triviaqa*/questions.jsonl")):
        if _own(p.parent.name):
            continue
        i, t = [], []
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    i.append(str(r["id"])); t.append(MF.norm_q(r["question"]))
        ids[f"data/processed/{p.parent.name}"], texts[f"data/processed/{p.parent.name}"] = i, t
    for d in sorted((root / "cache").glob("*/triviaqa")):
        if _own(d.parent.name):
            continue
        g, s = d / "generations.jsonl", d / "split.json"
        if g.exists():
            i, t = [], []
            with open(g, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        i.append(str(r["id"])); t.append(MF.norm_q(r["question"]))
            ids[f"cache/{d.parent.name}/generations"], texts[f"cache/{d.parent.name}/generations"] = i, t
        if s.exists():
            ids[f"cache/{d.parent.name}/split"] = _id_lists(json.loads(s.read_text()))
    return ids, texts


def _source_text_ids(src_ids: dict, src_texts: dict) -> set:
    """Ids whose question text is stored in a source (processed pools, cache generations)."""
    return {i for k, t in src_texts.items() for i in src_ids[k][: len(t)]}


def text_coverage(root: Path = PROJECT_ROOT, raw_root: Path | None = None) -> dict:
    """How the §32.1 exclusion by normalised text is fed (no draw): excluded ids, how many have a text in the rc files or in a
    stored question text, and how many have none (those can be excluded by id only)."""
    MF = _mf()
    if raw_root is None:
        from src.utils.config import load_config
        raw_root = Path(load_config(None, DS)["paths"]["raw_data_root"])
    src_ids, src_texts = exclusion_sources(root)
    excl = set().union(*src_ids.values())
    rc = {r["id"] for r in rc_records(raw_root)}
    st = _source_text_ids(src_ids, src_texts)
    return {"n_excluded": len(excl), "with_rc_text": len(excl & rc), "with_stored_text_only": len((excl - rc) & st),
            "without_any_text": len(excl - rc - st), "n_stored_texts": len({x for t in src_texts.values() for x in t})}


def derive(root: Path = PROJECT_ROOT, raw_root: Path | None = None) -> dict:
    MF = _mf()
    if raw_root is None:
        from src.utils.config import load_config
        raw_root = Path(load_config(None, DS)["paths"]["raw_data_root"])
    src_ids, src_texts = exclusion_sources(root)
    excl = set().union(*src_ids.values()) if src_ids else set()
    recs = rc_records(raw_root)
    first = {}
    for r in recs:                                   # same id in the web and wikipedia files: keep the first
        first.setdefault(r["id"], r)
    text = {i: MF.norm_q(r["question"]) for i, r in first.items()}
    bad_q = {text[i] for i in excl if i in text}
    for t in src_texts.values():
        bad_q |= set(t)
    cand, seen = [], set()
    for i in sorted(first):
        q = text[i]
        if i in excl or q in bad_q or q in seen:
            continue
        seen.add(q)
        cand.append(first[i])
    if len(cand) < N_TEST:
        _no(f"only {len(cand)} candidates remain after the exclusions (< {N_TEST}); no fallback")
    drawn = MF.draw(DS, cand, N_TEST, SEED)
    ids = sorted(r["id"] for r in drawn)
    assert len(set(ids)) == N_TEST and not set(ids) & excl and not {text[i] for i in ids} & bad_q
    return {"ids": ids, "excl": excl, "n_cand": len(cand), "why": {k: len(v) for k, v in src_ids.items()},
            "n_rc_records": len(recs), "n_rc_ids": len(first), "n_excl_texts": len(bad_q),
            "n_excl_without_text": len(excl - set(text) - _source_text_ids(src_ids, src_texts))}


def seal_record(d: dict, today: str | None = None) -> dict:
    return {"dataset": DS, "fresh_set": FSET, "purpose": "§32 E1: SEALED TriviaQA test (1,000), scored once per method",
            "created": today or dt.date.today().isoformat(), "seed": SEED, "n": N_TEST, "source_files": RC_FILES,
            "ids_sha256": sha_ids(d["ids"]), "excluded_ids_sha256": sha_ids(sorted(d["excl"])), "n_excluded": len(d["excl"]),
            "n_candidates": d["n_cand"], "excluded_sources": d["why"], "n_excluded_texts": d["n_excl_texts"],
            "n_excluded_ids_without_text": d["n_excl_without_text"], "n_rc_records": d["n_rc_records"],
            "n_rc_unique_ids": d["n_rc_ids"], "ids": d["ids"]}


def ids_cmd(check: bool = False, expect: str | None = None, root: Path = PROJECT_ROOT, raw_root: Path | None = None) -> dict:
    d = derive(root, raw_root)
    rec = seal_record(d)
    txt = "\n".join(d["ids"]) + "\n"
    if check:
        old = json.loads(SEAL.read_text())
        ok = (old["ids"] == rec["ids"] and old["ids_sha256"] == rec["ids_sha256"] == sha_ids(old["ids"])
              and IDS_TXT.read_text() == txt and (expect is None or old["ids_sha256"].startswith(expect)))
        out = {"matches": ok, "ids_sha256_16": old["ids_sha256"][:16], "ids_txt_sha256": sha_file(IDS_TXT),
               "excluded_set_same": old["excluded_ids_sha256"] == rec["excluded_ids_sha256"],
               "n_candidates_now": rec["n_candidates"], "n_candidates_written": old["n_candidates"]}
        build_log("ids_check", **out)
        print(json.dumps(out))
        if not ok:
            raise SystemExit("triviaqa_e1 does NOT match a re-derivation")
        return out
    if SEAL.exists() or IDS_TXT.exists():
        _no(f"{SEAL.name} / {IDS_TXT.name} exist: drawn once, never redrawn (use --check)")
    SEAL.write_text(json.dumps(rec, indent=1) + "\n")
    IDS_TXT.write_text(txt)
    out = {"n": N_TEST, "ids_sha256": rec["ids_sha256"], "ids_txt_sha256": sha_file(IDS_TXT), "seed": SEED,
           "excluded_ids_sha256": rec["excluded_ids_sha256"], "n_excluded": rec["n_excluded"], "n_candidates": rec["n_candidates"],
           "seal_json_sha256": sha_file(SEAL), "commit": git_state(False)["commit"]}
    build_log("ids", **out)
    print(json.dumps(out, indent=1))
    return out


def seal() -> dict:
    import src.plus.protocol as P
    register()
    if not SEAL.exists() or not IDS_TXT.exists():
        _no(f"{SEAL.name} / {IDS_TXT.name} do not exist: run `python -m src.plus.e1 ids` first (step 1)")
    return P.seal_record(DS, FSET)            # verifies ids against ids_sha256; reads NO answer, label or feature


def require_amendment() -> dict:
    """§32.1a must be committed with both hashes, and the two seal files committed unchanged, before any later step."""
    rec = seal()
    fsha = sha_file(IDS_TXT)
    plan = (_git_show(PLAN) or b"").decode("utf-8", "replace")
    need = [f"triviaqa_e1_ids.txt sha256 = {fsha}", f"ids_sha256 = {rec['ids_sha256']}"]
    miss = [n for n in need if n not in plan]
    if miss:
        _no(f"the §32.1a amendment is not committed at HEAD with {miss}")
    for p in (SEAL, IDS_TXT):
        if _git_show(str(p.relative_to(PROJECT_ROOT))) != p.read_bytes():
            _no(f"{p.relative_to(PROJECT_ROOT)} is not committed unchanged at HEAD")
    if IDS_TXT.read_text() != "\n".join(rec["ids"]) + "\n":
        _no("triviaqa_e1_ids.txt differs from triviaqa_e1.json")
    return rec


# ---------------------------------------------------------------- disk gate (§32.3, §32.3a)
def disk_free_gb(where: Path | None = None) -> float:
    w = Path(where or PROJECT_ROOT / "cache")
    while not w.exists():
        w = w.parent
    return shutil.disk_usage(w).free / 1e9


def disk_gate(est_gb: float, what: str, extraction: bool) -> dict:
    free = disk_free_gb()
    need = max(1.1 * est_gb, est_gb + MIN_FREE_GB) if extraction else max(1.1 * est_gb, 1.0)
    rec = {"estimate_gb": round(est_gb, 3), "need_free_gb": round(need, 3), "free_gb": round(free, 3)}
    if free < need:
        _no(f"{what}: {free:.1f} GB free < {need:.1f} GB needed (estimate {est_gb:.2f} GB; §32.3 gate / min_free_disk_gb 10)")
    return rec


def extract_estimate_gb(tag: str, scope: str) -> dict:
    """The extractor's own estimate (src.features.extract: stored tokens x L x (D x 2 B + k x 5 B)), on the CPU with the
    tokenizer only, and the §32.3 / §32.3a rate; the gate uses the larger (§32.3a.1). Reads questions and answers only."""
    from src.features.extract import build_sequences, stored_tokens
    from src.utils.config import setup_hf_env
    cfg = cfg_of(tag, [f"features.store_scope={scope}"])
    setup_hf_env(cfg)
    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["llm"]["repo_id"])
    mc = AutoConfig.from_pretrained(cfg["llm"]["repo_id"])
    with open(cdir(tag) / "generations.jsonl", encoding="utf-8") as f:
        rows = [{"id": r["id"], "question": r["question"], "answer": r["answer"], "context": r.get("context")}
                for r in map(json.loads, filter(str.strip, f))]
    n_tok = sum(stored_tokens(len(s[1]), s[2], scope) for s in build_sequences(tok, cfg, rows))
    import torch
    item = getattr(torch, cfg["features"]["store_dtype"]).itemsize
    est = n_tok * mc.num_hidden_layers * (mc.hidden_size * item + cfg["features"]["top_k"] * 5) / 1e9
    rate = len(rows) * RATE_GB[scope] / 1000
    return {"n": len(rows), "tokens": n_tok, "extractor_estimate_gb": round(est, 3), "rate_estimate_gb": round(rate, 3),
            "estimate_gb": max(est, rate)}


# ---------------------------------------------------------------- invocation records
def _runmod(mod: str) -> None:            # module-level so the tests can replace the real modules
    runpy.run_module(mod, run_name="__main__", alter_sys=True)


def _invoke(mod: str, argv: list[str], meta: dict, record) -> dict:
    """Run one module in this process; record commit, start / end, wall time, peak GPU memory, status (never a result)."""
    sys.argv = [mod] + list(argv)
    rec = {**meta, "module": mod, "argv": list(argv), "start": _now(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    status, err, t0 = "ok", None, time.time()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass
    try:
        _runmod(mod)
    except SystemExit as e:
        if e.code not in (None, 0):
            status, err = "failed", f"SystemExit({str(e.code)[:300]!r})"
            raise
    except BaseException as e:  # noqa: BLE001
        status, err = "failed", f"{type(e).__name__}: {e}"[:500]
        raise
    finally:
        rec.update({"end": _now(), "wall_s": round(time.time() - t0, 1), "status": status})
        if err:
            rec["error"] = err
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                rec.update({"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "device": torch.cuda.get_device_name(0)})
        except Exception:  # noqa: BLE001
            pass
        record(rec)
    return rec


def _gpu_meta(gs: dict) -> dict:
    return {**gs, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


# ---------------------------------------------------------------- §32.2 the test questions and answers
def test_questions(raw_root: Path | None = None) -> dict:
    """data/processed/triviaqa__mllm5k_e1/questions.jsonl (the 1,000 records, read BY ID, in id order; no require_unsealed,
    nothing printed but n) and split.json (all test, no label field) of both test caches."""
    from src.utils.config import load_config, processed_file
    rec = require_amendment()
    gs = git_state(True)
    if raw_root is None:
        raw_root = Path(load_config(None, DS)["paths"]["raw_data_root"])
    first = {}
    for r in rc_records(raw_root):
        first.setdefault(r["id"], r)
    miss = [i for i in rec["ids"] if i not in first]
    if miss:
        _no(f"{len(miss)} test ids are not in the rc files")
    text = "".join(json.dumps(first[i], ensure_ascii=False) + "\n" for i in rec["ids"])
    qf = processed_file(cfg_of(TEST_A))
    if qf.exists() and qf.read_text(encoding="utf-8") != text:
        _no(f"{qf} exists with other content")
    qf.parent.mkdir(parents=True, exist_ok=True)
    if not qf.exists():
        qf.write_text(text, encoding="utf-8")
    split = {"train": [], "val": [], "test": list(rec["ids"]),
             "e1": {"ids_sha256": rec["ids_sha256"], "note": "§32: all 1,000 are test; no label field (labels are never read)"}}
    for tag in (TEST_A, TEST_F):
        f = cdir(tag) / "split.json"
        if f.exists():
            if json.loads(f.read_text()) != split:
                _no(f"{f} exists with other content")
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(split, indent=1) + "\n")
    out = build_log("test_questions", n=len(rec["ids"]), commit=gs["commit"], questions_sha256=sha_file(qf),
                    questions_file=str(qf.relative_to(PROJECT_ROOT)), split_sha256=sha_file(cdir(TEST_A) / "split.json"))
    print(f"[e1] test_questions: n = {out['n']}")
    return out


def answers_summary(gpath: Path) -> dict:
    """n and the number of empty answers. Reads the 'id' and 'answer' fields only."""
    n, empty, ids = 0, 0, set()
    with open(gpath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["id"] in ids:
                    continue
                ids.add(r["id"]); n += 1
                empty += int(not str(r.get("answer") or "").strip())
    return {"n": n, "n_empty": empty, "ids_sha256": sha_ids(sorted(ids))}


def test_gen() -> dict:
    rec = require_amendment()
    gs = git_state(True)
    from src.utils.config import processed_file
    qf = processed_file(cfg_of(TEST_A))
    if not qf.exists() or not (cdir(TEST_A) / "split.json").exists():
        _no("run test_questions first")
    gpath = cdir(TEST_A) / "generations.jsonl"
    if gpath.exists() and answers_summary(gpath)["n"] >= N_TEST:
        _no(f"{gpath} is complete: the test answers are generated once")
    dg = disk_gate(0.01, "test_gen", extraction=False)
    argv = ["--dataset", DS, "--config", CFG, "--override", *GEN_OV, f"cache_tag={TEST_A}"]
    with label_silence():
        r = _invoke("src.features.generate", argv, {"stage": "test_gen", **_gpu_meta(gs)},
                    lambda x: build_log("test_gen_run", **{k: v for k, v in x.items() if k != "argv"}))
    s = answers_summary(gpath)
    if s["ids_sha256"] != rec["ids_sha256"]:
        _no("the generated ids are not the sealed ids")
    out = build_log("test_gen", n=s["n"], n_empty=s["n_empty"], generations_sha256=sha_file(gpath), commit=gs["commit"],
                    wall_s=r["wall_s"], disk=dg, overrides=GEN_OV)
    print(f"[e1] test_gen: n = {s['n']}, empty answers = {s['n_empty']}")
    return out


def _copy_once(src: Path, dst: Path) -> str:
    if dst.exists():
        if sha_file(dst) != sha_file(src):
            _no(f"{dst} exists and differs from {src}")
        return sha_file(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return sha_file(dst)


def copy_test_full() -> dict:
    """The full-sequence test cache gets the same answers (byte copy): no regeneration."""
    require_amendment()
    g = _copy_once(cdir(TEST_A) / "generations.jsonl", cdir(TEST_F) / "generations.jsonl")
    s = sha_file(cdir(TEST_F) / "split.json")
    return build_log("test_full_copy", generations_sha256=g, split_sha256=s)


def train_full_prep() -> dict:
    """cache __mllm5kaddfull: generations.jsonl and split.json of the 3,800 §22 add questions, byte copies (§32.3)."""
    require_amendment()
    gs = git_state(True)
    g = _copy_once(cdir(ADD) / "generations.jsonl", cdir(ADD_F) / "generations.jsonl")
    s = _copy_once(cdir(ADD) / "split.json", cdir(ADD_F) / "split.json")
    return step_log("train_full_prep", commit=gs["commit"], generations_sha256=g, split_sha256=s, source=str(cdir(ADD)))


def extract(which: str) -> dict:
    if which not in EXTRACT:
        _no(f"extract {which} (train_full | test_full | test_answer)")
    tag, scope = EXTRACT[which]
    require_amendment()
    gs = git_state(True)
    test = which.startswith("test")
    if test and which == "test_full" and not (cdir(TEST_F) / "generations.jsonl").exists():
        copy_test_full()
    if not test and not (cdir(ADD_F) / "generations.jsonl").exists():
        train_full_prep()
    idx = cdir(tag) / "index.json"
    if idx.exists():
        _no(f"{idx} exists: {which} was extracted already")
    est = extract_estimate_gb(tag, scope)
    dg = disk_gate(est["estimate_gb"], f"extract {which}", extraction=True)
    argv = ["--dataset", DS, "--config", CFG, "--override", *GEN_OV, f"cache_tag={tag}", f"features.store_scope={scope}"]
    log = (lambda x: build_log(f"extract_{which}_run", **{k: v for k, v in x.items() if k != "argv"})) if test else \
          (lambda x: step_log(f"extract_{which}_run", **x))
    with label_silence():
        r = _invoke("src.features.extract", argv, {"stage": f"extract_{which}", **_gpu_meta(gs)}, log)
    ix = json.loads(idx.read_text())
    n = ix["n"]
    if n != est["n"] or ix["store_scope"] != scope:
        _no(f"{idx}: n {n}, store_scope {ix['store_scope']} (want {est['n']}, {scope})")
    du = int(subprocess.run(["du", "-sB1", str(cdir(tag) / "features")], capture_output=True, text=True).stdout.split()[0])
    fields = dict(n=n, store_scope=scope, cache=str(cdir(tag).relative_to(PROJECT_ROOT)), du_bytes=du, estimate=est, disk=dg,
                  wall_s=r["wall_s"], s_per_answer=round(r["wall_s"] / max(n, 1), 4), commit=gs["commit"], overrides=GEN_OV)
    out = build_log(f"extract_{which}", **fields) if test else step_log(f"extract_{which}", **fields)
    print(f"[e1] extract {which}: n = {n}, du {du / 1e9:.2f} GB, {r['wall_s']:.0f} s")
    return out


def test_pooled() -> dict:
    """Pooled hidden states + signals of the answer-only test cache (as §22 plus_feats; SAPLMA reads pooled states)."""
    require_amendment()
    gs = git_state(True)
    if not (cdir(TEST_A) / "index.json").exists():
        _no("extract test_answer first")
    if (cdir(TEST_A) / "plus" / "signals.json").exists():
        _no("the test cache's plus/ files exist")
    dg = disk_gate(N_TEST * 32 * 4096 * 2 * 2 / 1e9, "test_pooled", extraction=False)
    argv = ["--dataset", DS, "--config", CFG, "--override", *GEN_OV, f"cache_tag={TEST_A}", "features.store_scope=answer"]
    with label_silence():
        r = _invoke("src.plus.pool_features", argv, {"stage": "test_pooled", **_gpu_meta(gs)},
                    lambda x: build_log("test_pooled_run", **{k: v for k, v in x.items() if k != "argv"}))
    p = cdir(TEST_A) / "plus"
    return build_log("test_pooled", files={f.name: sha_file(f) for f in sorted(p.iterdir()) if f.is_file()}, disk=dg,
                     wall_s=r["wall_s"], commit=gs["commit"])


def check_compact(limit: int | None = None) -> dict:
    """§32.3: compact_record(full test record) equals the answer-only test record for EVERY test answer (every tensor and the
    positions; the 'label' field is not compared and not read). Any difference -> stop."""
    import io

    import torch

    from src.features.extract import compact_record
    rec = require_amendment()
    ids = rec["ids"][:limit]
    fa, ff = cdir(TEST_A) / "features", cdir(TEST_F) / "features"
    bad, t0 = [], time.time()
    for i in ids:
        full = torch.load(ff / f"{i}.pt", map_location="cpu", weights_only=True)
        buf = io.BytesIO(); torch.save(compact_record(full), buf); buf.seek(0)
        c = torch.load(buf, map_location="cpu", weights_only=True)
        a = torch.load(fa / f"{i}.pt", map_location="cpu", weights_only=True)
        keys = (set(c) | set(a)) - {"label"}
        same = all(k in c and k in a and (torch.equal(c[k], a[k]) if torch.is_tensor(c[k]) else c[k] == a[k]) for k in keys)
        if not same:
            bad.append(i)
    res = "PASS" if not bad else "FAIL"
    out = build_log("check_compact", n_checked=len(ids), n_differ=len(bad), result=res, wall_s=round(time.time() - t0, 1),
                    complete=limit is None)
    print(f"[e1] check_compact: {len(ids)} checked, {len(bad)} differ -> {res}")
    if bad:
        raise SystemExit("§32.3: the full-sequence and answer-only test records differ: STOP")
    return out


# ---------------------------------------------------------------- §32.3 / §32.4 the 5k R view and R-5k
def build_r_view(cache_root: Path | None = None) -> Path:
    """cache __mllm5kfull: train = the §22 5k training set, val = the §20 val 300, every record FULL-sequence: the §20 FULL
    records (1,500) and the new __mllm5kaddfull records (3,800), symlinked; generations, index (labels as generated), split."""
    def d(tag):
        x = cdir(tag)
        return x if cache_root is None else Path(cache_root) / x.parent.name / x.name
    src, add, v5k, out = d(BASE20), d(ADD_F), d(VIEW_G), d(VIEW_R)
    if (out / "split.json").exists():
        _no(f"{out}/split.json exists: the view is built once")
    s20, sa, s5k = (json.loads((x / "split.json").read_text()) for x in (src, add, v5k))
    train, val = sorted(s5k["train"]), list(s5k["val"])
    if train != sorted(list(s20["train"]) + list(sa["train"])) or sorted(val) != sorted(s20["val"]) or s5k["test"] or s20["test"]:
        _no("the 5k view's split is not §20 train + the 3,800 / §20 val")
    i20, ia = json.loads((src / "index.json").read_text()), json.loads((add / "index.json").read_text())
    if i20.get("store_scope") != "all" or ia.get("store_scope") != "all" or i20.get("llm") != ia.get("llm") or ia.get("n") != len(sa["train"]):
        _no("both caches must hold FULL-sequence records of the same LLM (and __mllm5kaddfull all 3,800)")
    ex = {**{e["id"]: (src, e) for e in i20["examples"]}, **{e["id"]: (add, e) for e in ia["examples"]}}
    ids = train + val
    miss = [i for i in ids if i not in ex or not (ex[i][0] / "features" / ex[i][1]["file"]).exists()]
    if miss:
        _no(f"{len(miss)} view ids have no FULL record (e.g. {miss[:3]})")
    from src.plus.mllm5k import _gens
    g20, ga = _gens(src / "generations.jsonl"), _gens(add / "generations.jsonl")
    tmp = out.parent / (out.name + ".building")
    if tmp.is_symlink():
        _no(f"{tmp} is a symlink")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "features").mkdir(parents=True)
    for i in ids:
        (tmp / "features" / f"{i}.pt").symlink_to((ex[i][0] / "features" / ex[i][1]["file"]).resolve())
    gens = {i: (ga if ex[i][0] == add else g20)[i] for i in ids}
    lab = {i: int(ex[i][1]["label"]) for i in ids}
    if any(int(gens[i]["label"]) != lab[i] for i in ids):
        _no("index and generation labels differ")
    with open(tmp / "generations.jsonl", "w", encoding="utf-8") as fh:
        for i in ids:
            fh.write(json.dumps(gens[i], ensure_ascii=False) + "\n")
    (tmp / "index.json").write_text(json.dumps({**{k: v for k, v in i20.items() if k != "examples"}, "n": len(ids),
                                                "store_scope": "all", "e1_view": {"full_from": [str(src), str(add)]},
                                                "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]}, indent=1) + "\n")
    (tmp / "split.json").write_text(json.dumps({"train": train, "val": val, "test": [],
                                                "label_counts": {k: {"hallucination": sum(lab[i] for i in v), "fact": sum(1 - lab[i] for i in v)}
                                                                 for k, v in (("train", train), ("val", val), ("test", []))},
                                                "e1": {"train_sha256": sha_ids(train), "val_sha256": sha_ids(sorted(val)),
                                                       "same_split_as": str(v5k)}}, indent=1) + "\n")
    if out.exists():
        _no(f"{out} exists without split.json: remove it by hand")
    tmp.rename(out)
    return out


def view() -> dict:
    require_amendment()
    gs = git_state(True)
    out = build_r_view()
    return step_log("view", commit=gs["commit"], view=str(out.relative_to(PROJECT_ROOT)),
                    split_sha256=sha_file(out / "split.json"), index_sha256=sha_file(out / "index.json"))


def guard_config(overrides: list[str], ref_run: str, allowed: set[str], outputs: Path | None = None) -> dict:
    """Resolved config == the reference run's seed0/config.json except the allowed keys (inert: other presets' catalogue
    entries absent from the reference; the §31 switches absent from the reference and OFF)."""
    from src.plus.e3 import NEW_KEYS, _flat
    from src.utils.config import load_config
    cfg = load_config(str(PROJECT_ROOT / CFG), DS, overrides)
    ref = json.loads((Path(outputs or PROJECT_ROOT / "outputs") / LLM / DS / ref_run / "seed0" / "config.json").read_text())
    a, b = _flat(cfg), _flat(ref)

    def inert(k):
        return (k.startswith("llm_presets.") and k.split(".")[1] != LLM and k not in b) or \
               (k in NEW_KEYS and k not in b and a.get(k) is False)
    diff = {k: (b.get(k), a.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in allowed and not inert(k)}
    if diff:
        _no(f"config differs from {ref_run} beyond {sorted(allowed)}: {diff}")
    if cfg["train"]["seeds"] != SEEDS:
        _no(f"seeds {cfg['train']['seeds']}")
    return cfg


def guard_r5k(outputs: Path | None = None) -> dict:
    cfg = guard_config(R_OV, REF_R, {"cache_tag", "train.run_name"}, outputs)
    if cfg["graph"]["token_scope"] != "all" or cfg["cache_tag"] != VIEW_R:
        _no("R-5k must read the full-sequence view (graph.token_scope=all)")
    return cfg


def _resources(run: str, stage: str) -> Path:
    return run_path(run) / f"resources_{stage}.json"


def r5k(stage: str, rerun_seed: int | None = None, reason: str | None = None) -> None:
    from src.plus.e3 import append_record, seeds_done
    require_amendment()
    cfg = guard_r5k()
    gs = git_state(True)
    v = cdir(VIEW_R) / "split.json"
    if stage == "guard":
        print(f"[e1] r5k guard OK (= {REF_R} except cache_tag, run name); view {'exists' if v.exists() else 'NOT built'}")
        return
    if not v.exists():
        _no("build the view first")
    if FINAL.exists():
        _no(f"{FINAL.name} exists: R-5k is frozen")
    d = run_path(RUN_R)
    meta = {"run": RUN_R, **_gpu_meta(gs), "job": os.environ.get("PBS_JOBID", "local"), "host": os.uname().nodename}
    if stage == "train":
        dg = disk_gate(0.05, "r5k train", extraction=False)
        prev = json.loads(_resources(RUN_R, "train").read_text())["invocations"] if _resources(RUN_R, "train").exists() else []
        if rerun_seed is not None:
            if not reason or reason.split(":")[0].strip().lower() not in RERUN_REASONS:
                _no(f"a rerun needs --reason '<{'|'.join(RERUN_REASONS)}>: <what happened>' (technical failures only)")
            sd = d / f"seed{rerun_seed}"
            if sd.exists():
                k = 1
                while (d / f"seed{rerun_seed}.rerun{k}").exists():
                    k += 1
                sd.rename(d / f"seed{rerun_seed}.rerun{k}")
            step_log("r5k_rerun", seed=rerun_seed, reason=reason, commit=gs["commit"])
        for s in SEEDS:
            if s in seeds_done(d):
                print(f"[e1] r5k seed {s}: done; skipped", flush=True)
                continue
            failed = [r for r in prev if r.get("seed") == s and r.get("status") != "ok"]
            if failed and rerun_seed != s:
                _no(f"seed {s} failed before ({failed[-1].get('error')}): rerun only with --rerun-seed {s} --reason '<crash|nan|oom>: ...'")
            d.mkdir(parents=True, exist_ok=True)
            _invoke("src.train", ["--dataset", DS, "--config", CFG, "--override", *R_OV, "--seed", str(s)],
                    {**meta, "stage": "train", "seed": s, "overrides": R_OV, "disk": dg, **({"rerun_reason": reason} if rerun_seed == s else {})},
                    lambda x: append_record(_resources(RUN_R, "train"), x))
    elif stage == "eval_val":
        if seeds_done(d) != SEEDS:
            _no(f"seeds done {seeds_done(d)}")
        _invoke("src.evaluate", ["--dataset", DS, "--config", CFG, "--override", *R_OV, "--splits", "val"],
                {**meta, "stage": "eval_val", "seed": None, "overrides": R_OV}, lambda x: append_record(_resources(RUN_R, "eval_val"), x))
    else:
        _no(f"r5k {stage}")


# ---------------------------------------------------------------- §32.4 freeze
def frozen_files() -> dict:
    f = {}
    for run in (RUN_R, RUN_G):
        for s in SEEDS:
            for name in ("best.pt", "config.json"):
                f[f"outputs/{LLM}/{DS}/{run}/seed{s}/{name}"] = None
    for name in ("models.pt", "val_predictions.csv", "summary_val.json"):
        f[f"outputs/{LLM}/{DS}/{RUN_P}/plus_probes/{name}"] = None
    f[f"outputs/{LLM}/{DS}/{RUN_R}/eval/{DS}/summary_val.json"] = None
    for p in ("src/plus/e1.py", "src/plus/e1_eff.py", "scripts/e1_table.py", "docs/fresh_test_ids/triviaqa_e1.json",
              "docs/fresh_test_ids/triviaqa_e1_ids.txt"):
        f[p] = None
    return f


def freeze() -> Path:
    rec = require_amendment()
    gs = git_state(True)
    if FINAL.exists():
        _no(f"{FINAL} exists: frozen once")
    files = frozen_files()
    miss = [p for p in files if not (PROJECT_ROOT / p).exists()]
    if miss:
        _no(f"missing {miss}")
    files = {p: sha_file(PROJECT_ROOT / p) for p in files}
    L = [f"# §32 E1 final configuration (frozen {_now()}, commit {gs['commit'][:12]}); nothing below changes after this file",
         "", "Methods scored once each on triviaqa_e1 (§32.5): GLEAN-5k (`mllm_g5k`, existing), R-5k (`mllm_r5k`, new),",
         "SAPLMA-5k (`mllm_probes5k/plus_probes:saplma`, existing). All seeds 0-4; checkpoint per seed = best validation AUROC.",
         "", "**The R-5k validation results affect no decision (§32.1a).** A rerun was allowed only for a technical failure",
         "(crash, NaN, OOM), with the reason logged; reruns: " + ((", ".join(
             f"seed {r['seed']} ({r['reason']})" for r in map(json.loads, open(STEPS)) if r.get("step") == "r5k_rerun")
             if STEPS.exists() else "") or "none") + ".",
         "", "| file | sha256 |", "|---|---|"] + [f"| {p} | `{h}` |" for p, h in files.items()] + [
         "", f"Test ids: triviaqa_e1.json ids_sha256 `{rec['ids_sha256']}`.", "", f"UNSEAL triviaqa_e1 {rec['ids_sha256'][:16]}"]
    FINAL.write_text("\n".join(L) + "\n")
    step_log("freeze", commit=gs["commit"], final_sha256=sha_file(FINAL))
    print(f"[e1] wrote {FINAL.relative_to(PROJECT_ROOT)} ({len(files)} files); commit it before `score`")
    return FINAL


def require_frozen() -> dict:
    if not FINAL.exists():
        _no(f"{FINAL.name} missing")
    if _git_show(str(FINAL.relative_to(PROJECT_ROOT))) != FINAL.read_bytes():
        _no(f"{FINAL.name} is not committed unchanged at HEAD")
    want = dict(re.findall(r"^\| (\S+) \| `([0-9a-f]{64})` \|$", FINAL.read_text(), re.M))
    if set(want) != set(frozen_files()):
        _no("the frozen file list differs from this code's list")
    bad = [p for p, h in want.items() if sha_file(PROJECT_ROOT / p) != h]
    if bad:
        _no(f"files changed since the freeze: {bad}")
    return want


# ---------------------------------------------------------------- §32.6 du, §32.3a manifest and deletion of the training records
def du_train() -> dict:
    f = cdir(ADD_F) / "features"
    du = int(subprocess.run(["du", "-sB1", str(f)], capture_output=True, text=True).stdout.split()[0])
    n = len(list(f.glob("*.pt")))
    du20 = int(subprocess.run(["du", "-sB1", str(cdir(BASE20) / "features")], capture_output=True, text=True).stdout.split()[0])
    return step_log("du_train", features=str(f.relative_to(PROJECT_ROOT)), n=n, du_bytes=du,
                    gb_per_1000=round(du / 1e9 / max(n, 1) * 1000, 3), du20_bytes=du20)


def manifest_train(today: str | None = None) -> Path:
    require_frozen()
    f = cdir(ADD_F) / "features"
    rows = []
    for p in sorted(f.iterdir()):
        if not p.is_file() or p.is_symlink():
            _no(f"{p} is not a regular file")
        rows.append((p.name, p.stat().st_size, sha_file(p)))
    today = today or dt.date.today().isoformat()
    tsv = PROJECT_ROOT / "docs" / f"e1_train_full_manifest_{today}.tsv"
    with open(tsv, "w") as fh:
        fh.write(f"# §32.3a: {f.relative_to(PROJECT_ROOT)} (full-sequence, 3,800), manifest written before deletion\n# file\tbytes\tsha256\n")
        for r in rows:
            fh.write("%s\t%d\t%s\n" % r)
    meta = {"folder": str(f.relative_to(PROJECT_ROOT)), "n_files": len(rows), "bytes": sum(r[1] for r in rows),
            "rows_sha256": hashlib.sha256("".join("%s\t%d\t%s\n" % r for r in rows).encode()).hexdigest(),
            "index_json_sha256": sha_file(cdir(ADD_F) / "index.json"), "generations_sha256": sha_file(cdir(ADD_F) / "generations.jsonl")}
    tsv.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    step_log("manifest_train", **meta, manifest=tsv.name)
    return tsv


def delete_train() -> dict:
    """§32.3a step 5: only after the freeze (committed), the §32.6 du record and the manifest."""
    require_frozen()
    steps = [json.loads(l) for l in open(STEPS)] if STEPS.exists() else []
    if not any(r["step"] == "du_train" for r in steps) or not any(r["step"] == "manifest_train" for r in steps):
        _no("du_train and manifest_train must be recorded first")
    f = cdir(ADD_F) / "features"
    m = [r for r in steps if r["step"] == "manifest_train"][-1]
    pts = sorted(p for p in f.glob("*.pt"))
    if len(pts) != m["n_files"]:
        _no("the folder changed since the manifest")
    for p in pts:
        p.unlink()
    return step_log("delete_train", n_deleted=len(pts), free_gb_after=round(disk_free_gb(), 2))


# ---------------------------------------------------------------- §32.5 scoring once
def score_jobs(fset: str = FSET) -> list[tuple[str, str, list[str]]]:
    """The three scoring calls. The rehearsal (fset = e1rehearse) runs exactly these, with only the fresh-set name changed."""
    base = ["--dataset", DS, "--config", CFG]
    return [("GLEAN-5k", "src.evaluate", base + ["--override", *G_OV, f"dataset.fresh_set={fset}", "--fresh"]),
            ("R-5k", "src.evaluate", base + ["--override", *R_OV, f"dataset.fresh_set={fset}", "--fresh"]),
            ("SAPLMA-5k", "src.plus.fresh_linear", base + ["--override", f"llm.preset={LLM}", f"cache_tag={VIEW_G}",
                                                           f"dataset.fresh_set={fset}", "--spec", SAPLMA_SPEC])]


def score_outputs(fset: str = FSET) -> dict:
    return {"GLEAN-5k": run_path(RUN_G) / "eval" / f"{DS}_{fset}" / "summary.json",
            "R-5k": run_path(RUN_R) / "eval" / f"{DS}_{fset}" / "summary.json",
            "SAPLMA-5k": run_path(RUN_P) / "plus_probes" / fset / "summary_test.json"}


def _build_steps() -> dict:
    out = {}
    if BUILD_LOG.exists():
        for r in map(json.loads, filter(str.strip, open(BUILD_LOG))):
            out[r["step"]] = r
    return out


def score_checks() -> dict:
    """Everything that can be checked BEFORE the seal is opened."""
    rec = require_amendment()
    require_frozen()
    from src.plus.protocol import unsealed
    if not unsealed(DS, FSET):
        _no("no UNSEAL line")
    done = [k for k, p in score_outputs().items() if p.exists() or p.parent.exists()]
    if done:
        _no(f"already scored (or started): {done}; each method is scored ONCE")
    b = _build_steps()
    need = ["test_gen", "extract_test_full", "extract_test_answer", "test_pooled", "check_compact"]
    miss = [s for s in need if s not in b]
    if miss:
        _no(f"test build steps missing: {miss}")
    if b["check_compact"]["result"] != "PASS" or not b["check_compact"].get("complete"):
        _no("check_compact did not PASS on every test answer")
    if sha_file(cdir(TEST_A) / "generations.jsonl") != b["test_gen"]["generations_sha256"]:
        _no("the test generations changed after test_gen")
    for tag, scope in ((TEST_A, "answer"), (TEST_F, "all")):
        ix = json.loads((cdir(tag) / "index.json").read_text())
        sp = json.loads((cdir(tag) / "split.json").read_text())
        if ix["n"] != N_TEST or ix["store_scope"] != scope or sorted(sp["test"]) != rec["ids"] or sp["train"] or sp["val"]:
            _no(f"test cache {tag} incomplete")
    guard_config(G_OV + [f"dataset.fresh_set={FSET}"], RUN_G, {"dataset.fresh_set"})
    guard_config(R_OV + [f"dataset.fresh_set={FSET}"], RUN_R, {"dataset.fresh_set"})
    reh = [r for r in (map(json.loads, open(STEPS)) if STEPS.exists() else []) if r.get("step") == "rehearse"]
    if not reh or reh[-1].get("result") != "PASS" or reh[-1].get("final_sha256") != sha_file(FINAL):
        _no("the scoring rehearsal (score --rehearse) has not PASSED on the frozen configuration")
    import src.plus.protocol as P
    if P.SEAL_DIR != SEAL_DIR:
        _no(f"protocol.SEAL_DIR is {P.SEAL_DIR}, not {SEAL_DIR}")
    n = access_lines()
    if n != ACCESS_BEFORE:
        _no(f"access_log.jsonl has {n} lines (want {ACCESS_BEFORE} before the single scoring step)")
    return {"access_before": n}


def score(dry: bool = False) -> dict:
    register()
    chk = score_checks()
    gs = git_state(True)
    if dry:
        print("[e1] score --dry: every check passed; nothing opened:", json.dumps(chk))
        return chk
    n0, res = chk["access_before"], {}
    for k, (name, mod, argv) in enumerate(score_jobs()):
        r = _invoke(mod, argv, {"stage": "score", "method": name, **_gpu_meta(gs)},
                    lambda x, name=name: build_log(f"score_{name}", **{kk: v for kk, v in x.items() if kk != "argv"}))
        n = access_lines()
        last = json.loads(open(ACCESS_LOG).read().strip().splitlines()[-1])
        if n != n0 + k + 1 or last.get("fresh_set") != FSET:
            raise SystemExit(f"[e1] access log after {name}: {n} lines (want {n0 + k + 1}), last {last}: STOP")
        if not score_outputs()[name].exists():
            raise SystemExit(f"[e1] {name}: no output written: STOP")
        res[name] = r["wall_s"]
    out = build_log("score", access_before=n0, access_after=access_lines(), wall_s=res, commit=gs["commit"])
    print(f"[e1] scored once each: {list(res)}; access log {n0} -> {out['access_after']}")
    return out


# ---------------------------------------------------------------- §32.1a scoring rehearsal (validation answers; nothing of e1 touched)
REH = "e1rehearse"
REH_TOL_AUROC, REH_TOL_P = 1e-4, 5e-4


def _reh_paths() -> dict:
    d = OUT / "rehearsal"
    return {"dir": d, "seal_dir": d / "seal", "final": d / "final_config_rehearsal.md",
            "cache_a": cdir(f"{VIEW_G}_{REH}"), "cache_f": cdir(f"{VIEW_R}_{REH}")}


def build_rehearsal() -> dict:
    """The 300 validation answers as a sealed-test look-alike, built exactly as the e1 test caches are built:
    cache __mllm5k_e1rehearse (answer-only: compact_record of the §20 FULL records, the view's pooled-state rows and signals) and
    __mllm5kfull_e1rehearse (the same FULL records, symlinked); split = all 'test', in the validation order; a seal file and a
    final file with its UNSEAL line in outputs_e1/rehearsal/seal (its own access log there). Rebuilt from scratch each time."""
    import numpy as np
    import torch

    from src.features.extract import compact_record
    from src.plus.mllm5k import _gens
    rp = _reh_paths()
    for d in (rp["cache_a"], rp["cache_f"], rp["dir"]):
        if d.exists():
            shutil.rmtree(d)
    for k in score_outputs(REH).values():
        if k.parent.exists():
            shutil.rmtree(k.parent)
    v5k = json.loads((cdir(VIEW_G) / "split.json").read_text())
    vids = list(v5k["val"])
    src = cdir(BASE20)
    i20 = {e["id"]: e for e in json.loads((src / "index.json").read_text())["examples"]}
    g20 = _gens(src / "generations.jsonl")
    for tag_dir, scope in ((rp["cache_a"], "answer"), (rp["cache_f"], "all")):
        (tag_dir / "features").mkdir(parents=True)
        for i in vids:
            f = src / "features" / i20[i]["file"]
            if scope == "all":
                (tag_dir / "features" / f"{i}.pt").symlink_to(f.resolve())
            else:
                torch.save(compact_record(torch.load(f, map_location="cpu", weights_only=True)), tag_dir / "features" / f"{i}.pt")
        (tag_dir / "index.json").write_text(json.dumps({"n": len(vids), "top_k": 10, "store_scope": scope, "e1_rehearsal": True,
                                                        "examples": [{"id": i, "label": int(i20[i]["label"]), "file": f"{i}.pt"} for i in vids]}) + "\n")
        with open(tag_dir / "generations.jsonl", "w", encoding="utf-8") as fh:
            for i in vids:
                fh.write(json.dumps(g20[i], ensure_ascii=False) + "\n")
        (tag_dir / "split.json").write_text(json.dumps({"train": [], "val": [], "test": vids}) + "\n")
    pv = cdir(VIEW_G) / "plus"
    pid = json.loads((pv / "pooled_ids.json").read_text())
    pos = {i: j for j, i in enumerate(pid["ids"])}
    (rp["cache_a"] / "plus").mkdir()
    for k in pid["pools"]:
        a = np.load(pv / f"pooled_{k}.npy", mmap_mode="r")
        np.save(rp["cache_a"] / "plus" / f"pooled_{k}.npy", np.asarray(a[[pos[i] for i in vids]]))
    (rp["cache_a"] / "plus" / "pooled_ids.json").write_text(json.dumps({**pid, "ids": vids, "shape": [len(vids)] + pid["shape"][1:]}) + "\n")
    sig = json.loads((pv / "signals.json").read_text())
    (rp["cache_a"] / "plus" / "signals.json").write_text(json.dumps({**{k: v for k, v in sig.items() if k != "signals"},
                                                                    "signals": {i: sig["signals"][i] for i in vids}}) + "\n")
    rp["seal_dir"].mkdir(parents=True)
    srt = sorted(vids)
    (rp["seal_dir"] / f"{DS}_{REH}.json").write_text(json.dumps({"ids": srt, "ids_sha256": sha_ids(srt), "n": len(srt),
                                                                  "purpose": "§32.1a rehearsal: the 300 validation answers"}) + "\n")
    rp["final"].write_text(f"UNSEAL {DS}_{REH} {sha_ids(srt)[:16]}\n")
    return {"n": len(vids), "vids": vids}


def _pred_cols(path: Path, col) -> dict:
    with open(path) as f:
        return {r["id"]: (int(r["label"]), float(r[col])) for r in __import__("csv").DictReader(f)}


def rehearsal_compare() -> dict:
    """Per method and seed: AUROC of the rehearsal predictions vs the stored validation predictions (same ids, same labels)."""
    from sklearn.metrics import roc_auc_score
    ro = score_outputs(REH)
    stored = {"GLEAN-5k": (run_path(RUN_G) / "eval" / DS / "val_predictions.csv", "p_seed{s}"),
              "R-5k": (run_path(RUN_R) / "eval" / DS / "val_predictions.csv", "p_seed{s}"),
              "SAPLMA-5k": (run_path(RUN_P) / "plus_probes" / "val_predictions.csv", "saplma_seed{s}")}
    out, ok = {}, True
    for m, (sf, col) in stored.items():
        per = []
        for s in SEEDS:
            a = _pred_cols(sf, col.format(s=s))
            b = _pred_cols(ro[m].parent / f"seed{s}_predictions.csv", "p") if m != "SAPLMA-5k" else \
                _pred_cols(ro[m].parent / "test_predictions.csv", f"saplma_seed{s}")
            if set(a) != set(b) or any(a[i][0] != b[i][0] for i in a):
                ok = False
                per.append({"seed": s, "error": "ids or labels differ"})
                continue
            ids = sorted(a)
            y = [a[i][0] for i in ids]
            au_a, au_b = roc_auc_score(y, [a[i][1] for i in ids]), roc_auc_score(y, [b[i][1] for i in ids])
            dp = max(abs(a[i][1] - b[i][1]) for i in ids)
            good = abs(au_a - au_b) <= REH_TOL_AUROC and dp <= REH_TOL_P
            ok &= good
            per.append({"seed": s, "auroc_stored": au_a, "auroc_rehearsal": au_b, "max_abs_dp": dp, "ok": good})
        out[m] = per
    return {"result": "PASS" if ok else "FAIL", "methods": out, "tol_auroc": REH_TOL_AUROC, "tol_p": REH_TOL_P}


def rehearse() -> dict:
    """§32.1a: the scoring code path (score_jobs, unchanged modules, require_unsealed, outputs, once-only guards) for all three
    methods on the 300 validation answers. In this process only, protocol.SEAL_DIR points at outputs_e1/rehearsal/seal (its own
    access log, which must get exactly one line per method); docs/fresh_test_ids/access_log.jsonl and the e1 test caches /
    outputs are not touched (checked before and after)."""
    import src.plus.protocol as P
    require_amendment()
    require_frozen()
    gs = git_state(True)
    n_real = access_lines()
    snap = {p: sha_file(p) for p in sorted(SEAL_DIR.iterdir()) if p.is_file()}
    e1_out = {k: p.parent.exists() for k, p in score_outputs(FSET).items()}

    def e1_caches():
        return {str(f): sha_file(f) for tag in (TEST_A, TEST_F) for f in sorted(cdir(tag).glob("*")) if f.is_file()} \
            if any(cdir(t).exists() for t in (TEST_A, TEST_F)) else {}
    c0 = e1_caches()
    guard_config(G_OV + [f"dataset.fresh_set={REH}"], RUN_G, {"dataset.fresh_set"})
    guard_config(R_OV + [f"dataset.fresh_set={REH}"], RUN_R, {"dataset.fresh_set"})
    b = build_rehearsal()
    rp = _reh_paths()
    old_dir, old_final, old_ds = P.SEAL_DIR, P.FINAL_FILES.get(REH), P.FRESH_SET_DATASET.get(REH)
    P.SEAL_DIR, P.FINAL_FILES[REH], P.FRESH_SET_DATASET[REH] = rp["seal_dir"], rp["final"], DS
    rlog = rp["seal_dir"] / "access_log.jsonl"
    walls = {}
    try:
        for k, (name, mod, argv) in enumerate(score_jobs(REH)):
            r = _invoke(mod, argv, {"stage": "rehearse", "method": name, **_gpu_meta(gs)},
                        lambda x, name=name: step_log(f"rehearse_{name}", **{kk: v for kk, v in x.items() if kk != "argv"}))
            nr = sum(1 for l in open(rlog) if l.strip()) if rlog.exists() else 0
            if nr != k + 1 or access_lines() != n_real:
                raise SystemExit(f"[e1] rehearsal {name}: rehearsal log {nr} (want {k + 1}), real access log {access_lines()} "
                                 f"(want {n_real}): STOP")
            walls[name] = r["wall_s"]
    finally:
        P.SEAL_DIR = old_dir
        P.FINAL_FILES.pop(REH, None) if old_final is None else P.FINAL_FILES.__setitem__(REH, old_final)
        P.FRESH_SET_DATASET.pop(REH, None) if old_ds is None else P.FRESH_SET_DATASET.__setitem__(REH, old_ds)
    cmp = rehearsal_compare()
    untouched = (access_lines() == n_real and {p: sha_file(p) for p in sorted(SEAL_DIR.iterdir()) if p.is_file()} == snap
                 and {k: p.parent.exists() for k, p in score_outputs(FSET).items()} == e1_out and e1_caches() == c0)
    if not untouched:
        cmp["result"] = "FAIL"
    shutil.rmtree(rp["cache_a"] / "features", ignore_errors=True)           # 1.3 GB of compact copies; index etc. kept
    out = step_log("rehearse", result=cmp["result"], n=b["n"], comparison=cmp, real_access_lines=access_lines(),
                   e1_untouched=untouched, wall_s=walls, commit=gs["commit"], final_sha256=sha_file(FINAL))
    print(f"[e1] rehearsal: {cmp['result']} (real access log {access_lines()} lines, e1 untouched: {untouched})")
    for m, per in cmp["methods"].items():
        print(f"  {m}: " + ", ".join(f"seed {x['seed']} {x.get('auroc_stored', float('nan')):.4f} vs {x.get('auroc_rehearsal', float('nan')):.4f}" for x in per))
    if cmp["result"] != "PASS":
        raise SystemExit("[e1] scoring rehearsal FAILED: STOP (no scoring)")
    return out


# ---------------------------------------------------------------- status
def status() -> dict:
    st = {"seal": SEAL.exists(), "ids_txt": IDS_TXT.exists(), "final": FINAL.exists(), "access_lines": access_lines(),
          "build_steps": list(_build_steps()), "free_gb": round(disk_free_gb(), 1)}
    for tag in (TEST_A, TEST_F, ADD_F, VIEW_R):
        d = cdir(tag)
        st[tag] = {"generations": (d / "generations.jsonl").exists(), "index": (d / "index.json").exists(),
                   "split": (d / "split.json").exists()}
    from src.plus.e3 import seeds_done
    st["r5k_seeds_done"] = seeds_done(run_path(RUN_R))
    st["scored"] = {k: p.exists() for k, p in score_outputs().items()}
    print(json.dumps(st, indent=1))
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["ids", "test_questions", "test_gen", "train_full_prep", "extract", "test_pooled", "check_compact",
                                    "view", "r5k", "freeze", "du_train", "manifest_train", "delete_train", "score", "status"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--expect", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--rehearse", action="store_true")
    ap.add_argument("--rerun-seed", type=int, default=None)
    ap.add_argument("--reason", default=None)
    a = ap.parse_args(argv)
    register()
    c = a.cmd
    if c == "ids":
        ids_cmd(a.check, a.expect)
    elif c == "test_questions":
        test_questions()
    elif c == "test_gen":
        test_gen()
    elif c == "train_full_prep":
        train_full_prep()
    elif c == "extract":
        extract(a.arg)
    elif c == "test_pooled":
        test_pooled()
    elif c == "check_compact":
        check_compact()
    elif c == "view":
        print(view())
    elif c == "r5k":
        r5k(a.arg, a.rerun_seed, a.reason)
    elif c == "freeze":
        freeze()
    elif c == "du_train":
        print(du_train())
    elif c == "manifest_train":
        print(manifest_train())
    elif c == "delete_train":
        print(delete_train())
    elif c == "score":
        rehearse() if a.rehearse else score(a.dry)
    else:
        status()


if __name__ == "__main__":
    main()
