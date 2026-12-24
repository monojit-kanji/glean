"""§32 E1 tests (CPU only, no GPU job, no sealed test opened, no access-log line). Temporary files: outputs_e1/_test_tmp.

Real data read (read-only): the earlier TriviaQA id lists, pools and every cache/*/triviaqa generations.jsonl / split.json for
the EXCLUSION scan only (ids and question texts; nothing printed, no draw on real data), the §20 / §22 non-sealed
generations (tokenizer estimate), the saved configs and checkpoints of mllm_r / mllm_g5k (guards, CPU timing on 3 validation
records). Everything else is synthetic. At the end: every file under docs/fresh_test_ids/ is byte-identical to the start.

    CUDA_VISIBLE_DEVICES="" python scripts/test_e1.py
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "outputs_e1" / "_test_tmp"
if TMP.exists():
    shutil.rmtree(TMP)
TMP.mkdir(parents=True)
tempfile.tempdir = str(TMP)
os.environ["TMPDIR"] = str(TMP)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from src.plus import e1  # noqa: E402
import src.plus.protocol as P  # noqa: E402

RES = []
SEALDIR = ROOT / "docs" / "fresh_test_ids"


def check(name, ok, info=""):
    RES.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def snapshot(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file()}


def refused(fn, *a, **k) -> tuple[bool, str]:
    try:
        fn(*a, **k)
    except SystemExit as e:
        return True, str(e)[:160]
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:160]
    return False, "not refused"


@contextlib.contextmanager
def patched(obj, **kw):
    old = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


SNAP0 = snapshot(SEALDIR)
ACCESS0 = sum(1 for _ in open(SEALDIR / "access_log.jsonl"))
# since §32 scoring (job 53773, 2026-12-24) the real access log has 248 lines: 245 + one e1 line per method, all job 53773
_al = [json.loads(l) for l in open(SEALDIR / "access_log.jsonl")]
check("0 access log has 248 lines at start; the last 3 are the e1 lines of scoring job 53773",
      ACCESS0 == 248 and [r.get("fresh_set") for r in _al[-3:]] == ["e1"] * 3 and {r.get("job") for r in _al[-3:]} == {"53773.master"}
      and not any(r.get("fresh_set") == "e1" for r in _al[:-3]), str(ACCESS0))

# =============================================================== part 1: real data, read-only
# 1a: e1 is unknown to the shared code unless registered (a direct src.evaluate / fresh_linear call refuses before logging)
r = subprocess.run([sys.executable, "-c", "import src.plus.protocol as P; P._seal_key('triviaqa', 'e1')"], cwd=ROOT,
                   capture_output=True, text=True)
check("1a without src.plus.e1 the fresh set e1 is unknown (refused before any access-log write)",
      r.returncode != 0 and "unknown fresh set" in r.stderr)
e1.register()
check("1b registered in-process: seal key triviaqa_e1, final file docs/final_config_e1.md",
      P._seal_key("triviaqa", "e1") == "triviaqa_e1" and P.FINAL_FILES["e1"] == e1.FINAL)

# 1c the scoring caches are the ones the unchanged code derives (config.fresh_overrides)
from src.utils.config import fresh_overrides, load_config  # noqa: E402
fo_g = fresh_overrides(load_config(str(ROOT / e1.CFG), "triviaqa", e1.G_OV + ["dataset.fresh_set=e1"]))
fo_r = fresh_overrides(load_config(str(ROOT / e1.CFG), "triviaqa", e1.R_OV + ["dataset.fresh_set=e1"]))
check("1c fresh_overrides: GLEAN-5k / SAPLMA-5k -> cache mllm5k_e1, R-5k -> mllm5kfull_e1",
      f"cache_tag={e1.TEST_A}" in fo_g and f"cache_tag={e1.TEST_F}" in fo_r, f"{fo_g[0]} / {fo_r[0]}")

# 1d scoring code never loads questions (so the test caches, not the seal, are what is read; one require_unsealed per method)
import src.evaluate as EV  # noqa: E402
import src.plus.fresh_linear as FL  # noqa: E402
import src.train as TR  # noqa: E402
check("1d build_loaders / evaluate / fresh_linear never call load_questions",
      all("load_questions" not in inspect.getsource(f) for f in (TR.build_loaders, EV.main, FL.main)))
check("1e evaluate --fresh and fresh_linear call require_unsealed exactly once each",
      inspect.getsource(EV.main).count("require_unsealed(") == 1 and
      inspect.getsource(FL.main).count("require_unsealed(ds,") == 1)

# 1f the exclusion scan on the real files: every sha check passes, the e1 artefacts are never sources, counts > 0
src_ids, src_texts = e1.exclusion_sources()
seals = [k for k in src_ids if k.startswith("docs/fresh_test_ids/")]
check("1f exclusion scan (real): sealed id lists verified against their sha256",
      sorted(seals) == sorted(f"docs/fresh_test_ids/{p.name}" for p in SEALDIR.glob("triviaqa*.json") if p.name != e1.SEAL.name),
      f"{len(seals)} lists")  # the e1 seal (step 1) is never a source (1i)
check("1g exclusion scan: data/plus pools, processed pools, cache generations + splits all present",
      sum(k.startswith("data/plus/") for k in src_ids) == len(list((ROOT / "data/plus").glob("triviaqa*_ids.json")))
      and sum(k.startswith("data/processed/") for k in src_ids) == len([p for p in (ROOT / "data/processed").glob("triviaqa*/questions.jsonl")
                                                                         if not p.parent.name.endswith("_e1")])
      and sum(k.endswith("/generations") for k in src_ids) == len([p for p in (ROOT / "cache").glob("*/triviaqa/generations.jsonl")
                                                                   if not p.parent.parent.name.endswith("_e1")]),  # e1 test files (step 4) are never sources
      f"{len(src_ids)} sources, {len(set().union(*src_ids.values()))} ids")
mm = json.loads((SEALDIR / "triviaqa_mllm.json").read_text())["ids"]
p5 = json.loads((ROOT / "data/plus/triviaqa_mllm5k_ids.json").read_text())["blocks"]["add3800"]
allx = set().union(*src_ids.values())
check("1h the §20 sealed test and the 3,800 §22 questions are in the excluded set", set(mm) <= allx and set(p5) <= allx)
check("1i no E1 artefact is a source", not any(e1._own(k.split("/")[1]) for k in src_ids if k.startswith(("cache/", "data/processed/"))))
del src_ids, src_texts, allx
cov = e1.text_coverage()
check("1i2 text exclusion is complete on the real data: every excluded id has its question text (rc files or a stored text)",
      cov["without_any_text"] == 0 and cov["with_rc_text"] + cov["with_stored_text_only"] == cov["n_excluded"], json.dumps(cov))

# 1j the extractor's estimate, reproduced on the CPU (the gate's input), on the NON-sealed §20 / §22 caches
est20 = e1.extract_estimate_gb(e1.BASE20, "all")
est22 = e1.extract_estimate_gb(e1.ADD, "answer")
check("1j tokenizer estimate = the extractor's logged estimates (25.3 GB §20 full, 16.1 GB §22 answer-only)",
      abs(est20["extractor_estimate_gb"] - 25.34) < 0.01 and abs(est22["extractor_estimate_gb"] - 16.11) < 0.01
      and est20["tokens"] == 96072 and est22["tokens"] == 61067, f"{est20['extractor_estimate_gb']} / {est22['extractor_estimate_gb']}")
check("1k gate estimate = max(extractor, §32.3 rate)", abs(est20["estimate_gb"] - max(est20["extractor_estimate_gb"], 1500 * 16 / 1000)) < 1e-3
      and abs(est22["estimate_gb"] - max(est22["extractor_estimate_gb"], 3800 * 4.3 / 1000)) < 1e-3,
      f"{est20['estimate_gb']:.3f} / {est22['estimate_gb']:.3f}")

# 1l guards on the real saved configs
cfg_r = e1.guard_r5k()
check("1l R-5k resolves to mllm_r's config except cache tag and run name", cfg_r["cache_tag"] == "mllm5kfull"
      and cfg_r["train"]["run_name"] == "mllm_r5k" and cfg_r["graph"]["token_scope"] == "all")
ok, msg = refused(e1.guard_config, e1.R_OV + ["train.lr=0.5"], e1.REF_R, {"cache_tag", "train.run_name"})
check("1m any other difference is refused (train.lr)", ok and "train.lr" in msg, msg)
check("1n GLEAN-5k scoring config = mllm_g5k's saved config except dataset.fresh_set",
      bool(e1.guard_config(e1.G_OV + ["dataset.fresh_set=e1"], e1.RUN_G, {"dataset.fresh_set"})))
fake_out = TMP / "fake_outputs"
(fake_out / e1.LLM / e1.DS / e1.RUN_R / "seed0").mkdir(parents=True)
(fake_out / e1.LLM / e1.DS / e1.RUN_R / "seed0" / "config.json").write_text(json.dumps(cfg_r))
check("1o R-5k scoring config = the R-5k training config except dataset.fresh_set",
      bool(e1.guard_config(e1.R_OV + ["dataset.fresh_set=e1"], e1.RUN_R, {"dataset.fresh_set"}, outputs=fake_out)))

# 1p efficiency code paths on the CPU (3 real validation records; seed-0 checkpoints of mllm_g5k and mllm_r)
from src.plus import e1_eff  # noqa: E402
from src.features.extract import compact_record  # noqa: E402
vids = e1_eff.val_ids()[:3]
with patched(e1_eff, TMP=TMP / "eff_compact", WARM=1):
    cd = e1_eff.compact_val(vids)
    full0 = torch.load(e1.cdir(e1.BASE20) / "features" / f"{vids[0]}.pt", map_location="cpu", weights_only=True)
    c0 = torch.load(cd / f"{vids[0]}.pt", map_location="cpu", weights_only=True)
    cc = compact_record(full0)
    check("1p compact validation records = compact_record(full)", all(torch.equal(c0[k], cc[k]) if torch.is_tensor(cc[k]) else c0[k] == cc[k] for k in cc))
    cpu = torch.device("cpu")
    sg = e1_eff.scoring_time("GLEAN-5k", e1.RUN_G, e1.G_OV, cd, vids, 2, cpu)
    sr = e1_eff.scoring_time("R-5k", e1.REF_R, [f"llm.preset={e1.LLM}", "cache_tag=mllm"], e1.cdir(e1.BASE20) / "features", vids, 1, cpu)
    check("1q scoring-time path runs (GLEAN compact, R full)", sg["per_answer"]["n"] == 2 and sr["per_answer"]["n"] == 3,
          f"{sg['per_answer']['median_s']:.3f} s / {sr['per_answer']['median_s']:.3f} s per answer on CPU")
    import src.features.extract as EX
    def fake_ff(llm, tok, cfg, seq):   # reads e["label"] as the real forward_features does (job 53805: KeyError 'label')
        int(seq[0][0]["label"])
        return [torch.load(e1.cdir(e1.BASE20) / "features" / f"{seq[0][0]['id']}.pt", map_location="cpu", weights_only=True)]
    # the rows exactly as e1_eff.run() builds them: its own `rows = [...]` expression, on the real §20 generations
    import re as _re
    from src.plus.mllm5k import _gens
    _m = _re.search(r"^    rows = (\[.*? for i in ids\])$", inspect.getsource(e1_eff.run), _re.M | _re.S)
    try:
        rows = eval(_m.group(1), {"ids": vids, "gens": _gens(e1.cdir(e1.BASE20) / "generations.jsonl"), "int": int})
        with patched(EX, forward_features=fake_ff, build_sequences=lambda tok, cfg, ex: [(ex[0], [], 0)]):
            eg = e1_eff.end_to_end("GLEAN-5k", e1.RUN_G, e1.G_OV, None, None, {}, rows, cpu)
            er = e1_eff.end_to_end("R-5k", e1.REF_R, [f"llm.preset={e1.LLM}", "cache_tag=mllm"], None, None, {}, rows, cpu)
        ok_r, why_r = eg["per_answer"]["n"] == 3 and er["per_answer"]["n"] == 3, "rows from run()'s own expression"
    except Exception as ex:  # noqa: BLE001
        ok_r, why_r = False, f"{type(ex).__name__}: {ex}"
    check("1r end-to-end path (LLM pass mocked, rows as run() builds them, label read) builds both graphs and runs both models",
          ok_r, why_r)

check("1s end-to-end timing: ONE LLM load, the same placement for GLEAN-5k and R-5k, recorded once (and re-checked after)",
      inspect.getsource(e1_eff.run).count("load_llm(") == 1 and '"shared_by": ["R-5k", "GLEAN-5k"]' in inspect.getsource(e1_eff.run)
      and "placement changed" in inspect.getsource(e1_eff.run) and "llm_placement" not in inspect.getsource(e1_eff.run).replace("end_to_end_llm", ""))

# =============================================================== part 2: synthetic project (every path redirected)
S = TMP / "proj"
for sub in ("docs/fresh_test_ids", "data/plus", "data/processed", "cache", "outputs", "raw/Trivia dataset/trivia rc/qa", "outputs_e1"):
    (S / sub).mkdir(parents=True, exist_ok=True)
RAW = S / "raw"


def rc_file(rel, rows):
    (RAW / rel).write_text(json.dumps({"Data": [{"QuestionId": i, "Question": q, "Answer": {"Value": a, "Aliases": [a.upper()],
                                                                                         "NormalizedAliases": [a.lower()]}} for i, q, a in rows]}))


qs = [(f"q{k:03d}", f"Question number {k}?", f"ans{k}") for k in range(60)]
rc_file(e1.RC_FILES[0], qs[:30])
rc_file(e1.RC_FILES[1], qs[10:40] + [("q900", "question NUMBER   5?", "dup-text")])      # same ids again; a normalised-text duplicate
rc_file(e1.RC_FILES[2], qs[40:55])
rc_file(e1.RC_FILES[3], qs[50:60] + [("q901", "A new question?", "x"),
                                     ("q950", "  QUESTION number 1? ", "same text as the sealed id q001, other id"),
                                     ("q951", "who painted  the FALL of Icarus?", "same text as a stored question under a foreign id")])
ids_all = sorted({i for i, _, _ in qs} | {"q900", "q901"})
seal_x = ["q001", "q002"]
(S / "docs/fresh_test_ids/triviaqa_x.json").write_text(json.dumps({"ids": seal_x, "ids_sha256": e1.sha_ids(seal_x)}))
(S / "data/plus/triviaqa_p_ids.json").write_text(json.dumps({"blocks": {"a": ["q003"], "b": ["q004"]}, "ids_sha256": e1.sha_ids(["q003", "q004"])}))
(S / "data/processed/triviaqa__old").mkdir()
(S / "data/processed/triviaqa__old/questions.jsonl").write_text(json.dumps({"id": "zzz", "question": "Question number 6?"}) + "\n")
(S / "data/processed/triviaqa__mllm5k_e1").mkdir()
(S / "data/processed/triviaqa__mllm5k_e1/questions.jsonl").write_text(json.dumps({"id": "q010", "question": "Question number 10?"}) + "\n")
for tag, gens, split in (("m__sealed", [{"id": "q007", "question": "Question number 7?", "answer": "A", "label": 1}], {"train": [], "val": [], "test": ["q008"]}),
                         ("m__other", [{"id": "foreign_1", "question": "Who painted the Fall of Icarus?"}], {"test": []}),
                         ("m__mllm5kfull_e1", [{"id": "q011", "question": "Question number 11?"}], {"test": ["q012"]})):
    d = S / "cache" / tag / "triviaqa"; d.mkdir(parents=True)
    (d / "generations.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens))
    (d / "split.json").write_text(json.dumps(split))
excluded = {"q001", "q002", "q003", "q004", "q006", "q007", "q008"}      # q006: text of processed 'zzz'; q010-q012: own artefacts (NOT excluded)

with patched(e1, N_TEST=5):
    d1 = e1.derive(S, RAW)
    d2 = e1.derive(S, RAW)
    MF = e1._mf()
    norm = MF.norm_q
    first = {}
    for r in e1.rc_records(RAW):
        first.setdefault(r["id"], r)
    exq = {norm(first[i]["question"]) for i in excluded if i in first} | {norm("Question number 6?"), norm("Question number 7?"),
                                                                           norm("Who painted the Fall of Icarus?")}
    cand, seen = [], set()
    for i in sorted(first):
        q = norm(first[i]["question"])
        if i in excluded or q in exq or q in seen:
            continue
        seen.add(q); cand.append(first[i])
    want = sorted(r["id"] for r in MF.draw("triviaqa", cand, 5, 3301))
    check("2a draw = make_fresh_pools.draw(candidates, n, seed 3301) on the de-duplicated, excluded candidates", d1["ids"] == want, str(d1["ids"]))
    check("2b deterministic; sorted; no excluded id or text; own artefacts not excluded",
          d1["ids"] == d2["ids"] == sorted(d1["ids"]) and not set(d1["ids"]) & excluded and not {norm(first[i]["question"]) for i in d1["ids"]} & exq
          and {"q010", "q011", "q012"} & {r["id"] for r in cand} == {"q010", "q011", "q012"})
    check("2c normalised-text duplicate dropped (first by id kept): q005 kept, q900 dropped",
          "q900" not in {r["id"] for r in cand} and "q005" in {r["id"] for r in cand})
    candids = {r["id"] for r in cand}
    with patched(e1, N_TEST=len(cand)):
        allids = set(e1.derive(S, RAW)["ids"])
    check("2c2 text exclusion: a question seen before under ANOTHER id cannot enter (q950 = text of sealed id q001; q951 = text "
          "stored under the foreign id foreign_1; q006 = text of processed id zzz)",
          not {"q950", "q951", "q006"} & allids and not {"q950", "q951", "q006"} & candids and len(allids) == len(cand))
    check("2d candidate count and source counts recorded", d1["n_cand"] == len(cand) and d1["why"]["docs/fresh_test_ids/triviaqa_x.json"] == 2)
with patched(e1, N_TEST=len(cand) + 1):
    ok, msg = refused(e1.derive, S, RAW)
    check("2e fewer candidates than n -> refused, no fallback", ok and "no fallback" in msg)
bad = S / "data/plus/triviaqa_bad_ids.json"
bad.write_text(json.dumps({"ids": ["q1"], "ids_sha256": "0" * 64}))
ok = False
try:
    e1.exclusion_sources(S)
except ValueError as e:
    ok = "ids_sha256" in str(e)
check("2f an edited id list (sha mismatch) stops the scan", ok)
bad.unlink()

# redirect every path of the module into the synthetic project
SD = S / "docs/fresh_test_ids"
GITSHOW = {}
OV = [f"paths.cache_dir={S / 'cache'}", f"paths.processed_dir={S / 'data/processed'}", f"paths.output_dir={S / 'outputs'}"]
redir = dict(SEAL_DIR=SD, SEAL=SD / "triviaqa_e1.json", IDS_TXT=SD / "triviaqa_e1_ids.txt", BUILD_LOG=SD / "e1_build_log.jsonl",
             ACCESS_LOG=SD / "access_log.jsonl", FINAL=S / "docs/final_config_e1.md", OUT=S / "outputs_e1",
             STEPS=S / "outputs_e1/steps.jsonl", GEN_OV=e1.GEN_OV + OV, N_TEST=5,
             git_state=lambda require_clean=True: {"commit": "f" * 40, "src_configs_clean": True, "descends_from_registry": True},
             _git_show=lambda path: GITSHOW.get(path), run_path=lambda run: S / "outputs" / e1.LLM / e1.DS / run)
with patched(e1, **redir), patched(P, SEAL_DIR=SD):
    e1.register()
    (SD / "access_log.jsonl").write_text("".join('{"x": %d}\n' % k for k in range(245)))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = e1.ids_cmd(root=S, raw_root=RAW)
    rec = json.loads(e1.SEAL.read_text())
    check("2g ids: seal json + ids.txt written; ids_sha256 = sha of the sorted ids; protocol.seal_record accepts it",
          rec["ids"] == d1["ids"] and rec["ids_sha256"] == e1.sha_ids(sorted(d1["ids"])) and e1.IDS_TXT.read_text() == "\n".join(d1["ids"]) + "\n"
          and P.seal_record("triviaqa", "e1")["ids"] == d1["ids"])
    check("2h ids are never printed", not any(i in buf.getvalue() for i in d1["ids"]))
    bl = [json.loads(l) for l in open(e1.BUILD_LOG)]
    check("2i build log line written (no label / score field); nothing in the access log",
          bl[-1]["step"] == "ids" and sum(1 for _ in open(e1.ACCESS_LOG)) == 245)
    check("2j ids are drawn once: a second write is refused", refused(e1.ids_cmd, root=S, raw_root=RAW)[0])
    with contextlib.redirect_stdout(io.StringIO()):
        chk = e1.ids_cmd(check=True, expect=rec["ids_sha256"][:16], root=S, raw_root=RAW)
    check("2k ids --check re-derives the same ids (own artefacts ignored)", chk["matches"] and chk["excluded_set_same"])
    okl = []
    for k in ("label_rate", "n_label", "auroc", "pos_rate", "hallucination", "score_x"):
        try:
            e1.build_log("x", **{k: 1}); okl.append(False)
        except ValueError:
            okl.append(True)
    check("2l build_log refuses label / rate / score fields", all(okl))

    # amendment
    ok1, m1 = refused(e1.require_amendment)
    fsha = e1.sha_file(e1.IDS_TXT)
    GITSHOW[e1.PLAN] = f"... `triviaqa_e1_ids.txt sha256 = {fsha}`; `ids_sha256 = {'0' * 64}` ...".encode()
    ok2, m2 = refused(e1.require_amendment)
    GITSHOW[e1.PLAN] = f"... `triviaqa_e1_ids.txt sha256 = {fsha}`; `ids_sha256 = {rec['ids_sha256']}` ...".encode()
    ok3, m3 = refused(e1.require_amendment)
    GITSHOW[str(e1.SEAL.relative_to(e1.PROJECT_ROOT))] = e1.SEAL.read_bytes()
    GITSHOW[str(e1.IDS_TXT.relative_to(e1.PROJECT_ROOT))] = e1.IDS_TXT.read_bytes()
    try:
        e1.require_amendment(); ok4 = True
    except SystemExit:
        ok4 = False
    check("2m require_amendment: refused without §32.1a, with a wrong hash, with uncommitted seal files; passes when all committed",
          ok1 and ok2 and ok3 and ok4, f"{m1[:60]} | {m3[:60]}")

    # label_silence on the generator's own message templates (as they appear in src/features/generate.py)
    gsrc = Path(ROOT / "src/features/generate.py").read_text()
    check("2n the generator's label lines are the ones the filter matches",
          'log.info(f"labels: hallucination=' in gsrc and "label counts {split['label_counts']}" in gsrc)
    lf = S / "silence.log"
    script = S / "fake_logger.py"
    script.write_text("from src.utils.logging_utils import get_logger\nimport sys\nlog = get_logger('generate', sys.argv[1])\n"
                      "log.info('  64/1000 generated (20s)')\nlog.info('labels: hallucination=300 fact=700')\n"
                      "log.info(\"split sizes: train=0, val=0, test=1000; label counts {'test': {'hallucination': 3}}\")\n"
                      "log.info('index.json written with 1000 examples')\n")
    so = io.StringIO()
    with e1.label_silence(), contextlib.redirect_stdout(so):
        import runpy
        sys.argv = ["x", str(lf)]
        runpy.run_path(str(script), run_name="__main__")
    txt = lf.read_text()
    check("2o label_silence: label lines dropped from the log file AND the job log; progress lines kept",
          "hallucination" not in txt and "label counts" not in txt and "64/1000" in txt and "index.json written" in txt
          and "hallucination" not in so.getvalue())

    # test questions (the synthetic own-artefact folder of 2b is removed first)
    shutil.rmtree(S / "data/processed/triviaqa__mllm5k_e1")
    with contextlib.redirect_stdout(io.StringIO()):
        tq = e1.test_questions(raw_root=RAW)
    from src.utils.config import processed_file
    qf = processed_file(e1.cfg_of(e1.TEST_A))
    qrows = [json.loads(l) for l in open(qf)]
    spl = json.loads((e1.cdir(e1.TEST_A) / "split.json").read_text())
    check("2p test_questions: the 1,000 (here 5) records by id, in id order, gold answers from the rc files; split all test, no label field",
          [r["id"] for r in qrows] == rec["ids"] and qrows[0]["gold_answers"] and spl["test"] == rec["ids"] and not spl["train"]
          and "label_counts" not in spl and json.loads((e1.cdir(e1.TEST_F) / "split.json").read_text()) == spl)
    check("2q test_questions: no access-log line", sum(1 for _ in open(e1.ACCESS_LOG)) == 245)

    # test_gen (generator mocked: writes answers with labels and logs label lines)
    def fake_generate(mod):
        import src.utils.logging_utils as LU
        args = sys.argv
        tag = [a for a in args if a.startswith("cache_tag=")][-1].split("=", 1)[1]
        cfgx = e1.cfg_of(tag)
        dd = e1.cdir(tag)
        log = LU.get_logger("generate", dd / "generate.log")
        with open(dd / "generations.jsonl", "w") as f:
            for k, q in enumerate(qrows):
                f.write(json.dumps({"id": q["id"], "question": q["question"], "answer": "" if k == 1 else f"a{k}", "label": k % 2}) + "\n")
        log.info("labels: hallucination=2 fact=3")
        assert mod == "src.features.generate" and cfgx
    with patched(e1, _runmod=fake_generate), contextlib.redirect_stdout(io.StringIO()) as so:
        tg = e1.test_gen()
    glog = (e1.cdir(e1.TEST_A) / "generate.log").read_text()
    check("2r test_gen: reports n and the empty-answer count only; label line suppressed; build log has no label field",
          tg["n"] == 5 and tg["n_empty"] == 1 and "hallucination" not in glog and "hallucination" not in so.getvalue()
          and not any("label" in k for k in tg))
    check("2s test_gen refuses once the answers are complete", refused(e1.test_gen)[0])
    summ = e1.answers_summary(e1.cdir(e1.TEST_A) / "generations.jsonl")
    nolab = S / "nolab.jsonl"
    nolab.write_text("".join(json.dumps({"id": f"i{k}", "answer": "" if k else "x"}) + "\n" for k in range(3)))
    check("2t answers_summary works on records WITHOUT a label field (it never reads labels)",
          e1.answers_summary(nolab) == {"n": 3, "n_empty": 2, "ids_sha256": e1.sha_ids(["i0", "i1", "i2"])} and summ["n"] == 5)

    # disk gate
    with patched(e1, disk_free_gb=lambda where=None: 30.0):
        g1 = refused(e1.disk_gate, 21.0, "x", True)[0]          # need max(23.1, 31) = 31 > 30
        g2 = not refused(e1.disk_gate, 19.0, "x", True)[0]      # need 29
        g3 = not refused(e1.disk_gate, 25.0, "x", False)[0]     # need 27.5
        g4 = refused(e1.disk_gate, 28.0, "x", False)[0]         # need 30.8
    check("2u disk gate: extraction needs max(1.1 x est, est + 10 GB); other steps 1.1 x est", g1 and g2 and g3 and g4)

    # extraction (extractor mocked; estimate mocked)
    def fake_extract(mod):
        tag = [a for a in sys.argv if a.startswith("cache_tag=")][-1].split("=", 1)[1]
        scope = [a for a in sys.argv if a.startswith("features.store_scope=")][-1].split("=", 1)[1]
        dd = e1.cdir(tag)
        (dd / "features").mkdir(parents=True, exist_ok=True)
        rows = [json.loads(l) for l in open(dd / "generations.jsonl")]
        for r_ in rows:
            (dd / "features" / f"{r_['id']}.pt").write_bytes(b"x" * 100)
        (dd / "index.json").write_text(json.dumps({"n": len(rows), "store_scope": scope, "examples": []}))
    est_fake = lambda tag, scope: {"n": 5, "tokens": 1, "extractor_estimate_gb": 0.1, "rate_estimate_gb": 0.1, "estimate_gb": 0.1}
    with patched(e1, _runmod=fake_extract, extract_estimate_gb=est_fake, disk_free_gb=lambda where=None: 500.0), \
         contextlib.redirect_stdout(io.StringIO()):
        xf = e1.extract("test_full")
        xa = e1.extract("test_answer")
        again = refused(e1.extract, "test_answer")[0]
    check("2v extract test_full copies the answers byte-identically, then extracts; test steps go to the build log",
          e1.sha_file(e1.cdir(e1.TEST_F) / "generations.jsonl") == e1.sha_file(e1.cdir(e1.TEST_A) / "generations.jsonl")
          and xf["store_scope"] == "all" and xa["store_scope"] == "answer" and xf["s_per_answer"] >= 0
          and "extract_test_full" in e1._build_steps() and again)
    check("2w no access-log line after generation and extraction", sum(1 for _ in open(e1.ACCESS_LOG)) == 245)

    # compact check (synthetic records)
    for tag in (e1.TEST_A, e1.TEST_F):
        shutil.rmtree(e1.cdir(tag) / "features")
        (e1.cdir(tag) / "features").mkdir()
    g = torch.Generator().manual_seed(0)
    for k, i in enumerate(rec["ids"]):
        n_, L_, D_, K_ = 9 + k, 3, 8, 4
        full = {"hidden": torch.randn(L_, n_, D_, generator=g).to(torch.bfloat16), "nbr_idx": torch.randint(0, n_, (L_, n_, K_), generator=g).to(torch.int16),
                "nbr_w": torch.rand(L_, n_, K_, generator=g).to(torch.float16), "nbr_mask": torch.rand(L_, n_, K_, generator=g) > 0.3,
                "label": k % 2, "n_tokens": n_, "answer_start": 5}
        torch.save(full, e1.cdir(e1.TEST_F) / "features" / f"{i}.pt")
        comp = compact_record(full)
        comp["label"] = 1 - comp["label"]        # labels are not compared (not read)
        torch.save(comp, e1.cdir(e1.TEST_A) / "features" / f"{i}.pt")
    with contextlib.redirect_stdout(io.StringIO()):
        cc_ok = e1.check_compact()
    bad_i = rec["ids"][2]
    comp = torch.load(e1.cdir(e1.TEST_A) / "features" / f"{bad_i}.pt", weights_only=True)
    comp["hidden"][0, 0, 0] += 1
    torch.save(comp, e1.cdir(e1.TEST_A) / "features" / f"{bad_i}.pt")
    with contextlib.redirect_stdout(io.StringIO()):
        cc_bad = refused(e1.check_compact)
    check("2x check_compact: PASS when every tensor equals compact_record(full) (label ignored); one differing value -> STOP",
          cc_ok["result"] == "PASS" and cc_ok["complete"] and cc_bad[0] and e1._build_steps()["check_compact"]["result"] == "FAIL")

    # the 5k R view
    def cache(tag, ids, scope, split, lab=None):
        dd = e1.cdir(tag); (dd / "features").mkdir(parents=True, exist_ok=True)
        lab = lab or {i: k % 2 for k, i in enumerate(ids)}       # deterministic, both classes
        for i in ids:
            (dd / "features" / f"{i}.pt").write_bytes(b"r")
        (dd / "index.json").write_text(json.dumps({"n": len(ids), "store_scope": scope, "llm": "m", "top_k": 10,
                                                   "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]}))
        (dd / "generations.jsonl").write_text("".join(json.dumps({"id": i, "question": i, "answer": "a", "label": lab[i]}) + "\n" for i in ids))
        (dd / "split.json").write_text(json.dumps(split))
    tr20, va20, add = ["t1", "t2"], ["v1", "v2"], ["a1", "a2", "a3"]
    cache(e1.BASE20, tr20 + va20, "all", {"train": tr20, "val": va20, "test": []})
    cache(e1.ADD_F, add, "all", {"train": add, "val": [], "test": []})
    (e1.cdir(e1.VIEW_G)).mkdir(parents=True)
    (e1.cdir(e1.VIEW_G) / "split.json").write_text(json.dumps({"train": sorted(tr20 + add), "val": va20, "test": []}))
    vw = e1.build_r_view()
    vs, vi = json.loads((vw / "split.json").read_text()), json.loads((vw / "index.json").read_text())
    links = {p.name: os.readlink(p) for p in (vw / "features").iterdir()}
    check("2y R view: train = §20 train + the 3,800 (FULL), val = §20 val; symlinks into the two FULL caches; store_scope all",
          vs["train"] == sorted(tr20 + add) and vs["val"] == va20 and vi["store_scope"] == "all" and len(links) == 7
          and all(e1.ADD_F in links[f"{i}.pt"] for i in add) and all(f"__{e1.BASE20}/" in links[f"{i}.pt"] for i in tr20 + va20))
    check("2z the view is built once", refused(e1.build_r_view)[0])
    shutil.rmtree(vw)
    ix = json.loads((e1.cdir(e1.ADD_F) / "index.json").read_text()); ix["store_scope"] = "answer"
    (e1.cdir(e1.ADD_F) / "index.json").write_text(json.dumps(ix))
    check("2aa a compact (answer-only) training cache is refused for R", refused(e1.build_r_view)[0])
    ix["store_scope"] = "all"; (e1.cdir(e1.ADD_F) / "index.json").write_text(json.dumps(ix))
    e1.build_r_view()

    # R-5k training: technical-failure rerun rule (src.train mocked)
    from src.plus import e3
    fail = {"seed": 2, "times": 1}

    def fake_train(mod):
        s = int(sys.argv[sys.argv.index("--seed") + 1])
        if mod == "src.train" and s == fail["seed"] and fail["times"] > 0:
            fail["times"] -= 1
            raise RuntimeError("CUDA out of memory (simulated)")
        sd = e1.run_path(e1.RUN_R) / f"seed{s}"; sd.mkdir(parents=True, exist_ok=True)
        (sd / "done.json").write_text("{}")
    with patched(e1, _runmod=fake_train, guard_r5k=lambda outputs=None: {}), contextlib.redirect_stdout(io.StringIO()):
        try:
            e1.r5k("train"); first_ok = False
        except RuntimeError:
            first_ok = True
        n_rec = len(json.loads(e1._resources(e1.RUN_R, "train").read_text())["invocations"])
        no_reason = refused(e1.r5k, "train")[0]
        bad_reason = refused(e1.r5k, "train", 2, "just because")[0]
        e1.r5k("train", 2, "oom: CUDA out of memory on seed 2 (simulated)")
        recs = json.loads(e1._resources(e1.RUN_R, "train").read_text())["invocations"]
    check("2bb R-5k: a failed seed stops the job; its retry is refused without a reason, and with a non-technical reason",
          first_ok and n_rec == 3 and no_reason and bad_reason)
    check("2cc R-5k: rerun with 'oom: ...' runs, is logged with its reason; done seeds are never retrained",
          e3.seeds_done(e1.run_path(e1.RUN_R)) == e1.SEEDS
          and [r_.get("rerun_reason", "")[:3] for r_ in recs if r_["seed"] == 2] == ["", "oom"]
          and [r_["status"] for r_ in recs if r_["seed"] == 2] == ["failed", "ok"]
          and [r_["seed"] for r_ in recs].count(0) == 1
          and any(json.loads(l)["step"] == "r5k_rerun" for l in open(e1.STEPS)))

    # freeze, require_frozen
    FR = S / "frozen"
    files = {p: None for p in e1.frozen_files()}
    for p in files:
        (FR / p).parent.mkdir(parents=True, exist_ok=True); (FR / p).write_text(f"content of {p}")
    with patched(e1, PROJECT_ROOT=FR, FINAL=FR / "docs/final_config_e1.md"), contextlib.redirect_stdout(io.StringIO()):
        e1.register()
        GITSHOW[str(e1.SEAL.relative_to(ROOT))] = e1.SEAL.read_bytes()
        orig_req = e1.require_amendment
        with patched(e1, require_amendment=lambda: json.loads(e1.SEAL.read_text())):
            e1.freeze()
            ftxt = e1.FINAL.read_text()
            unseal_ok = ftxt.strip().splitlines()[-1] == f"UNSEAL triviaqa_e1 {rec['ids_sha256'][:16]}" and "affect no decision" in ftxt \
                and "seed 2 (oom" in ftxt
            r1 = refused(e1.require_frozen)[0]                             # not committed
            GITSHOW["docs/final_config_e1.md"] = e1.FINAL.read_bytes()
            r2 = not refused(e1.require_frozen)[0]
            (FR / "src/plus/e1.py").write_text("changed")
            r3 = refused(e1.require_frozen)[0]
            r4 = refused(e1.freeze)[0]
    e1.register()
    check("2dd freeze: sha256 of every file, the no-decision statement, the rerun record, UNSEAL line last; frozen once",
          unseal_ok and r4)
    check("2ee require_frozen: refused if not committed or if any frozen file changed", r1 and r2 and r3)

    # the real protocol on the synthetic seal: refused (no log) without UNSEAL; one log line with it
    lines0 = sum(1 for _ in open(e1.ACCESS_LOG))
    try:
        P.require_unsealed("triviaqa", "test", "e1"); pr1 = False
    except P.SealedError:
        pr1 = sum(1 for _ in open(e1.ACCESS_LOG)) == lines0
    e1.FINAL.write_text(f"UNSEAL triviaqa_e1 {rec['ids_sha256'][:16]}\n")
    P.require_unsealed("triviaqa", "test", "e1")
    pr2 = sum(1 for _ in open(e1.ACCESS_LOG)) == lines0 + 1 and json.loads(open(e1.ACCESS_LOG).read().splitlines()[-1])["fresh_set"] == "e1"
    check("2ff protocol (unchanged) with e1 registered: SEALED and NO log line before UNSEAL; one line per opening after", pr1 and pr2)
    (SD / "access_log.jsonl").write_text("".join('{"x": %d}\n' % k for k in range(245)))

    # rehearsal (scorers mocked; the real protocol is called for the rehearsal set): synthetic validation records and stored predictions
    for k, i in enumerate(va20):
        n_ = 7 + k
        torch.save({"hidden": torch.randn(3, n_, 8, generator=g).to(torch.bfloat16), "nbr_idx": torch.randint(0, n_, (3, n_, 4), generator=g).to(torch.int16),
                    "nbr_w": torch.rand(3, n_, 4, generator=g).to(torch.float16), "nbr_mask": torch.rand(3, n_, 4, generator=g) > 0.3,
                    "label": 0, "n_tokens": n_, "answer_start": 4}, e1.cdir(e1.BASE20) / "features" / f"{i}.pt")
    pv = e1.cdir(e1.VIEW_G) / "plus"; pv.mkdir(parents=True, exist_ok=True)
    vorder = ["t1", "t2", "a1", "a2", "a3", "v1", "v2"]
    pl = {k: np.random.default_rng(k == "mean").standard_normal((7, 3, 8)).astype(np.float16) for k in ("last", "mean")}
    for k in pl:
        np.save(pv / f"pooled_{k}.npy", pl[k])
    (pv / "pooled_ids.json").write_text(json.dumps({"ids": vorder, "pools": ["last", "mean"], "shape": [7, 3, 8], "dtype": "float16"}))
    (pv / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": 2 + j} for j, i in enumerate(vorder)}}))
    lab20 = {e["id"]: e["label"] for e in json.loads((e1.cdir(e1.BASE20) / "index.json").read_text())["examples"]}
    for vv in va20 + ["v3", "v4"]:
        lab20.setdefault(vv, 0)
    stored_p = {m: {i: [0.1 * (s + 1) + 0.3 * lab20[i] + 0.01 * j for s in range(5)] for j, i in enumerate(va20)} for m in ("g", "r", "p")}
    for run, m in ((e1.RUN_G, "g"), (e1.RUN_R, "r")):
        f_ = e1.run_path(run) / "eval" / "triviaqa"; f_.mkdir(parents=True, exist_ok=True)
        with open(f_ / "val_predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["id", "label", "n_answer"] + [f"p_seed{s}" for s in range(5)])
            for i in va20:
                w.writerow([i, lab20[i], 2, *stored_p[m][i]])
    f_ = e1.run_path(e1.RUN_P) / "plus_probes"; f_.mkdir(parents=True, exist_ok=True)
    with open(f_ / "val_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["id", "label"] + [f"saplma_seed{s}" for s in range(5)])
        for i in va20:
            w.writerow([i, lab20[i], *stored_p["p"][i]])
    seen = {"calls": [], "compact_ok": None, "plus_ok": None, "seal_dir": None}

    def fake_reh(mod, perturb=False):
        fset = [a for a in sys.argv if a.startswith("dataset.fresh_set=")][-1].split("=", 1)[1]
        name = "SAPLMA-5k" if mod == "src.plus.fresh_linear" else ("R-5k" if f"cache_tag={e1.VIEW_R}" in sys.argv else "GLEAN-5k")
        seen["calls"].append((name, fset)); seen["seal_dir"] = str(P.SEAL_DIR)
        P.require_unsealed("triviaqa", f"rehearsal {name}", fset)          # the real protocol, on the rehearsal seal
        rp = e1._reh_paths()
        tids = json.loads((rp["cache_a"] / "split.json").read_text())["test"]
        if name == "GLEAN-5k":
            seen["compact_ok"] = all(all(torch.equal(a_, b_) if torch.is_tensor(a_) else a_ == b_ for a_, b_ in
                                         ((torch.load(rp["cache_a"] / "features" / f"{i}.pt", weights_only=True)[kk],
                                           compact_record(torch.load(e1.cdir(e1.BASE20) / "features" / f"{i}.pt", weights_only=True))[kk])
                                          for kk in ("hidden", "nbr_idx", "nbr_w", "nbr_mask", "offset"))) for i in tids)
            pa = np.load(rp["cache_a"] / "plus" / "pooled_last.npy")
            seen["plus_ok"] = np.array_equal(pa, pl["last"][[vorder.index(i) for i in tids]]) and tids == va20
        m = {"GLEAN-5k": "g", "R-5k": "r", "SAPLMA-5k": "p"}[name]
        out_ = e1.score_outputs(fset)[name]; out_.parent.mkdir(parents=True, exist_ok=True); out_.write_text("{}")
        if name == "SAPLMA-5k":
            with open(out_.parent / "test_predictions.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["id", "label", "n_answer"] + [f"saplma_seed{s}" for s in range(5)])
                for i in tids:
                    w.writerow([i, lab20[i], 2, *stored_p[m][i]])
        else:
            for s in range(5):
                with open(out_.parent / f"seed{s}_predictions.csv", "w", newline="") as fh:
                    w = csv.writer(fh); w.writerow(["id", "label", "p", "n_answer"])
                    for j, i in enumerate(tids):
                        pp = stored_p[m][i][s] + (0.5 * (j % 2) * (s == 0 and perturb and name == "GLEAN-5k"))
                        w.writerow([i, lab20[i], pp, 2])
    acc0 = e1.sha_file(e1.ACCESS_LOG)
    with patched(e1, require_amendment=lambda: json.loads(e1.SEAL.read_text()), require_frozen=lambda: {},
                 guard_config=lambda *a, **k: {}, _runmod=fake_reh), contextlib.redirect_stdout(io.StringIO()):
        rr = e1.rehearse()
    rlog = e1._reh_paths()["seal_dir"] / "access_log.jsonl"
    check("2ff2 rehearsal: the three scoring calls of score_jobs, only the fresh-set name changed (e1rehearse), in order",
          seen["calls"] == [("GLEAN-5k", "e1rehearse"), ("R-5k", "e1rehearse"), ("SAPLMA-5k", "e1rehearse")]
          and all([a_ for a_ in x[2] if "fresh_set" not in a_] == [a_ for a_ in y[2] if "fresh_set" not in a_] and x[:2] == y[:2]
                  for x, y in zip(e1.score_jobs(e1.REH), e1.score_jobs())))
    check("2ff3 rehearsal caches built as the test caches: compact records = compact_record(FULL), pooled rows copied, validation order",
          seen["compact_ok"] and seen["plus_ok"])
    check("2ff4 rehearsal: the real protocol opened the REHEARSAL seal (3 lines in its own log); the access log byte-identical; "
          "protocol.SEAL_DIR restored", rr["result"] == "PASS" and sum(1 for _ in open(rlog)) == 3 and e1.sha_file(e1.ACCESS_LOG) == acc0
          and seen["seal_dir"].endswith("rehearsal/seal") and P.SEAL_DIR == SD)
    check("2ff5 rehearsal: nothing written to the e1 test caches or e1 outputs; AUROCs equal the stored validation results",
          rr["e1_untouched"] and all(x["ok"] for per in rr["comparison"]["methods"].values() for x in per)
          and not any(p_.parent.exists() for p_ in e1.score_outputs().values()))
    with patched(e1, require_amendment=lambda: json.loads(e1.SEAL.read_text()), require_frozen=lambda: {},
                 guard_config=lambda *a, **k: {}, _runmod=lambda mod: fake_reh(mod, perturb=True)), contextlib.redirect_stdout(io.StringIO()):
        rf = refused(e1.rehearse)
        last = [json.loads(l) for l in open(e1.STEPS)][-1]
    check("2ff6 a rehearsal mismatch (GLEAN-5k seed 0) FAILS and is logged",
          rf[0] and last["step"] == "rehearse" and last["result"] == "FAIL" and not last["comparison"]["methods"]["GLEAN-5k"][0]["ok"])
    fail_rec = last
    with patched(e1, require_amendment=lambda: json.loads(e1.SEAL.read_text()), require_frozen=lambda: {},
                 guard_config=lambda *a, **k: {}, _runmod=fake_reh), contextlib.redirect_stdout(io.StringIO()):
        e1.rehearse()

    # scoring: pre-checks, then exactly one opening per method
    with patched(e1, require_amendment=lambda: json.loads(e1.SEAL.read_text()), require_frozen=lambda: {}):
        (e1.OUT).mkdir(parents=True, exist_ok=True)
        ok_a, m_a = refused(e1.score_checks)                                   # check_compact FAILED above
        bl_lines = [json.loads(l) for l in open(e1.BUILD_LOG)]
        bl_lines.append({**[b for b in bl_lines if b["step"] == "check_compact"][-1], "result": "PASS", "n_differ": 0})
        bl_lines.append({"step": "test_pooled"})
        e1.BUILD_LOG.write_text("".join(json.dumps(b) + "\n" for b in bl_lines))
        for tag, scope in ((e1.TEST_A, "answer"), (e1.TEST_F, "all")):
            (e1.cdir(tag) / "index.json").write_text(json.dumps({"n": 5, "store_scope": scope, "examples": []}))
        with patched(e1, guard_config=lambda *a, **k: {}):
            ok_b = not refused(e1.score_checks)[0]
            with open(e1.STEPS, "a") as fh:
                fh.write(json.dumps(fail_rec) + "\n")
            blocked = refused(e1.score_checks)
            with patched(e1, require_amendment=lambda: json.loads(e1.SEAL.read_text()), require_frozen=lambda: {}, _runmod=fake_reh), \
                 contextlib.redirect_stdout(io.StringIO()):
                e1.rehearse()
            check("2ff7 scoring is refused unless the LAST rehearsal PASSED on the frozen file", ok_b and blocked[0] and "rehearsal" in blocked[1]
                  and not refused(e1.score_checks)[0], blocked[1][:80])
            with open(e1.ACCESS_LOG, "a") as f:
                f.write("{}\n")
            ok_c, m_c = refused(e1.score_checks)
            (SD / "access_log.jsonl").write_text("".join('{"x": %d}\n' % k for k in range(245)))
            calls = []

            def fake_score(mod):
                ov = sys.argv
                name = "SAPLMA-5k" if mod == "src.plus.fresh_linear" else ("R-5k" if f"cache_tag={e1.VIEW_R}" in ov else "GLEAN-5k")
                calls.append(name)
                with open(e1.ACCESS_LOG, "a") as f:
                    f.write(json.dumps({"dataset": "triviaqa", "fresh_set": "e1", "purpose": name}) + "\n")
                p_ = e1.score_outputs()[name]; p_.parent.mkdir(parents=True, exist_ok=True); p_.write_text("{}")
            with patched(e1, _runmod=fake_score), contextlib.redirect_stdout(io.StringIO()):
                sc = e1.score()
                again = refused(e1.score)
            check("2gg score: checks pass only with check_compact PASS and 245 access lines; refused at 246", ok_a and ok_b and ok_c,
                  f"{m_a[:50]} | {m_c[:50]}")
            check("2hh score: GLEAN-5k, R-5k, SAPLMA-5k each once, in that order; access log 245 -> 248; a second scoring refused",
                  calls == ["GLEAN-5k", "R-5k", "SAPLMA-5k"] and sc["access_after"] == 248 and again[0] and "ONCE" in again[1])
            for p_ in e1.score_outputs().values():
                shutil.rmtree(p_.parent)
            (SD / "access_log.jsonl").write_text("".join('{"x": %d}\n' % k for k in range(245)))
            calls.clear()

            def fake_score_bad(mod):
                fake_score(mod)
                if mod == "src.evaluate" and len(calls) == 2:
                    with open(e1.ACCESS_LOG, "a") as f:
                        f.write(json.dumps({"fresh_set": "e1"}) + "\n")       # an extra opening
            with patched(e1, _runmod=fake_score_bad), contextlib.redirect_stdout(io.StringIO()):
                stop = refused(e1.score)
            check("2ii score: any access-log count other than one per method STOPS before the next method", stop[0] and calls == ["GLEAN-5k", "R-5k"])

# =============================================================== part 3: the table (synthetic scores) and the model manifest
import e1_table as T  # noqa: E402
rs = np.random.default_rng(1)
n = 400
yt = (rs.random(n) < 0.35).astype(int)
idsT = [f"t{k:04d}" for k in range(n)]
TS = TMP / "table"
(TS / "docs").mkdir(parents=True)
outs = {"GLEAN-5k": TS / "g/eval/triviaqa_e1/summary.json", "R-5k": TS / "r/eval/triviaqa_e1/summary.json",
        "SAPLMA-5k": TS / "p/plus_probes/e1/summary_test.json"}


def write_scores(shift_g):
    shared = yt * 1.0 + rs.normal(0, 1.0, n)          # GLEAN and R share their scores up to seed noise (+ GLEAN's shift)
    for m, p_ in outs.items():
        p_.parent.mkdir(parents=True, exist_ok=True)
        base = yt * 0.8 + rs.normal(0, 1.0, n) if m == "SAPLMA-5k" else shared.copy()
        if m == "GLEAN-5k":
            base = base - shift_g * yt
        if m == "SAPLMA-5k":
            with open(p_.parent / "test_predictions.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["id", "label", "n_answer"] + [f"saplma_seed{s}" for s in range(5)])
                for k in range(n):
                    w.writerow([idsT[k], yt[k], 3, *[base[k] + rs.normal(0, .1) for _ in range(5)]])
            p_.write_text(json.dumps({"methods": {"saplma": {"test_length_controlled_auroc": {"mean": 0.7}}}}))
        else:
            for s in range(5):
                with open(p_.parent / f"seed{s}_predictions.csv", "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["id", "label", "p", "n_answer"])
                    for k in range(n):
                        w.writerow([idsT[k], yt[k], base[k] + rs.normal(0, .1), 3 + k % 5])
            p_.write_text(json.dumps({"length_controlled_auroc": {"mean": 0.7}}))


sealT = TS / "seal.json"
sealT.write_text(json.dumps({"ids": idsT}))
with patched(e1, score_outputs=lambda: outs, SEAL=sealT, OUT=TS / "o", STEPS=TS / "o/steps.jsonl", BUILD_LOG=TS / "bl.jsonl"), \
     patched(T, ROOT=TS, B=400), contextlib.redirect_stdout(io.StringIO()):
    write_scores(0.0)
    T.main()
    r0 = json.loads((TS / "docs/e1_results.json").read_text())
    write_scores(0.8)
    T.main()
    r1 = json.loads((TS / "docs/e1_results.json").read_text())
from sklearn.metrics import roc_auc_score  # noqa: E402
Pg = np.array([[float(r_["p"]) for r_ in sorted(csv.DictReader(open(outs["GLEAN-5k"].parent / f"seed{s}_predictions.csv")), key=lambda r_: r_["id"])] for s in range(5)])
check("3a AUROC rows = sklearn roc_auc_score", np.allclose(T.auroc_rows(yt, Pg), [roc_auc_score(yt, p) for p in Pg]))
check("3b primary: equal methods -> 'holds'; GLEAN much worse -> 'does not hold' (90% two-level lower end vs -0.015)",
      r0["primary"]["non_inferiority"] == "holds" and r1["primary"]["non_inferiority"] == "does not hold"
      and r0["primary"]["ci90_two_level"][0] > -0.015 >= r1["primary"]["ci90_two_level"][0],
      f"{r0['primary']['ci90_two_level']} / {r1['primary']['ci90_two_level']}")
# two-level interval = a brute-force loop with the documented generators
Bq = 300
qd = T.rng(0).integers(0, n, size=(Bq, n))
sdg, sdr = T.rng(1).integers(0, 5, size=(Bq, 5)), T.rng(2).integers(0, 5, size=(Bq, 5))
Pr = np.array([[float(r_["p"]) for r_ in sorted(csv.DictReader(open(outs["R-5k"].parent / f"seed{s}_predictions.csv")), key=lambda r_: r_["id"])] for s in range(5)])
v = [np.mean([roc_auc_score(yt[q], Pg[s][q]) for s in sdg[b]]) - np.mean([roc_auc_score(yt[q], Pr[s][q]) for s in sdr[b]]) for b, q in enumerate(qd)]
A = {"g": T.boot_aurocs(yt, Pg, qd), "r": T.boot_aurocs(yt, Pr, qd)}
tl = T.two_level(A, {"g": sdg, "r": sdr}, "g", "r", 0.90)
check("3c two-level interval = brute-force loop (same question draws, independent seed draws)",
      np.allclose(tl["ci"], [np.quantile(v, .05), np.quantile(v, .95)]))
check("3d secondary comparisons and question-level intervals present; draws hashed; B stated",
      set(r0["secondary"]) == {"GLEAN-5k - SAPLMA-5k", "R-5k - SAPLMA-5k", "GLEAN-5k - R-5k"}
      and "ci95_question_level" in r0["secondary"]["GLEAN-5k - R-5k"] and r0["question_draws_sha16"] and r0["B"] == 400)
with patched(e1, score_outputs=lambda: {**outs, "R-5k": TS / "missing.json"}):
    check("3e the table refuses before all three methods are scored", refused(T.load_scores, e1)[0])

import hf_manifest as H  # noqa: E402
HB = TMP / "hub"
for repo, rev in (("Qwen/Qwen2-7B-Instruct", "a" * 40), ("mistralai/Mistral-7B-Instruct-v0.2", "b" * 40)):
    dd = H.repo_dir(repo, HB)
    (dd / "refs").mkdir(parents=True); (dd / "refs" / "main").write_text(rev)
    (dd / "blobs").mkdir(); (dd / "snapshots" / rev).mkdir(parents=True)
    big = os.urandom(1000); hb = hashlib.sha256(big).hexdigest()
    (dd / "blobs" / hb).write_bytes(big); (dd / "blobs" / ("c" * 40)).write_text("{}")
    (dd / "snapshots" / rev / "model.safetensors").symlink_to(f"../../blobs/{hb}")
    (dd / "snapshots" / rev / "config.json").symlink_to(f"../../blobs/{'c' * 40}")
    (HB / ".locks" / dd.name).mkdir(parents=True)
with contextlib.redirect_stdout(io.StringIO()):
    mf = H.write(["Qwen/Qwen2-7B-Instruct"], out=TMP / "hfm.json", hub=HB)
    m = json.loads(mf.read_text())["repos"][0]
    okm = m["revision"] == "a" * 40 and len(m["files"]) == 2 and all(f["sha256"] == hashlib.sha256(((H.repo_dir(m["repo"], HB) / "blobs" / f["blob"])).read_bytes()).hexdigest() for f in m["files"])
    notallowed = refused(H.write, ["mistralai/Mistral-7B-Instruct-v0.2"], TMP / "hfm2.json", HB)[0]
    H.delete(mf, hub=HB)
check("3f model manifest: revision, every snapshot file and blob with bytes and sha256 (LFS names verified)", okm)
check("3g deletion removes exactly the listed model and its lock; Mistral stays; a model not on the user's list is refused",
      not H.repo_dir("Qwen/Qwen2-7B-Instruct", HB).exists() and not (HB / ".locks" / "models--Qwen--Qwen2-7B-Instruct").exists()
      and H.repo_dir("mistralai/Mistral-7B-Instruct-v0.2", HB).exists() and notallowed)

# =============================================================== part 4: PBS script and invariants
pbs = (ROOT / "run_e1.pbs").read_text()
check("4a run_e1.pbs: bash syntax, fixed GPU policy, job name tracklgd_*, TMPDIR in the project, never /tmp",
      subprocess.run(["bash", "-n", str(ROOT / "run_e1.pbs")]).returncode == 0 and "tracklgd_gpu_setup" in pbs
      and "#PBS -N tracklgd_e1" in pbs and 'TMPDIR="$PROJECT_DIR/outputs_e1/_tmp"' in pbs and all("/tmp" not in l.split("#")[0] for l in pbs.splitlines()))
check("4b GPU stages only through src.plus.e1 / e1_eff (each guarded); score is its own stage",
      all(s in pbs for s in ("test_gen)", "train_full)", "r5k)", "test_feats)", "efficiency)", "score)")))
check("4c every file under docs/fresh_test_ids/ is byte-identical to the start (access log still 248 lines)",
      snapshot(SEALDIR) == SNAP0 and sum(1 for _ in open(SEALDIR / "access_log.jsonl")) == 248)
# 4d was "no e1 seal or e1 output exists" at step 0; steps 1-7 create the seal, test generations and training records on purpose
check("4d e1 scored exactly once: every method's summary exists, access log 248, a second scoring is refused",   # since job 53773
      all(p.exists() for p in e1.score_outputs().values()) and sum(1 for _ in open(SEALDIR / "access_log.jsonl")) == 248
      and refused(e1.score_checks)[0])

n_ok = sum(ok for _, ok in RES)
print(f"\n{n_ok}/{len(RES)} checks passed")
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(0 if n_ok == len(RES) else 1)
