"""§25c CPU test (2026-11-24). Writes only under <WORK>. Reuses helpers of scripts/test_cwse13b.py (file recorder, tiny caches),
with the 7B shapes (32 layers, 4096). No model is loaded; nothing real is written.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONPATH=. python scripts/test_cwse7r.py <WORK dir> [test names ...]
"""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
WORK = Path(sys.argv[1]).resolve()
import test_cwse13b as H  # noqa: E402  (its helpers; its own checks are not run)

H.L13, H.D13 = 32, 4096
FAILS = []
ACC = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
WAITER, PBS = ROOT / "scripts" / "cwse7r_waiter.sh", ROOT / "run_cwse7r.pbs"
DS3 = ["squad", "nq_open", "svamp"]


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
    if not ok:
        FAILS.append(name)


def main():
    import torch
    torch.set_num_threads(2)
    WORK.mkdir(parents=True, exist_ok=True)
    acc0 = ACC.read_text()
    H.install_recorder()
    allt = (test_unchanged, test_config, test_seals, test_dev_ids, test_cleaning, test_no_test_before_final, test_dry_run, test_table,
            test_argv, test_waiter_lock, test_retry, test_structure)
    pick = sys.argv[2:]
    for t in [t for t in allt if not pick or t.__name__ in pick]:
        print(f"-- {t.__name__}")
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            check(f"{t.__name__} ran without an exception", False, repr(e))
    check("no line written to the real access log", ACC.read_text() == acc0)
    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    sys.exit(1 if FAILS else 0)


def test_unchanged():
    h = json.loads((ROOT / "docs" / "cwse13b_7b_files.json").read_text())["files"]
    diff = [f for f, v in h.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != v]
    check("the §25 7B files and results (cwse.yaml, cwse.py, run_cwse.pbs, cwse_waiter.sh, cwse_table.py, test_cwse.py, "
          "cwse_comparison.*) are byte-identical to their pre-§25b hashes", not diff, diff)
    import config_snapshot_25b as S
    old, new = json.loads(S.SNAP.read_text())["configs"], S.resolved()
    check("every pre-§25b config (316, incl. §25 cwse.yaml) still resolves identically", all(old[k] == new.get(k) for k in old))


def test_config():
    import src.plus.cwse as W
    import src.plus.cwse7r as R
    ok = True
    for ds in DS3:
        c, c7 = R.cfg_of(ds), W.cfg_of(ds)
        a, b = json.loads(json.dumps(c, default=str)), json.loads(json.dumps(c7, default=str))
        a.pop("llm_presets", None); b.pop("llm_presets", None)
        diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        ok &= diff <= {"cache_tag", "generation", "train"} and c["cache_tag"] == "cwse7r"
        ok &= {k for k in c["generation"] if c["generation"][k] != c7["generation"].get(k)} == {"max_new_tokens"} and c["generation"]["max_new_tokens"] == 64
        ok &= {k for k in c["train"] if c["train"][k] != c7["train"].get(k)} == {"run_name"} and c["train"]["run_name"] == "cwse7r_g"
        ok &= c["llm"]["preset"] == "llama2-7b-chat"
    check("cwse7r.yaml resolves EXACTLY as the §25 cwse.yaml except cache_tag (cwse7r), max_new_tokens (64) and the run name "
          "(cwse7r_g): same decoding, prompts, labels, G config, batch sizes", ok)


def test_seals():
    import src.plus.cwse7r as R
    import src.plus.protocol as P
    import src.utils.config as C
    R.register()
    ok = all(R.make_seals(check=True).values())
    bp = (ROOT / "docs" / "beat_plan.md").read_text()
    for ds in DS3:
        s = json.loads((R.SEAL_DIR / f"{ds}_cwse7r.json").read_text())
        src = json.loads((R.SEAL_DIR / f"{ds}_cwse.json").read_text())
        ok &= s["ids"] == src["ids"] and s["ids_sha256"] == src["ids_sha256"] and P._seal_key(ds, "cwse7r") == f"{ds}_cwse7r"
        ok &= len(re.findall(rf"^UNSEAL {ds}_cwse7r {s['ids_sha256'][:16]}$", bp, re.M)) == 1
        fo = C.fresh_overrides(R.cfg_of(ds, "cwse7r", ["dataset.fresh_set=cwse7r"]))
        ok &= fo[0] == "cache_tag=cwse7r_sealed" and any(x.startswith("dataset.files=[") for x in fo)
    c7 = __import__("src.plus.cwse", fromlist=["cfg_of"]).cfg_of("squad")
    ok &= C.fresh_overrides({**c7, "dataset": {**c7["dataset"], "fresh_set": "cwse"}})[0] == "cache_tag=cwse_sealed"
    check("seals <ds>_cwse7r = copies of <ds>_cwse (same ids / sha256), one UNSEAL line each (§25c.2); fresh_set=cwse7r -> "
          "llama2-7b-chat__cwse7r_sealed; the §25 fresh set cwse still -> __cwse_sealed", ok)


def test_dev_ids():
    import src.plus.cwse7r as R
    ok = True
    for ds in DS3:
        s = json.loads(R.write_devsplit(ds, cache_dir=WORK / "dev").read_text())
        s7 = json.loads((ROOT / "cache" / "llama2-7b-chat__cwse" / ds / "split.json").read_text())
        te = set(json.loads((R.SEAL_DIR / f"{ds}_cwse7r.json").read_text())["ids"])
        ok &= (s["train"], s["val"]) == (s7["train"], s7["val"]) and not (set(s["train"]) | set(s["val"])) & te
    check("dev splits = the §25 7B train / val ids exactly; disjoint from the sealed tests", ok)


def test_cleaning():
    import src.features.llm as LL
    import src.plus.cwse7r as R
    R.register()
    C = LL.clean_answer
    lead = "Here's the answer to your question in a few words taken directly from the passage:"
    cases = {lead + "\n\nRestrictive culture.": "Restrictive culture.", "The answer to the problem is:\n27": "27",
             "Here is the answer: U2": "U2", "Sure!\nDenver Broncos": "Denver Broncos", "Sure! The answer is 328.": "The answer is 328.",
             "Surely not.": "Surely not.", "Denver Broncos": "Denver Broncos", lead: lead}
    got = {k: C(k, True, True) for k in cases}
    check("§25c cleaning = the §25b.4 rule (the same function as 13B): ':' lead-in lines skipped (incl. the 7B SVAMP 'The answer to "
          "the problem is:'), ': ' clauses dropped, the §25 filler rules kept", got == cases and getattr(C, "_cwse13b_colon", False), got)
    code = ("import src.plus.cwse as W; W.register(); import src.features.llm as LL; "
            "print(repr(LL.clean_answer('The answer to the problem is:\\n27', True, True)))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=str(ROOT))
    check("the §25 wrapper alone (as every §25 job ran) is unchanged: 'The answer to the problem is:\\n27' -> the lead-in line",
          r.stdout.strip() == repr("The answer to the problem is:"), r.stdout + r.stderr[-200:])


def test_no_test_before_final():
    import src.plus.cwse7r as R
    from src.data.loaders import load_questions
    H.OPENED.clear(); H.REC["on"] = True
    try:
        for ds in DS3:
            load_questions(R.cfg_of(ds))
            R.write_devsplit(ds, cache_dir=WORK / "dev2")
    finally:
        H.REC["on"] = False
    bad = sorted({p for p in H.OPENED if "/docs/fresh_test_ids/" in p or "validation-00000" in p or "SVAMP/data/test-" in p})
    check("dev stage: no seal file and no test parquet opened", not bad, bad)
    out = WORK / "gout"
    args = ["--dataset", "svamp", "--override", "llm.preset=llama2-7b-chat", "dataset.fresh_set=cwse7r"]
    before = H.raises(lambda: R.guard(args, out), SystemExit)
    d = out / R.PRESET / "svamp"
    (d / "cwse7r_g" / "eval" / "svamp").mkdir(parents=True, exist_ok=True)
    (d / "cwse7r_g" / "eval" / "svamp" / "summary_val.json").write_text(json.dumps({"val_auroc": {"values": [0.7] * 5}}))
    for s in range(5):
        (d / "cwse7r_g" / f"seed{s}").mkdir(parents=True, exist_ok=True); (d / "cwse7r_g" / f"seed{s}" / "done.json").write_text("{}")
    (d / "cwse7r_probes" / "plus_probes").mkdir(parents=True, exist_ok=True)
    (d / "cwse7r_probes" / "plus_probes" / "summary_val.json").write_text(json.dumps({"methods": {"saplma": {}, "linear_last": {}, "linear_mean": {}}}))
    after = not H.raises(lambda: R.guard(args, out), SystemExit)
    other = (H.raises(lambda: R.guard(["--override", "llm.preset=llama2-13b-chat"], out), SystemExit)
             and H.raises(lambda: R.guard(["--override", "cache_tag=cwse"], out), SystemExit))
    check("the §25c wrapper refuses sealed steps until that dataset's §25c G (5 seeds) and probes are done, any other preset, and "
          "the §25 cache tag cwse", before and after and other)
    w = WAITER.read_text()
    pre = w[: w.index("# ---------------- FINAL stage")]
    pre = pre[: pre.index("if [ $MODE = argvtest ]")] + pre[pre.index("exec 7>"):]
    check("waiter: no seal or test file before the FINAL stage; the seal check and sealed steps after the training loop",
          not re.search(r"seals --check|splits --check|sealed_gen|STAGES=score|cwse7r_sealed", pre) and w.index("seals --check") > w.index('job "T $ds G'))


def test_dry_run():
    import transformers
    import src.features.llm as LL
    import src.plus.cwse7r as R
    root = WORK / "dry"
    proc, cache, out = root / "proc", root / "cache", root / "out"
    rng = np.random.default_rng(0)
    ov = ["llm.preset=llama2-7b-chat", f"paths.processed_dir={proc}", f"paths.cache_dir={cache}", f"paths.output_dir={out}"]
    o_llm, o_tok = LL.load_llm, transformers.AutoTokenizer.from_pretrained
    def stop(*a, **k):
        raise H.Stop()
    LL.load_llm, transformers.AutoTokenizer.from_pretrained = stop, stop
    def wrap(mod, ds, o):
        argv0 = list(sys.argv)
        try:
            R.main(["run", mod, "--dataset", ds, "--config", R.CFG, "--override", *o])
        finally:
            sys.argv = argv0
    res, H.OPENED[:] = {}, []
    H.REC["on"] = True
    try:
        for ds in DS3:
            r = res[ds] = {}
            wrap("src.data.prepare", ds, ov)
            p = R.W.pool(ds)
            r["prepare"] = sorted(json.loads(l)["id"] for l in open(proc / f"{ds}__cwse7r" / "questions.jsonl")) == sorted(p["blocks"]["train"] + p["blocks"]["val"])
            R.write_devsplit(ds, cache_dir=cache / "llama2-7b-chat__cwse7r")
            try:
                wrap("src.features.generate", ds, ov); r["generate"] = "no model load?"
            except H.Stop:
                r["generate"] = True
            tiny = root / f"tiny_{ds}"
            ids = [f"{ds}_x{k:02d}" for k in range(24)]
            td = tiny / "llama2-7b-chat__cwse7r" / ds
            H._fake_cache(td, ids, rng, pooled=False)
            moved = td / "features" / f"{ids[0]}.pt"
            moved.rename(td / "held.pt")
            tov = ["llm.preset=llama2-7b-chat", f"paths.processed_dir={proc}", f"paths.cache_dir={tiny}", f"paths.output_dir={out}",
                   "train.num_workers=0", "train.epochs=1", "train.seeds=[0]", "train.bf16=false"]
            for mod, key in (("src.features.extract", "extract"), ("src.plus.pool_features", "pool_features")):
                try:
                    wrap(mod, ds, tov); r[key] = "no model / tokenizer load?"
                except H.Stop:
                    r[key] = True
            (td / "held.pt").rename(moved)
            H._fake_cache(td, ids, rng, pooled=True)
            wrap("src.plus.probes", ds, tov + ["train.run_name=cwse7r_probes", "--methods", "saplma", "linear_last", "linear_mean"])
            r["probes"] = (out / "llama2-7b-chat" / ds / "cwse7r_probes" / "plus_probes" / "summary_val.json").exists()
            wrap("src.train", ds, tov)
            wrap("src.evaluate", ds, tov + ["--splits", "val"])
            r["train+eval (run cwse7r_g from the config)"] = (out / "llama2-7b-chat" / ds / "cwse7r_g" / "eval" / ds / "summary_val.json").exists()
    finally:
        H.REC["on"] = False
        LL.load_llm, transformers.AutoTokenizer.from_pretrained = o_llm, o_tok
    check("dry run through the §25c wrapper on CPU (3 datasets): prepare for real, generate / extract / pool_features up to the "
          "stubbed model load, probes, train and evaluate on tiny 32 x 4096 caches; run names cwse7r_*", all(v is True for r in res.values() for v in r.values()), res)
    bad = sorted({p for p in H.OPENED if "/docs/fresh_test_ids/" in p or "validation-00000" in p or "SVAMP/data/test-" in p})
    check("dry run: no seal or test file opened", not bad, bad)


def test_table():
    import cwse7r_table as T
    import final_tables_mllm as FT
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(4)
    out, cache = WORK / "tout", WORK / "tcache"
    for ds, n in (("squad", 1200), ("nq_open", 1200), ("svamp", 300)):
        ids = [f"{ds}_{i:04d}" for i in rng.permutation(n)]
        y = (rng.random(n) < 0.4).astype(int)
        d = out / T.P / ds / "cwse7r_g" / "eval" / f"{ds}_cwse7r"; d.mkdir(parents=True, exist_ok=True)
        a = []
        for s in range(5):
            p = 1 / (1 + np.exp(-(1.5 * y + rng.normal(0, 1, n))))
            with open(d / f"seed{s}_predictions.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["id", "label", "p"]); w.writerows(zip(ids, y, p))
            a.append(roc_auc_score(y, p))
        (d / "summary.json").write_text(json.dumps({"test_auroc": {"mean": float(np.mean(a))}}))
        pb = out / T.P / ds / "cwse7r_probes" / "plus_probes" / "cwse7r"; pb.mkdir(parents=True, exist_ok=True)
        cols, res = {}, {}
        for m in ("saplma", "linear_last", "linear_mean"):
            a = []
            for s in range(5):
                cols[f"{m}_seed{s}"] = 1 / (1 + np.exp(-(1.0 * y + rng.normal(0, 1, n)))); a.append(roc_auc_score(y, cols[f"{m}_seed{s}"]))
            res[m] = {"test_auroc": {"mean": float(np.mean(a))}}
        with open(pb / "test_predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["id", "label"] + list(cols))
            for j in rng.permutation(n):
                w.writerow([ids[j], y[j]] + [cols[c][j] for c in cols])
        (pb / "summary_test.json").write_text(json.dumps({"methods": res}))
        sd = cache / f"{T.P}__cwse7r_sealed" / ds / "plus"; sd.mkdir(parents=True, exist_ok=True)
        (sd / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": int(rng.integers(1, 9)), "mean_logprob": float(-rng.random() - 0.3 * t)}
                                                                 for i, t in zip(ids, y)}}))
    docs = WORK / "tdocs"; docs.mkdir(exist_ok=True)
    (docs / "cwse_comparison.json").write_text((ROOT / "docs" / "cwse_comparison.json").read_text())
    r = T.main(out=out, cache=cache, docs=docs)
    L = T.load(out, cache, "svamp")
    D = FT.draws([300])
    g = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["G"]["P"]]) for d in D])
    s = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["SAPLMA"]["P"]]) for d in D])
    md = (docs / "cwse7r_comparison.md").read_text()
    o25 = json.loads((ROOT / "docs" / "cwse_comparison.json").read_text())["results"]["squad"]["methods"]["G"]["auroc"]
    check("table: C2 by hand over the same draws; C1 against the 7B CWSE values (0.748 / 0.722 / 0.843); the ORIGINAL §25 numbers "
          "and claims alongside; the declared-second-look note",
          np.allclose(r["svamp"]["claims"]["C2"]["ci95"], FT.q(g - s)) and r["svamp"]["claims"]["C1"]["cwse_reported"] == 0.843
          and f"{o25:.4f}" in md and "DECLARED second look" in md and md.count("**C1**") == 3 and ("(holds)" in md or "(does not hold)" in md))


def test_argv():
    st, rec = WORK / "qsub_stub.sh", WORK / "qsub_argv.bin"
    st.write_text(f"#!/bin/bash\nprintf '%s\\0' \"$@\" > '{rec}'\necho 99999.stub\n"); st.chmod(0o755)
    r = subprocess.run(["bash", str(WAITER), "--argv-test"], env={**os.environ, "CWSE7R_QSUB": str(st), "CWSE7R_LOGDIR": str(WORK / "alogs")},
                       capture_output=True, text=True, timeout=60)
    a = [x.decode() for x in rec.read_bytes().split(b"\0")[:-1]] if rec.exists() else []
    check("qsub argv: a -v value with spaces reaches qsub as ONE argument (run_cwse7r.pbs)",
          r.returncode == 0 and len(a) == 5 and a[-1] == "run_cwse7r.pbs" and "STAGES=sealed_gen score" in a[3], a)
    w = WAITER.read_text()
    q = [l for l in w.splitlines() if '"$QSUB"' in l and not l.lstrip().startswith("#")]
    jobs = [l.strip() for l in re.sub(r"\\\n\s*", " ", w).splitlines() if l.strip().startswith('job "')]
    check("one quoted qsub call; all 5 job kinds (+ the --retry-test hook) pass one quoted -v value",
          len(q) == 1 and '-v "$vars"' in q[0] and len(jobs) == 6 and all(re.search(r'\d\d:\d\d:\d\d\s+"DATASET=[^"]*"$', j) for j in jobs))


def test_waiter_lock():
    logs = WORK / "wlogs"; logs.mkdir(exist_ok=True)
    st, rec = WORK / "qsub_stub2.sh", WORK / "qsub_argv2.bin"
    st.write_text(f"#!/bin/bash\nprintf '%s\\0' \"$@\" > '{rec}'\necho 99999.stub\n"); st.chmod(0o755)
    lock = logs / ".cwse13b_waiter.lock"
    env = {**os.environ, "CWSE7R_LOGDIR": str(logs), "CWSE7R_QSUB": str(st)}
    fh = open(lock, "w"); fcntl.flock(fh, fcntl.LOCK_EX)
    p = subprocess.Popen(["bash", str(WAITER), "--lock-test"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(4)
    blocked = p.poll() is None
    lg = "".join(f.read_text() for f in logs.glob("cwse7r_waiter_*.log"))
    fcntl.flock(fh, fcntl.LOCK_UN); fh.close()
    try:
        rc = p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill(); rc = -1
    lg2 = "".join(f.read_text() for f in logs.glob("cwse7r_waiter_*.log"))
    check("§25c waiter BLOCKS while the 13B waiter's lock is held (still waiting after 4 s) and proceeds when it is released",
          blocked and "waiting for the lock" in lg and "lock acquired" not in lg and rc == 0 and "lock acquired" in lg2)
    (logs / "cwse13b_waiter_20261125_010000.log").write_text("x §25b CWSE 13B waiter started (pid 1; mode run); log x\nx STOPPED: DG squad ...\n")
    r1 = subprocess.run(["bash", str(WAITER), "--lock-test"], env=env, capture_output=True, text=True, timeout=60)
    check("§25c.3: with the 13B waiter STOPPED (or never run) the §25c waiter proceeds (no 13B ALL DONE gate); nothing submitted",
          r1.returncode == 0 and "lock acquired and HELD" in r1.stderr and "cwse13b_waiter.sh STOPPED" not in r1.stderr and not rec.exists())


def test_retry():
    H.check_retry(WAITER, "cwse7r", WORK / "retry", check)
    lk = WORK / "lk" / "logs" / ".cwse13b_waiter.lock"
    rc, lg, n, probe = H.retry_case(WAITER, "cwse7r", WORK / "lk", 1, env_extra={"CWSE7R_LOCK13": str(lk)}, lock_probe=lk)
    check("§25c waiter HOLDS logs/.cwse13b_waiter.lock at every submission (the 13B waiter cannot start a job meanwhile)",
          rc == 0 and n == 2 and probe == ["held", "held"], (rc, n, probe))


def test_structure():
    w, p = WAITER.read_text(), PBS.read_text()
    check("run_cwse7r.pbs: the §25c wrapper, 7B preset, offload 8 (as §25), run names cwse7r_g / cwse7r_probes only (never the §25 "
          "cwse_g / cwse_probes), fresh set cwse7r only in sealed_gen / score",
          "W=(python -m src.plus.cwse7r run)" in p and "llm.preset=llama2-7b-chat" in p and "llm.offload_gpu_gib=8" in p
          and not re.search(r"\bcwse_g\b|\bcwse_probes\b|cwse13b", p.replace("§25b", "")) and p.count("dataset.fresh_set=cwse7r") == 3)
    check("§25c waiter: waits for and holds logs/.cwse13b_waiter.lock, no 13B ALL DONE gate (§25c.3); 3 datasets; 7B outputs / caches "
          "with the cwse7r tags; 3 UNSEAL lines; its own lock; bash -n of waiter and PBS",
          '$LOGDIR/.cwse13b_waiter.lock' in w and "flock 8; }" in w and "prev_status" not in w and "ALLDONE" not in w and 'DATASETS="squad nq_open svamp"' in w and "= 3 ]" in w
          and "__cwse7r" in w and ".cwse7r_waiter.lock" in w and "cwse7r_g/eval" in w
          and all(subprocess.run(["bash", "-n", str(f)]).returncode == 0 for f in (WAITER, PBS)))


if __name__ == "__main__":
    main()
