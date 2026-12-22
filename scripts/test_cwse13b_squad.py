"""§28 Part A tests (CPU). Run in chunks:
    python scripts/test_cwse13b_squad.py frozen wrapper b2 smoke guard   # chunk 1 (b2: §28.9 batch-2 override)
    python scripts/test_cwse13b_squad.py waiter                          # chunk 2 (stubbed qsub: retry, deadline, lock, quoting)
    python scripts/test_cwse13b_squad.py table check                     # chunk 3
    python scripts/test_cwse13b_squad.py --frozen-only                   # used by the waiter: the §25b files are unchanged
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
WAITER, SMOKE = ROOT / "scripts" / "cwse13b_squad_waiter.sh", ROOT / "run_cwse13b_squad_smoke.pbs"
WRAP = Path(os.environ.get("C13SQ_WRAP") or ROOT / "run_cwse13b_squad.pbs")   # §28.10: the staged wrapper can be tested before it is installed
WORK = Path(tempfile.mkdtemp(prefix="t_c13sq_", dir=os.environ.get("TMPDIR", "/tmp")))
FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  [{str(info)[:400]}]"), flush=True)
    if not ok:
        FAILS.append(name)


def test_frozen():
    d = json.loads((ROOT / "docs" / "cwse13b_squad_frozen_files.json").read_text())["files"]
    bad = [f for f, h in d.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    check(f"the {len(d)} §25b / shared files Part A runs are unchanged (sha256 snapshot of 2026-11-29)", not bad, bad)


def test_wrapper():
    fake = WORK / "proj"; fake.mkdir()
    (fake / "run_cwse13b.pbs").write_text('echo "DATASET=$DATASET STAGES=$STAGES"\n')
    r = subprocess.run(["bash", str(WRAP)], env={**os.environ, "PROJECT_DIR": str(fake), "STAGES": "dev_gen"}, capture_output=True, text=True)
    r2 = subprocess.run(["bash", str(WRAP)], env={**os.environ, "PROJECT_DIR": str(fake), "STAGES": "dev_gen", "DATASET": "nq_open"},
                        capture_output=True, text=True)
    w = WRAP.read_text()
    check("wrapper: runs the UNCHANGED run_cwse13b.pbs with DATASET=squad and the given STAGES; refuses another dataset",
          r.returncode == 0 and r.stdout.strip() == "DATASET=squad STAGES=dev_gen" and r2.returncode == 2
          and 'exec bash "$PROJECT_DIR/run_cwse13b.pbs"' in w, (r.stdout, r.stderr, r2.returncode))
    s = SMOKE.read_text()
    check("smoke script: new scratch tag cwse13b28_smoke only, offload 10, no rm, prints the 20 triples, peak memory and feature files",
          "cache_tag=cwse13b28_smoke" in s and "llm.offload_gpu_gib=10" in s and "rm -" not in s and "ALL 20" in s and "peak GPU memory" in s
          and "feature files" in s and "dataset.fresh_set" not in s)


def test_smoke():
    import src.plus.cwse13b as C13
    import src.plus.cwse13b_squad as S
    proc, cache = WORK / "sp", WORK / "sc"
    ids = S.smoke_prep(proc_dir=proc, cache_dir=cache)
    qs = [json.loads(l) for l in open(proc / "squad__cwse13b28_smoke" / "questions.jsonl")]
    tr = set(C13.dev_blocks("squad")[0])
    L = [len(q["context"] or "") + len(q["question"]) for q in qs]
    check("smoke prep: 20 SQuAD DEV train-pool questions, longest prompts first, into the scratch tag only",
          len(ids) == 20 and set(ids) <= tr and L == sorted(L, reverse=True) and (cache / "squad" / "split.json").exists())
    try:
        S.smoke_prep(proc_dir=proc, cache_dir=cache); ok = False
    except SystemExit as e:
        ok = "exists" in str(e)
    check("smoke prep refuses when the scratch files exist (no deletion by code)", ok)


def test_guard():
    import src.plus.cwse13b as C13
    out = WORK / "gout"
    try:
        C13.guard(["--dataset", "squad", "dataset.fresh_set=cwse13b"], out=out); ok = False
    except SystemExit as e:
        ok = "REFUSED" in str(e)
    check("the unchanged §25b guard refuses the SQuAD sealed step before G (5 seeds) + probes exist", ok)
    w = WAITER.read_text()
    i_tr, i_sc, i_cv, i_sg = (w.index(k) for k in ('py "$(trained)" || die', "run python -m src.plus.cwse13b_squad sealcheck",
                                                   "src.plus.cwse13b_squad cwse_value >>", 'job "SG squad'))
    dev = w[w.index("squad: development\"") : w.index("FINAL stage (sealed test)\"")]
    check("waiter order: no sealed step / seal file before the FINAL stage; there: trained -> sealcheck -> CWSE value confirmed -> SG -> SC",
          i_tr < i_sc < i_cv < i_sg < w.index('job "SC squad') and "sealed_gen" not in dev and "sealcheck" not in dev and "fresh_set" not in w, dev[:200])
    import src.plus.cwse13b_squad as S
    r = S.seal_check()
    # §28.9: after the SG attempts the seal HAS been opened by prepare ("build the cwse13b test pool"); allowed only if nothing was scored
    acc = [json.loads(l) for l in open(ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl") if l.strip()]
    acc = [a for a in acc if a.get("dataset") == "squad" and a.get("fresh_set") == "cwse13b"]
    only_prep = all(a["purpose"].startswith("build the cwse13b test pool") for a in acc)
    check("seal squad_cwse13b = squad_cwse (ids, sha256); §25b.3 UNSEAL line present; not opened, or opened only by the SG prepare step "
          "(no scoring line)", r["seal_equals_squad_cwse"] and r["unseal_line"] and r["n"] == 1200
          and (not r["opened_before"] or (acc and only_prep)), (r, [a["purpose"] for a in acc]))
    p = WORK / "plan.md"
    p.write_text("x\n")
    v0 = S.cwse_value(p)
    p.write_text("x\nCWSE13B_SQUAD_CONFIRMED 0.754\n")
    check("CWSE value: None until the user's confirmation line exists; then read from it (0.754)", v0 is None and S.cwse_value(p) == 0.754)


def test_waiter():
    import test_cwse13b as H
    H.check_retry(WAITER, "cwse13b_squad", WORK / "retry", check)
    now = int(time.time())
    rc, lg, n, _ = H.retry_case(WAITER, "cwse13b_squad", WORK / "dl1", 0, env_extra={"CWSE13B_SQUAD_DEADLINE": str(now + 3600), "CWSE13B_SQUAD_WT": "10:00:00"})
    rc2, lg2, n2, _ = H.retry_case(WAITER, "cwse13b_squad", WORK / "dl2", 0, env_extra={"CWSE13B_SQUAD_DEADLINE": str(now + 2 * 3600), "CWSE13B_SQUAD_DL_EXTRA": "4"})
    rc3, lg3, n3, _ = H.retry_case(WAITER, "cwse13b_squad", WORK / "dl3", 0, env_extra={"CWSE13B_SQUAD_DEADLINE": str(now + 6 * 3600), "CWSE13B_SQUAD_DL_EXTRA": "4"})
    check("deadline 2026-12-02 23:59 IST (§28.A): a job that would end after it is NOT submitted (Part A dropped, seal closed); the sealed "
          "step needs + the scoring walltime (10 min + 4 h vs 2 h: dropped; vs 6 h: submitted)",
          rc == 0 and n == 0 and "PART A DROPPED" in lg and rc2 == 0 and n2 == 0 and "dropped=1" in lg2 and rc3 == 0 and n3 == 1
          and "dropped=0" in lg3, (n, n2, n3, lg[-300:]))
    rc4, lg4, n4, _ = H.retry_case(WAITER, "cwse13b_squad", WORK / "dl4", 2, env_extra={"CWSE13B_SQUAD_DEADLINE": str(now + 6 * 3600), "CWSE13B_SQUAD_DL_EXTRA": "4"})
    check("OOM retries re-check the deadline (fits: 3 submissions, done)", rc4 == 0 and n4 == 3 and lg4.count("deadline ok") == 3, (n4, lg4[-400:]))
    dflt = subprocess.run(["bash", "-c", "date -d '2026-12-02 23:59:59 +0530' +%s"], capture_output=True, text=True).stdout.strip()
    check("default deadline = 2026-12-02 23:59:59 +0530", f"date -d '2026-12-02 23:59:59 +0530' +%s" in WAITER.read_text() and dflt.isdigit())
    _, _, _, probe = H.retry_case(WAITER, "cwse13b_squad", WORK / "lk", 1, lock_probe=WORK / "lk" / "logs" / ".cwse13b_waiter.lock")
    check("the waiter HOLDS the shared lock logs/.cwse13b_waiter.lock at every submission", probe == ["held", "held"], probe)
    st = WORK / "argv"; st.mkdir()
    (st / "qsub").write_text(f'#!/bin/bash\nfor a in "$@"; do echo "[$a]"; done > "{st}/argv"\necho 1.stub\n'); (st / "qsub").chmod(0o755)
    subprocess.run(["bash", str(WAITER), "--argv-test"], env={**os.environ, "CWSE13B_SQUAD_QSUB": str(st / "qsub")}, capture_output=True)
    a = (st / "argv").read_text().split("\n")
    check("qsub -v value is ONE argument (spaces kept)", "[STAGES=sealed_gen score,FRESH_MIN_GB=8]" in a and "[run_cwse13b_squad.pbs]" in a, a)
    w = WAITER.read_text()
    check("waiter: gates dev 10 GB / sealed 8 GB; own instance lock; queue-empty start; 13B weights; UNSEAL line; frozen-file check; "
          "the dropped path writes 'not run (compute)'", '120 10 \\' in w and '120 8 \\' in w and ".cwse13b_squad_instance.lock" in w
          and "wait_queue_empty" in w and "model_ok" in w and "UNSEAL squad_cwse13b" in w and "--frozen-only" in w and "--dropped" in w)


def _synthetic(out, cache, rng, n=1200):
    from sklearn.metrics import roc_auc_score
    import cwse13b_table as T
    ids = [f"squad_{i:04d}" for i in rng.permutation(n)]
    y = (rng.random(n) < 0.3).astype(int)
    d = out / T.P / "squad" / "cwse_g" / "eval" / "squad_cwse13b"; d.mkdir(parents=True)
    a = []
    for s in range(5):
        p = 1 / (1 + np.exp(-(1.6 * y + rng.normal(0, 1, n))))
        with open(d / f"seed{s}_predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["id", "label", "p"]); w.writerows(zip(ids, y, p))
        a.append(roc_auc_score(y, p))
    (d / "summary.json").write_text(json.dumps({"test_auroc": {"mean": float(np.mean(a))}}))
    pb = out / T.P / "squad" / "cwse_probes" / "plus_probes" / "cwse13b"; pb.mkdir(parents=True)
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
    sd = cache / f"{T.P}__cwse13b_sealed" / "squad" / "plus"; sd.mkdir(parents=True)
    (sd / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": int(rng.integers(1, 9)), "mean_logprob": float(-rng.random())} for i in ids}}))


def test_table():
    import cwse13b_squad_table as TT
    import cwse13b_table as T
    import final_tables_mllm as FT
    out, cache, docs = WORK / "tout", WORK / "tcache", WORK / "tdocs"; docs.mkdir()
    _synthetic(out, cache, np.random.default_rng(7))
    plan = WORK / "tplan.md"; plan.write_text("no confirmation\n")
    try:
        TT.main([], out=out, cache=cache, docs=docs, plan=plan); ok = False
    except SystemExit as e:
        ok = "not confirmed" in str(e)
    check("table refuses to score before the CWSE value is confirmed", ok)
    plan.write_text("CWSE13B_SQUAD_CONFIRMED 0.754\n")
    c = TT.main([], out=out, cache=cache, docs=docs, plan=plan)
    L = T.load(out, cache, "squad"); D = FT.draws([1200])
    g = np.array([FT.stat_auc([(L["y"], L["M"]["G"]["P"])], d) for d in D]); s = np.array([FT.stat_auc([(L["y"], L["M"]["SAPLMA"]["P"])], d) for d in D])
    md = (docs / "cwse13b_squad_comparison.md").read_text()
    check("table: C1 = GLEAN − SAPLMA paired CI over the same draws (by hand); C2 vs the confirmed 0.754 on (b) = 3 subsets of 400; "
          "CWSE / SAPLMA / GLEAN rows", np.allclose(c["claims"]["C1"]["ci95"], FT.q(g - s)) and c["claims"]["C2"]["cwse_reported"] == 0.754
          and len(c["methods"]["G"]["cwse_style_subsets"]) == 3 and "| CWSE (reported) |" in md and "| GLEAN (G) |" in md and "| SAPLMA |" in md
          and "**C1** GLEAN − SAPLMA" in md and "**C2** GLEAN (b)" in md)
    TT.main(["--dropped"], out=out, cache=cache, docs=docs, plan=plan)
    check("table --dropped: 'not run (compute)'", "not run (compute)" in (docs / "cwse13b_squad_comparison.md").read_text()
          and json.loads((docs / "cwse13b_squad_comparison.json").read_text())["status"].startswith("not run (compute)"))


def test_check():
    logs = WORK / "clogs"; logs.mkdir()
    st = WORK / "cst"; st.mkdir()
    (st / "qselect").write_text("#!/bin/bash\n"); (st / "qselect").chmod(0o755)
    n0 = sum(1 for _ in open(ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"))
    r = subprocess.run(["bash", str(WAITER), "--check"], env={**os.environ, "CWSE13B_SQUAD_LOGDIR": str(logs), "CWSE13B_SQUAD_QSELECT": str(st / "qselect")},
                       capture_output=True, text=True, timeout=900)
    lg = "".join(f.read_text() for f in logs.glob("cwse13b_squad_waiter_*.log"))
    n1 = sum(1 for _ in open(ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"))
    check("waiter --check: exit 0, ALL DONE (--check), DG / P / T / SG / SC listed, nothing submitted, access log unchanged",
          r.returncode == 0 and "ALL DONE (--check)" in lg and all(k in lg for k in ("DG squad", "P squad", "T squad", "SG squad", "SC squad"))
          and "submitted" not in lg.replace("would be submitted", "") and n0 == n1, (r.returncode, lg[-800:]))
    print(lg)


def test_b2():
    """§28.9 / §28.10 / §28.12: sealed_gen: free-memory gate (>= 10 GiB), then a per-job copy of run_cwse13b.pbs with ONE changed line
    (§28.12: offload 6 GiB, generation batch 1); other stages unchanged, no gate."""
    real = (ROOT / "run_cwse13b.pbs").read_text()
    off = 'OFF="llm.offload_gpu_gib=10 llm.offload_skip_if_free_gib=1000"'
    check("b2: the real run_cwse13b.pbs has the OFF line exactly once", real.splitlines().count(off) == 1)
    fake = WORK / "projb2"; (fake / "logs").mkdir(parents=True)
    body = "line one\n" + off + "\necho \"STAGES=$STAGES OFF=$OFF\"\n"
    (fake / "run_cwse13b.pbs").write_text(body)
    env = {**os.environ, "PROJECT_DIR": str(fake), "PBS_JOBID": "t1", "C13SQ_FREE_CMD": "echo 12.30", "C13SQ_GATE_SLEEP": "0", "C13SQ_GATE_CHECKS": "3"}
    r = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "sealed_gen"}, capture_output=True, text=True)
    cp = fake / "logs" / "cwse13b_squad_sealedgen_o6b1_t1.sh"
    diff = list(zip(body.splitlines(), cp.read_text().splitlines())) if cp.exists() else []
    nd = sum(a != b for a, b in diff)
    gl = (fake / "logs" / "cwse13b_squad_gate_t1.log").read_text() if (fake / "logs" / "cwse13b_squad_gate_t1.log").exists() else ""
    check("b2: sealed_gen -> OFF = offload 6 + generation.batch_size=1 (§28.12); the saved copy differs in exactly one line; the source is unchanged",
          r.returncode == 0 and r.stdout.strip() == "STAGES=sealed_gen OFF=llm.offload_gpu_gib=6 llm.offload_skip_if_free_gib=1000 generation.batch_size=1"
          and nd == 1 and len(diff) == len(body.splitlines()) and (fake / "run_cwse13b.pbs").read_text() == body, (r.stdout, r.stderr, nd))
    check("b2: gate passes at the first check when >= 10 GiB is free (logged; 10.00 passes, threshold from §28.12)", gl.count("gate check") == 1 and "12.30 GiB free" in gl and "need >= 10)" in gl, gl)
    r8 = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "sealed_gen", "PBS_JOBID": "t8", "C13SQ_FREE_CMD": "echo 10.00"}, capture_output=True, text=True)
    r9 = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "sealed_gen", "PBS_JOBID": "t9", "C13SQ_FREE_CMD": "echo 9.99"}, capture_output=True, text=True)
    w = WRAP.read_text()
    check("b2: threshold exactly 10 GiB (10.00 runs, 9.99 waits -> exit 4); defaults 10 min x 73 checks (12 h)",
          r8.returncode == 0 and r9.returncode == 4 and 'GATE_SLEEP="${C13SQ_GATE_SLEEP:-600}"' in w and 'GATE_CHECKS="${C13SQ_GATE_CHECKS:-73}"' in w,
          (r8.returncode, r9.returncode))
    r2 = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "dev_gen", "PBS_JOBID": "t0"}, capture_output=True, text=True)
    r3 = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "sealed_gen score"}, capture_output=True, text=True)
    r5 = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "score", "PBS_JOBID": "t5"}, capture_output=True, text=True)
    check("b2: other stages run the unchanged script (no override, no gate); sealed_gen with another stage is refused",
          r2.returncode == 0 and r2.stdout.strip() == "STAGES=dev_gen OFF=llm.offload_gpu_gib=10 llm.offload_skip_if_free_gib=1000"
          and r5.returncode == 0 and "batch_size" not in r5.stdout and not (fake / "logs" / "cwse13b_squad_gate_t0.log").exists()
          and not (fake / "logs" / "cwse13b_squad_gate_t5.log").exists() and r3.returncode == 2, (r2.stdout, r5.stdout, r3.returncode, r3.stderr))
    r6 = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "sealed_gen", "PBS_JOBID": "t6", "C13SQ_FREE_CMD": "echo 4.57"},
                        capture_output=True, text=True)
    g6 = (fake / "logs" / "cwse13b_squad_gate_t6.log").read_text() if (fake / "logs" / "cwse13b_squad_gate_t6.log").exists() else ""
    check("b2: gate never satisfied -> exit 4 after all checks, nothing run, no copy, no 'CUDA out of memory' text (the waiter stops)",
          r6.returncode == 4 and r6.stdout == "" and g6.count("gate check") == 3 and "exit 4" in g6
          and not (fake / "logs" / "cwse13b_squad_sealedgen_o6b1_t6.sh").exists() and "out of memory" not in (r6.stderr + g6).lower(), (r6, g6))
    r7 = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "sealed_gen", "PBS_JOBID": "t7", "C13SQ_FREE_CMD": "exit 3"},
                        capture_output=True, text=True)
    check("b2: a failing memory check counts as 0 GiB free (no crash, no run)", r7.returncode == 4 and r7.stdout == "", r7)
    (fake / "run_cwse13b.pbs").write_text(body.replace(off, off + "  # changed"))
    r4 = subprocess.run(["bash", str(WRAP)], env={**env, "STAGES": "sealed_gen", "PBS_JOBID": "t2"}, capture_output=True, text=True)
    wl = WAITER.read_text().splitlines()[37]
    check("§28.12a: waiter line 38 sets WT_SG=32:00:00 (WT_DG 16 h, WT_SC 4 h unchanged); qsub gets -l walltime=$wt",
          wl.startswith("WT_DG=16:00:00; WT_SG=32:00:00; WT_SC=04:00:00") and '"$QSUB" -l "walltime=$wt"' in WAITER.read_text(), wl)
    check("b2: refuses if the OFF line is not found exactly once", r4.returncode == 2 and not (fake / "logs" / "cwse13b_squad_sealedgen_o6b1_t2.sh").exists(), r4)


TESTS = {"frozen": test_frozen, "wrapper": test_wrapper, "b2": test_b2, "smoke": test_smoke, "guard": test_guard, "waiter": test_waiter,
         "table": test_table, "check": test_check}

if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--frozen-only"]:
        test_frozen(); shutil.rmtree(WORK, ignore_errors=True); sys.exit(1 if FAILS else 0)
    for k in args or list(TESTS):
        TESTS[k]()
    shutil.rmtree(WORK, ignore_errors=True)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
