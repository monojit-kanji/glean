"""§21 CPU test (2026-11-22). Writes only under <WORK>. Reads no real sealed id: the seal tests use SYNTHETIC seal files (ids
taken from the §20 TRAIN blocks) in a scratch seal folder with a scratch access log; the waiter tests use a scratch lock and
log folder. Real files read: configs, the §20 pool files (train / val ids), raw question files, the two waiter scripts.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_mllm_final.py <WORK dir>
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
FAILS = []
CFG = str(ROOT / "configs" / "experiments" / "mllm.yaml")
ACC = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
WAITER = ROOT / "scripts" / "mllm_final_waiter.sh"


def check(name, ok, info=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)
    if not ok:
        FAILS.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


def sha(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    acc0 = ACC.read_text()
    test_registration_and_seal()
    test_declaration()
    test_tables_draws()
    test_waiter()
    test_mistral_config()
    check("no line written to the real access log", ACC.read_text() == acc0)
    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


# ---------------------------------------------------------------- registration + seal (synthetic seals)
def test_registration_and_seal():
    import src.plus.protocol as P
    import src.utils.config as C
    from src.utils.config import load_config
    o_key, o_fo = P._seal_key, C.fresh_overrides
    before = {"fresh3": o_key("triviaqa", "fresh3"), "a20": o_key("sciq", "fresh_a20")}
    c20 = load_config(CFG, "sciq", ["cache_tag=short_a20_6k5", "dataset.fresh_set=fresh_a20"])
    fo20 = o_fo(c20)
    from src.plus import mllm_final as MFn
    final = WORK / "final_config_mllm.md"
    MFn.register(final)
    check("registration: mllm keys <ds>_mllm (TriviaQA, SciQ, HaluEval; TruthfulQA refused); other keys unchanged",
          [P._seal_key(d, "mllm") for d in ("triviaqa", "sciq", "halueval")] == ["triviaqa_mllm", "sciq_mllm", "halueval_mllm"]
          and raises(lambda: P._seal_key("truthfulqa", "mllm"), ValueError)
          and P._seal_key("triviaqa", "fresh3") == before["fresh3"] and P._seal_key("sciq", "fresh_a20") == before["a20"])
    fo = {t: C.fresh_overrides(load_config(CFG, "sciq", [f"cache_tag={t}", "dataset.fresh_set=mllm", "llm.preset=qwen2-7b-instruct"]))
          for t in ("mllm", "mllm400")}
    fc = load_config(CFG, "sciq", ["llm.preset=qwen2-7b-instruct", "dataset.fresh_set=mllm"] + fo["mllm"])
    check("registration: fresh_set=mllm with mllm / mllm400 -> the same sealed cache <preset>__mllm_sealed, all test; "
          "fresh_a20 mapping unchanged", fo["mllm"] == fo["mllm400"] and "cache_tag=mllm_sealed" in fo["mllm"]
          and C.dataset_cache_dir(fc).parent.name == "qwen2-7b-instruct__mllm_sealed" and C.fresh_overrides(c20) == fo20)

    # synthetic seals in a scratch seal folder (ids from the §20 TRAIN blocks, so no real sealed id is used)
    sd = WORK / "seals"; sd.mkdir(exist_ok=True)
    fake = {}
    for ds in ("triviaqa", "sciq", "halueval"):
        pool = json.loads((ROOT / "data" / "plus" / f"{ds}_mllm_ids.json").read_text())
        ids = pool["blocks"]["train"][:20]
        fake[ds] = ids
        (sd / f"{ds}_mllm.json").write_text(json.dumps({"ids": ids, "ids_sha256": sha(ids), "source_files": pool["source_files"]}))
    old_dir, old_root = P.SEAL_DIR, P.PROJECT_ROOT
    P.SEAL_DIR, P.PROJECT_ROOT = sd, WORK            # scratch seals; refusal messages print paths relative to WORK
    try:
        final.write_text("# no UNSEAL line yet\n")
        from src.data.loaders import load_questions
        refused = all(raises(lambda d=ds: P.require_unsealed(d, "test", "mllm"), P.SealedError) for ds in fake)
        refused_loader = raises(lambda: load_questions(load_config(CFG, "sciq", ["dataset.pool=fresh", "dataset.fresh_set=mllm"])), P.SealedError)
        check("before the UNSEAL line: require_unsealed and the fresh-pool loader refuse every mllm seal; nothing is logged",
              refused and refused_loader and not (sd / "access_log.jsonl").exists() and not P.unsealed("sciq", "mllm"))
        final.write_text("".join(f"UNSEAL {ds}_mllm {sha(ids)[:16]}\n" for ds, ids in fake.items()))
        q = load_questions(load_config(CFG, "sciq", ["dataset.pool=fresh", "dataset.fresh_set=mllm"]))
        log = [json.loads(l) for l in (sd / "access_log.jsonl").read_text().splitlines()]
        check("after the UNSEAL line: the loader returns exactly the sealed ids in seal order, and the opening is logged "
              "(fresh_set mllm)", [r["id"] for r in q] == fake["sciq"] and log[-1]["fresh_set"] == "mllm" and log[-1]["dataset"] == "sciq")
        bad = json.loads((sd / "sciq_mllm.json").read_text()); bad["ids"] = bad["ids"][1:]
        (sd / "sciq_mllm.json").write_text(json.dumps(bad))
        check("an edited seal file is refused (ids vs sha256)", raises(lambda: P.require_unsealed("sciq", "t", "mllm"), P.SealedError))
    finally:
        P.SEAL_DIR, P.PROJECT_ROOT = old_dir, old_root
    pbs = (ROOT / "run_mllm_final.pbs").read_text()
    gen = pbs[pbs.index("\n    sealed_gen)"): pbs.index("\n    score)")]
    steps = re.findall(r'"\$\{W\[@\]\}" (src\.[\w.]+)', gen)
    check("run_mllm_final.pbs sealed_gen: every step through the wrapper; the first is prepare (opens the seal), then generate, "
          "extract, pool_features", steps == ["src.data.prepare", "src.features.generate", "src.features.extract", "src.plus.pool_features"])
    w = WAITER.read_text()
    i_decl, i_grep = w.index('cpu "F declaration'), w.index("lacks its 3 UNSEAL lines")
    i_seal = w.index('for P in qwen2-7b-instruct "$STAGE2" mistral-7b-instruct; do sealed_llm')
    body = w[w.index("run_llm() {"): w.index("score_outputs() {")]
    check("waiter order: the sealed stage runs only after the declaration and the 3-UNSEAL check; run_llm (stage 3) never "
          "touches a sealed set", i_decl < i_grep < i_seal and "mllm_sealed" not in body and "fresh_set" not in body
          and "run_mllm_final.pbs" not in body)


# ---------------------------------------------------------------- declaration from validation files only
def write_val(out, P, ds, run, kind, mean):
    folds = [f"_f{k}" for k in range(5)] if ds == "truthfulqa" else [""]
    for f in folds:
        if kind == "t":
            d = out / P / ds / f"{run}{f}" / "eval" / ds
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary_val.json").write_text(json.dumps({"val_auroc": {"mean": mean, "std": 0.004, "values": [mean] * 5}, "n_val": 300}))
        else:
            d = out / P / ds / f"{run}{f}" / "plus_probes"
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary_val.json").write_text(json.dumps({"n_val": 300, "seeds": [0, 1, 2, 3, 4], "methods": {
                m: {"val_auroc": {"mean": mean - 0.01 * j, "std": 0.003}} for j, m in enumerate(("saplma", "linear_mean", "linear_last"))}}))


def test_declaration():
    import make_final_config_mllm as MC
    out, cache, docs = WORK / "out", WORK / "cache", WORK / "docs"
    for d in (out, cache, docs):
        d.mkdir(exist_ok=True)
    choice = WORK / "choice.txt"; choice.write_text("llama2-7b-chat\n")
    acc = WORK / "acc.jsonl"; acc.write_text("")
    kw = dict(out=out, cache=cache, md=docs / "fc.md", js=docs / "fc.json", acc=acc, pool_dir=ROOT / "data" / "plus", choice=choice)
    check("declaration refuses while any validation summary is missing", raises(lambda: MC.main([], **kw), SystemExit))
    for P in ("qwen2-7b-instruct", "llama2-7b-chat", "mistral-7b-instruct"):
        for ds in MC.DATASETS:
            for a in ([""] + (["400"] if ds in ("triviaqa", "sciq") else [])):
                write_val(out, P, ds, f"mllm_g{a}", "t", 0.80)
                write_val(out, P, ds, f"mllm_r{a}", "t", 0.79)
                write_val(out, P, ds, f"mllm_probes{a}", "p", 0.78)
    MC.READ.clear()
    rec = MC.main(["--write"], **kw)
    reads = [Path(p) for p in rec["files_read"]]
    allowed = all(p.name == "summary_val.json" or p.name.endswith("_mllm_ids.json") or p in (choice, acc) for p in reads)
    txt = (docs / "fc.md").read_text()
    shas = {ds: json.loads((ROOT / "data" / "plus" / f"{ds}_mllm_ids.json").read_text())["sealed_test_ids_sha256"][:16]
            for ds in ("triviaqa", "sciq", "halueval")}
    check("declaration reads ONLY validation summaries (+ pool files for the UNSEAL keys, the stage-2 choice, the access log): "
          "no seal file, cache, prediction or test file", allowed and not any("fresh_test_ids" in str(p) and p != acc for p in reads)
          and len({p for p in reads if p.name == "summary_val.json"}) == 3 * (2 * 2 * 3 + 3 + 5 * 3), len(set(reads)))
    check("declaration: 3 UNSEAL lines with the pools' sealed sha16; Rule 1 per LLM x dataset (G leads here); every method listed",
          all(f"UNSEAL {ds}_mllm {s}" in txt for ds, s in shas.items()) and len(re.findall(r"^UNSEAL ", txt, re.M)) == 3
          and all(rec["results"][P][ds]["rule1"]["final"] == "G" for P in rec["presets"] for ds in MC.DATASETS)
          and txt.count("| linear_last |") == 12)
    check("declaration written once", raises(lambda: MC.main(["--write"], **kw), SystemExit))
    (docs / "fc.md").rename(docs / "fc.md.k"); (docs / "fc.json").rename(docs / "fc.json.k")
    (cache / "qwen2-7b-instruct__mllm_sealed").mkdir()
    r1 = raises(lambda: MC.main([], **kw), SystemExit)
    (cache / "qwen2-7b-instruct__mllm_sealed").rmdir()
    acc.write_text(json.dumps({"dataset": "sciq", "fresh_set": "mllm"}) + "\n")
    r2 = raises(lambda: MC.main([], **kw), SystemExit)
    acc.write_text("")
    check("declaration refuses after a sealed cache or an mllm access-log line exists", r1 and r2)


# ---------------------------------------------------------------- tables: the same draws for every method
def wcsv(p, header, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def fake_scores(out, cache, P, ds, rng):
    from sklearn.metrics import roc_auc_score
    from src.evaluate import val_thresholds
    groups = range(5) if ds == "truthfulqa" else [None]
    arms = ["", "400"] if ds in ("triviaqa", "sciq") else [""]
    sig = {}
    for k in groups:
        n = 60 if ds == "truthfulqa" else 200
        ids = [f"{ds}_{k}_{i}" for i in range(n)]
        y = (rng.random(n) < 0.4).astype(int)
        for i, t in zip(ids, y):
            sig[i] = {"n_answer": int(rng.integers(2, 20)), "mean_logprob": float(-rng.random() - 0.5 * t)}
        vy = (rng.random(80) < 0.4).astype(int)
        f = "" if k is None else f"_f{k}"
        for a in arms:
            for m, strength in (("g", 1.5), ("r", 1.0)):
                d = out / P / ds / f"mllm_{m}{a}{f}" / "eval" / (ds if k is not None else f"{ds}_mllm")
                aucs = []
                for s in range(5):
                    p = 1 / (1 + np.exp(-(strength * y + rng.normal(0, 1, n))))
                    wcsv(d / f"seed{s}_predictions.csv", ["id", "label", "p", "n_answer"], [[i, t, x, 3] for i, t, x in zip(ids, y, p)])
                    (d / f"seed{s}_metrics.json").write_text(json.dumps({"val_thresholds": {"max_f1": 0.5}}))
                    aucs.append(roc_auc_score(y, p))
                (d / "summary.json").write_text(json.dumps({"test_auroc": {"mean": float(np.mean(aucs))}, "length_controlled_auroc": {"mean": 0.7}}))
            base = out / P / ds / f"mllm_probes{a}{f}" / "plus_probes"
            T, V, res = {}, {}, {}
            for m in ("saplma", "linear_mean", "linear_last"):
                aucs = []
                for s in range(5):
                    T[f"{m}_seed{s}"] = 1 / (1 + np.exp(-(0.8 * y + rng.normal(0, 1, n))))
                    V[f"{m}_seed{s}"] = 1 / (1 + np.exp(-(0.8 * vy + rng.normal(0, 1, 80))))
                    aucs.append(roc_auc_score(y, T[f"{m}_seed{s}"]))
                res[m] = {"test_auroc": {"mean": float(np.mean(aucs))}, "test_length_controlled_auroc": {"mean": 0.6}}
            sub = "fresh" if k is not None else "mllm"
            wcsv(base / sub / "test_predictions.csv", ["id", "label"] + list(T), [[i, t] + [T[c][j] for c in T] for j, (i, t) in enumerate(zip(ids, y))])
            wcsv(base / "val_predictions.csv", ["id", "label"] + list(V), [[f"v{j}", vy[j]] + [V[c][j] for c in V] for j in range(80)])
            (base / sub / "summary_test.json").write_text(json.dumps({"methods": res}))
    sd = cache / f"{P}__{'mllm' if ds == 'truthfulqa' else 'mllm_sealed'}" / ds / "plus"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "signals.json").write_text(json.dumps({"signals": sig}))


def test_tables_draws():
    import final_tables_mllm as FT
    from sklearn.metrics import roc_auc_score
    out, cache = WORK / "tout", WORK / "tcache"
    rng = np.random.default_rng(5)
    for ds in ("sciq", "truthfulqa"):
        fake_scores(out, cache, "qwen2-7b-instruct", ds, rng)
    c = FT.cell(out, cache, "qwen2-7b-instruct", "sciq")
    t = FT.cell(out, cache, "qwen2-7b-instruct", "truthfulqa")
    shas = {e["draws_sha16"] for e in c["methods"].values()}
    check("tables: ONE set of draws per cell, recorded by every method and arm (10 rows for SciQ; 5 for TruthfulQA)",
          len(shas) == 1 and len(c["methods"]) == 10 and len({e["draws_sha16"] for e in t["methods"].values()}) == 1 and len(t["methods"]) == 5)
    D = FT.draws([200])
    check("tables: the cell's draws = draws(sizes, seed 0, 1,000), and differ between cells of other sizes",
          FT.draws_sha(D) == c["draws_sha16"] and t["draws_sha16"] != c["draws_sha16"] and len(D) == 1000)
    # G - SAPLMA by hand with the same draws
    def load(m):
        return FT.load(out, "qwen2-7b-instruct", "sciq", m, "", None)
    g, s = load("G"), load("SAPLMA")
    pos = {i: j for j, i in enumerate(s["ids"])}
    idx = np.array([pos[i] for i in g["ids"]])
    sP = s["P"][:, idx]
    dd = [np.mean([roc_auc_score(g["y"][d[0]], p[d[0]]) for p in g["P"]]) - np.mean([roc_auc_score(g["y"][d[0]], p[d[0]]) for p in sP]) for d in D]
    check("claim G - SAPLMA: CI = quantiles of the paired differences over the SAME draws (by hand)",
          np.allclose(c["claims"]["G - SAPLMA"]["ci95"], FT.q(dd)) and c["claims"]["G - SAPLMA"]["holds"] == (FT.q(dd)[0] > 0))
    cc = c["confident_check"]
    check("confident check: top mean_logprob tercile (~1/3 of n), G vs -mean_logprob, CIs, B2 rule",
          60 <= cc["n_top_tercile"] <= 75 and len(cc["G_ci95"]) == 2 and cc["holds"] == (cc["G_auroc"] >= 0.65 and cc["G_auroc"] >= cc["certainty_only_auroc"] + 0.1))
    check("TruthfulQA cell: AUROC = mean over the 5 folds (cross-checked against each job inside cell())", t["groups"] == 5 and t["n"] == 300)


# ---------------------------------------------------------------- waiter: lock, status, structure
def test_waiter():
    logs = WORK / "wlogs"; logs.mkdir(exist_ok=True)
    lock = WORK / "fake_mllm_waiter.lock"
    env = {**os.environ, "MLLM_LOCK": str(lock), "MLLM_LOGDIR": str(logs)}
    fh = open(lock, "w"); fcntl.flock(fh, fcntl.LOCK_EX)
    p = subprocess.Popen(["bash", str(WAITER), "--lock-test"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(4)
    blocked = p.poll() is None
    lg = sorted(logs.glob("mllm_final_waiter_*.log"))[-1].read_text()
    check("waiter BLOCKS while the mllm_waiter lock is held (still waiting after 4 s; nothing past the lock)",
          blocked and "waiting for the lock" in lg and "lock acquired" not in lg)
    fcntl.flock(fh, fcntl.LOCK_UN); fh.close()
    try:
        rc = p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill(); rc = -1
    lg = sorted(logs.glob("mllm_final_waiter_*.log"))[-1].read_text()
    check("waiter proceeds as soon as the lock is released", rc == 0 and "lock acquired" in lg)
    # status of the newest REAL mllm_waiter log
    (logs / "mllm_waiter_20990101_000000.log").write_text("2099-01-01 00:00:00 MLLM waiter started (pid 1); log x\n"
                                                          "2099-01-01 00:00:01 STOPPED: G failed\n")
    (logs / "mllm_waiter_20990101_000100.log").write_text("2099-01-01 00:01:00 MLLM waiter started (pid 2); log y (--check: nothing)\n"
                                                          "2099-01-01 00:01:01 ALL DONE (--check): a, b\n")
    r = subprocess.run(["bash", str(WAITER)], env=env, capture_output=True, text=True, timeout=60)
    check("waiter stops with a clear message when mllm_waiter.sh STOPPED (a later --check log is ignored); nothing submitted",
          r.returncode == 1 and "mllm_waiter.sh STOPPED" in r.stderr and not re.search(r"submitted \S+.*: \d+", r.stderr)
          and "would be submitted" not in r.stderr)
    (logs / "mllm_waiter_20990101_000000.log").write_text("2099-01-01 00:00:00 MLLM waiter started (pid 1); log x\n")
    r = subprocess.run(["bash", str(WAITER)], env=env, capture_output=True, text=True, timeout=60)
    check("waiter stops when mllm_waiter.sh did not finish (no ALL DONE)", r.returncode == 1 and "did not finish" in r.stderr)
    w = WAITER.read_text()
    orig = (ROOT / "scripts" / "mllm_waiter.sh").read_text()
    body = lambda s: [l for l in s[s.index("run_llm() {"): s.index('\n  cpu "C $P validation table')].splitlines()[1:]
                      if not l.strip().startswith("#")]          # the steps, without the header and comment lines
    check("stage 3 = run_llm COPIED from mllm_waiter.sh (identical steps; the running script is not sourced)",
          body(w) == body(orig) and "source scripts/mllm_waiter.sh" not in w and ". scripts/mllm_waiter.sh" not in w)
    check("waiter blocks on the SAME lock file mllm_waiter.sh holds, with a blocking flock",
          'LOCKF="${MLLM_LOCK:-logs/.mllm_waiter.lock}"' in w and "\n  flock 8 " in w and 'exec 9> "$PROJ/logs/.mllm_waiter.lock"' in orig)
    syn = all(subprocess.run(["bash", "-n", str(f)]).returncode == 0 for f in (WAITER, ROOT / "run_mllm_final.pbs"))
    check("bash -n: mllm_final_waiter.sh and run_mllm_final.pbs", syn)


# ---------------------------------------------------------------- Mistral's §20 config
def test_mistral_config():
    from src.data.loaders import load_questions
    from src.utils.config import dataset_cache_dir, load_config
    ok, info = True, {}
    for ds in ("triviaqa", "sciq", "halueval", "truthfulqa"):
        c = load_config(CFG, ds, ["llm.preset=mistral-7b-instruct"])
        ok &= dataset_cache_dir(c).parent.name == "mistral-7b-instruct__mllm" and c["llm"]["repo_id"] == "mistralai/Mistral-7B-Instruct-v0.2"
        ok &= not c["train"].get("init_from") and c["protocol"] == "plus"
        q = [r["id"] for r in load_questions(c)]
        if ds == "truthfulqa":
            ok &= len(q) == 817 and (c.get("labels") or {}).get("set") == "bleurt_diff"
        else:
            pool = json.loads((ROOT / "data" / "plus" / f"{ds}_mllm_ids.json").read_text())
            ok &= c["dataset"]["pool"] == f"mllm_{ds}" and q == sorted(pool["blocks"]["train"] + pool["blocks"]["val"])
        info[ds] = len(q)
    check("Mistral (preset mistral-7b-instruct) on mllm.yaml resolves to the §20 pools (train + val ids exactly; TruthfulQA all 817 "
          "with bleurt_diff), cache mistral-7b-instruct__mllm, no G40k init", ok, info)


if __name__ == "__main__":
    main()
