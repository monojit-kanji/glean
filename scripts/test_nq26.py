"""§26 CPU test (2026-11-25). Writes only under <WORK> (and reads the real configs, pool / seal id files, the NQ-Open source files
for the re-derivation, the frozen-file hashes and the scripts). Reuses helpers of scripts/test_cwse13b.py (file recorder, tiny
caches, stubbed-qsub retry runner) with the 7B shapes (32 layers, 4096). No model is loaded; no seal is opened.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONPATH=. python scripts/test_nq26.py <WORK dir> [test names ...]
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
WAITER, PBS, RESTART = ROOT / "scripts" / "nq26_waiter.sh", ROOT / "run_nq26.pbs", ROOT / "scripts" / "restart13b_drop_squad.sh"
DS = "nq_open"
BAD = ("/docs/fresh_test_ids/", "validation-00000")      # a seal file or the NQ-Open test source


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
    allt = (test_unchanged, test_config, test_splits, test_registration, test_guard, test_no_test_before_final, test_dry_run,
            test_table, test_argv, test_waiter_lock, test_retry, test_structure, test_restart)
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


def _sha_file(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- §25 / §25c files unchanged
def test_unchanged():
    rec = json.loads((ROOT / "docs" / "nq26_frozen_files.json").read_text())["files"]
    diff = [f for f, v in rec.items() if _sha_file(ROOT / f) != v]
    check(f"the {len(rec)} §25 / §25c files, NQ-Open caches, models' outputs and seal / pool files that §26 reads are byte-identical "
          "to their pre-§26 hashes (docs/nq26_frozen_files.json)", not diff and len(rec) == 33, diff)


# ---------------------------------------------------------------- config
def test_config():
    import src.plus.cwse7r as R
    import src.plus.nq26 as N
    c, c7 = N.cfg_of(), R.cfg_of(DS)
    a, b = json.loads(json.dumps(c, default=str)), json.loads(json.dumps(c7, default=str))
    a.pop("llm_presets", None); b.pop("llm_presets", None)
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    tdiff = {k for k in set(a["train"]) | set(b["train"]) if a["train"].get(k) != b["train"].get(k)}
    ca = N.cfg_of("nq26add", ["dataset.pool=nq26add"])
    check("nq26.yaml resolves EXACTLY as the §25c cwse7r.yaml except cache_tag (nq26) and the run name (nq26_g): same decoding "
          "(T 0.6 / top-k 50 / top-p 0.9 / seed 42, max_new_tokens 64), prompt, labels, G config, batch sizes; the add cache = tag "
          "nq26add, pool nq26add",
          diff == {"cache_tag", "train"} and tdiff == {"run_name"} and c["cache_tag"] == "nq26" and c["train"]["run_name"] == "nq26_g"
          and c["generation"] == c7["generation"] and c["generation"]["max_new_tokens"] == 64 and c["generation"]["do_sample"] is True
          and ca["cache_tag"] == "nq26add" and ca["dataset"]["pool"] == "nq26add" and c["llm"]["preset"] == "llama2-7b-chat",
          (diff, tdiff))


# ---------------------------------------------------------------- the draw
def test_splits():
    import src.plus.cwse as W
    import src.plus.nq26 as N
    r = N.make_splits(check=True)
    check("pool + fresh seal = a fresh re-derivation (seed 0) from the NQ-Open train / validation files", all(r.values()), r)
    p, s = N.pool26(), json.loads(N.SEAL_FILE.read_text())
    p25, s25 = W.pool(DS), json.loads((N.SEAL_DIR / "nq_open_cwse.json").read_text())
    b = p["blocks"]
    ok = (len(b["train1200"]), len(b["add3800"]), len(b["val300"]), len(s["ids"])) == (1200, 3800, 300, 1200)
    ok &= b["train1200"] == sorted(p25["blocks"]["train"]) and b["val300"] == sorted(p25["blocks"]["val"])
    ok &= all(i.startswith("nq_tr_") for i in b["add3800"]) and all(i.startswith("nq_va_") for i in s["ids"])
    allp = set(b["train1200"]) | set(b["add3800"]) | set(b["val300"])
    ok &= len(allp) == 5300 and not set(s["ids"]) & set(s25["ids"]) and not set(s["ids"]) & allp
    check("pool: train = the §25 train 1,200 + 3,800 NEW train-file ids; val = the §25 val 300; fresh test = 1,200 validation-file "
          "ids, none of the §25 sealed 1,200", ok)
    txt = {r["id"]: W.norm_q(r["question"]) for r in W.records(DS, "dev") + W.records(DS, "test")}
    tv = {txt[i] for i in allp}
    tt = {txt[i] for i in s["ids"]}
    check("by normalised text: the 5,300 train / val questions are unique, and disjoint from the fresh test and from the §25 sealed "
          "test; the fresh test is unique", len(tv) == 5300 and not tv & tt and not tv & {txt[i] for i in s25["ids"]} and len(tt) == 1200)
    bp = (ROOT / "docs" / "beat_plan.md").read_text()
    check("seal: sha256 of its ids, recorded in the pool; exactly one UNSEAL line (§26.7) with its sha16; sealcheck passes",
          W.sha(s["ids"]) == s["ids_sha256"] == p["sealed_test_ids_sha256"] and bp.count(f"UNSEAL nq_open_fresh26 {s['ids_sha256'][:16]}\n") == 1
          and bp.count("UNSEAL nq_open_fresh26") == 1 and all(N.seal_check().values()))


# ---------------------------------------------------------------- registration
def test_registration():
    import src.features.llm as LL
    import src.plus.nq26 as N
    import src.plus.protocol as P
    import src.utils.config as C
    N.register()
    key = P._seal_key(DS, "nq26") == "nq_open_fresh26" and H.raises(lambda: P._seal_key("squad", "nq26"), ValueError)
    f5 = C.fresh_overrides(N.cfg_of("nq26", ["dataset.fresh_set=nq26"]))
    f12 = C.fresh_overrides(N.cfg_of("cwse7r", ["dataset.fresh_set=nq26"], config=N.CFG12))
    f7 = C.fresh_overrides(N.cfg_of("cwse7r", ["dataset.fresh_set=cwse7r"], config=N.CFG12))
    bad = H.raises(lambda: C.fresh_overrides(N.cfg_of("nq26add", ["dataset.fresh_set=nq26"])), ValueError)
    check("fresh set nq26 -> seal key nq_open_fresh26; 5k (tag nq26) and 1.2k (tag cwse7r) both map to cache nq26_sealed, all test, the "
          "validation source; any other tag refused; the §25c fresh set cwse7r still maps to cwse7r_sealed",
          key and f5 == f12 and f5[0] == "cache_tag=nq26_sealed" and "validation-00000" in f5[-1] and "dataset.pool=fresh" in f5
          and f7[0] == "cache_tag=cwse7r_sealed" and bad, (f5, f12, f7))
    Cl = LL.clean_answer
    cases = {"The answer to the problem is:\n27": "27", "Here is the answer: U2": "U2", "Sure!\nDenver Broncos": "Denver Broncos"}
    check("the §25c answer cleaning (§25b.4 rule) is active in the §26 process", {k: Cl(k, True, True) for k in cases} == cases
          and getattr(Cl, "_cwse13b_colon", False))


def _fake_trained(out: Path, g: str, pr: str):
    d = out / "llama2-7b-chat" / DS
    (d / g / "eval" / DS).mkdir(parents=True, exist_ok=True)
    (d / g / "eval" / DS / "summary_val.json").write_text(json.dumps({"val_auroc": {"values": [0.7] * 5}}))
    for s in range(5):
        (d / g / f"seed{s}").mkdir(parents=True, exist_ok=True); (d / g / f"seed{s}" / "done.json").write_text("{}")
    (d / pr / "plus_probes").mkdir(parents=True, exist_ok=True)
    (d / pr / "plus_probes" / "summary_val.json").write_text(json.dumps({"methods": {"saplma": {}, "linear_last": {}, "linear_mean": {}}}))


# ---------------------------------------------------------------- guard
def test_guard():
    import src.plus.nq26 as N
    out = WORK / "gout"
    b5 = ["--dataset", DS, "--config", N.CFG, "--override", "llm.preset=llama2-7b-chat"]
    b12 = ["--dataset", DS, "--config", N.CFG12, "--override", "llm.preset=llama2-7b-chat"]
    sealed5 = b5 + ["train.run_name=nq26_g", "dataset.fresh_set=nq26", "--fresh"]
    sealed12 = b12 + ["train.run_name=cwse7r_g", "dataset.fresh_set=nq26", "--fresh"]
    g = lambda m, a: H.raises(lambda: N.guard(m, a, out), SystemExit)
    before = g("src.evaluate", sealed5) and g("src.evaluate", sealed12)
    _fake_trained(out, "cwse7r_g", "cwse7r_probes")
    only12 = g("src.evaluate", sealed5)
    _fake_trained(out, "nq26_g", "nq26_probes")
    after = not g("src.evaluate", sealed5) and not g("src.evaluate", sealed12) \
        and not g("src.plus.fresh_linear", b12 + ["dataset.fresh_set=nq26", "--spec", "cwse7r_probes/plus_probes:saplma+linear_last+linear_mean"]) \
        and not g("src.data.prepare", b5 + ["dataset.fresh_set=nq26"])
    refused = all(g(m, a) for m, a in (
        ("src.features.generate", b12),                                   # never writes a §25c cache
        ("src.train", b12 + ["train.run_name=cwse7r_g"]),                 # never retrains a §25c model
        ("src.evaluate", b12 + ["train.run_name=nq26_g", "dataset.fresh_set=nq26", "--fresh"]),
        ("src.evaluate", b12 + ["cache_tag=cwse7r", "train.run_name=cwse7r_g", "dataset.fresh_set=nq26", "--fresh"]),
        ("src.train", b5 + ["train.run_name=cwse7r_g"]), ("src.features.generate", b5 + ["cache_tag=cwse7r"]),
        ("src.train", ["--dataset", "squad", "--config", N.CFG]), ("src.train", b5 + ["llm.preset=llama2-13b-chat"]),
        ("src.train", ["--dataset", DS, "--config", "configs/experiments/cwse.yaml"])))
    check("guard: the fresh test opens only after the 5k G (5 seeds) and probes are done (and the 1.2k ones exist); with cwse7r.yaml "
          "ONLY the scoring of cwse7r_g / cwse7r_probes on the §26 fresh test; no §25c cache / run is written; NQ-Open, 7B, nq26 "
          "tags and runs only", before and only12 and after and refused, (before, only12, after, refused))


# ---------------------------------------------------------------- nothing sealed before the final stage
def test_no_test_before_final():
    import src.plus.nq26 as N
    from src.data.loaders import load_questions
    H.OPENED.clear(); H.REC["on"] = True
    try:
        q = load_questions(N.cfg_of("nq26add", ["dataset.pool=nq26add"]))
        q5 = load_questions(N.cfg_of())
        f = N.write_add_split(cache_root=WORK / "ac")
    finally:
        H.REC["on"] = False
    bad = sorted({p for p in H.OPENED if any(x in p for x in BAD)})
    check("dev stage: the add pool loads exactly the 3,800 new train-file ids; the base pool is still the §25 1,500; the add split "
          "= the 3,800; no seal file and no test source opened",
          sorted(r["id"] for r in q) == N.pool26()["blocks"]["add3800"] and len(q5) == 1500
          and json.loads(f.read_text())["train"] == N.pool26()["blocks"]["add3800"] and not bad, bad)
    w = WAITER.read_text()
    pre = w[: w.index("# ---------------- FINAL stage")]
    pre = pre[: pre.index("if [ $MODE = argvtest ]")] + pre[pre.index("exec 7>"):]
    check("waiter: before the FINAL stage nothing reads a seal or test file (no sealcheck, no sealed step, no fresh_set); the seal "
          "check and the sealed steps come after the 5k training",
          not re.search(r"sealcheck|sealed_gen|STAGES=score|nq26_sealed|fresh_set|fresh_test_ids|validation-|splits --check", pre)
          and w.index("sealcheck") > w.index('job "T G on the 5k view') and 'py "$(trained)" || die' in w)
    p = PBS.read_text()
    stages = {m.group(1): m.group(2) for m in re.finditer(r"\n    (\w+)\)\n(.*?);;", p, re.S)}
    check("run_nq26.pbs: fresh_set=nq26 appears only in the sealed_gen and score stages",
          set(stages) == {"add_gen", "probes", "train", "sealed_gen", "score"}
          and all("fresh_set" not in stages[k] for k in ("add_gen", "probes", "train")) and "fresh_set=nq26" in stages["sealed_gen"], list(stages))


# ---------------------------------------------------------------- dry run (CPU)
def test_dry_run():
    import transformers
    import src.features.llm as LL
    import src.plus.cwse as W
    import src.plus.nq26 as N
    root = WORK / "dry"
    proc, cache, out, tiny = root / "proc", root / "cache", root / "out", root / "tiny"
    rng = np.random.default_rng(0)
    ov = ["llm.preset=llama2-7b-chat", f"paths.processed_dir={proc}", f"paths.cache_dir={cache}", f"paths.output_dir={out}"]
    add = ["cache_tag=nq26add", "dataset.pool=nq26add"]
    o_llm, o_tok = LL.load_llm, transformers.AutoTokenizer.from_pretrained
    def stop(*a, **k):
        raise H.Stop()
    LL.load_llm, transformers.AutoTokenizer.from_pretrained = stop, stop
    def wrap(mod, o, config=None):
        argv0 = list(sys.argv)
        try:
            N.main(["run", mod, "--dataset", DS, "--config", config or N.CFG, "--override", *o])
        finally:
            sys.argv = argv0
    r = {}
    H.OPENED[:] = []
    H.REC["on"] = True
    try:
        wrap("src.data.prepare", ov + add)
        r["prepare (3,800 real ids)"] = sorted(json.loads(l)["id"] for l in open(proc / "nq_open__nq26add" / "questions.jsonl")) == N.pool26()["blocks"]["add3800"]
        N.write_add_split(cache_root=cache)
        try:
            wrap("src.features.generate", ov + add); r["generate"] = "no model load?"
        except H.Stop:
            r["generate"] = True
        # tiny caches: a "§25c" 1.2k cache (train 12 / val 4) and an "add" cache (8), a tiny pool file
        tr, va, nw = [f"nq_tr_9{k:03d}" for k in range(12)], [f"nq_tr_8{k:03d}" for k in range(4)], [f"nq_tr_7{k:03d}" for k in range(8)]
        blocks = {"train1200": sorted(tr), "add3800": sorted(nw), "val300": sorted(va)}
        pf = root / "tiny_pool.json"
        pf.write_text(json.dumps({"blocks": blocks, "ids_sha256": W.sha(sorted(tr + nw + va))}))
        d12, da = tiny / "llama2-7b-chat__cwse7r" / DS, tiny / "llama2-7b-chat__nq26add" / DS
        H._fake_cache(d12, sorted(tr) + sorted(va), rng, pooled=True)
        (d12 / "split.json").write_text(json.dumps({"train": sorted(tr), "val": sorted(va), "test": []}))
        H._fake_cache(da, sorted(nw), rng, pooled=False)
        moved = da / "features" / f"{sorted(nw)[0]}.pt"; moved.rename(da / "held.pt")
        tov = ["llm.preset=llama2-7b-chat", f"paths.processed_dir={proc}", f"paths.cache_dir={tiny}", f"paths.output_dir={out}",
               "train.num_workers=0", "train.epochs=1", "train.seeds=[0]", "train.bf16=false"]
        for mod, key in (("src.features.extract", "extract"), ("src.plus.pool_features", "pool_features")):
            try:
                wrap(mod, tov + add); r[key] = "no model / tokenizer load?"
            except H.Stop:
                r[key] = True
        (da / "held.pt").rename(moved)
        H._fake_cache(da, sorted(nw), rng, pooled=True)
        (da / "split.json").write_text(json.dumps({"train": sorted(nw), "val": [], "test": []}))
        v = N.build_view(cache_root=tiny, pool_file=pf, log=lambda *a: None)
        s = json.loads((v / "split.json").read_text())
        pid = json.loads((v / "plus" / "pooled_ids.json").read_text())["ids"]
        PL, PA = np.load(v / "plus" / "pooled_last.npy"), np.load(da / "plus" / "pooled_last.npy")
        j, ja = pid.index(sorted(nw)[3]), json.loads((da / "plus" / "pooled_ids.json").read_text())["ids"].index(sorted(nw)[3])
        r["view"] = (s["train"] == sorted(tr + nw) and s["val"] == sorted(va) and len(pid) == 24
                     and (v / "features" / f"{nw[0]}.pt").resolve() == (da / "features" / f"{nw[0]}.pt").resolve()
                     and (v / "features" / f"{tr[0]}.pt").resolve() == (d12 / "features" / f"{tr[0]}.pt").resolve()
                     and np.array_equal(PL[j], PA[ja]) and json.loads((v / "index.json").read_text())["store_scope"] == "answer")
        r["view built once"] = H.raises(lambda: N.build_view(cache_root=tiny, pool_file=pf), FileExistsError)
        wrap("src.plus.probes", tov + ["train.run_name=nq26_probes", "--methods", "saplma", "linear_last", "linear_mean"])
        r["probes (5k view)"] = (out / "llama2-7b-chat" / DS / "nq26_probes" / "plus_probes" / "summary_val.json").exists()
        wrap("src.train", tov + ["train.run_name=nq26_g"])
        wrap("src.evaluate", tov + ["train.run_name=nq26_g", "--splits", "val"])
        r["train + eval_val (run nq26_g)"] = (out / "llama2-7b-chat" / DS / "nq26_g" / "eval" / DS / "summary_val.json").exists()
        r["the tiny §25c cache unchanged by the view"] = json.loads((d12 / "split.json").read_text())["train"] == sorted(tr)
    finally:
        H.REC["on"] = False
        LL.load_llm, transformers.AutoTokenizer.from_pretrained = o_llm, o_tok
    check("dry run through the §26 wrapper on CPU: prepare for real (the 3,800), generate / extract / pool_features up to the stubbed "
          "model load, the 5k view (symlinks to both caches, rows copied), probes, train and evaluate --splits val on it",
          all(x is True for x in r.values()), r)
    bad = sorted({p for p in H.OPENED if any(x in p for x in BAD)})
    check("dry run: no seal file and no test source opened by any dev-stage step", not bad, bad)


# ---------------------------------------------------------------- table (synthetic)
def test_table():
    import final_tables_mllm as FT
    import nq26_table as T
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(5)
    out, cache = WORK / "tout", WORK / "tcache"
    n = 1200
    ids = [f"nq_va_{i}" for i in rng.permutation(n)]
    y = (rng.random(n) < 0.7).astype(int)
    for arm, (g, pr), sg in (("5k", T.ARMS["5k"], 1.6), ("1.2k", T.ARMS["1.2k"], 1.2)):
        d = out / T.P / DS / g / "eval" / f"{DS}_nq26"; d.mkdir(parents=True, exist_ok=True)
        perm = rng.permutation(n)
        a = []
        for s in range(5):
            p = 1 / (1 + np.exp(-(sg * y + rng.normal(0, 1, n))))
            with open(d / f"seed{s}_predictions.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["id", "label", "p"]); w.writerows((ids[j], y[j], p[j]) for j in perm)
            a.append(roc_auc_score(y, p))
        (d / "summary.json").write_text(json.dumps({"test_auroc": {"mean": float(np.mean(a))}}))
        pb = out / T.P / DS / pr / "plus_probes" / "nq26"; pb.mkdir(parents=True, exist_ok=True)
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
    sd = cache / f"{T.P}__nq26_sealed" / DS / "plus"; sd.mkdir(parents=True, exist_ok=True)
    (sd / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": int(rng.integers(1, 9)), "mean_logprob": float(-rng.random() - 0.3 * t)}
                                                             for i, t in zip(ids, y)}}))
    docs = WORK / "tdocs"; docs.mkdir(exist_ok=True)
    c = T.main(out=out, cache=cache, docs=docs)
    L = T.load(out, cache)
    D = FT.draws([n])
    b5 = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["G5k"]["P"]]) for d in D])
    b12 = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["G1.2k"]["P"]]) for d in D])
    bs = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["SAPLMA5k"]["P"]]) for d in D])
    md = (docs / "nq26_comparison.md").read_text()
    check("table: C3 = G5k − G1.2k and C2 = G5k − SAPLMA5k paired-bootstrap CIs over the SAME draws (by hand); predictions aligned "
          "by id across the 5k / 1.2k files (shuffled orders); (b) = 3 subsets of 400; C1 vs 0.722; 9 method rows; 3 claims",
          np.allclose(c["claims"]["C3"]["ci95"], FT.q(b5 - b12)) and np.allclose(c["claims"]["C2"]["ci95"], FT.q(b5 - bs))
          and len(c["methods"]["G5k"]["cwse_style_subsets"]) == 3 and c["claims"]["C1"]["cwse_reported"] == 0.722
          and len(c["methods"]) == 9 and all(f"**C{k}**" in md for k in (1, 2, 3)) and "| G1.2k |" in md)


# ---------------------------------------------------------------- waiter: qsub quoting, lock, OOM retry
def test_argv():
    st, rec = WORK / "qsub_stub.sh", WORK / "qsub_argv.bin"
    st.write_text(f"#!/bin/bash\nprintf '%s\\0' \"$@\" > '{rec}'\necho 99999.stub\n"); st.chmod(0o755)
    r = subprocess.run(["bash", str(WAITER), "--argv-test"], env={**os.environ, "NQ26_QSUB": str(st), "NQ26_LOGDIR": str(WORK / "alogs")},
                       capture_output=True, text=True, timeout=60)
    a = [x.decode() for x in rec.read_bytes().split(b"\0")[:-1]] if rec.exists() else []
    check("qsub argv: a -v value with spaces reaches qsub as ONE argument (run_nq26.pbs)",
          r.returncode == 0 and len(a) == 5 and a[-1] == "run_nq26.pbs" and "STAGES=sealed_gen score" in a[3], a)
    w = WAITER.read_text()
    q = [l for l in w.splitlines() if '"$QSUB"' in l and not l.lstrip().startswith("#")]
    jobs = [l.strip() for l in re.sub(r"\\\n\s*", " ", w).splitlines() if l.strip().startswith('job "')]
    check("one quoted qsub call; all 5 job kinds (+ the --retry-test hook) pass one quoted -v value",
          len(q) == 1 and '-v "$vars"' in q[0] and len(jobs) == 6 and all(re.search(r'\d\d:\d\d:\d\d\s+"STAGES=[^"]*"$', j) for j in jobs), jobs)


def test_waiter_lock():
    logs = WORK / "wlogs"; logs.mkdir(exist_ok=True)
    lock = logs / ".cwse13b_waiter.lock"
    env = {**os.environ, "NQ26_LOGDIR": str(logs), "NQ26_QSUB": "/bin/false"}
    fh = open(lock, "w"); fcntl.flock(fh, fcntl.LOCK_EX)
    p = subprocess.Popen(["bash", str(WAITER), "--lock-test"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(4)
    blocked = p.poll() is None
    lg = "".join(f.read_text() for f in logs.glob("nq26_waiter_*.log"))
    fcntl.flock(fh, fcntl.LOCK_UN); fh.close()
    try:
        rc = p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill(); rc = -1
    lg2 = "".join(f.read_text() for f in logs.glob("nq26_waiter_*.log"))
    check("§26 waiter WAITS while the 13B waiter's lock is held (still waiting after 4 s) and starts when it is released",
          blocked and "waiting for the lock" in lg and "lock acquired" not in lg and rc == 0 and "lock acquired and HELD" in lg2)


def test_retry():
    H.check_retry(WAITER, "nq26", WORK / "retry", check)
    lk = WORK / "lk" / "logs" / ".cwse13b_waiter.lock"
    rc, lg, n, probe = H.retry_case(WAITER, "nq26", WORK / "lk", 1, env_extra={"NQ26_LOCK13": str(lk)}, lock_probe=lk)
    check("§26 waiter HOLDS logs/.cwse13b_waiter.lock at every submission (a restarted 13B waiter cannot run meanwhile)",
          rc == 0 and n == 2 and probe == ["held", "held"], (rc, n, probe))


def test_structure():
    w, p = WAITER.read_text(), PBS.read_text()
    check("run_nq26.pbs: the §26 wrapper for every python step, 7B preset, offload 8 (as §25c), runs nq26_g / nq26_probes; the 1.2k "
          "models (cwse7r.yaml) appear ONLY in the score stage; fixed slice policy",
          "W=(python -m src.plus.nq26 run)" in p and "llm.preset=llama2-7b-chat" in p and "llm.offload_gpu_gib=8" in p
          and "pbs_gpu_policy.sh" in p and p.count('"${B12[@]}"') == 2 and p.index('"${B12[@]}"') > p.index("    score)")
          and not re.search(r"^\s*python -m src\.(data|features|train|evaluate)", p, re.M) and "cwse13b" not in p)
    check("§26 waiter: waits for and holds logs/.cwse13b_waiter.lock; its own lock; NQ-Open only; the UNSEAL line, the §25c cache and "
          "models checked before any job; disk gates 18 / 4 / 7 GB; ALL DONE / STOPPED; bash -n of waiter, PBS and restart helper",
          "$LOGDIR/.cwse13b_waiter.lock" in w and "flock 8; }" in w and ".nq26_waiter.lock" in w and "UNSEAL nq_open_fresh26" in w
          and "__cwse7r/nq_open 1500" in w and " 120 18 " in w and "gate 4 " in w and " 120 7 " in w and 'log "ALL DONE' in w
          and all(subprocess.run(["bash", "-n", str(f)]).returncode == 0 for f in (WAITER, PBS, RESTART)))


# ---------------------------------------------------------------- the 13B restart helper (§25b.6)
def test_restart():
    t = RESTART.read_text()
    fn = re.search(r"^safe_line\(\) \{.*?; \}\n", t, re.M | re.S).group(0)
    lines = {"2026-11-25 18:50:15 waiting for SG triviaqa: open the seal -> 500 sealed answers -> labels -> COMPACT features -> pooled (45241.master)": 0,
             "2026-11-25 18:50:15 waiting: 1 PBS job(s) of x queued/running; polling every 5 min": 0,
             "2026-11-25 18:50:15 DG svamp (45237.master): CUDA out of memory (see its .err); retry 1/3 of the same step in 15 min (resumes from the saved outputs)": 0,
             "2026-11-25 18:50:14 RUN: python -m src.plus.cwse13b seals --check": 1,
             "2026-11-25 18:50:14 SG triviaqa: disk ok (40 GB free >= 10 GB)": 1,
             "2026-11-25 08:49:26 waiting for the lock logs/.cwse13b_waiter.lock (held by scripts/cwse7r_waiter.sh while it runs)": 1}
    got = {l: subprocess.run(["bash", "-c", fn + 'safe_line "$1"', "x", l]).returncode for l in lines}
    check("restart helper: stops the 13B waiter only while it waits for a PBS job / the queue / an OOM pause, never in a CPU step",
          got == lines, got)
    code = re.search(r"python3 - <<'EOF'.*?\n(.*?)\nEOF\n", t, re.S).group(1)
    tmp = WORK / "rst"; (tmp / "scripts").mkdir(parents=True, exist_ok=True)
    (tmp / "scripts" / "cwse13b_table.py").write_text((ROOT / "scripts" / "cwse13b_table.py").read_text())
    r1 = subprocess.run([sys.executable, "-c", code], cwd=tmp, capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, "-c", code], cwd=tmp, capture_output=True, text=True)
    new = (tmp / "scripts" / "cwse13b_table.py").read_text()
    sys.path.insert(0, str(tmp / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("t13copy", tmp / "scripts" / "cwse13b_table.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    md = m.markdown({}, {}, ["squad"])
    check("restart helper: the table text for the missing SQuAD becomes amendment 6 (text only; idempotent); the rendered row keeps "
          "'## squad: not run: compute cost'",
          "set to amendment 6" in r1.stdout and "already amendment 6" in r2.stdout and "§25b.6, amendment 6" in m.MISSING
          and "## squad: not run: compute cost (§25b.6" in md and "§25b.5: 13B SQuAD was not finished" not in new, r1.stderr[-300:])
    a6 = int(subprocess.run(["date", "-d", "2026-11-25 19:36:00 +0530", "+%s"], capture_output=True, text=True).stdout)
    rc, lg, n, _ = H.retry_case(H.WAITER, "cwse13b", WORK / "a6", 0, env_extra={"CWSE13B_DL_ON": "1", "CWSE13B_DEADLINE": str(a6), "CWSE13B_WT": "16:00:00"})
    check("the running 13B waiter's own code, given CWSE13B_DEADLINE = the amendment-6 time, drops SQuAD before submitting any SQuAD "
          "job (0 submissions; seal closed)", rc == 0 and n == 0 and "SQuAD DROPPED" in lg and f"CWSE13B_DEADLINE=\"$A6_EPOCH\"" in t
          and 'A6="2026-11-25 19:36:00 +0530"' in t, (rc, n, lg[-300:]))


if __name__ == "__main__":
    main()
