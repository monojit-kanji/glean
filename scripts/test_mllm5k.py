"""§22 CPU test (2026-11-22). Writes only under <WORK>. Real files read: configs, the pool files, the seal files' ids (for the
disjointness check only; nothing is opened, no access-log line), raw question files, cache/*/triviaqa/split.json test lists,
8 cached Qwen2 §20 VALIDATION feature files (FULL vs COMPACT graph), the waiter / PBS scripts.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_mllm5k.py <WORK dir>
"""
from __future__ import annotations

import csv
import fcntl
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
WAITER = ROOT / "scripts" / "mllm5k_waiter.sh"
PBS = ROOT / "run_mllm5k.pbs"
POOL = ROOT / "data" / "plus" / "triviaqa_mllm5k_ids.json"
PRESETS = ["qwen2-7b-instruct", "llama2-7b-chat", "mistral-7b-instruct"]


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
    if not ok:
        FAILS.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        print("   (raised", type(e).__name__, str(e)[:200], ")")
        return False
    return False


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    acc0 = ACC.read_text()
    real0 = {p: p.exists() for p in (ROOT / "data" / "processed" / "triviaqa__mllm5kadd",
                                      *[ROOT / "cache" / f"{P}__{t}" for P in PRESETS for t in ("mllm5kadd", "mllm5k")])}
    for t in (test_pool, test_registration, test_view, test_equiv, test_tables, test_argv, test_waiter, test_structure):
        print(f"-- {t.__name__}")
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            check(f"{t.__name__} ran without an exception", False, repr(e))
    check("no line written to the real access log; no real §22 cache or question file created",
          ACC.read_text() == acc0 and all(p.exists() == v for p, v in real0.items()))
    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    sys.exit(1 if FAILS else 0)


# ---------------------------------------------------------------- (1) the 3,800: disjoint, deterministic, the same for every LLM
def test_pool():
    import make_fresh_pools as MF
    import make_mllm5k_pool as M5
    from src.data.loaders import LOADERS, load_questions
    from src.utils.config import load_config
    rec = json.loads(POOL.read_text())
    ids = rec["blocks"]["add3800"]
    d1, d2 = M5.derive(), M5.derive()
    check("pool: deterministic (two derivations identical) and equal to the written file; 3,800 distinct ids; sha256 matches",
          sorted(d1["ids"]) == sorted(d2["ids"]) == ids and len(set(ids)) == 3800 and M5.sha(sorted(ids)) == rec["ids_sha256"])
    # independent exclusion set (not via make_mllm_pools.excluded_ids)
    excl, parts = set(), {}
    for f in sorted((ROOT / "docs" / "fresh_test_ids").glob("triviaqa*.json")):
        r = json.loads(f.read_text()); x = set(r.get("ids") or []); parts[f.name] = x; excl |= x
    for f in sorted((ROOT / "cache").glob("*/triviaqa/split.json")):
        x = set(json.loads(f.read_text()).get("test") or []); parts[f"test {f.parent.parent.name}"] = x; excl |= x
    cfg = load_config(None, "triviaqa")
    x = {r["id"] for r in load_questions({**cfg, "dataset": {**cfg["dataset"], "pool": "extra_test"}})}; parts["extra_test"] = x; excl |= x
    a16 = json.loads((ROOT / "data" / "plus" / "triviaqa_a16_ids.json").read_text())
    p20 = json.loads((ROOT / "data" / "plus" / "triviaqa_mllm_ids.json").read_text())
    for k, v in (("A16 val", a16["blocks"]["val"]), ("§20 train", p20["blocks"]["train"]), ("§20 val", p20["blocks"]["val"])):
        parts[k] = set(v); excl |= set(v)
    must = ["triviaqa.json", "triviaqa_fresh2.json", "triviaqa_fresh3.json", "triviaqa_mllm.json", "A16 val", "§20 train", "§20 val"]
    check("pool: every required set is in the check (fresh, fresh2, fresh3, §20 seal, A16 val, §20 train / val, test lists, extra test)",
          all(len(parts.get(k, ())) > 0 for k in must) and any(k.startswith("test ") for k in parts), {k: len(v) for k, v in parts.items()})
    check("pool: disjoint BY ID from every sealed / test set ever used and from the §20 train / val blocks",
          not set(ids) & excl, {k: len(set(ids) & v) for k, v in parts.items() if set(ids) & v})
    root = Path(cfg["paths"]["raw_data_root"])
    allrec = LOADERS["triviaqa"](root, cfg) + LOADERS["triviaqa"](root, {**cfg, "dataset": {**cfg["dataset"], "files": a16["source_files"]}})
    txt = {}
    for r in allrec:
        txt.setdefault(r["id"], MF.norm_q(r["question"]))
    bad = {txt[i] for i in excl if i in txt}
    mine = [txt[i] for i in ids]
    check("pool: disjoint BY NORMALISED TEXT from the same sets (texts from the rc dev + train files); no duplicate text inside",
          not set(mine) & bad and len(set(mine)) == 3800 and all(i in txt for i in excl), len(set(mine) & bad))
    check("pool: drawn from the rc dev files (the §20 source), seed 3105",
          rec["source_files"] == p20["source_files"] and rec["seed"] == 3105 and rec["mllm20_pool_ids_sha256"] == p20["ids_sha256"])
    import src.plus.mllm5k as M
    M.register()
    same = []
    for P in PRESETS:
        c = load_config(CFG, "triviaqa", [f"llm.preset={P}", "cache_tag=mllm5kadd", "dataset.pool=mllm5k_triviaqa", "dataset.a16_blocks=[add3800]"])
        same.append([r["id"] for r in load_questions(c)])
    check("pool: the SAME 3,800 questions for every LLM (the registered pool resolves identically for Qwen2, Llama-2, Mistral)",
          all(s == sorted(ids) for s in same))


# ---------------------------------------------------------------- wrapper: registration + sealed guard
def test_registration():
    import src.data.loaders as L
    import src.plus.mllm5k as M
    import src.plus.protocol as P
    import src.utils.config as C
    from src.utils.config import load_config
    M.register(); M.register()
    fo = lambda tag, extra=(): C.fresh_overrides(load_config(CFG, "triviaqa", ["llm.preset=qwen2-7b-instruct", f"cache_tag={tag}",
                                                                              "dataset.fresh_set=mllm", *extra]))
    check("registration: AMEND_POOLS mllm5k_triviaqa; §21's mllm sets still registered (seal key triviaqa_mllm)",
          L.AMEND_POOLS["mllm5k_triviaqa"] == ("triviaqa", "triviaqa_mllm5k_ids.json") and P._seal_key("triviaqa", "mllm") == "triviaqa_mllm")
    check("registration: fresh_set=mllm with cache_tag mllm5k -> the SAME sealed cache as §21 (<P>__mllm_sealed, all test)",
          fo("mllm5k") == fo("mllm") and fo("mllm5k")[0] == "cache_tag=mllm_sealed")
    check("registration: cache_tag mllm5kadd + fresh_set=mllm is refused; fresh set 'fresh' unchanged",
          raises(lambda: fo("mllm5kadd"), ValueError)
          and C.fresh_overrides(load_config(None, "sciq", ["cache_tag=short"]))[0] == "cache_tag=short_fresh")
    fc, fr = WORK / "fc.md", WORK / "fr.json"
    for p in (fc, fr):
        p.unlink(missing_ok=True)
    g = lambda mod, a: M.guard_sealed(mod, a, fc, fr)
    ok_g = ["--override", "cache_tag=mllm5k", "dataset.fresh_set=mllm", "train.run_name=mllm_g5k", "--fresh"]
    ok_p = ["--override", "cache_tag=mllm5k", "dataset.fresh_set=mllm", "--spec", "mllm_probes5k/plus_probes:saplma"]
    before = raises(lambda: g("src.evaluate", ok_g), SystemExit)
    fc.write_text("x"); fr.write_text("{}")
    after = not raises(lambda: g("src.evaluate", ok_g), SystemExit) and not raises(lambda: g("src.plus.fresh_linear", ok_p), SystemExit)
    other = (raises(lambda: g("src.evaluate", ["cache_tag=mllm", "dataset.fresh_set=mllm", "train.run_name=mllm_g", "--fresh"]), SystemExit)
             and raises(lambda: g("src.evaluate", ["cache_tag=mllm5k", "dataset.fresh_set=mllm", "train.run_name=mllm_g", "--fresh"]), SystemExit)
             and raises(lambda: g("src.plus.fresh_linear", ["cache_tag=mllm5k", "dataset.fresh_set=mllm", "--spec", "mllm_probes/plus_probes:saplma"]), SystemExit)
             and raises(lambda: g("src.data.prepare", ["cache_tag=mllm5k", "dataset.fresh_set=mllm"]), SystemExit))
    check("wrapper guard: sealed scoring refused before docs/final_config_mllm.md + final_results_mllm.json; then allowed ONLY for "
          "mllm_g5k / mllm_probes5k on cache_tag mllm5k (mllm_g, mllm_probes, cache_tag mllm, other modules refused)", before and after and other)


# ---------------------------------------------------------------- the 5k view (synthetic caches)
def test_view():
    import src.plus.mllm5k as M
    rng = np.random.default_rng(1)
    croot = WORK / "vcache"
    P = "qwen2-7b-instruct"
    tr20, va20, add = [f"t{i:02d}" for i in range(12)], [f"v{i}" for i in range(3)], [f"a{i:02d}" for i in range(38)]
    pool20 = WORK / "p20.json"; pool20.write_text(json.dumps({"blocks": {"train": tr20, "val": va20}, "ids_sha256": "x" * 64}))
    pool5 = WORK / "p5.json"; pool5.write_text(json.dumps({"blocks": {"add3800": add}, "ids_sha256": M._sha(sorted(add))}))
    L_, D_ = 3, 4
    arrs = {}
    for tag, ids, scope in (("mllm", tr20 + va20, "all"), ("mllm5kadd", add, "answer")):
        d = croot / f"{P}__{tag}" / "triviaqa"
        (d / "features").mkdir(parents=True, exist_ok=True); (d / "plus").mkdir(exist_ok=True)
        lab = {i: int(rng.random() < .4) for i in ids}
        order = list(rng.permutation(ids))
        for i in ids:
            (d / "features" / f"{i}.pt").write_text(f"{tag}:{i}")
        (d / "index.json").write_text(json.dumps({"n": len(ids), "llm": "Q", "store_scope": scope, "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]}))
        with open(d / "generations.jsonl", "w") as fh:
            for i in ids:
                fh.write(json.dumps({"id": i, "label": lab[i], "answer": "x"}) + "\n")
        (d / "split.json").write_text(json.dumps({"train": tr20 if tag == "mllm" else add, "val": va20 if tag == "mllm" else [], "test": []}))
        for k in ("last", "mean"):
            a = rng.random((len(ids), L_, D_)).astype(np.float16); np.save(d / "plus" / f"pooled_{k}.npy", a)
            arrs[(tag, k)] = {i: a[j] for j, i in enumerate(order)}
        (d / "plus" / "pooled_ids.json").write_text(json.dumps({"ids": order, "pools": ["last", "mean"], "shape": [len(ids), L_, D_]}))
        (d / "plus" / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": j, "mean_logprob": -j / 10} for j, i in enumerate(ids)}}))
    out = M.build_view(P, cache_root=croot, pool_file=pool5, pool20=pool20, log=lambda *a: None)
    s = json.loads((out / "split.json").read_text())
    idx = json.loads((out / "index.json").read_text())
    pid = json.loads((out / "plus" / "pooled_ids.json").read_text())["ids"]
    ok_rows = all(np.array_equal(np.load(out / "plus" / f"pooled_{k}.npy")[j],
                                 arrs[("mllm5kadd" if i in add else "mllm", k)][i]) for k in ("last", "mean") for j, i in enumerate(pid))
    sig = json.loads((out / "plus" / "signals.json").read_text())["signals"]
    links = all((out / "features" / f"{i}.pt").read_text() == (f"mllm5kadd:{i}" if i in add else f"mllm:{i}") for i in s["train"] + s["val"])
    check("view: train = §20 train + the new ids (sorted), val = the §20 val list UNCHANGED, test empty; store_scope mixed",
          s["train"] == sorted(tr20 + add) and s["val"] == va20 and s["test"] == [] and idx["store_scope"] == "mixed" and idx["n"] == 53)
    check("view: features are symlinks to the right cache (FULL §20 / COMPACT new); pooled rows and signals copied exactly per id",
          links and ok_rows and len(pid) == 53 and set(sig) == set(pid) and sig["a05"] == {"n_answer": 5, "mean_logprob": -0.5})
    check("view: built once (a second build is refused)",
          raises(lambda: M.build_view(P, cache_root=croot, pool_file=pool5, pool20=pool20, log=lambda *a: None), FileExistsError))


# ---------------------------------------------------------------- (4) FULL vs COMPACT graph on cached Qwen2 validation answers
def test_equiv():
    import io

    import torch

    import src.plus.mllm5k as M
    from src.data.graph_dataset import graph_item
    from src.features.extract import compact_record
    r = M.equiv("qwen2-7b-instruct", n=8)
    check("G graph: FULL record == COMPACT record (token_scope=answer, the run's layers) on 8 cached Qwen2 §20 VALIDATION answers",
          r["all_equal"] and r["n"] == 8 and all(v["offset"] > 0 for v in r["ids"].values()), r)
    i = sorted(r["ids"])[0]
    full = torch.load(Path(r["cache"]) / "features" / f"{i}.pt", map_location="cpu", weights_only=True)
    c = compact_record(full); c = {**c, "offset": c["offset"] - 1}         # a wrong offset must be detected
    a, b = graph_item(full, i, 0, None, "answer"), graph_item(c, i, 0, None, "answer")
    check("G graph check is sensitive: a compact record with a wrong offset gives a different graph",
          a["hidden"].shape != b["hidden"].shape or not torch.equal(a["hidden"], b["hidden"]))
    buf = io.BytesIO(); torch.save(compact_record(full), buf)
    check("compact record is much smaller than the full one (answer tokens + 1)",
          len(buf.getvalue()) < 0.5 * (Path(r["cache"]) / "features" / f"{i}.pt").stat().st_size)


# ---------------------------------------------------------------- (5) claims use the SAME draws as final_tables_mllm.py
def wcsv(p, header, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def test_tables():
    import final_tables_mllm as FT
    import final_tables_mllm5k as F5
    import test_mllm_final as TF
    from sklearn.metrics import roc_auc_score
    out, cache = WORK / "tout", WORK / "tcache"
    P = "qwen2-7b-instruct"
    rng = np.random.default_rng(7)
    for ds in FT.DATASETS:
        TF.fake_scores(out, cache, P, ds, rng)
        # certainty unrelated to the label here, so every most-certain tercile holds both classes (the §21 fake signal can
        # leave a tercile with no hallucination, and then no AUROC exists in any draw)
        sf = cache / f"{P}__{'mllm' if ds == 'truthfulqa' else 'mllm_sealed'}" / ds / "plus" / "signals.json"
        sg = json.loads(sf.read_text())
        for v in sg["signals"].values():
            v["mean_logprob"] = float(-rng.random())
        sf.write_text(json.dumps(sg))
    base = out / P / "triviaqa"
    ids = [r["id"] for r in FT.rows(base / "mllm_g" / "eval" / "triviaqa_mllm" / "seed0_predictions.csv")]
    y = np.array([int(r["label"]) for r in FT.rows(base / "mllm_g" / "eval" / "triviaqa_mllm" / "seed0_predictions.csv")])
    perm = rng.permutation(len(ids))                                        # 5k files in ANOTHER question order
    d = base / "mllm_g5k" / "eval" / "triviaqa_mllm"
    aucs = []
    for s in range(5):
        p = 1 / (1 + np.exp(-(2.0 * y + rng.normal(0, 1, len(y)))))
        wcsv(d / f"seed{s}_predictions.csv", ["id", "label", "p", "n_answer"], [[ids[j], y[j], p[j], 3] for j in perm])
        (d / f"seed{s}_metrics.json").write_text(json.dumps({"val_thresholds": {"max_f1": 0.5}}))
        aucs.append(roc_auc_score(y, p))
    (d / "summary.json").write_text(json.dumps({"test_auroc": {"mean": float(np.mean(aucs))}, "length_controlled_auroc": {"mean": 0.7}}))
    pb = base / "mllm_probes5k" / "plus_probes"
    T, V, res = {}, {}, {}
    vy = (rng.random(80) < 0.4).astype(int)
    for m in ("saplma", "linear_mean", "linear_last"):
        a_ = []
        for s in range(5):
            T[f"{m}_seed{s}"] = 1 / (1 + np.exp(-(0.9 * y + rng.normal(0, 1, len(y)))))
            V[f"{m}_seed{s}"] = 1 / (1 + np.exp(-(0.9 * vy + rng.normal(0, 1, 80))))
            a_.append(roc_auc_score(y, T[f"{m}_seed{s}"]))
        res[m] = {"test_auroc": {"mean": float(np.mean(a_))}, "test_length_controlled_auroc": {"mean": 0.6}}
    wcsv(pb / "mllm" / "test_predictions.csv", ["id", "label"] + list(T), [[ids[j], y[j]] + [T[c][j] for c in T] for j in perm])
    wcsv(pb / "val_predictions.csv", ["id", "label"] + list(V), [[f"v{j}", vy[j]] + [V[c][j] for c in V] for j in range(80)])
    (pb / "mllm" / "summary_test.json").write_text(json.dumps({"methods": res}))
    sv = {"mean": 0.8, "std": 0.01, "values": [0.8] * 5}
    for run in ("mllm_g5k", "mllm_g"):
        (base / run / "eval" / "triviaqa").mkdir(parents=True, exist_ok=True)
        (base / run / "eval" / "triviaqa" / "summary_val.json").write_text(json.dumps({"val_auroc": sv}))
    for run in ("mllm_probes5k", "mllm_probes"):
        (base / run / "plus_probes" / "summary_val.json").write_text(json.dumps({"methods": {m: {"val_auroc": sv} for m in res}}))
    r21 = {P: {ds: FT.cell(out, cache, P, ds) for ds in FT.DATASETS}}
    fc = WORK / "fc.json"; fc.write_text(json.dumps({"presets": [P]}))
    rj = WORK / "r21.json"; rj.write_text(json.dumps({"results": r21}))
    oj = WORK / "r5k.json"
    r = F5.main([], out=out, cache=cache, fc_path=fc, r21_path=rj, out_json=oj)
    t = r["trivia5k"][P]
    D = FT.draws([len(ids)])
    check("5k claims: the draws are final_tables_mllm.draws(sizes) and their hash = §21's TriviaQA cell hash",
          t["draws_sha16"] == FT.draws_sha(D) == r21[P]["triviaqa"]["draws_sha16"])

    def boot(load_arm, m):
        x = FT.load(out, P, "triviaqa", m, load_arm, None)
        pos = {i: j for j, i in enumerate(x["ids"])}
        Pm = x["P"][:, [pos[i] for i in ids]]
        return np.array([np.mean([roc_auc_score(y[dd[0]], p[dd[0]]) for p in Pm]) for dd in D])
    g5, s5, g12 = boot("5k", "G"), boot("5k", "SAPLMA"), boot("", "G")
    c1, c2 = t["claims"]["G5k - SAPLMA5k"], t["claims"]["G5k - G1.2k"]
    check("5k claims: G5k − SAPLMA5k and G5k − G1.2k CIs = quantiles of paired differences over the SAME draws (by hand, "
          "after re-aligning the 5k files' other question order)",
          np.allclose(c1["ci95"], FT.q(g5 - s5)) and np.allclose(c2["ci95"], FT.q(g5 - g12)) and c1["holds"] == (FT.q(g5 - s5)[0] > 0))
    cf = r["confident"][P]
    check("confident table: 4 datasets, G / R / SAPLMA / linear_last / certainty-only with CIs (+ G5k, SAPLMA5k on TriviaQA); "
          "G and certainty-only equal §21's confident check, draws hashes equal §21's",
          set(cf) == set(FT.DATASETS) and {"G", "R", "SAPLMA", "linear_last", "certainty-only", "G (5k)", "SAPLMA (5k)"} == set(cf["triviaqa"]["auroc"])
          and set(cf["sciq"]["auroc"]) == {"G", "R", "SAPLMA", "linear_last", "certainty-only"}
          and all(abs(cf[ds]["auroc"]["G"]["auroc"] - r21[P][ds]["confident_check"]["G_auroc"]) < 1e-9 for ds in cf))
    bad = json.loads(rj.read_text()); bad["results"][P]["triviaqa"]["draws_sha16"] = "0" * 16
    rj2 = WORK / "r21_bad.json"; rj2.write_text(json.dumps(bad))
    check("tables refuse when the draws differ from §21's (nothing written)",
          raises(lambda: F5.main([], out=out, cache=cache, fc_path=fc, r21_path=rj2, out_json=WORK / "r5k_bad.json"), SystemExit)
          and not (WORK / "r5k_bad.json").exists())


# ---------------------------------------------------------------- (2) qsub argv: one argument per -v value
def stub(path: Path, rec: Path):
    path.write_text(f"#!/bin/bash\nprintf '%s\\0' \"$@\" > '{rec}'\necho 99999.stub\n"); path.chmod(0o755)


def argv_of(rec: Path) -> list[str]:
    return [a.decode() for a in rec.read_bytes().split(b"\0")[:-1]] if rec.exists() else []


def test_argv():
    st, rec = WORK / "qsub_stub.sh", WORK / "qsub_argv.bin"
    stub(st, rec)
    env = {**os.environ, "MLLM5K_QSUB": str(st), "MLLM_LOGDIR": str(WORK / "alogs")}
    r = subprocess.run(["bash", str(WAITER), "--argv-test"], env=env, capture_output=True, text=True, timeout=60)
    a = argv_of(rec)
    v = a[a.index("-v") + 1] if "-v" in a else ""
    print("   qsub argv:", a)
    check("qsub argv: the waiter's submit() passes a TruthfulQA-style -v value with spaces as ONE argument "
          "(-l walltime=.. -v <value> <pbs>: 5 args; FOLDS=0 1 2 3 4 and STAGES=train eval_val inside it)",
          r.returncode == 0 and len(a) == 5 and a[0] == "-l" and a[-1] == "run_experiment.pbs"
          and "FOLDS=0 1 2 3 4" in v and "STAGES=train eval_val" in v and "EXTRA_OVERRIDES=cache_tag=mllm5k graph.token_scope=answer" in v, a)
    rec.unlink(missing_ok=True)
    fo = ",FOLDS=0 1 2 3 4"
    subprocess.run(["bash", "-c", f'fo="{fo}"; "{st}" -v DATASET=truthfulqa$fo run_experiment.pbs'])
    check("negative control: the 15:05 bug (unquoted $fo) splits the same value into several qsub arguments", len(argv_of(rec)) > 3)
    w = WAITER.read_text()
    q = [l for l in w.splitlines() if re.search(r'"\$QSUB"|\bqsub\b', l) and not l.lstrip().startswith("#")]
    joined = re.sub(r"\\\n\s*", " ", w)
    jobs = [l.strip() for l in joined.splitlines() if l.strip().startswith('job "')]
    unq = [j for j in jobs if not re.search(r'(run_experiment|run_mllm5k)\.pbs\s+\d\d:\d\d:\d\d\s+"(DATASET|LLM)=[^"]*"$', j)]
    check("the waiter calls qsub in ONE place (submit) with -v \"$vars\" quoted; every job passes its -v value as one quoted string",
          len([l for l in q if '"$QSUB"' in l]) == 1 and any('-v "$vars"' in l for l in q) and len(jobs) == 4 and not unq,
          {"qsub lines": q, "unquoted": unq})


# ---------------------------------------------------------------- (3) the waiter blocks on the held lock; status handling
def test_waiter():
    logs = WORK / "wlogs"; logs.mkdir(exist_ok=True)
    st, rec = WORK / "qsub_stub2.sh", WORK / "qsub_argv2.bin"
    stub(st, rec)
    lock = WORK / "fake_final.lock"
    env = {**os.environ, "MLLM5K_LOCK": str(lock), "MLLM_LOGDIR": str(logs), "MLLM5K_QSUB": str(st)}
    fh = open(lock, "w"); fcntl.flock(fh, fcntl.LOCK_EX)
    p = subprocess.Popen(["bash", str(WAITER), "--lock-test"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(4)
    blocked = p.poll() is None
    lg = "".join(f.read_text() for f in logs.glob("mllm5k_waiter_*.log"))
    check("waiter BLOCKS while the mllm_final_waiter lock is held (still waiting after 4 s; nothing past the lock)",
          blocked and "waiting for the lock" in lg and "lock acquired" not in lg)
    fcntl.flock(fh, fcntl.LOCK_UN); fh.close()
    try:
        rc = p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill(); rc = -1
    lg = "".join(f.read_text() for f in logs.glob("mllm5k_waiter_*.log"))
    check("waiter proceeds as soon as the lock is released", rc == 0 and "lock acquired" in lg)

    def flog(name, lines):
        (logs / name).write_text("\n".join(lines) + "\n")
    flog("mllm_final_waiter_20261123_010000.log", ["2026-11-23 01:00:00 MLLM final waiter started (pid 1; mode run); log x",
                                                   "2026-11-23 02:00:00 STOPPED: SG qwen2 ... did not exit 0"])
    flog("mllm_final_waiter_20261123_020000.log", ["2026-11-23 02:00:00 MLLM final waiter started (pid 2; mode check); log x",
                                                   "2026-11-23 02:00:01 ALL DONE (--check): docs/final_config_mllm.md"])
    r = subprocess.run(["bash", str(WAITER)], env=env, capture_output=True, text=True, timeout=60)
    check("waiter stops with a clear message when mllm_final_waiter.sh STOPPED (a later --check log is ignored); nothing submitted",
          r.returncode == 1 and "mllm_final_waiter.sh STOPPED" in r.stderr and not rec.exists())
    flog("mllm_final_waiter_20261123_030000.log", ["2026-11-23 03:00:00 MLLM final waiter started (pid 3; mode run); log x",
                                                   "2026-11-23 03:00:05 submitted SG ..."])
    r = subprocess.run(["bash", str(WAITER)], env=env, capture_output=True, text=True, timeout=60)
    check("waiter stops when mllm_final_waiter.sh did not finish (no ALL DONE); nothing submitted",
          r.returncode == 1 and "did not finish" in r.stderr and not rec.exists())
    if not (ROOT / "docs" / "final_config_mllm.md").exists():
        flog("mllm_final_waiter_20261123_040000.log", ["2026-11-23 04:00:00 MLLM final waiter started (pid 4; mode run); log x",
                                                       "2026-11-23 05:00:00 ALL DONE: docs/final_config_mllm.md, docs/final_results_mllm.md"])
        r = subprocess.run(["bash", str(WAITER)], env=env, capture_output=True, text=True, timeout=60)
        check("ALL DONE is accepted, and the waiter still requires docs/final_config_mllm.md + final_results_mllm.json (nothing submitted)",
              r.returncode == 1 and "finished: ALL DONE" in r.stderr and "final_config_mllm.md missing" in r.stderr and not rec.exists())
    w = WAITER.read_text()
    check("waiter blocks on the SAME lock file mllm_final_waiter.sh holds (exec 7> logs/.mllm_final_waiter.lock), with a blocking flock",
          'LOCKF="${MLLM5K_LOCK:-logs/.mllm_final_waiter.lock}"' in w and "\n  flock 8 " in w
          and 'exec 7> "$LOGDIR/.mllm_final_waiter.lock"' in (ROOT / "scripts" / "mllm_final_waiter.sh").read_text())


# ---------------------------------------------------------------- structure
def test_structure():
    w, p = WAITER.read_text(), PBS.read_text()
    body = w[w.index("arm5k() {"): w.index("\n}\n", w.index("arm5k() {"))]
    order = [body.index(k) for k in ('"S $P', '"Q questions', '"G $P triviaqa', '"V $P 5k view', '"P $P triviaqa probes',
                                     '"T $P triviaqa G (5k', '"E $P FULL vs COMPACT', 'sealedok', '"SC $P triviaqa')]
    check("waiter per LLM: split, questions, answers + COMPACT features, view, probes, G, FULL-vs-COMPACT check, sealed cache check, "
          "then sealed scoring; tables after all LLMs",
          order == sorted(order) and w.index('for P in qwen2-7b-instruct "$STAGE2" mistral-7b-instruct; do arm5k') < w.index('"TB tables'))
    check("waiter: compact features (features.store_scope=answer) with the §20 generation overrides; G with graph.token_scope=answer; "
          "R is never trained at 5k",
          "features.store_scope=answer $GENOV" in w and 'GENOV="generation.batch_size=64 features.min_free_disk_gb=5 $OFF"' in w
          and "RUN=mllm_g5k" in w and "cache_tag=mllm5k graph.token_scope=answer" in w and "mllm_r5k" not in w)
    sc = p[p.index("    score)"):]
    check("run_mllm5k.pbs: both scoring steps through src.plus.mllm5k, cache_tag=mllm5k, fresh_set=mllm, runs mllm_g5k / mllm_probes5k "
          "(G with token_scope=answer), an existing output is skipped",
          'W=(python -m src.plus.mllm5k run)' in p and 'cache_tag=mllm5k dataset.fresh_set=mllm' in p
          and '"${W[@]}" src.evaluate "${B[@]}" train.run_name=mllm_g5k graph.token_scope=answer --fresh' in sc
          and '"${W[@]}" src.plus.fresh_linear "${B[@]}" --spec mllm_probes5k/plus_probes:saplma+linear_last+linear_mean' in sc
          and sc.count("already scored") == 2 and "pbs_gpu_policy.sh" in p)
    syn = all(subprocess.run(["bash", "-n", str(f)]).returncode == 0 for f in (WAITER, PBS))
    check("bash -n: mllm5k_waiter.sh and run_mllm5k.pbs", syn)


if __name__ == "__main__":
    main()
