"""CPU test of the A15 code (2026-11-16) on SYNTHETIC caches; nothing real is read or written except the
fresh2 seal checks at the end (which must REFUSE and log nothing). Every path points to WORK.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_a15_pipeline.py <WORK dir>

Covers: src.plus.a15_cache (combined cache: sizes, no old-test id, symlinks, merged labels/pooled rows);
TrackLGD training on it with the noise model and nsr.anchor_setup (anchors from the old train ids);
src.plus.probes (linear_mean, SAPLMA); out-of-fold runs with seed 0 only + src.plus.stack --bases tracklgd
linear_mean --oof-seeds 0 --linear-from; fresh2: fresh_overrides, evaluate --fresh and fresh_linear (probes and
the ensemble) with dataset.fresh_set=fresh2 (seal stubbed), outputs in <...>_fresh2 / fresh2, run-once refusal;
protocol: the real fresh2 set stays sealed.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_nsr_pipeline as TN  # noqa: E402

WORK, ROOT = TN.WORK, TN.ROOT
check, FAILS = TN.check, TN.FAILS
CFG = str(ROOT / "configs" / "experiments" / "plus_short.yaml")
ACCESS_LOG = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"


def run_main(mod, argv):
    old = sys.argv
    sys.argv = ["x", *argv]
    try:
        return mod.main()
    finally:
        sys.argv = old


def add_generations(d, ids):
    with open(d / "generations.jsonl", "w") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "question": f"question {i}?", "answer": f"answer {i}", "label": 0}) + "\n")


def keep_only(d, keep, split):
    keep = set(keep)
    for p in (d / "features").glob("*.pt"):
        if p.stem not in keep:
            p.unlink()
    idx = json.load(open(d / "index.json"))
    idx["examples"] = [{**e, "file": e["id"] + ".pt"} for e in idx["examples"] if e["id"] in keep]
    json.dump({**idx, "n": len(idx["examples"]), "top_k": 3, "llm": "synthetic", "store_dtype": "float32"}, open(d / "index.json", "w"))
    json.dump(split, open(d / "split.json", "w"))
    add_generations(d, sorted(keep))
    return {e["id"]: e["label"] for e in idx["examples"]}


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(4)
    log_before = ACCESS_LOG.read_bytes() if ACCESS_LOG.exists() else None
    from src.utils.config import dataset_cache_dir, fresh_overrides, load_config
    import src.plus.nsr_data as ND

    # ---------------- synthetic old cache (short) and pool cache (short_pool5k)
    d_old, ids, z, tr, va, te = TN.build("triviaqa", "short", n=400)
    idx = json.load(open(d_old / "index.json"))
    json.dump({**idx, "n": 400, "top_k": 3, "llm": "synthetic", "store_dtype": "float32",
               "examples": [{**e, "file": e["id"] + ".pt"} for e in idx["examples"]]}, open(d_old / "index.json", "w"))
    add_generations(d_old, ids)
    md, anchor, ev = TN.human_files("triviaqa", "short", ids, z, tr, va)
    ND.MANUAL, ND.HUMAN_SPLIT = md, md / "human_split.json"
    d_pool, ids7, *_ = TN.build("triviaqa", "short_pool5k", n=700, seed=0)
    p_tr, p_va = ids7[400:560], ids7[560:600]
    lab = keep_only(d_pool, p_tr + p_va, {"train": sorted(p_tr + p_va), "val": [], "test": []})
    rng = np.random.default_rng(3)
    for s in ("fuzzy", "match_or_rouge", "rouge_diff", "bleurt"):
        json.dump({"set": s, "method": s, "ids_scope": "all",
                   "labels": {i: int(v if rng.random() > 0.1 else 1 - v) for i, v in lab.items()}},
                  open(d_pool / "labels" / f"{s}.json", "w"))
    pool_file = WORK / "pool5k.json"
    json.dump({"train": p_tr, "val": p_va}, open(pool_file, "w"))

    # ---------------- combined cache
    from src.plus import a15_cache
    base = load_config(CFG, "triviaqa", TN.overrides())
    out = a15_cache.build(base, pool_file=pool_file)
    sp = json.load(open(out / "split.json"))
    check("a15 cache: train = old 180 + pool 160, val = old 50 + pool 40, no test",
          (len(sp["train"]), len(sp["val"]), sp["test"]) == (340, 90, []))
    allids = set(sp["train"]) | set(sp["val"])
    check("a15 cache: no old-test id anywhere", not (allids & set(te)) and
          not any((out / "features" / f"{i}.pt").exists() for i in te))
    check("a15 cache: features are symlinks to the two source caches",
          all((out / "features" / f"{i}.pt").is_symlink() for i in allids) and
          (out / "features" / f"{p_tr[0]}.pt").resolve() == (d_pool / "features" / f"{p_tr[0]}.pt").resolve())
    pm = np.load(out / "plus" / "pooled_mean.npy"); pid = json.load(open(out / "plus" / "pooled_ids.json"))["ids"]
    om = np.load(d_old / "plus" / "pooled_mean.npy"); pp = np.load(d_pool / "plus" / "pooled_mean.npy")
    check("a15 cache: pooled rows copied from the right source",
          np.array_equal(pm[pid.index(tr[3])], om[ids.index(tr[3])]) and np.array_equal(pm[pid.index(p_va[2])], pp[ids7.index(p_va[2])]))
    L = json.load(open(out / "labels" / "bleurt.json"))
    check("a15 cache: merged labeller files cover every train/val id", set(L["labels"]) == allids)
    try:
        a15_cache.build(base, pool_file=pool_file); check("a15 cache refuses a rebuild", False)
    except FileExistsError:
        check("a15 cache refuses a rebuild", True)

    A15 = ["cache_tag=short_a15", "nsr.anchor_setup=short", "dataset.fresh_set=fresh2"]
    ov = lambda run, extra=(): TN.overrides([f"train.run_name={run}", *A15, *extra])

    # ---------------- TrackLGD with the noise model on the combined cache
    import src.train as T
    from src.train import build_loaders
    c = load_config(CFG, "triviaqa", ov("g5k_fam", ["graph.token_scope=answer", "nsr.noise=fam"]))
    ld = build_loaders(c, shuffle_train=False)
    rep = ld["nsr_report"]
    check("training on the a15 cache: 340 train / 90 val, anchors from the old train ids (setup 'short')",
          len(ld["train"].dataset) == 340 and len(ld["val"].dataset) == 90 and rep["anchors"]["n_anchors"] > 0
          and set(rep["anchors"]["files"][0]["name"].split("_")[:2]) == {"triviaqa", "short"}, f"anchors {rep['anchors']['n_anchors']}")
    for s in c["train"]["seeds"]:
        T.train_one_seed(c, s)
    check("noise-model run trained (2 seeds)", all((Path(WORK) / "out" / "mistral-7b-instruct" / "triviaqa" / "g5k_fam" / f"seed{s}" / "done.json").exists()
                                                  for s in c["train"]["seeds"]))

    # ---------------- base run G5k + its validation predictions, probes, seed-0 out-of-fold runs, stack
    import src.evaluate as E
    G = ["graph.token_scope=answer"]
    cg = load_config(CFG, "triviaqa", ov("g5k", G))
    for s in cg["train"]["seeds"]:
        T.train_one_seed(cg, s)
    run_main(E, ["--dataset", "triviaqa", "--config", CFG, "--override", *ov("g5k", G), "--splits", "val"])
    from src.plus import probes
    probes.SAPLMA_LAYERS = [2, 3, 4]
    run_main(probes, ["--dataset", "triviaqa", "--config", CFG, "--override", *ov("base5k"), "--methods", "linear_mean", "saplma"])
    for f in range(5):
        cf = load_config(CFG, "triviaqa", ov(f"g5k_oof{f}", G + ["dataset.split.oof_k=5", f"dataset.split.oof_fold={f}", "train.seeds=[0]"]))
        T.train_one_seed(cf, 0)
    from src.plus import stack
    run_main(stack, ["--dataset", "triviaqa", "--config", CFG, "--override", *ov("x", G), "--base-run", "g5k",
                     "--bases", "tracklgd", "linear_mean", "--oof-seeds", "0", "--linear-from", "base5k/plus_probes",
                     "--out-name", "e5k"])
    S = json.load(open(WORK / "out" / "mistral-7b-instruct" / "triviaqa" / "e5k" / "summary_val.json"))
    check("stack (A15): bases tracklgd + linear_mean, seed-0 out-of-fold, layer/C from the probes' val choice, decision printed",
          S["bases"] == ["tracklgd", "linear_mean"] and S["oof_seeds"] == [0] and "stack" in S["methods"]
          and "kept" in S["decision"]["stack_vs_best"] and S["n_train"] == 340 and S["n_val"] == 90,
          f"stack {S['methods']['stack']['val_auroc']['mean']:.3f}")

    # ---------------- fresh2 (seal stubbed): synthetic held-out ids of the pool generator
    fcfg = load_config(CFG, "triviaqa", ov("g5k", G) + fresh_overrides(load_config(CFG, "triviaqa", ov("g5k", G))))
    check("fresh_overrides with fresh_set=fresh2 on the a15 cache -> <preset>__short_fresh2",
          str(dataset_cache_dir(fcfg)).endswith("mistral-7b-instruct__short_fresh2/triviaqa"))
    d_f2, *_ = TN.build("triviaqa", "short_fresh2", n=700, seed=0)
    f2 = ids7[600:700]
    keep_only(d_f2, f2, {"train": [], "val": [], "test": f2})
    shutil.rmtree(d_f2 / "labels")
    calls = []

    def stub(ds, purpose, fset="fresh"):
        calls.append(fset)
        return {"ids": list(f2)}
    E.require_unsealed = stub
    run_main(E, ["--dataset", "triviaqa", "--config", CFG, "--override", *ov("g5k", G), "--fresh"])
    sf = WORK / "out" / "mistral-7b-instruct" / "triviaqa" / "g5k" / "eval" / "triviaqa_fresh2" / "summary.json"
    check("evaluate --fresh (fresh2): eval/triviaqa_fresh2, 100 questions, seal asked for 'fresh2'",
          sf.exists() and json.load(open(sf))["n_test"] == 100 and calls[-1] == "fresh2")
    import src.plus.fresh_linear as FL
    FL.require_unsealed = stub
    e5 = WORK / "out" / "mistral-7b-instruct" / "triviaqa" / "e5k"
    FL.main(["--dataset", "triviaqa", "--config", CFG, "--override", *ov("x", G), "--spec",
             "base5k/plus_probes:linear_mean+saplma", "e5k/.:stack"])
    st = json.load(open(e5 / "fresh2" / "summary_test.json"))
    pr = json.load(open(WORK / "out" / "mistral-7b-instruct" / "triviaqa" / "base5k" / "plus_probes" / "fresh2" / "summary_test.json"))
    check("fresh_linear (fresh2): probes and the ensemble scored after validation reproduction, outputs in fresh2/",
          st["n_test"] == 100 and "stack" in st["methods"] and set(pr["methods"]) == {"linear_mean", "saplma"})
    try:
        FL.main(["--dataset", "triviaqa", "--config", CFG, "--override", *ov("x", G), "--spec", "e5k/.:stack"])
        check("fresh_linear (fresh2) refuses a second test", False)
    except FileExistsError:
        check("fresh_linear (fresh2) refuses a second test", True)

    # ---------------- the real fresh2 seal stays shut (no final_config_a15.md yet)
    import src.plus.protocol as PR
    if PR.unsealed("triviaqa", "fresh2"):
        # since 2026-11-17 fresh2 is open (final_config_a15.md). Never call require_unsealed on a real open set
        # from a test: it would append to the real access log (it did once, 2026-11-17 13:16; run_log.md).
        print("[SKIP] real fresh2 is unsealed (A15 finals fixed); its seal checks are skipped")
    else:
        check("protocol: real fresh2 is sealed", True)
        try:
            PR.require_unsealed("triviaqa", "test", "fresh2"); check("protocol: require_unsealed(fresh2) refuses", False)
        except PR.SealedError:
            check("protocol: require_unsealed(fresh2) refuses", True)
    try:
        PR.seal_record("sciq", "fresh2"); check("protocol: fresh2 exists for TriviaQA only", False)
    except ValueError:
        check("protocol: fresh2 exists for TriviaQA only", True)
    log_after = ACCESS_LOG.read_bytes() if ACCESS_LOG.exists() else None
    check("the real access log is unchanged", log_before == log_after)
    print(f"\n{len(FAILS)} failure(s)" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
