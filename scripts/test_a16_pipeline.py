"""CPU test of the A16 code (2026-11-17). Everything is written under WORK; the real caches are only READ.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_a16_pipeline.py <WORK dir> [--real N]

Synthetic part: features.store_scope=answer (extract.compact_record) gives exactly the same graph sample as the
full record for graph.token_scope=answer, and refuses token_scope=all; src.features.extract with --ids-json/--keys
and store_scope=answer (LLM mocked); src.plus.a16_view (sizes, symlinks, labels, refusals); TrackLGD answer-only
graph and the noise model trained on a view (no human anchor in train -> 0 anchors); SAPLMA with pooled_last only;
fresh3: fresh_overrides, evaluate --fresh and fresh_linear with the seal stubbed; the real fresh3 stays sealed and the
real access log is unchanged; the real A16 pool loads from the raw rc train files (questions only).
--real N: N real full feature files of cache/mistral-7b-instruct__short_pool5k/triviaqa (read-only) are compacted;
graph samples and src.plus.pool_features outputs (signals, pooled_last, pooled_mean; real tokenizer + lm_head on CPU)
must be identical to those of the full records.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REAL_N = 0
if "--real" in sys.argv:
    k = sys.argv.index("--real"); REAL_N = int(sys.argv[k + 1]); del sys.argv[k:k + 2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_nsr_pipeline as TN  # noqa: E402
from test_a15_pipeline import add_generations, run_main  # noqa: E402

WORK, ROOT = TN.WORK, TN.ROOT
check, FAILS = TN.check, TN.FAILS
CFG = str(ROOT / "configs" / "experiments" / "plus_short.yaml")
ACCESS_LOG = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"


def same_item(a, b):
    keys = ("hidden", "nbr_idx", "nbr_w", "nbr_mask", "answer_mask")
    return all(torch.equal(a[k], b[k]) for k in keys) and all(a[k] == b[k] for k in ("n_answer", "n_tokens", "label"))


def compact_cache(d, ids):
    from src.features.extract import compact_record
    full = {}
    for i in ids:
        p = d / "features" / f"{i}.pt"
        r = torch.load(p, weights_only=False)
        full[i] = r
        torch.save(compact_record(r), p)
    idx = json.load(open(d / "index.json"))
    json.dump({**idx, "n": len(ids), "top_k": 3, "llm": "synthetic", "store_dtype": "float32", "store_scope": "answer",
               "examples": [{**e, "file": e["id"] + ".pt"} for e in idx["examples"] if e["id"] in set(ids)]},
              open(d / "index.json", "w"))
    return full


def write_plus(d, ids):
    """pooled_last + signals of a compact synthetic cache (what pool_features --pools last writes)."""
    P, S = [], {}
    for i in ids:
        r = torch.load(d / "features" / f"{i}.pt", weights_only=False)
        P.append(r["hidden"][:, -1].float().numpy())
        S[i] = {"n_answer": int(r["n_tokens"] - r["answer_start"]), "mean_logprob": -1.0, "min_logprob": -3.0,
                "mean_entropy": 1.0, "max_entropy": 2.0}
    (d / "plus").mkdir(exist_ok=True)
    for f in (d / "plus").glob("pooled_*.npy"):
        f.unlink()
    np.save(d / "plus" / "pooled_last.npy", np.stack(P).astype(np.float16))
    json.dump({"ids": list(ids), "pools": ["last"]}, open(d / "plus" / "pooled_ids.json", "w"))
    json.dump({"signals": S}, open(d / "plus" / "signals.json", "w"))


def synthetic():
    from src.data.graph_dataset import graph_item
    from src.utils.config import dataset_cache_dir, fresh_overrides, load_config
    import src.plus.nsr_data as ND

    # ---------------- master cache short_a16 (compact) + pool file fixture
    d, ids, z, *_ = TN.build("triviaqa", "short_a16", n=800, seed=1)
    add_generations(d, ids)
    idx = json.load(open(d / "index.json"))
    json.dump({**idx, "examples": [{**e, "file": e["id"] + ".pt"} for e in idx["examples"]]}, open(d / "index.json", "w"))
    blocks = {"val": ids[0:80], "t10k": ids[80:280], "t20k_add": ids[280:480], "t40k_add": ids[480:680]}
    fresh = ids[680:800]
    rec = {"blocks": blocks, "sizes": {"10k": ["t10k"], "20k": ["t10k", "t20k_add"], "40k": ["t10k", "t20k_add", "t40k_add"]},
           "ids_sha256": "synthetic"}
    pool_file = WORK / "a16_ids.json"
    json.dump(rec, open(pool_file, "w"))
    lab = {e["id"]: e["label"] for e in idx["examples"]}
    rng = np.random.default_rng(5)
    for s in ("fuzzy", "match_or_rouge", "rouge_diff", "bleurt"):
        json.dump({"set": s, "method": s, "ids_scope": "all",
                   "labels": {i: int(v if rng.random() > 0.1 else 1 - v) for i, v in lab.items() if i not in set(fresh)}},
                  open(d / "labels" / f"{s}.json", "w"))
    full = compact_cache(d, ids[:680])
    r0 = torch.load(d / "features" / f"{ids[0]}.pt", weights_only=False)
    check("compact record: tokens from answer_start - 1, offset recorded, full n_tokens kept",
          r0["offset"] == full[ids[0]]["answer_start"] - 1 and r0["hidden"].shape[1] == full[ids[0]]["n_tokens"] - r0["offset"]
          and r0["n_tokens"] == full[ids[0]]["n_tokens"] and r0["nbr_idx"].dtype == torch.int16)
    ok = all(same_item(graph_item(full[i], i, 0, token_scope="answer"),
                       graph_item(torch.load(d / "features" / f"{i}.pt", weights_only=False), i, 0, token_scope="answer"))
             for i in ids[:680])
    check("graph_item(answer) identical for compact and full records (680 synthetic)", ok)
    ok2 = all(same_item(graph_item(full[i], i, 0, layers=[1, 3], token_scope="answer"),
                        graph_item(torch.load(d / "features" / f"{i}.pt", weights_only=False), i, 0, layers=[1, 3], token_scope="answer"))
              for i in ids[:50])
    check("... also with a layer subset", ok2)
    try:
        graph_item(r0, ids[0], 0, token_scope="all"); check("compact record refuses token_scope=all", False)
    except ValueError:
        check("compact record refuses token_scope=all", True)

    # ---------------- extract: --ids-json/--keys + store_scope=answer (LLM mocked)
    import src.features.extract as X
    import src.features.llm as LLM
    dx, idsx, *_ = TN.build("triviaqa", "xtr", n=40, seed=2)
    fullx = {i: torch.load(dx / "features" / f"{i}.pt", weights_only=False) for i in idsx}
    shutil.rmtree(dx / "features"); (dx / "index.json").unlink()
    add_generations(dx, idsx)
    json.dump({"blocks": {"a": idsx[:10], "b": idsx[10:25]}}, open(WORK / "xids.json", "w"))
    saved = (LLM.load_llm, X.build_sequences, X.forward_features)
    LLM.load_llm = lambda cfg: (SimpleNamespace(device="cpu", config=SimpleNamespace(num_hidden_layers=4, hidden_size=16)), None)
    X.build_sequences = lambda tok, cfg, ex: [(e, list(range(fullx[e["id"]]["n_tokens"])), fullx[e["id"]]["answer_start"]) for e in ex]
    X.forward_features = lambda model, tok, cfg, chunk: [dict(fullx[e["id"]]) for e, _, _ in chunk]
    xo = TN.overrides(["cache_tag=xtr", "features.store_scope=answer", "features.min_free_disk_gb=0"])
    run_main(X, ["--dataset", "triviaqa", "--config", CFG, "--override", *xo, "--ids-json", str(WORK / "xids.json"), "--keys", "a"])
    got = sorted(p.stem for p in (dx / "features").glob("*.pt"))
    xi = json.load(open(dx / "index.json"))
    rx = torch.load(dx / "features" / f"{idsx[0]}.pt", weights_only=False)
    check("extract --keys a: only block a extracted, compact, index store_scope=answer",
          got == sorted(idsx[:10]) and xi["store_scope"] == "answer" and rx["offset"] > 0
          and same_item(graph_item(rx, idsx[0], 0, token_scope="answer"), graph_item(fullx[idsx[0]], idsx[0], 0, token_scope="answer")))
    run_main(X, ["--dataset", "triviaqa", "--config", CFG, "--override", *xo, "--ids-json", str(WORK / "xids.json"), "--keys", "a", "b"])
    check("extract resumes: blocks a+b present, a not rewritten", len(list((dx / "features").glob("*.pt"))) == 25)
    try:
        run_main(X, ["--dataset", "triviaqa", "--config", CFG, "--override", *TN.overrides(["cache_tag=xtr"]),
                     "--ids-json", str(WORK / "xids.json"), "--keys", "b"])
        check("extract refuses to mix store_scope=all into a compact cache", False)
    except ValueError:
        check("extract refuses to mix store_scope=all into a compact cache", True)
    LLM.load_llm, X.build_sequences, X.forward_features = saved

    # ---------------- views
    from src.plus import a16_view
    base = load_config(CFG, "triviaqa", TN.overrides())
    v10 = a16_view.build(base, "10k", pool_file=pool_file)
    sp = json.load(open(v10 / "split.json"))
    check("view 10k: train = t10k (200), val = val (80), no test, symlinks to the master",
          (sorted(sp["train"]), sorted(sp["val"]), sp["test"]) == (sorted(blocks["t10k"]), sorted(blocks["val"]), [])
          and (v10 / "features" / f"{blocks['t10k'][0]}.pt").is_symlink()
          and (v10 / "features" / f"{blocks['t10k'][0]}.pt").resolve() == (d / "features" / f"{blocks['t10k'][0]}.pt").resolve())
    L = json.load(open(v10 / "labels" / "bleurt.json"))
    check("view 10k: labeller files cover exactly train + val", set(L["labels"]) == set(blocks["t10k"] + blocks["val"]))
    v20 = a16_view.build(base, "20k", pool_file=pool_file)
    check("view 20k: nested train (t10k + t20k_add = 400), same val",
          len(json.load(open(v20 / "split.json"))["train"]) == 400 and sorted(json.load(open(v20 / "split.json"))["val"]) == sorted(blocks["val"]))
    try:
        a16_view.build(base, "10k", pool_file=pool_file); check("view refuses a rebuild", False)
    except FileExistsError:
        check("view refuses a rebuild", True)
    (d / "features" / f"{blocks['t40k_add'][0]}.pt").unlink()
    try:
        a16_view.build(base, "40k", pool_file=pool_file); check("view 40k refuses when a block's features are missing", False)
    except FileNotFoundError:
        check("view 40k refuses when a block's features are missing", True)
    write_plus(v10, sp["train"] + sp["val"])

    # ---------------- training on the 10k view: answer-only graph, noise model with no anchor in train
    md, *_ = TN.human_files("triviaqa", "short", ids, z, fresh[:60], fresh[60:])   # human labels only on non-A16 ids
    ND.MANUAL, ND.HUMAN_SPLIT = md, md / "human_split.json"
    A16 = ["cache_tag=short_a16_10k", "graph.token_scope=answer", "features.store_scope=answer",
           "nsr.anchor_setup=short", "dataset.fresh_set=fresh3"]
    ov = lambda run, extra=(): TN.overrides([f"train.run_name={run}", *A16, *extra])
    import src.train as T
    c = load_config(CFG, "triviaqa", ov("f10k", ["nsr.noise=fam"]))
    ld = T.build_loaders(c, shuffle_train=False)
    check("noise model on the 10k view: 200 train / 80 val, 4 labellers, 0 anchors",
          len(ld["train"].dataset) == 200 and len(ld["val"].dataset) == 80 and ld["nsr_report"]["anchors"]["n_anchors"] == 0
          and len(ld["nsr_report"]["names"]) == 4)
    for s in c["train"]["seeds"]:
        T.train_one_seed(c, s)
    cg = load_config(CFG, "triviaqa", ov("g10k"))
    for s in cg["train"]["seeds"]:
        T.train_one_seed(cg, s)
    out = WORK / "out" / "mistral-7b-instruct" / "triviaqa"
    check("G10k and F10k trained (2 seeds each)", all((out / r / f"seed{s}" / "done.json").exists() for r in ("g10k", "f10k") for s in (0, 1)))
    try:
        T.build_loaders(load_config(CFG, "triviaqa", TN.overrides(["train.run_name=bad", "cache_tag=short_a16_10k"])), shuffle_train=False)["train"].dataset[0]
        check("training with token_scope=all on a compact view refuses", False)
    except ValueError:
        check("training with token_scope=all on a compact view refuses", True)
    import src.evaluate as E
    run_main(E, ["--dataset", "triviaqa", "--config", CFG, "--override", *ov("g10k"), "--splits", "val"])
    sv = json.load(open(out / "g10k" / "eval" / "triviaqa" / "summary_val.json"))
    check("evaluate --splits val on the view (80 val)", sv["n_val"] == 80)
    from src.plus import probes
    probes.SAPLMA_LAYERS = [2, 3, 4]
    run_main(probes, ["--dataset", "triviaqa", "--config", CFG, "--override", *ov("base10k"), "--methods", "saplma"])
    ps = json.load(open(out / "base10k" / "plus_probes" / "summary_val.json"))
    check("SAPLMA with pooled_last only (no pooled_mean file)", "saplma" in ps["methods"] and ps["n_train"] == 200)

    # ---------------- fresh3 (seal stubbed)
    fcfg = load_config(CFG, "triviaqa", ov("g10k") + fresh_overrides(load_config(CFG, "triviaqa", ov("g10k"))))
    check("fresh_overrides: view short_a16_10k + fresh_set=fresh3 -> <preset>__short_fresh3, store_scope answer kept",
          str(dataset_cache_dir(fcfg)).endswith("mistral-7b-instruct__short_fresh3/triviaqa") and fcfg["features"]["store_scope"] == "answer")
    df3, ids3, *_ = TN.build("triviaqa", "short_fresh3", n=800, seed=1)
    for p in (df3 / "features").glob("*.pt"):
        if p.stem not in set(fresh):
            p.unlink()
    idx3 = json.load(open(df3 / "index.json"))
    json.dump({**idx3, "examples": [{**e, "file": e["id"] + ".pt"} for e in idx3["examples"] if e["id"] in set(fresh)]}, open(df3 / "index.json", "w"))
    compact_cache(df3, fresh)
    json.dump({"train": [], "val": [], "test": fresh}, open(df3 / "split.json", "w"))
    add_generations(df3, fresh)
    shutil.rmtree(df3 / "labels")
    write_plus(df3, fresh)
    calls = []

    def stub(ds, purpose, fset="fresh"):
        calls.append(fset)
        return {"ids": list(fresh)}
    E.require_unsealed = stub
    run_main(E, ["--dataset", "triviaqa", "--config", CFG, "--override", *ov("g10k"), "--fresh"])
    sf = out / "g10k" / "eval" / "triviaqa_fresh3" / "summary.json"
    check("evaluate --fresh (fresh3): eval/triviaqa_fresh3, 120 questions, compact cache, seal asked for 'fresh3'",
          sf.exists() and json.load(open(sf))["n_test"] == 120 and calls[-1] == "fresh3")
    import src.plus.fresh_linear as FL
    FL.require_unsealed = stub
    FL.main(["--dataset", "triviaqa", "--config", CFG, "--override", *ov("x"), "--spec", "base10k/plus_probes:saplma"])
    pr = json.load(open(out / "base10k" / "plus_probes" / "fresh3" / "summary_test.json"))
    check("fresh_linear (fresh3): SAPLMA scored with pooled_last only, outputs in fresh3/", pr["n_test"] == 120 and set(pr["methods"]) == {"saplma"})
    try:
        run_main(E, ["--dataset", "triviaqa", "--config", CFG, "--override", *ov("g10k"), "--fresh"])
        check("evaluate --fresh (fresh3) refuses a second test", False)
    except FileExistsError:
        check("evaluate --fresh (fresh3) refuses a second test", True)


def real_checks(n):
    """Read-only: n real full records -> compact; graph samples and pool_features outputs must be identical."""
    from src.data.graph_dataset import graph_item
    from src.features.extract import compact_record
    src = ROOT / "cache" / "mistral-7b-instruct__short_pool5k" / "triviaqa"
    # 2026-11-18: the user deleted the 4,500 pool5k TRAIN feature files (run_log); only its 500 validation files remain
    keep = set(json.load(open(ROOT / "data" / "plus" / "triviaqa_pool5k_ids.json"))["val"])
    idx = [e for e in json.load(open(src / "index.json"))["examples"] if e["id"] in keep and (src / "features" / e["file"]).exists()]
    if len(idx) < n:
        raise SystemExit(f"--real {n}: only {len(idx)} pool5k validation feature files exist")
    pick = [idx[j] for j in np.random.default_rng(0).choice(len(idx), n, replace=False)]
    gens = {r["id"]: r for r in map(json.loads, filter(str.strip, open(src / "generations.jsonl", encoding="utf-8")))}
    ok, n_full, n_comp = True, 0, 0
    for tag in ("rfull", "rcomp"):
        d = WORK / "cache" / f"mistral-7b-instruct__{tag}" / "triviaqa"
        if d.exists():
            shutil.rmtree(d)
        (d / "features").mkdir(parents=True)
        with open(d / "generations.jsonl", "w", encoding="utf-8") as f:
            for e in pick:
                f.write(json.dumps(gens[e["id"]], ensure_ascii=False) + "\n")
        json.dump({"n": n, "store_scope": "all" if tag == "rfull" else "answer", "examples": pick}, open(d / "index.json", "w"))
    for e in pick:
        p = src / "features" / e["file"]
        r = torch.load(p, map_location="cpu", weights_only=True)
        c = compact_record(r)
        (WORK / "cache" / "mistral-7b-instruct__rfull" / "triviaqa" / "features" / e["file"]).symlink_to(p.resolve())
        torch.save(c, WORK / "cache" / "mistral-7b-instruct__rcomp" / "triviaqa" / "features" / e["file"])
        ok &= same_item(graph_item(r, e["id"], 0, token_scope="answer"), graph_item(c, e["id"], 0, token_scope="answer"))
        n_full += r["hidden"].shape[1]; n_comp += c["hidden"].shape[1]
    check(f"REAL: graph_item(answer) identical for {n} compact vs full records", ok,
          f"stored tokens {n_comp} vs {n_full} ({n_comp / n_full:.1%})")
    import src.plus.pool_features as PF
    for tag in ("rfull", "rcomp"):
        run_main(PF, ["--dataset", "triviaqa", "--config", CFG, "--override", f"paths.cache_dir={WORK / 'cache'}",
                      f"cache_tag={tag}", "--pools", "last", "mean"])
    a, b = (WORK / "cache" / f"mistral-7b-instruct__{t}" / "triviaqa" / "plus" for t in ("rfull", "rcomp"))
    sa, sb = (json.load(open(x / "signals.json"))["signals"] for x in (a, b))
    check("REAL: pool_features signals identical (n_answer, log-probabilities, entropies)", sa == sb)
    check("REAL: pool_features pooled_last / pooled_mean identical",
          all(np.array_equal(np.load(a / f"pooled_{k}.npy"), np.load(b / f"pooled_{k}.npy")) for k in ("last", "mean")))


def real_loader_and_seal(log_before):
    from src.data.loaders import load_questions
    from src.utils.config import a16_overrides, load_config
    base = load_config(CFG, "triviaqa", [])
    c = load_config(CFG, "triviaqa", a16_overrides(base) + ["dataset.a16_blocks=[val]"])
    q = load_questions(c)
    rec = json.load(open(ROOT / "data" / "plus" / "triviaqa_a16_ids.json"))
    check("REAL: A16 pool loads from the rc train files (val block: 2,000 questions with gold answers)",
          sorted(r["id"] for r in q) == sorted(rec["blocks"]["val"]) and all(r["gold_answers"] for r in q))
    import src.plus.protocol as PR
    if PR.unsealed("triviaqa", "fresh3"):    # never call require_unsealed on an open real set: it writes the real log
        print("[SKIP] real fresh3 is unsealed; its seal checks are skipped")
        return
    check("protocol: real fresh3 is sealed (no final_config_a16.md / UNSEAL line)", True)
    try:
        PR.require_unsealed("triviaqa", "test", "fresh3"); check("protocol: require_unsealed(fresh3) refuses", False)
    except PR.SealedError:
        check("protocol: require_unsealed(fresh3) refuses", True)
    try:
        load_questions(load_config(CFG, "triviaqa", ["dataset.pool=fresh", "dataset.fresh_set=fresh3"]))
        check("loader: fresh3 pool refuses while sealed", False)
    except PR.SealedError:
        check("loader: fresh3 pool refuses while sealed", True)
    check("protocol: the sealed fresh3 file matches its sha256", len(PR.seal_record("triviaqa", "fresh3")["ids"]) == 1000)
    log_after = ACCESS_LOG.read_bytes() if ACCESS_LOG.exists() else None
    check("the real access log is unchanged", log_before == log_after)


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.set_num_threads(4)
    log_before = ACCESS_LOG.read_bytes() if ACCESS_LOG.exists() else None
    synthetic()
    if REAL_N:
        real_checks(REAL_N)
    real_loader_and_seal(log_before)
    print(f"\n{len(FAILS)} failure(s)" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
