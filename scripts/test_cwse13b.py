"""§25b CPU test (2026-11-24). Writes only under <WORK>. Real files read: configs, the §20 / §25 pool files, the seal files (only
in the seal checks, never while the dev-stage recorder is on), the CWSE parquet TRAIN files and TriviaQA rc dev files, the §25
7B files (hashes), docs/cwse_comparison.json, the waiter / PBS scripts; everything else is synthetic. No model is loaded.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_cwse13b.py <WORK dir> [test names ...]
Long runs on the login node have been killed (SIGKILL, not memory); the tests can be run in chunks by name, and torch uses 2 threads.
"""
from __future__ import annotations

import builtins
import csv
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
WORK = Path(sys.argv[1]).resolve()
FAILS = []
ACC = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
WAITER = ROOT / "scripts" / "cwse13b_waiter.sh"
PBS, SMOKE = ROOT / "run_cwse13b.pbs", ROOT / "run_cwse13b_smoke.pbs"
DS4 = ["triviaqa", "squad", "nq_open", "svamp"]
OPENED: list[str] = []
REC = {"on": False}
L13, D13 = 40, 5120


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


def install_recorder():
    import pandas as pd
    o_open, o_popen, o_pq = builtins.open, pathlib.Path.open, pd.read_parquet

    def rec(p):
        if REC["on"] and isinstance(p, (str, os.PathLike)):
            OPENED.append(str(Path(p).resolve()))
    def b_open(f, *a, **k):
        rec(f); return o_open(f, *a, **k)
    def p_open(self, *a, **k):
        rec(self); return o_popen(self, *a, **k)
    def r_pq(f, *a, **k):
        rec(f); return o_pq(f, *a, **k)
    builtins.open, io.open, pathlib.Path.open, pd.read_parquet = b_open, b_open, p_open, r_pq


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    acc0 = ACC.read_text()
    install_recorder()
    import torch
    torch.set_num_threads(2)
    allt = (test_7b_unchanged, test_preset_and_config, test_seals, test_dev_ids, test_filler, test_40_layers, test_no_test_before_final,
            test_dry_run, test_smoke_prep, test_table, test_argv, test_structure, test_retry_deadline_lock)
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


# ---------------------------------------------------------------- the §25 7B config and files are unchanged
def test_7b_unchanged():
    import config_snapshot_25b as S
    old = json.loads(S.SNAP.read_text())["configs"]
    new = S.resolved()
    bad = [k for k in old if old[k] != new.get(k)]
    n7 = [k for k in old if "cwse.yaml" in k]
    check(f"every existing config resolves exactly as before the llama2-13b-chat preset was added ({len(old)} configs, incl. the "
          f"{len(n7)} §25 cwse.yaml ones: 7 datasets x 4 presets; the only new ones are §25c's cwse7r.yaml)", not bad and len(old) == 316
          and all(k.startswith("configs/experiments/cwse7r.yaml|") for k in set(new) - set(old)), bad[:5])
    h = json.loads((ROOT / "docs" / "cwse13b_7b_files.json").read_text())["files"]
    diff = [f for f, v in h.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != v]
    check("the §25 7B files (cwse.yaml, cwse.py, run_cwse.pbs, cwse_waiter.sh, cwse_table.py, test_cwse.py, cwse_comparison.*) are "
          "byte-identical to their hashes taken before §25b", not diff, diff)
    import src.plus.cwse as W
    import src.plus.cwse13b as T
    import src.utils.config as C
    T.register()
    c7 = W.cfg_of("squad")
    fo7 = C.fresh_overrides({**c7, "dataset": {**c7["dataset"], "fresh_set": "cwse"}})
    check("with the 13B registration loaded, the 7B wrapper still maps fresh_set=cwse to llama2-7b-chat__cwse_sealed (unchanged)",
          c7["llm"]["preset"] == "llama2-7b-chat" and c7["cache_tag"] == "cwse" and fo7[0] == "cache_tag=cwse_sealed")


# ---------------------------------------------------------------- preset + config
def test_preset_and_config():
    import src.plus.cwse13b as T
    from src.utils.config import load_config
    T.register()
    cs = {ds: T.cfg_of(ds) for ds in DS4}
    l = cs["squad"]["llm"]
    ok = l["repo_id"] == "meta-llama/Llama-2-13b-chat-hf" and l["num_layers"] == L13 and l["hidden_size"] == D13 and l["use_chat_template"]
    l7 = load_config(None, "triviaqa", ["llm.preset=llama2-7b-chat"])["llm"]
    ok &= all(l[k] == l7[k] for k in ("dtype", "attn_implementation", "revision"))
    check("preset llama2-13b-chat: meta-llama/Llama-2-13b-chat-hf, 40 layers, hidden 5120, chat template; dtype / attention as the 7B preset", ok, l)
    g = {ds: c["generation"] for ds, c in cs.items()}
    ok = all(x["do_sample"] is True and x["temperature"] == 0.6 and x["top_k"] == 50 and x["top_p"] == 0.9 and x["seed"] == 42
             and x["max_new_tokens"] == 64 and x["first_line_only"] and x["first_sentence_only"] and x["label_method"] == "fuzzy_match" for x in g.values())
    import src.plus.cwse as W
    for ds in ("squad", "nq_open", "svamp"):
        c7 = W.cfg_of(ds)
        ok &= g[ds]["chat_prompt"] == c7["generation"]["chat_prompt"] and cs[ds]["features"]["max_seq_len"] == 1024
        ok &= (cs[ds].get("labels") or {}).get("set") == (c7.get("labels") or {}).get("set")
        ok &= cs[ds]["train"] == {**c7["train"]} and cs[ds]["graph"] == c7["graph"] and cs[ds]["model"] == c7["model"]
    m20 = load_config("configs/experiments/mllm.yaml", "triviaqa", ["llm.preset=llama2-7b-chat"])
    ok &= g["triviaqa"]["chat_prompt"] == m20["generation"]["chat_prompt"] and cs["triviaqa"]["dataset"]["pool"] == "mllm_triviaqa"
    ok &= cs["triviaqa"]["dataset"]["a16_blocks"] == ["train", "val"] and all(g["triviaqa"][k] == m20["generation"][k] for k in
                                                                              ("do_sample", "temperature", "top_k", "top_p", "seed",
                                                                               "first_line_only", "first_sentence_only", "label_method"))
    ok &= m20["generation"]["max_new_tokens"] == 32 and all(W.cfg_of(d)["generation"]["max_new_tokens"] == 32 for d in ("squad", "nq_open", "svamp"))
    ok &= cs["triviaqa"]["graph"]["token_scope"] == "answer" and all(c["cache_tag"] == "cwse13b" for c in cs.values())
    check("cwse13b.yaml: §20 decoding except max_new_tokens 64 (§25b.4; 7B and §20 keep 32); SQuAD / NQ-Open / SVAMP prompts, labels, G config, train settings = §25 7B; TriviaQA = the §20 "
          "pool (train / val blocks) with the §20 prompt, decoding and fuzzy_match labels; cache tag cwse13b", ok)
    bs = {ds: (c["generation"]["batch_size"], c["features"]["batch_size"]) for ds, c in cs.items()}
    check("13B memory settings (§25b.2, §25b.5): generation batch 32 (SQuAD 4), extraction batch 2 (SQuAD 1); offload 10 GiB on "
          "the GPU, always (run_cwse13b.pbs; 16 -> 10 on 2026-11-25, run_log)", bs == {"triviaqa": (32, 2), "squad": (4, 1), "nq_open": (32, 2), "svamp": (32, 2)}
          and 'OFF="llm.offload_gpu_gib=10 llm.offload_skip_if_free_gib=1000"' in PBS.read_text() and "offload_gpu_gib=16" not in PBS.read_text(), bs)


# ---------------------------------------------------------------- seals, UNSEAL lines, registration
def test_seals():
    import src.plus.cwse13b as T
    import src.plus.protocol as P
    import src.utils.config as C
    T.register()
    ok = all(T.make_seals(check=True).values())
    bp = (ROOT / "docs" / "beat_plan.md").read_text()
    for ds in DS4:
        s = json.loads((T.SEAL_DIR / f"{ds}_cwse13b.json").read_text())
        src = json.loads(T.seal_source(ds).read_text())
        ok &= s["ids"] == src["ids"] and s["ids_sha256"] == src["ids_sha256"] == T.W.sha(s["ids"])
        ok &= len(re.findall(rf"^UNSEAL {ds}_cwse13b {s['ids_sha256'][:16]}$", bp, re.M)) == 1
        ok &= P._seal_key(ds, "cwse13b") == f"{ds}_cwse13b"
    ok &= json.loads((T.SEAL_DIR / "triviaqa_cwse13b.json").read_text())["copied_from"] == "triviaqa_mllm.json"
    check("seals: <ds>_cwse13b = copies of the §25 seals and of the §20 TriviaQA seal (triviaqa_mllm.json; same ids and sha256); "
          "exactly one UNSEAL line each in beat_plan.md §25b.3; seal keys registered", ok)
    fo = {ds: C.fresh_overrides(T.cfg_of(ds, "cwse13b", ["dataset.fresh_set=cwse13b"])) for ds in DS4}
    ok = all(f[0] == "cache_tag=cwse13b_sealed" and "dataset.pool=fresh" in f and "dataset.split.mode=all_test" in f for f in fo.values())
    ok &= not any(x.startswith("dataset.files") for x in fo["triviaqa"])
    for ds in ("squad", "nq_open", "svamp"):
        fc = T.cfg_of(ds, "cwse13b", ["dataset.fresh_set=cwse13b"] + fo[ds])
        ok &= (Path(fc["paths"]["raw_data_root"]) / fc["dataset"]["files"][0]).resolve() == (T.W.RAW / T.W.SRC[ds]["test"]).resolve()
    ok &= raises(lambda: C.fresh_overrides(T.cfg_of("squad", "cwse13b_smoke", ["dataset.fresh_set=cwse13b"])), ValueError)
    check("fresh_set=cwse13b -> cache llama2-13b-chat__cwse13b_sealed, all test; the test parquet only on this path (TriviaQA: its "
          "rc dev files, as §20); refused for any other cache tag", ok, fo)


# ---------------------------------------------------------------- dev ids = §20 / §25 ids; disjoint from the sealed tests
def test_dev_ids():
    import src.plus.cwse13b as T
    ok, info = True, {}
    for ds in DS4:
        f = T.write_devsplit(ds, cache_dir=WORK / "dev")
        s = json.loads(f.read_text())
        if ds == "triviaqa":
            p = json.loads((ROOT / "data" / "plus" / "triviaqa_mllm_ids.json").read_text())["blocks"]
            s20 = json.loads((ROOT / "cache" / "llama2-7b-chat__mllm" / "triviaqa" / "split.json").read_text())
            ok &= s["train"] == sorted(p["train"]) and s["val"] == sorted(p["val"]) and set(s["train"]) == set(s20["train"]) and set(s["val"]) == set(s20["val"])
        else:
            p = json.loads((ROOT / "data" / "plus" / f"{ds}_cwse_ids.json").read_text())["blocks"]
            s7 = json.loads((ROOT / "cache" / "llama2-7b-chat__cwse" / ds / "split.json").read_text())
            ok &= s["train"] == p["train"] and s["val"] == p["val"] and (s7["train"], s7["val"]) == (s["train"], s["val"])
        te = set(json.loads((T.SEAL_DIR / f"{ds}_cwse13b.json").read_text())["ids"])
        ok &= not (set(s["train"]) | set(s["val"])) & te and not set(s["train"]) & set(s["val"]) and s["test"] == []
        info[ds] = (len(s["train"]), len(s["val"]), len(te))
    check("dev splits: the SAME train / val ids as the §20 Llama-2 TriviaQA run and the §25 7B runs; disjoint from the 13B sealed "
          "tests; sizes TriviaQA 1,200 / 300 / 500, SQuAD & NQ-Open 1,200 / 300 / 1,200, SVAMP 560 / 140 / 300", ok
          and info == {"triviaqa": (1200, 300, 500), "squad": (1200, 300, 1200), "nq_open": (1200, 300, 1200), "svamp": (560, 140, 300)}, info)


# ---------------------------------------------------------------- the §25 filler cleaning is active under the 13B registration
def test_filler():
    import src.features.llm as LL
    import src.plus.cwse13b as T
    T.register()
    C = LL.clean_answer
    cases = {"Sure!\nDenver Broncos": "Denver Broncos", "Sure thing! Here is the answer:\n\nU2": "U2", "Sure! The answer is 328.": "The answer is 328.",
             "Of course. Paris is the capital.": "Paris is the capital.", "Sure!": "Sure!", "Surely not.": "Surely not.", "Denver Broncos": "Denver Broncos"}
    got = {k: C(k, True, True) for k in cases}
    check("filler cleaning (§25 amendments 2-3) is active in the 13B wrapper process, with the same results as §25", got == cases
          and getattr(C, "_cwse_filler", False), got)
    lead = "Here's the answer to your question in a few words taken directly from the passage:"
    c4 = {lead + "\n\nRestrictive culture.": "Restrictive culture.",
          "Here's the answer to the question based on the passage:\nThe Reconstruction Era ended in 1877.": "The Reconstruction Era ended in 1877.",
          "Here is the answer: U2": "U2", "Sure! Here is the answer: U2": "U2", "Sure thing! Here is the answer:\n\nU2": "U2",
          "Answer:\nNeutral Sections.": "Neutral Sections.", lead: lead, "Restrictive culture.": "Restrictive culture.",
          "Europe, the United States, Japan, and Australia.": "Europe, the United States, Japan, and Australia.",
          "Of course!\nHere's what I found:\nParis": "Paris"}
    got4 = {k: C(k, True, True) for k in c4}
    check("§25b.4 13B cleaning: ANY leading line ending with ':' is skipped when a later line exists (the exact smoke lead-ins "
          "\"Here's the answer to your question in a few words taken directly from the passage:\" / \"... based on the passage:\"); a "
          "leading clause ending with ': ' is dropped when content follows ('Here is the answer: U2' -> 'U2'); a lone lead-in line "
          "stays; plain answers unchanged", got4 == c4 and getattr(C, "_cwse13b_colon", False), got4)
    code = ("import src.plus.cwse as W; W.register(); import src.features.llm as LL; "
            "print(repr(LL.clean_answer('Here is the answer: U2', True, True)), repr(LL.clean_answer(" + repr(lead + "\n\nRestrictive culture.") + ", True, True)), "
            "getattr(LL.clean_answer, '_cwse13b_colon', False))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=str(ROOT))
    check("the 7B wrapper (src.plus.cwse alone, as every §25 job ran) keeps the §25 rule: 'Here is the answer: U2' unchanged, the "
          "long lead-in line kept (§25 behaviour); the 13B rule exists only in the 13B process",
          r.stdout.strip() == f"'Here is the answer: U2' {lead!r} False", r.stdout + r.stderr[-300:])


# ---------------------------------------------------------------- 40 layers / 5120: G, LA2, SAPLMA grid, probes, pool_features
def test_40_layers():
    import torch
    import src.plus.cwse13b as T
    from src.data.graph_dataset import collate_graphs, graph_item
    from src.models.tracklgd import TrackLGD
    from src.plus.probes import saplma_layers
    cfg = T.cfg_of("squad")
    torch.manual_seed(0)
    items = []
    for k in range(3):
        n = 3 + k
        d = {"hidden": torch.randn(L13, n, D13), "nbr_idx": torch.randint(0, n, (L13, n, 10), dtype=torch.int16), "nbr_w": torch.rand(L13, n, 10).half(),
             "nbr_mask": torch.ones(L13, n, 10, dtype=torch.bool), "n_tokens": 30 + n - 1, "answer_start": 30, "offset": 29}
        items.append(graph_item(d, f"x{k}", k % 2, cfg["graph"]["layers"], "answer", False))
    b = collate_graphs(items)
    m = TrackLGD.from_config(cfg, D13).eval()
    with torch.no_grad():
        o = m(b["hidden"], b["nbr_idx"], b["nbr_w"], b["nbr_mask"], b["node_mask"], answer_mask=b["answer_mask"])
    check("G / LA2 on 40-layer, 5120-dim compact records: finite logits, LA2 weights over all 40 layers x nodes sum to 1",
          torch.isfinite(o["logits"]).all().item() and o["omega"].shape[1] == L13 and torch.allclose(o["omega"].sum((1, 2)), torch.ones(3), atol=1e-4))
    check("SAPLMA layer grid for 40 layers = the same fractions of the depth: 20, 25, 30, 35, 40", saplma_layers(L13) == [20, 25, 30, 35, 40])
    check("pool_features / probes take L and D from the preset (40, 5120); nothing in the shared code had to change",
          cfg["llm"]["num_layers"] == L13 and cfg["llm"]["hidden_size"] == D13)


# ---------------------------------------------------------------- no test file is read before the final stage
def test_no_test_before_final():
    import src.plus.cwse13b as T
    from src.data.loaders import load_questions
    OPENED.clear(); REC["on"] = True
    try:
        for ds in DS4:
            load_questions(T.cfg_of(ds))
            T.write_devsplit(ds, cache_dir=WORK / "dev2")
    finally:
        REC["on"] = False
    bad = sorted({p for p in OPENED if "/docs/fresh_test_ids/" in p or "validation-00000" in p or "SVAMP/data/test-" in p})
    check("dev stage (questions for all 4 datasets, dev splits): no seal file, no test parquet opened (TriviaQA: the §20 pool file "
          "and the rc dev files, as §20)", not bad and any("triviaqa_mllm_ids.json" in p for p in OPENED), bad)
    out = WORK / "gout"
    args = ["--dataset", "triviaqa", "--override", "llm.preset=llama2-13b-chat", "dataset.fresh_set=cwse13b"]
    before = raises(lambda: T.guard(args, out), SystemExit)
    d = out / T.PRESET / "triviaqa"
    (d / "cwse_g" / "eval" / "triviaqa").mkdir(parents=True, exist_ok=True)
    (d / "cwse_g" / "eval" / "triviaqa" / "summary_val.json").write_text(json.dumps({"val_auroc": {"values": [0.7] * 5}}))
    for s in range(5):
        (d / "cwse_g" / f"seed{s}").mkdir(parents=True, exist_ok=True); (d / "cwse_g" / f"seed{s}" / "done.json").write_text("{}")
    (d / "cwse_probes" / "plus_probes").mkdir(parents=True, exist_ok=True)
    (d / "cwse_probes" / "plus_probes" / "summary_val.json").write_text(json.dumps({"methods": {"saplma": {}, "linear_last": {}, "linear_mean": {}}}))
    after = not raises(lambda: T.guard(args, out), SystemExit)
    wrong = raises(lambda: T.guard(["--dataset", "squad", "--override", "llm.preset=llama2-7b-chat"], out), SystemExit)
    check("the 13B wrapper refuses every sealed step (fresh_set=cwse13b) until that dataset's G (5 seeds) and probes are done; it "
          "refuses any preset but llama2-13b-chat", before and after and wrong)
    w = WAITER.read_text()
    dev = w[w.index("# ---------------- dev + training"): w.index("# ---------------- FINAL stage")]
    pre = w[: w.index("# ---------------- FINAL stage")]
    pre = pre[: pre.index("if [ $MODE = argvtest ]")] + pre[pre.index("exec 7>"):]     # the --argv-test hook submits a dummy value only
    check("waiter: before the FINAL stage nothing reads a seal or test file (no seals --check, no §25 splits --check, no sealed "
          "stage); the seal check and every sealed step come after the training loop for ALL datasets",
          not re.search(r"seals --check|splits --check|sealed_gen|STAGES=score|cwse13b_sealed", pre)
          and w.index("seals --check") > w.index('job "T $ds G') and 'py "$(trained $ds)" || die' in w and "SG $ds" not in dev)
    sq = w[w.index("# ---------------- SQuAD LAST"):]
    check("§25b.5 order: TriviaQA, NQ-Open, SVAMP trained, then THEIR final stage and table, then SQuAD dev + training + final stage "
          "LAST (under DL_ON=1, the deadline guard); SQuAD's sealed step is never reached without its own training check",
          'DATASETS="triviaqa nq_open svamp"' in w and w.index('for ds in $DATASETS; do final_stage') < w.index("# ---------------- SQuAD LAST")
          and w.index("--datasets triviaqa nq_open svamp") < w.index("# ---------------- SQuAD LAST")
          and sq.index("DL_ON=1") < sq.index("dev_train squad") < sq.index("final_stage squad")
          and "2026-11-30 23:59:59 +0530" in w and "DL_EXTRA=4" in w)


# ---------------------------------------------------------------- dry run of every dev-stage module through the 13B wrapper (CPU)
class Stop(Exception):
    pass


def _wrap(mod, ds, ov):
    import src.plus.cwse13b as T
    argv0 = list(sys.argv)
    try:
        T.main(["run", mod, "--dataset", ds, "--config", T.CFG, "--override", *ov])
    finally:
        sys.argv = argv0


def _fake_cache(d: Path, ids, rng, pooled=True):
    import torch
    (d / "features").mkdir(parents=True, exist_ok=True); (d / "plus").mkdir(exist_ok=True); (d / "labels").mkdir(exist_ok=True)
    lab = {i: int(k % 3 == 0) for k, i in enumerate(ids)}
    (d / "split.json").write_text(json.dumps({"train": ids[:16], "val": ids[16:], "test": []}))
    (d / "index.json").write_text(json.dumps({"n": len(ids), "store_scope": "answer", "llm": "meta-llama/Llama-2-13b-chat-hf",
                                              "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]}))
    with open(d / "generations.jsonl", "w") as fh:
        for i in ids:
            fh.write(json.dumps({"id": i, "question": f"q {i}", "answer": "an answer", "label": lab[i], "context": None}) + "\n")
    (d / "labels" / "number.json").write_text(json.dumps({"set": "number", "labels": lab}))
    for k, i in enumerate(ids):
        if not (d / "features" / f"{i}.pt").exists():
            n = 3 + k % 3
            torch.save({"hidden": torch.randn(L13, n, D13) + 0.3 * lab[i], "nbr_idx": torch.randint(0, n, (L13, n, 10), dtype=torch.int16),
                        "nbr_w": torch.rand(L13, n, 10).half(), "nbr_mask": torch.ones(L13, n, 10, dtype=torch.bool), "label": lab[i],
                        "n_tokens": 20 + n - 1, "answer_start": 20, "offset": 19}, d / "features" / f"{i}.pt")
    if pooled:
        for pool in ("last", "mean"):
            np.save(d / "plus" / f"pooled_{pool}.npy", (rng.standard_normal((len(ids), L13, D13)) + np.array([lab[i] for i in ids])[:, None, None]).astype(np.float16))
        (d / "plus" / "pooled_ids.json").write_text(json.dumps({"ids": ids, "pools": ["last", "mean"], "shape": [len(ids), L13, D13], "dtype": "float16"}))
        (d / "plus" / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": 2 + k % 3, "log_n_answer": 1.0, "mean_logprob": -0.5,
                                                                              "min_logprob": -1.0, "mean_entropy": 1.0, "max_entropy": 2.0}
                                                                          for k, i in enumerate(ids)}}))


def test_dry_run():
    import transformers
    import src.features.llm as LL
    import src.plus.cwse13b as T
    root = WORK / "dry"
    proc, cache, out = root / "proc", root / "cache", root / "out"
    rng = np.random.default_rng(0)
    ov = ["llm.preset=llama2-13b-chat", f"paths.processed_dir={proc}", f"paths.cache_dir={cache}", f"paths.output_dir={out}"]
    o_llm, o_tok = LL.load_llm, transformers.AutoTokenizer.from_pretrained
    def stop(*a, **k):
        raise Stop()
    LL.load_llm, transformers.AutoTokenizer.from_pretrained = stop, stop
    res, OPENED[:] = {}, []
    REC["on"] = True
    try:
        for ds in DS4:
            r = res[ds] = {}
            _wrap("src.data.prepare", ds, ov)
            q = [json.loads(l) for l in open(proc / f"{ds}__cwse13b" / "questions.jsonl")]
            tr, va = T.dev_blocks(ds)
            r["prepare"] = sorted(x["id"] for x in q) == sorted(tr + va)
            T.write_devsplit(ds, cache_dir=cache / "llama2-13b-chat__cwse13b")
            try:
                _wrap("src.features.generate", ds, ov); r["generate"] = "no model load?"
            except Stop:
                r["generate"] = True
            tiny = root / f"tiny_{ds}"
            ids = [f"{ds}_x{k:02d}" for k in range(24)]
            td = tiny / "llama2-13b-chat__cwse13b" / ds
            _fake_cache(td, ids, rng, pooled=False)
            moved = td / "features" / f"{ids[0]}.pt"
            moved.rename(td / "held.pt")
            tov = ["llm.preset=llama2-13b-chat", f"paths.processed_dir={proc}", f"paths.cache_dir={tiny}", f"paths.output_dir={out}",
                   "train.num_workers=0", "train.epochs=1", "train.seeds=[0]", "train.bf16=false"]
            for mod, key in (("src.features.extract", "extract"), ("src.plus.pool_features", "pool_features")):
                try:
                    _wrap(mod, ds, tov); r[key] = "no model / tokenizer load?"
                except Stop:
                    r[key] = True
            (td / "held.pt").rename(moved)
            _fake_cache(td, ids, rng, pooled=True)
            _wrap("src.plus.probes", ds, tov + ["train.run_name=cwse_probes", "--methods", "saplma", "linear_last", "linear_mean"])
            sv = json.loads((out / "llama2-13b-chat" / ds / "cwse_probes" / "plus_probes" / "summary_val.json").read_text())
            r["probes"] = set(sv["methods"]) == {"saplma", "linear_last", "linear_mean"} and sv["chosen_on_val"]["saplma"]["layer"] in (20, 25, 30, 35, 40)
            _wrap("src.train", ds, tov + ["train.run_name=cwse_g"])
            _wrap("src.evaluate", ds, tov + ["train.run_name=cwse_g", "--splits", "val"])
            r["train+eval"] = (out / "llama2-13b-chat" / ds / "cwse_g" / "eval" / ds / "summary_val.json").exists()
    finally:
        REC["on"] = False
        LL.load_llm, transformers.AutoTokenizer.from_pretrained = o_llm, o_tok
    check("dry run through the 13B wrapper on CPU, all 4 datasets (incl. TriviaQA): prepare for real (the dev pool ids), generate / "
          "extract / pool_features up to the stubbed model / tokenizer load, probes (SAPLMA layer in the 40-layer grid), train (1 epoch) "
          "and evaluate --splits val on tiny 40 x 5120 caches; no exception", all(v is True for r in res.values() for v in r.values()), res)
    bad = sorted({p for p in OPENED if "/docs/fresh_test_ids/" in p or "validation-00000" in p or "SVAMP/data/test-" in p})
    check("dry run: no seal file and no test parquet opened by any dev-stage module", not bad, bad)


# ---------------------------------------------------------------- smoke-test questions (scratch tag)
def test_smoke_prep():
    import src.plus.cwse13b as T
    OPENED.clear(); REC["on"] = True
    try:
        ids = T.smoke_prep(20, proc_dir=WORK / "sproc", cache_dir=WORK / "scache")
    finally:
        REC["on"] = False
    q = [json.loads(l) for l in open(WORK / "sproc" / "squad__cwse13b_smoke" / "questions.jsonl")]
    tr = set(T.dev_blocks("squad")[0])
    from src.data.loaders import load_questions
    allq = [r for r in load_questions(T.cfg_of("squad", "cwse13b_smoke")) if r["id"] in tr]
    longest = sorted(len(r["context"]) + len(r["question"]) for r in allq)[-20:]
    s = json.loads((WORK / "scache" / "squad" / "split.json").read_text())
    bad = sorted({p for p in OPENED if "/docs/fresh_test_ids/" in p or "validation-00000" in p})
    check("smoke questions: the 20 longest-prompt SQuAD DEV (train-pool) questions, scratch tag cwse13b_smoke, split 15 / 5; no seal or "
          "test file opened", len(q) == 20 and set(ids) <= tr and sorted(len(r["context"]) + len(r["question"]) for r in q) == longest
          and len(s["train"]) == 15 and len(s["val"]) == 5 and not bad, bad)
    p = SMOKE.read_text()
    check("run_cwse13b_smoke.pbs: fixed slice policy; scratch tag only (cache_tag=cwse13b_smoke); the 13B memory settings; no sealed "
          "step; reports peak memory and times",
          "pbs_gpu_policy.sh" in p and "cache_tag=cwse13b_smoke" in p and "llm.offload_gpu_gib=16" in p and "llm.preset=llama2-13b-chat" in p
          and not re.search(r"fresh_set|sealed_gen|--fresh|fresh_linear", p) and "SMOKE TIMES" in p and "smoke_prep" in p)


# ---------------------------------------------------------------- table (synthetic)
def test_table():
    import cwse13b_table as T
    import final_tables_mllm as FT
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(4)
    out, cache = WORK / "tout", WORK / "tcache"
    for ds, n in (("triviaqa", 500), ("squad", 1200), ("nq_open", 1200), ("svamp", 300)):
        ids = [f"{ds}_{i:04d}" for i in rng.permutation(n)]
        y = (rng.random(n) < 0.4).astype(int)
        d = out / T.P / ds / "cwse_g" / "eval" / f"{ds}_cwse13b"; d.mkdir(parents=True, exist_ok=True)
        a = []
        for s in range(5):
            p = 1 / (1 + np.exp(-(1.5 * y + rng.normal(0, 1, n))))
            with open(d / f"seed{s}_predictions.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["id", "label", "p"]); w.writerows(zip(ids, y, p))
            a.append(roc_auc_score(y, p))
        (d / "summary.json").write_text(json.dumps({"test_auroc": {"mean": float(np.mean(a))}}))
        pb = out / T.P / ds / "cwse_probes" / "plus_probes" / "cwse13b"; pb.mkdir(parents=True, exist_ok=True)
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
        sd = cache / f"{T.P}__cwse13b_sealed" / ds / "plus"; sd.mkdir(parents=True, exist_ok=True)
        (sd / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": int(rng.integers(1, 9)), "mean_logprob": float(-rng.random() - 0.3 * t)}
                                                                 for i, t in zip(ids, y)}}))
    docs = WORK / "tdocs"; docs.mkdir(exist_ok=True)
    (docs / "cwse_comparison.json").write_text((ROOT / "docs" / "cwse_comparison.json").read_text())
    r3 = T.main(["--datasets", "triviaqa", "nq_open", "svamp"], out=out, cache=cache, docs=docs)
    md3, j3 = (docs / "cwse13b_comparison.md").read_text(), json.loads((docs / "cwse13b_comparison.json").read_text())
    check("table without SQuAD (§25b.5): 3 datasets scored, SQuAD shown as 'not run: compute cost', 6 claims over 3 datasets",
          set(r3) == {"triviaqa", "nq_open", "svamp"} and j3["datasets"] == ["triviaqa", "nq_open", "svamp"] and list(j3["missing"]) == ["squad"]
          and "## squad: not run: compute cost" in md3 and "6 claims over 3 datasets" in md3 and md3.count("**C1**") == 3
          and "| squad | not run (compute; §25b.5) |" in md3)
    r = T.main(out=out, cache=cache, docs=docs)
    L = T.load(out, cache, "triviaqa")
    D = FT.draws([500])
    g = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["G"]["P"]]) for d in D])
    s = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["SAPLMA"]["P"]]) for d in D])
    tq = r["triviaqa"]
    check("table: C2 = G − SAPLMA paired-bootstrap CI over the SAME draws (by hand); TriviaQA (b) = 3 subsets of 400 of its 500; "
          "SVAMP all 300; C1 against the 13B CWSE values (0.738 / 0.754 / 0.706 / 0.879)",
          np.allclose(tq["claims"]["C2"]["ci95"], FT.q(g - s)) and len(tq["methods"]["G"]["cwse_style_subsets"]) == 3
          and len(r["svamp"]["methods"]["G"]["cwse_style_subsets"]) == 1
          and all(r[ds]["claims"]["C1"]["cwse_reported"] == v for ds, v in {"triviaqa": .738, "squad": .754, "nq_open": .706, "svamp": .879}.items()))
    md = (docs / "cwse13b_comparison.md").read_text()
    check("table: 4 datasets (json 'datasets' = all 4, nothing missing), 5 methods, (a)-(d), 8 claims, the real §25 7B AUROCs alongside ('not run for 7B' for TriviaQA)",
          all(f"## {ds}" in md for ds in ("triviaqa", "squad", "nq_open", "svamp")) and "not run for 7B" in md and md.count("**C1**") == 4
          and json.loads((docs / "cwse13b_comparison.json").read_text())["missing"] == {} and "8 claims over 4 datasets" in md)


# ---------------------------------------------------------------- qsub quoting
def test_argv():
    st, rec = WORK / "qsub_stub.sh", WORK / "qsub_argv.bin"
    st.write_text(f"#!/bin/bash\nprintf '%s\\0' \"$@\" > '{rec}'\necho 99999.stub\n"); st.chmod(0o755)
    argv = lambda: [a.decode() for a in rec.read_bytes().split(b"\0")[:-1]] if rec.exists() else []
    r = subprocess.run(["bash", str(WAITER), "--argv-test"], env={**os.environ, "CWSE13B_QSUB": str(st), "CWSE13B_LOGDIR": str(WORK / "alogs")},
                       capture_output=True, text=True, timeout=60)
    a = argv()
    v = a[a.index("-v") + 1] if "-v" in a else ""
    check("qsub argv: a -v value with spaces reaches qsub as ONE argument (5 args, run_cwse13b.pbs)",
          r.returncode == 0 and len(a) == 5 and a[-1] == "run_cwse13b.pbs" and "STAGES=sealed_gen score" in v and "FOLDS=0 1 2 3 4" in v, a)
    w = WAITER.read_text()
    q = [l for l in w.splitlines() if '"$QSUB"' in l and not l.lstrip().startswith("#")]
    joined = re.sub(r"\\\n\s*", " ", w)
    jobs = [l.strip() for l in joined.splitlines() if l.strip().startswith('job "')]
    bad = [j for j in jobs if not re.search(WT_RE + r'\s+"DATASET=[^"]*"$', j)]
    check("the waiter calls qsub in ONE place with -v \"$vars\" quoted; all 5 job kinds (+ the --retry-test hook) pass their -v value "
          "as one quoted string", len(q) == 1 and '-v "$vars"' in q[0] and len(jobs) == 6 and not bad, bad)


WT_RE = r'(\d\d:\d\d:\d\d|"\$\{WTG\[\$ds\]\}"|"\$\{CWSE13B_WT:-00:10:00\}")'


# ---------------------------------------------------------------- OOM retry (both waiters), deadline, lock: stubbed qsub / qstat / qselect
def retry_case(waiter, pre, work, n_oom, other=False, env_extra=None, lock_probe=None, timeout=120):
    """Run <waiter> --retry-test with stubs: the first n_oom submissions exit 1 with 'CUDA out of memory' in their .err (or one
    exit 1 with another error if other=True); the next one exits 0 and writes the step's done file. Returns (rc, log, n_submissions,
    lock_probe results)."""
    import shutil
    if work.exists():
        shutil.rmtree(work)
    logs, errd = work / "logs", work / "err"; logs.mkdir(parents=True); errd.mkdir()
    st = work / "stub"; st.mkdir()
    probe = f'flock -n "{lock_probe}" true && echo free >> "{st}/probe" || echo held >> "{st}/probe"' if lock_probe else ":"
    (st / "qsub").write_text(f"""#!/bin/bash
n=$(( $(cat "{st}/n" 2>/dev/null || echo 0) + 1 )); echo $n > "{st}/n"
{probe}
if [ $n -le {n_oom} ]; then echo "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 314.00 MiB." > "{errd}/{pre}_squad_$n.stub.err"; echo 1 > "{st}/es$n"
elif [ {int(other)} = 1 ]; then echo "ValueError: something else" > "{errd}/{pre}_squad_$n.stub.err"; echo 1 > "{st}/es$n"
else touch "{logs}/retry_done"; echo 0 > "{st}/es$n"; fi
echo $n.stub
""")
    (st / "qstat").write_text(f"""#!/bin/bash
id="$3"; echo "    job_state = F"; echo "    Exit_status = $(cat "{st}/es${{id%%.*}}")"
""")
    (st / "qselect").write_text("#!/bin/bash\n")
    for f in ("qsub", "qstat", "qselect"):
        (st / f).chmod(0o755)
    P = pre.upper()
    env = {**os.environ, f"{P}_LOGDIR": str(logs), f"{P}_QSUB": str(st / "qsub"), f"{P}_QSTAT": str(st / "qstat"),
           f"{P}_QSELECT": str(st / "qselect"), f"{P}_ERRDIR": str(errd), f"{P}_OOM_WAIT": "0", **(env_extra or {})}
    r = subprocess.run(["bash", str(waiter), "--retry-test"], env=env, capture_output=True, text=True, timeout=timeout)
    lg = "".join(f.read_text() for f in logs.glob(f"{pre}_waiter_*.log"))
    n = int((st / "n").read_text()) if (st / "n").exists() else 0
    pr = (st / "probe").read_text().split() if (st / "probe").exists() else []
    return r.returncode, lg, n, pr


def check_retry(waiter, pre, work, checkf):
    rc, lg, n, _ = retry_case(waiter, pre, work / "r2", 2)
    checkf(f"{pre} waiter: CUDA OOM twice -> logged, resubmitted the SAME step after the wait, done on the 3rd submission",
           rc == 0 and n == 3 and lg.count("CUDA out of memory (see its .err); retry") == 2 and "retry 2/3" in lg
           and "R test step: done" in lg and "STOPPED" not in lg, (rc, n, lg[-600:]))
    rc, lg, n, _ = retry_case(waiter, pre, work / "r4", 9)
    checkf(f"{pre} waiter: CUDA OOM on all of 1 + 3 retries -> STOPPED after 4 submissions",
           rc == 1 and n == 4 and "again after 3 retries" in lg and "STOPPED" in lg, (rc, n, lg[-600:]))
    rc, lg, n, _ = retry_case(waiter, pre, work / "ro", 0, other=True)
    checkf(f"{pre} waiter: any other error (no 'CUDA out of memory' in the .err) STOPS at once, no retry",
           rc == 1 and n == 1 and "retry 1/" not in lg and "CUDA out of memory" not in lg and "did not exit 0" in lg, (rc, n, lg[-600:]))


def test_retry_deadline_lock():
    import time as _t
    check_retry(WAITER, "cwse13b", WORK / "retry", check)
    now = int(_t.time())
    rc, lg, n, _ = retry_case(WAITER, "cwse13b", WORK / "dl1", 0, env_extra={"CWSE13B_DL_ON": "1", "CWSE13B_DEADLINE": str(now + 3600), "CWSE13B_WT": "10:00:00"})
    rc2, lg2, n2, _ = retry_case(WAITER, "cwse13b", WORK / "dl2", 0, env_extra={"CWSE13B_DL_ON": "1", "CWSE13B_DEADLINE": str(now + 2 * 3600), "CWSE13B_DL_EXTRA": "4"})
    rc3, lg3, n3, _ = retry_case(WAITER, "cwse13b", WORK / "dl3", 0, env_extra={"CWSE13B_DL_ON": "1", "CWSE13B_DEADLINE": str(now + 6 * 3600), "CWSE13B_DL_EXTRA": "4"})
    check("§25b.5 deadline: a SQuAD job whose walltime would end after the deadline is NOT submitted (SQuAD dropped, seal closed); the "
          "sealed step also needs the scoring walltime (10 min + 4 h vs 2 h: dropped; vs 6 h: submitted)",
          rc == 0 and n == 0 and "SQuAD DROPPED" in lg and "dropped=1" in lg and rc2 == 0 and n2 == 0 and "dropped=1" in lg2
          and rc3 == 0 and n3 == 1 and "deadline ok" in lg3 and "dropped=0" in lg3, (n, n2, n3))
    # OOM retry + deadline: a retry is submitted only if it still fits
    rc4, lg4, n4, _ = retry_case(WAITER, "cwse13b", WORK / "dl4", 2, env_extra={"CWSE13B_DL_ON": "1", "CWSE13B_DEADLINE": str(now + 6 * 3600), "CWSE13B_DL_EXTRA": "4"})
    check("OOM retries under the deadline guard: each retry re-checks the deadline (fits: 3 submissions, done)",
          rc4 == 0 and n4 == 3 and lg4.count("deadline ok") == 3, (n4, lg4[-500:]))
    # the GPU lock: the 13B waiter waits while logs/.cwse13b_waiter.lock is held (by the §25c waiter), and holds it while it runs
    import fcntl
    w = WORK / "lk"; logs = w / "logs"
    import shutil
    shutil.rmtree(w, ignore_errors=True); logs.mkdir(parents=True)
    fh = open(logs / ".cwse13b_waiter.lock", "w"); fcntl.flock(fh, fcntl.LOCK_EX)
    pr = subprocess.Popen(["bash", str(WAITER), "--retry-test"], env={**os.environ, "CWSE13B_LOGDIR": str(logs), "CWSE13B_QSUB": "/bin/false",
                          "CWSE13B_QSELECT": "/bin/true"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _t.sleep(4)
    blocked = pr.poll() is None
    lg = "".join(f.read_text() for f in logs.glob("cwse13b_waiter_*.log"))
    fcntl.flock(fh, fcntl.LOCK_UN); fh.close()
    try:
        pr.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pr.kill()
    lg2 = "".join(f.read_text() for f in logs.glob("cwse13b_waiter_*.log"))
    _, _, _, probe = retry_case(WAITER, "cwse13b", WORK / "lk2", 1, lock_probe=WORK / "lk2" / "logs" / ".cwse13b_waiter.lock")
    check("13B waiter WAITS while the shared lock is held (the §25c waiter running) and proceeds when it is released; it HOLDS the "
          "lock at every submission", blocked and "waiting for the lock" in lg and "lock acquired" not in lg and "lock acquired" in lg2
          and probe == ["held", "held"], (blocked, probe))


# ---------------------------------------------------------------- structure
def test_structure():
    w, p = WAITER.read_text(), PBS.read_text()
    check("waiter: own flock, queue-empty start, the 13B weights required before any job, 4 UNSEAL lines checked, disk gates, "
          "TriviaQA + SQuAD + NQ-Open + SVAMP, ALL DONE / STOPPED, 13B outputs and caches only",
          "flock -n 7" in w and "wait_queue_empty" in w and "model_ok" in w and "= 4 ]" in w and "gate()" in w
          and 'DATASETS="triviaqa nq_open svamp"' in w and "dev_train squad" in w and ".cwse13b_instance.lock" in w and 'log "ALL DONE' in w and 'log "STOPPED: ' in w
          and "O=outputs/llama2-13b-chat" in w and "C=cache/llama2-13b-chat" in w and "llama2-7b" not in w)
    check("run_cwse13b.pbs: fixed slice policy; every python step through src.plus.cwse13b with the 13B preset; the seal opened only "
          "in sealed_gen (fresh_set cwse13b); score skips existing outputs",
          "pbs_gpu_policy.sh" in p and "W=(python -m src.plus.cwse13b run)" in p and "llm.preset=llama2-13b-chat" in p
          and p.count("dataset.fresh_set=cwse13b") == 3 and p.count("already scored") == 2 and "llama2-7b" not in p
          and not re.search(r"^\s*python -m src\.(data|features|train|evaluate)", p, re.M))
    check("bash -n: cwse13b_waiter.sh, run_cwse13b.pbs, run_cwse13b_smoke.pbs",
          all(subprocess.run(["bash", "-n", str(f)]).returncode == 0 for f in (WAITER, PBS, SMOKE)))


if __name__ == "__main__":
    main()
