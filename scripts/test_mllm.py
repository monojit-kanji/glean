"""§20 MLLM CPU test (2026-11-22). Reads only ids (pool / seal files, earlier Mistral seal id lists and cache split.json test
lists), raw question files and configs; writes only under <WORK>. No answer, feature or label of any sealed set is read; no
access-log line is written.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_mllm.py <WORK dir>
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
WORK = Path(sys.argv[1]).resolve()
FAILS = []
CFG = str(ROOT / "configs" / "experiments" / "mllm.yaml")
ACC = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
PRESETS = {"qwen2-7b-instruct": ("Qwen/Qwen2-7B-Instruct", 28, 3584), "llama2-7b-chat": ("meta-llama/Llama-2-7b-chat-hf", 32, 4096),
           "gemma2-9b-it": ("google/gemma-2-9b-it", 42, 3584)}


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


def main():
    import make_fresh_pools as MF
    import make_mllm_pools as P
    from src.plus import mllm, probes, protocol
    from src.plus.pool_features import answer_signals
    from src.utils.config import dataset_cache_dir, load_config
    acc0 = ACC.read_text()
    WORK.mkdir(parents=True, exist_ok=True)

    # ---------------- splits: determinism, sizes, disjointness, no overlap with earlier Mistral sealed / test sets
    recs = {}
    for ds in P.SPEC:
        cfg = load_config(None, ds)
        s1, p1 = P.records(ds, cfg, "2026-11-22")
        s2, p2 = P.records(ds, cfg, "2026-11-22")
        recs[ds] = (s1, p1)
        sp = P.SPEC[ds]
        b = p1["blocks"]
        tr, va, te = set(b["train"]), set(b["val"]), set(s1["ids"])
        check(f"{ds}: split deterministic (two derivations identical, same sha16 {s1['ids_sha256'][:16]})", s1 == s2 and p1 == p2)
        check(f"{ds}: sizes {sp['n'] - sp['test'] - sp['val']} / {sp['val']} / {sp['test']} and disjoint"
              + ("; train400 = 400 inside train" if ds != "halueval" else ""),
              len(tr) == sp["n"] - sp["test"] - sp["val"] and len(va) == sp["val"] and len(te) == sp["test"]
              and not (tr & va) and not (tr & te) and not (va & te)
              and (ds == "halueval" or (len(b["train400"]) == 400 and set(b["train400"]) <= tr)))
        excl, why = P.excluded_ids(ds, cfg)
        seals = set()
        for f in (ROOT / "docs" / "fresh_test_ids").glob(f"{ds}*.json"):
            if not f.stem.endswith("_mllm"):
                seals |= set(json.loads(f.read_text())["ids"])
        allc = {r["id"]: MF.norm_q(r["question"]) for r in MF.candidates(ds, cfg)}
        bad_text = {allc[i] for i in excl if i in allc}
        mine = tr | va | te
        check(f"{ds}: no overlap with any earlier Mistral sealed set ({len(seals)} ids) or scored test list ({len(excl)} ids in all), "
              "by id and by normalised question text", not (mine & seals) and not (mine & excl)
              and not ({allc[i] for i in mine} & bad_text) and len({allc[i] for i in mine}) == len(mine))
        check(f"{ds}: hashes: sealed ids_sha256 = protocol._ids_sha256 (what seals verify); pool sha over its blocks; pool records the seal sha",
              s1["ids_sha256"] == protocol._ids_sha256(s1["ids"])
              and p1["ids_sha256"] == MF.ids_sha256(sorted(i for v in b.values() for i in v))
              and p1["sealed_test_ids_sha256"] == s1["ids_sha256"])
        if ds == "halueval":
            r = p1["provided_hallucination_rate"]
            check("halueval: provided answers balanced (draw) and every split near 0.5", all(0.4 < v < 0.6 for v in r.values()), r)
    ids_all = {ds: set(recs[ds][0]["ids"]) | set(recs[ds][1]["blocks"]["train"]) | set(recs[ds][1]["blocks"]["val"]) for ds in recs}
    check("datasets do not share ids", not (ids_all["triviaqa"] & ids_all["sciq"]) and not (ids_all["sciq"] & ids_all["halueval"]))
    real = [ROOT / "docs" / "fresh_test_ids" / f"{ds}_mllm.json" for ds in P.SPEC] + [ROOT / "data" / "plus" / f"{ds}_mllm_ids.json" for ds in P.SPEC]
    if all(f.exists() for f in real):
        check("REAL files (written by the waiter's C0) equal the derivation (--check)", P.main(["--check"]) == 0)
    else:
        check("REAL files: not written yet (the waiter's C0 writes them once)", not any(f.exists() for f in real))
    # writing once / refusing, in WORK
    sd, pd_ = WORK / "seal", WORK / "pool"
    sd.mkdir(exist_ok=True); pd_.mkdir(exist_ok=True)
    P.main([], sd, pd_)
    check("make_mllm_pools writes 3 seals + 3 pools once (WORK), --check passes, a second write is refused",
          len(list(sd.glob("*_mllm.json"))) == 3 and P.main(["--check"], sd, pd_) == 0 and raises(lambda: P.main([], sd, pd_), SystemExit))
    tam = json.loads((pd_ / "sciq_mllm_ids.json").read_text())
    tam["blocks"]["train"][0] = tam["blocks"]["test"][0] if "test" in tam["blocks"] else "sciq2_999999"
    (WORK / "tampered.json").write_text(json.dumps(tam))
    check("a tampered pool file is refused (sha check)", raises(lambda: mllm.pool("sciq", WORK / "tampered.json"), ValueError))
    seal = json.loads((sd / "sciq_mllm.json").read_text())
    check("seal file sha16 = the derivation's", seal["ids_sha256"] == recs["sciq"][0]["ids_sha256"])

    # ---------------- configs for all three candidate models (+ Mistral unchanged)
    ok, info = True, {}
    for p, (repo, L, D) in PRESETS.items():
        for ds in ("triviaqa", "sciq", "halueval", "truthfulqa"):
            c = load_config(CFG, ds, [f"llm.preset={p}"])
            ok &= (c["llm"]["repo_id"], c["llm"]["num_layers"], c["llm"]["hidden_size"]) == (repo, L, D)
            ok &= dataset_cache_dir(c).parent.name == f"{p}__mllm" and c["protocol"] == "plus"
            ok &= c["llm"]["dtype"] == "bfloat16" and c["llm"]["attn_implementation"] == "eager"
            g = c["generation"]
            ok &= (g["temperature"], g["top_k"], g["top_p"], g["max_new_tokens"], g["first_sentence_only"]) == (0.6, 50, 0.9, 32, True)
            want = {"triviaqa": ("fuzzy_match", "generate", None), "sciq": ("fuzzy_match", "generate", None),
                    "halueval": ("match_or_rouge", "provided", None), "truthfulqa": ("rouge_diff", "generate", "bleurt_diff")}[ds]
            ok &= (g["label_method"], g["answer_source"], (c.get("labels") or {}).get("set")) == want
            info[(p, ds)] = (c["train"]["batch_size"], c["train"]["grad_accum_steps"])
    pin = all(v == ((8, 2) if ds == "triviaqa" else (4, 4)) for (p, ds), v in info.items())
    check("configs load for Qwen2-7B-Instruct, Llama-2-7b-chat, Gemma-2-9b-it x 4 datasets: repo, depth/width (= their config.json), "
          "bf16 + eager, the short-answer sampling, labels (fuzzy / provided / bleurt_diff), cache <preset>__mllm, pinned batches", ok and pin)
    m = load_config(str(ROOT / "configs" / "experiments" / "plus_short.yaml"), "sciq")
    check("Mistral's plus_short config unchanged (preset, cache_tag short, run plus_short_ref)",
          (m["llm"]["preset"], m["cache_tag"], m["train"]["run_name"]) == ("mistral-7b-instruct", "short", "plus_short_ref"))
    gc = WORK.parent / "gate"
    if gc.exists():
        okc = True
        for p, (repo, L, D) in PRESETS.items():
            f = gc / repo.replace("/", "__") / "config.json"
            if f.exists():
                cj = json.loads(f.read_text()); okc &= (cj["num_hidden_layers"], cj["hidden_size"]) == (L, D)
        check("preset depth / width = the models' own config.json (fetched in the gated-access check)", okc)

    # ---------------- shared-code changes leave Mistral runs unchanged
    check("SAPLMA layers: 32-layer models unchanged [16..32]; Qwen2 28 -> [14,18,21,24,28]; Gemma-2 42 -> [21,26,32,37,42]; "
          "an override (tests) is kept", probes.saplma_layers(32) == [16, 20, 24, 28, 32] and probes.saplma_layers(28) == [14, 18, 21, 24, 28]
          and probes.saplma_layers(42) == [21, 26, 32, 37, 42] and _override(probes))
    h = torch.randn(9, 8); W = torch.randn(50, 8); ids = list(range(9))
    a0, a1, a2 = answer_signals(h, ids, 4, W), answer_signals(h, ids, 4, W, None), answer_signals(h, ids, 4, W, 30.0)
    check("certainty signals: no softcap (every model but Gemma-2) = the old computation; Gemma-2's softcap changes them",
          a0 == a1 and a2["mean_logprob"] != a0["mean_logprob"])
    gsrc = (ROOT / "src" / "features" / "generate.py").read_text()
    check("generation passes repetition_penalty=1.0 explicitly (Qwen2's generation_config default 1.05 cannot apply; "
          "Mistral has no such default)", "repetition_penalty=1.0" in gsrc)
    from src.data.loaders import AMEND_POOLS
    check("loader pools: a16 / a17 unchanged, mllm_<ds> added",
          AMEND_POOLS["a16"] == ("triviaqa", "triviaqa_a16_ids.json") and AMEND_POOLS["a17"] == ("sciq", "sciq_a17_ids.json")
          and AMEND_POOLS["mllm_sciq"] == ("sciq", "sciq_mllm_ids.json"))

    # ---------------- split writer + 400 view + Rule 1 on a synthetic cache
    base = load_config(CFG, "sciq", ["llm.preset=qwen2-7b-instruct", f"paths.cache_dir={WORK / 'cache'}", f"paths.output_dir={WORK / 'out'}"])
    f = mllm.write_split(base, pd_ / "sciq_mllm_ids.json")
    sp = json.loads(f.read_text())
    check("split.json = the pool's train / val, test empty (sealed test not in the cache)",
          sp["train"] == tam_orig(pd_)["train"] and sp["val"] == tam_orig(pd_)["val"] and sp["test"] == [])
    d = f.parent
    (d / "features").mkdir(); (d / "plus").mkdir(); (d / "labels").mkdir()
    ex = []
    with open(d / "generations.jsonl", "w") as g:
        for i in sp["train"] + sp["val"]:
            torch.save({"x": 1}, d / "features" / f"{i}.pt"); ex.append({"id": i, "label": 0, "file": f"{i}.pt"})
            g.write(json.dumps({"id": i, "answer": "a", "label": 0}) + "\n")
    json.dump({"n": len(ex), "store_scope": "all", "examples": ex}, open(d / "index.json", "w"))
    json.dump({"labels": {e["id"]: 0 for e in ex}, "method": "fuzzy_match"}, open(d / "labels" / "fuzzy.json", "w"))
    np.save(d / "plus" / "pooled_last.npy", np.zeros((2, 2), np.float16))
    v = mllm.view400(base, pd_ / "sciq_mllm_ids.json")
    s4 = json.loads((v / "split.json").read_text())
    check("400 view <preset>__mllm400: train = train400 (400), val = the same 300, feature symlinks, plus/ symlinked",
          v.parent.name == "qwen2-7b-instruct__mllm400" and len(s4["train"]) == 400 and s4["val"] == sp["val"]
          and (v / "features" / f"{s4['train'][0]}.pt").is_symlink() and (v / "plus" / "pooled_last.npy").is_symlink()
          and len(json.loads((v / "index.json").read_text())["examples"]) == 700)
    t2 = json.loads((pd_ / "sciq_mllm_ids.json").read_text())        # a VALID pool (sha recomputed) with other train / val ids
    t2["blocks"]["train"][0], t2["blocks"]["val"][0] = t2["blocks"]["val"][0], t2["blocks"]["train"][0]
    t2["ids_sha256"] = MF.ids_sha256(sorted(i for b in t2["blocks"].values() for i in b))
    (WORK / "other_pool.json").write_text(json.dumps(t2))
    check("split writer refuses to overwrite an existing split.json with other ids",
          raises(lambda: mllm.write_split(base, WORK / "other_pool.json"), ValueError))
    R = lambda **kw: {k: {"mean": a, "std": b} for k, (a, b) in kw.items()}
    c0 = mllm.rule1(R(G=(.80, .01), R=(.81, .005), SAPLMA=(.70, .01), linear_mean=(.69, 0), linear_last=(.6, 0)))   # G not tied
    c1 = mllm.rule1(R(G=(.806, .01), R=(.81, .005), SAPLMA=(.70, .01), linear_mean=(.69, 0), linear_last=(.6, 0)))  # G tied
    c2 = mllm.rule1(R(G=(.78, .01), R=(.70, .005), SAPLMA=(.80, .01), linear_mean=(.795, 0), linear_last=(.6, 0)))
    c3 = mllm.rule1(R(G=(.70, .01), R=(.71, .005), SAPLMA=(.72, .01), linear_mean=(.80, 0), linear_last=(.80, 0)))
    check("Rule 1 (§20.4): leader's std as tolerance; tie order G > R > SAPLMA > linear_mean > linear_last",
          c0["final"] == "R" and c1["final"] == "G" and c2["final"] == "SAPLMA" and c3["final"] == "linear_mean")

    # ---------------- waiter
    w = (ROOT / "scripts" / "mllm_waiter.sh").read_text()
    syn = subprocess.run(["bash", "-n", str(ROOT / "scripts" / "mllm_waiter.sh")]).returncode == 0
    check("waiter: bash -n; never scores or generates a sealed test (no eval_test / eval_fresh / fresh_gen / fresh_linear / "
          "a20_fresh); stage 1 Qwen2, stage 2 Llama-2 if gated access, else Gemma-2; token never echoed",
          syn and not any(x in w for x in ("eval_test", "eval_fresh", "fresh_gen", "fresh_linear", "a20_fresh"))
          and "STAGE1=qwen2-7b-instruct" in w and "STAGE2=llama2-7b-chat" in w and "STAGE2=gemma2-9b-it" in w
          and "cat \"$HOME/.cache/huggingface/token\"" not in w and "echo $HF_TOKEN" not in w)
    check("no access-log line written", ACC.read_text() == acc0)
    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


def _override(probes):
    old = probes.SAPLMA_LAYERS
    probes.SAPLMA_LAYERS = [2, 3]
    try:
        return probes.saplma_layers(4) == [2, 3] and probes.saplma_layers(28) == [2, 3]
    finally:
        probes.SAPLMA_LAYERS = old


def tam_orig(pd_):
    return json.loads((pd_ / "sciq_mllm_ids.json").read_text())["blocks"]


if __name__ == "__main__":
    main()
