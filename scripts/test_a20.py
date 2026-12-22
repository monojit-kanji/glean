"""A20 CPU test (2026-11-21; docs/beat_plan.md §19). Synthetic caches and runs under <WORK>; the seal is STUBBED wherever code
would open it (src.plus.a20.build_fresh, src.evaluate, src.plus.fresh_linear), so no access-log line is written. The real part
only READS: the A17 pool file (fresh_a20 is derived in memory; nothing is written), configs, run configs / split files of the
existing SciQ runs (HARD RULE), the G40k checkpoints (strict load), the A17 master's processed questions (training ids only),
the A17 master / view files (hashes, computed twice, nothing written) and the waiter text. fresh_a17 and the first SciQ sealed
set are never read.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_a20.py <WORK dir>
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import test_nsr_pipeline as TN  # noqa: E402
from test_a15_pipeline import run_main  # noqa: E402
from test_a16_pipeline import write_plus  # noqa: E402

WORK, check = TN.WORK, TN.check
CFG = str(ROOT / "configs" / "experiments" / "plus_short.yaml")
WAITER = (ROOT / "scripts" / "a20_waiter.sh").read_text()
ACC = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
L, D, K3 = 4, 16, 3
U = np.random.default_rng(99).normal(size=D); U /= np.linalg.norm(U)


def wvar(name):
    line = next(l for l in WAITER.splitlines() if l.startswith(f"{name}="))
    v = line.split("=", 1)[1].strip().strip('"')
    for k in ("ANS", "FS", "INIT"):
        v = v.replace(f"${k}", wvar(k)) if f"${k}" in v else v
    return v


def acc_text():
    return ACC.read_text()


# ======================================================================== real (read only)
def real_checks():
    import make_sciq_a20_pools as P
    import make_final_config_a20 as MF
    from src.plus import a20
    from src.plus import protocol as PR
    from src.utils.config import dataset_cache_dir, fresh_overrides, load_config, run_dir
    a17 = json.load(open(ROOT / "data" / "plus" / "sciq_a17_ids.json"))
    f, b = P.derive(a17)
    f2, _ = P.derive(a17)
    seal, poolrec = P.records(a17, "2026-11-21")
    add = set(a17["blocks"]["t7k5_add"])
    check("REAL derivation (in memory): fresh_a20 = 1,000 of t7k5_add (seed 2060, deterministic); t7k5_rest = the other 1,500; "
          "val / t5k = the A17 blocks; 6k5 = 6,500; disjoint",
          len(f) == 1000 and set(f) <= add and f == f2 and len(b["t7k5_rest"]) == 1500 and set(b["t7k5_rest"]) == add - set(f)
          and b["val"] == sorted(a17["blocks"]["val"]) and b["t5k"] == sorted(a17["blocks"]["t5k"])
          and len(a20.train_ids(poolrec)) == 6500 and not (set(f) & set(a20.train_ids(poolrec))) and not (set(f) & set(b["val"])))
    check("REAL seal record: ids_sha256 = protocol._ids_sha256 (what seal_record verifies); the pool records the seal's sha",
          seal["ids_sha256"] == PR._ids_sha256(seal["ids"]) and poolrec["fresh_a20_ids_sha256"] == seal["ids_sha256"]
          and seal["set"] == "fresh_a20" and seal["seed"] == 2060)
    sf, pf = ROOT / "docs" / "fresh_test_ids" / "sciq_fresh_a20.json", ROOT / "data" / "plus" / "sciq_a20_ids.json"
    check("REAL files: the seal / pool are written only by the waiter's C0 (absent now, or equal to the derivation)",
          (not sf.exists() and not pf.exists()) or (json.load(open(sf))["ids"] == f and json.load(open(pf))["blocks"] == b))

    # protocol + cache mapping
    check("protocol: sciq + fresh_a20 -> key sciq_fresh_a20, opened by docs/final_config_a20.md; TriviaQA refused",
          PR._seal_key("sciq", "fresh_a20") == "sciq_fresh_a20" and PR.FINAL_FILES["fresh_a20"].name == "final_config_a20.md"
          and _raises(lambda: PR._seal_key("triviaqa", "fresh_a20"), ValueError))
    mp = {}
    for tag, fs in (("short_a20_6k5", "fresh_a20"), ("short_a20_6k5v2", "fresh_a20"), ("short_a20_6k5full", "fresh_a20"),
                    ("short_a17_7k5", "fresh_a17"), ("short_a17_5k", "fresh_a20"), ("short", "fresh_a20"), ("short", "fresh")):
        c = load_config(CFG, "sciq", [f"cache_tag={tag}", f"dataset.fresh_set={fs}"])
        mp[(tag, fs)] = dataset_cache_dir(load_config(CFG, "sciq", [f"cache_tag={tag}", f"dataset.fresh_set={fs}"] + fresh_overrides(c))).parent.name
    check("fresh_overrides: the A20 views, short_a17_5k and short (+ fresh_a20) -> short_fresh_a20; A17 and first-set mappings unchanged",
          all(v == "mistral-7b-instruct__short_fresh_a20" for (t, fs), v in mp.items() if fs == "fresh_a20")
          and mp[("short_a17_7k5", "fresh_a17")] == "mistral-7b-instruct__short_fresh_a17" and mp[("short", "fresh")] == "mistral-7b-instruct__short_fresh")

    # waiter overrides = declaration overrides
    check("waiter overrides B_OV / V2_OV / V1_OV = make_final_config_a20 CONF; INIT = G40k {seed}; forced offload; batch 64 for V2",
          wvar("B_OV") == MF.CONF["B"][3] and wvar("V2_OV") == MF.CONF["V2"][3] and wvar("V1_OV") == MF.CONF["V1"][3]
          and wvar("INIT") == MF.INIT and wvar("OFF") == "llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
          and "STAGES=a20_v2_gen,EXTRA_OVERRIDES=\"generation.batch_size=64 $OFF\"" in WAITER)
    bad_lines = [l for l in WAITER.splitlines() if ("fresh_a17" in l or "short_fresh/" in l or "short_fresh\"" in l
                                                    or "sciq.json" in l) and not l.lstrip().startswith("#")
                 and "acc_count" not in l and "N17" not in l and "f=='fresh_a17'" not in l]
    check("waiter never names fresh_a17, the first sealed set or its cache (only the access-log counters)", bad_lines == [], bad_lines)
    from src.models.tracklgd import TrackLGD
    from src.utils.checkpoint import load_checkpoint
    ok = True
    for name in ("B", "V2", "V1"):
        c = MF.run_cfg(name, [MF.INIT])
        st = load_checkpoint(ROOT / "outputs/mistral-7b-instruct/triviaqa/a16_g40k/seed0/best.pt", map_location="cpu", restore_rng=False)
        TrackLGD.from_config(c, st["d_model"]).load_state_dict(st["model"], strict=True)
        ok &= (c["train"]["batch_size"], c["train"]["grad_accum_steps"]) == (4, 4) and c["graph"]["token_scope"] == ("all" if name == "V1" else "answer")
    check("REAL G40k seed-0 checkpoint loads strictly into B, V2 and V1 (V1: token_scope=all); pinned 4 x 4", ok)
    vc = load_config(CFG, "sciq", ["generation.batch_size=64", "llm.offload_gpu_gib=8"])
    st = a20.v2_settings(vc)
    check("REAL config: V2 sampling settings = generation (T 0.6, top-k 50, top-p 0.9, 32 tokens, first line + sentence, "
          "fuzzy_match); 64 questions x 3 per call", st["temperature"] == 0.6 and st["top_k"] == 50 and st["top_p"] == 0.9
          and st["first_sentence_only"] and st["batch_questions"] == 64 and st["k"] == 3)
    trs = set(a20.train_ids(poolrec))
    got = set()
    for l in open(ROOT / "data" / "processed" / "sciq__short_a17" / "questions.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in trs and r.get("gold_answers"):
            got.add(r["id"])
    check("REAL A17 processed questions hold all 6,500 training questions with gold answers (V2 labeller input)", got == trs)

    # HARD RULE on the real runs, with the derived ids
    sealed = set(f)
    A = "graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a20"

    def verdict(run, ov, kind="t"):
        c = load_config(CFG, "sciq", ov.split() + [f"train.run_name={run}"])
        try:
            a20.check_tracklgd(c, MF.SEEDS, sealed, run) if kind == "t" else a20.check_linear(c, run_dir(c) / "plus_probes", "probe", sealed)
            return "allowed"
        except a20.HardRuleError:
            return "refused"
    allowed = {r: verdict(r, ov, k) for r, ov, k in (("a17_g5k", f"cache_tag=short_a17_5k {A}", "t"),
                                                     ("a17_baselines5k", f"cache_tag=short_a17_5k {A}", "l"),
                                                     ("a18_zs_g40k", f"cache_tag=short_a17_5k {A}", "t"),
                                                     ("plus_short_ref", "dataset.fresh_set=fresh_a20", "t"),
                                                     ("plus_short_sce", "dataset.fresh_set=fresh_a20", "t"),
                                                     ("plus_short_sce_nsrfam", "dataset.fresh_set=fresh_a20", "t"))}
    refused = {f"{r}@{t}": verdict(r, f"cache_tag={t} {A}", k) for r, t, k in (
        ("a18_ft_g40k_7k5", "short_a17_7k5", "t"), ("a18_ft_g40k_7k5", "short_a17_5k", "t"), ("a17_g7k5", "short_a17_7k5", "t"),
        ("a17_g7k5", "short_a17_5k", "t"), ("a17_baselines7k5", "short_a17_7k5", "l"), ("a17_baselines7k5", "short_a17_5k", "l"))}
    check("REAL HARD RULE: G5k, SP5k, ZS (via its TriviaQA G40k source), R / SCE / PROP 0.7k allowed; FT7k5, G7k5, SP7k5 "
          "refused (also when pointed at the 5k cache)", set(allowed.values()) == {"allowed"} and set(refused.values()) == {"refused"},
          {**allowed, **refused})
    check("make_final_config_a20 --selftest (Rule 1, 9 cases)", MF.selftest() == 0)
    import a20_hashes as H
    s1, s2 = H.snapshot(), H.snapshot()
    check("REAL A17 hash snapshot (master + 5k/7k5 views + processed questions + pool; nothing written) is deterministic; 8,500 answers",
          s1 == s2 and s1["master n answers"] == 8500)


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


# ======================================================================== synthetic helpers
def rec_for(rng, z, q=6):
    n_ans = int(np.clip(np.round(np.exp(1.6 + 0.5 * z + rng.normal(0, 0.5))), 2, 30))
    N = q + n_ans
    h = rng.normal(0, 1, (L, N, D)) + (1.2 * z * U)[None, None]
    idx = np.stack([np.stack([np.maximum(0, np.arange(N) - t - 1) for t in range(K3)], -1)] * L)
    return {"hidden": torch.tensor(h, dtype=torch.float32), "nbr_idx": torch.tensor(idx, dtype=torch.int32),
            "nbr_w": torch.full((L, N, K3), 1 / K3), "nbr_mask": torch.tensor(idx < np.arange(N)[None, :, None] + 1),
            "label": int(z), "n_tokens": N, "answer_start": q}


def mk_cache(tag, ids, labels, split, rng, full=True, answer=None, gold=True):
    """Synthetic cache (generations with fuzzy-consistent answers, index, labels/fuzzy.json, split); returns full records."""
    from src.features.extract import compact_record
    d = WORK / "cache" / f"mistral-7b-instruct__{tag}" / "sciq"
    if d.exists():
        shutil.rmtree(d)
    (d / "features").mkdir(parents=True); (d / "labels").mkdir(); (d / "plus").mkdir()
    FULL = {}
    with open(d / "generations.jsonl", "w") as fh:
        for i in ids:
            r = rec_for(rng, labels[i])
            FULL[i] = r
            torch.save(r if full else compact_record(r), d / "features" / f"{i}.pt")
            ans = (answer or {}).get(i, f"answer {i}" if labels[i] == 0 else "nothing known")
            fh.write(json.dumps({"id": i, "question": f"question {i}?", "answer": ans, "label": int(labels[i]),
                                 "label_info": {}, "context": None}) + "\n")
    json.dump({"n": len(ids), "top_k": K3, "llm": "synthetic", "store_dtype": "float32", "store_scope": "all" if full else "answer",
               "examples": [{"id": i, "label": int(labels[i]), "file": f"{i}.pt"} for i in ids]}, open(d / "index.json", "w"))
    json.dump({"set": "fuzzy", "method": "fuzzy_match", "n": len(ids), "labels": {i: int(labels[i]) for i in ids}},
              open(d / "labels" / "fuzzy.json", "w"))
    json.dump(split, open(d / "split.json", "w"))
    return d, FULL


def labels_for(ids, rng, p=0.4):
    return {i: int(rng.random() < p) for i in ids}


def fake_config(dst_run, seeds, cache_tag, init=None, like=None):
    """Seed folders with a config.json only (enough for the HARD RULE, which reads configs and splits)."""
    base = json.load(open(like))
    for s in seeds:
        sd = dst_run / f"seed{s}"
        sd.mkdir(parents=True, exist_ok=True)
        c = json.loads(json.dumps(base))
        c["cache_tag"] = cache_tag
        c["train"]["init_from"] = init
        json.dump(c, open(sd / "config.json", "w"))


# ======================================================================== synthetic: A20 end to end
def synthetic():
    import src.evaluate as E
    import src.plus.fresh_linear as FL
    import src.train as T
    import make_sciq_a20_pools as P
    import make_final_config_a20 as MF
    import final_tables_a16 as FTA
    import final_tables_a20 as F20
    import a20_hashes as H
    from src.plus import a16_view, a20, probes
    from src.plus.protocol import _ids_sha256
    from src.data.labeling import label_answer
    from src.features.extract import compact_record
    from src.utils.config import load_config, run_dir

    rng = np.random.default_rng(20)
    out = WORK / "out" / "mistral-7b-instruct" / "sciq"
    base = load_config(CFG, "sciq", TN.overrides())
    # ---------------- A17 master (compact) + pool; ids look like the real ones
    ids = [f"sciq2_{i:05d}" for i in range(1310)]
    blocks17 = {"val": ids[:60], "t5k": ids[60:210], "t7k5_add": ids[210:]}
    lab = labels_for(ids, rng)
    M, FULL = mk_cache("short_a17", ids, lab, {"train": ids, "val": [], "test": []}, rng, full=False)
    proc = WORK / "proc" / "sciq__short_a17"
    proc.mkdir(parents=True, exist_ok=True)
    with open(proc / "questions.jsonl", "w") as fh:
        for i in ids:
            fh.write(json.dumps({"id": i, "dataset": "sciq", "question": f"question {i}?", "gold_answers": [f"answer {i}"],
                                 "incorrect_answers": [], "context": None}) + "\n")
    lab_gen = {i: label_answer(f"answer {i}" if lab[i] == 0 else "nothing known", {"gold_answers": [f"answer {i}"]}, "fuzzy_match")[0] for i in ids[:50]}
    check("synthetic master: answers 'answer <id>' / 'nothing known' get the labels the real fuzzy labeller gives",
          all(lab_gen[i] == lab[i] for i in lab_gen))
    a17f = WORK / "a17_ids.json"
    json.dump({"blocks": blocks17, "sizes": {"5k": ["t5k"], "7k5": ["t5k", "t7k5_add"]}, "ids_sha256": _ids_sha256(sorted(ids))}, open(a17f, "w"))
    v5 = a16_view.build(base, "5k", pool_file=a17f, key="a17")
    v7 = a16_view.build(base, "7k5", pool_file=a17f, key="a17")
    write_plus(v5, json.load(open(v5 / "split.json"))["train"] + json.load(open(v5 / "split.json"))["val"])
    write_plus(v7, json.load(open(v7 / "split.json"))["train"] + json.load(open(v7 / "split.json"))["val"])

    # ---------------- C0 seal + pool (WORK paths), C1 hashes before
    sealf, poolf = WORK / "sciq_fresh_a20.json", WORK / "sciq_a20_ids.json"
    P.main([], a17f, sealf, poolf)
    sealed_list = json.load(open(sealf))["ids"]
    sealed = set(sealed_list)
    check("C0 (synthetic): 1,000 sealed ids from t7k5_add; the 6k5 pool = t5k + the other 100; written once; --check matches",
          len(sealed) == 1000 and sealed <= set(blocks17["t7k5_add"]) and P.main(["--check"], a17f, sealf, poolf) == 0
          and _raises(lambda: P.main([], a17f, sealf, poolf), SystemExit))
    a20.POOL_FILE = poolf
    a20.sealed_ids = lambda: set(sealed)
    hk = dict(m=M, views=[v5, v7], proc=proc / "questions.jsonl", pool=a17f)
    hb, ha = WORK / "hb.json", WORK / "ha.json"
    H.main(["before"], before=hb, after=ha, **hk)
    check("C1 hashes before written; check passes when nothing changed", H.main(["check"], before=hb, after=ha, **hk) == 0)

    # ---------------- B view
    vb = a20.build_view(base, "b", poolf)
    sb = json.load(open(vb / "split.json"))
    tr = sorted(blocks17["t5k"] + [i for i in blocks17["t7k5_add"] if i not in sealed])
    check("C2 B view short_a20_6k5: train 250 (t5k + t7k5_rest), val 60 (A17 val), no sealed id, compact symlinks to the master, labels = master",
          sb["train"] == tr and sb["val"] == sorted(blocks17["val"]) and not (set(sb["train"] + sb["val"]) & sealed)
          and (vb / "features" / f"{tr[0]}.pt").is_symlink() and json.load(open(vb / "labels" / "fuzzy.json"))["labels"][tr[0]] == lab[tr[0]]
          and json.load(open(vb / "index.json"))["store_scope"] == "answer")
    check("view built once; a pool overlapping the seal is refused (HARD RULE)",
          _raises(lambda: a20.build_view(base, "b", poolf), FileExistsError)
          and _raises(lambda: a20.build_view(base, "v1", poolf, sealed=sealed | {tr[0]}), a20.HardRuleError))

    # ---------------- V2 samples (fake sampler in place of the LLM call), resumable
    calls = []

    def fake(qs, seed):
        calls.append((qs[0]["id"], len(qs), seed))
        return [[f"answer {q['id']}\nsecond line", f"Wrong thing. More text.", f"answer {q['id']} indeed. Extra sentence"] for q in qs]
    vcfg = load_config(CFG, "sciq", TN.overrides(["generation.batch_size=64"]))
    vs = a20.v2_generate(vcfg, log=lambda *_: None, generate_fn=fake)
    rows = [json.loads(l) for l in open(vs / "generations.jsonl")]
    byid = {r["id"]: r for r in rows}
    seeds_ok = all(sd == a20.V2_SEED + zlib.crc32(first.encode()) for first, n, sd in calls)
    check("J2 V2 (fake sampler): 3 samples per training question (750), ids <qid>__v2s1..3, batches of 64 questions, "
          "seed = 20261121 + crc32(first id); cleaned to the first line / sentence; fuzzy labels at generation time (0, 1, 0)",
          len(rows) == 750 and [n for _, n, _ in calls] == [64, 64, 64, 58] and seeds_ok
          and byid[f"{tr[0]}__v2s1"]["answer"] == f"answer {tr[0]}" and byid[f"{tr[0]}__v2s3"]["answer"] == f"answer {tr[0]} indeed."
          and [byid[f"{tr[0]}__v2s{j}"]["label"] for j in (1, 2, 3)] == [0, 1, 0]
          and {r["question_id"] for r in rows} == set(tr) and len(json.load(open(vs / "split.json"))["train"]) == 750)
    keep = [l for l in open(vs / "generations.jsonl")][:-100]          # an interrupted run: the last 100 rows lost
    open(vs / "generations.jsonl", "w").writelines(keep)
    calls.clear()
    a20.v2_generate(vcfg, log=lambda *_: None, generate_fn=fake)
    rows2 = {}
    for l in open(vs / "generations.jsonl"):
        r = json.loads(l); rows2[r["id"]] = r
    check("J2 resumable: after losing 100 rows, only the incomplete questions are sampled again; 750 distinct rows",
          sum(n for _, n, _ in calls) == 34 and len(rows2) == 750)
    bad = load_config(CFG, "sciq", TN.overrides(["generation.temperature=0.7"]))
    check("V2 refuses other sampling settings (T 0.7)", _raises(lambda: a20.v2_generate(bad, log=lambda *_: None, generate_fn=fake), ValueError))
    # J3 stand-in: compact features of the samples (label from the row), index.json as extract writes it
    srows = {r["id"]: r for r in map(json.loads, open(vs / "generations.jsonl"))}
    (vs / "features").mkdir(exist_ok=True)
    for i, r in srows.items():
        torch.save(compact_record(rec_for(rng, r["label"])), vs / "features" / f"{i}.pt")
    json.dump({"n": len(srows), "top_k": K3, "store_dtype": "float32", "store_scope": "answer",
               "examples": [{"id": i, "label": int(srows[i]["label"]), "file": f"{i}.pt"} for i in sorted(srows)]}, open(vs / "index.json", "w"))
    vv2 = a20.build_view(base, "v2", poolf)
    s2 = json.load(open(vv2 / "split.json"))
    check("C3 V2 view: train = 250 answers + 750 samples (all samples of a question in train), val = the same 60 (one answer each); "
          "sample features symlink to short_a20_v2s; labels from generation time",
          len(s2["train"]) == 1000 and s2["val"] == sb["val"] and sorted(a20.base_qid(i) for i in s2["train"] if "__v2s" in i) == sorted(tr * 3)
          and (vv2 / "features" / f"{tr[0]}__v2s2.pt").resolve().parent.parent.name == "sciq"
          and "short_a20_v2s" in str((vv2 / "features" / f"{tr[0]}__v2s2.pt").resolve())
          and json.load(open(vv2 / "labels" / "fuzzy.json"))["labels"][f"{tr[0]}__v2s2"] == 1)

    # ---------------- V1 view (answers only) + J5 stand-in (FULL records, index store_scope all)
    vv1 = a20.build_view(base, "v1", poolf)
    s1 = json.load(open(vv1 / "split.json"))
    check("C4 V1 view: the same 250 + 60 answers, no features and no index yet (the extract stage writes FULL ones)",
          s1["train"] == sb["train"] and s1["val"] == sb["val"] and not list((vv1 / "features").iterdir()) and not (vv1 / "index.json").exists())
    for i in s1["train"] + s1["val"]:
        torch.save(FULL[i], vv1 / "features" / f"{i}.pt")
    json.dump({"n": 310, "top_k": K3, "store_dtype": "float32", "store_scope": "all",
               "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in sorted(s1["train"] + s1["val"])]}, open(vv1 / "index.json", "w"))

    # ---------------- runs: G40k stand-in (other ids), B / V2 / V1 from it, G5k, SP5k, ZS, 13 Nov stand-ins
    tq = [f"tq_{i:04d}" for i in range(300)]
    mk_cache("tq40k", tq, labels_for(tq, rng), {"train": tq[:240], "val": tq[240:], "test": []}, rng)
    ovs = lambda run, ov, extra=(): TN.overrides([f"train.run_name={run}", *ov.split(), *extra])
    cg = load_config(CFG, "sciq", ovs("g40k", "cache_tag=tq40k graph.token_scope=answer"))
    for s in cg["train"]["seeds"]:
        T.train_one_seed(cg, s)
    init = f"train.init_from={out / 'g40k' / 'seed{seed}' / 'best.pt'}"
    MF.SEEDS = [0, 1]
    for name in ("B", "V2", "V1"):
        _, _, run, ov = MF.CONF[name]
        c = load_config(CFG, "sciq", ovs(run, ov, [init]))
        for s in c["train"]["seeds"]:
            T.train_one_seed(c, s)
        run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs(run, ov), "--splits", "val"])
    log0 = (out / "a20_v1" / "seed0" / "train.log").read_text()
    check("B, V2, V1 trained from the G40k stand-in (init_from, strict) and validated on the 60 A17 validation answers; "
          "V2 trained on 1,000 answers, V1 on full graphs",
          all(len(json.load(open(out / r / "eval" / "sciq" / "summary_val.json"))["val_auroc"]["values"]) == 2 for r in ("a20_b", "a20_v2", "a20_v1"))
          and "initialised from" in log0 and "train 1000" in (out / "a20_v2" / "seed0" / "train.log").read_text())
    _, _, run, ov = MF.REFS["G5k"]
    c = load_config(CFG, "sciq", ovs(run, ov))
    for s in c["train"]["seeds"]:
        T.train_one_seed(c, s)
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs(run, ov), "--splits", "val"])
    probes.SAPLMA_LAYERS = [2, 3]
    run_main(probes, ["--dataset", "sciq", "--config", CFG, "--override", *ovs("a17_baselines5k", MF.REFS["SP5k"][3]), "--methods", "saplma"])
    for s in (0, 1):
        (out / "a18_zs_g40k" / f"seed{s}").mkdir(parents=True, exist_ok=True)
        for f in ("best.pt", "done.json"):
            (out / "a18_zs_g40k" / f"seed{s}" / f).symlink_to(out / "g40k" / f"seed{s}" / f)
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs("a18_zs_g40k", MF.REFS["ZS"][3]), "--splits", "val"])
    old = [f"old_{i:04d}" for i in range(260)]
    mk_cache("short", old, labels_for(old, rng), {"train": old[:180], "val": old[180:230], "test": old[230:]}, rng)
    MF.REFS["SCE0.7k"] = ("T+", "t", "plus_short_sce", MF.FS)        # synthetic stand-ins share one plain run (the real
    MF.REFS["PROP0.7k"] = ("P", "t", "plus_short_sce_nsrfam", MF.FS)  # overrides were scored on fresh_a17 unchanged)
    c = load_config(CFG, "sciq", ovs("plus_short_ref", MF.FS))
    for s in c["train"]["seeds"]:
        T.train_one_seed(c, s)
    for r in ("plus_short_sce", "plus_short_sce_nsrfam"):
        for s in (0, 1):
            (out / r / f"seed{s}").mkdir(parents=True, exist_ok=True)
            for f in ("best.pt", "done.json", "config.json"):
                (out / r / f"seed{s}" / f).symlink_to(out / "plus_short_ref" / f"seed{s}" / f)
    for r in ("plus_short_ref", "plus_short_sce", "plus_short_sce_nsrfam"):
        run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs(r, MF.FS), "--splits", "val"])

    # forbidden stand-ins: the real deny-listed name, a renamed 7k5 run, a master-trained run, an init chain, a V2 view with a sealed sample
    like = out / "a17_g5k" / "seed0" / "config.json"
    fake_config(out / "a18_ft_g40k_7k5", (0, 1), "short_a17_7k5", init=str(out / "g40k" / "seed{seed}" / "best.pt"), like=like)
    fake_config(out / "sneaky_7k5", (0, 1), "short_a17_7k5", like=like)
    fake_config(out / "sneaky_master", (0, 1), "short_a17", like=like)
    fake_config(out / "sneaky_init", (0, 1), "short_a17_5k", init=str(out / "sneaky_7k5" / "seed{seed}" / "best.pt"), like=like)
    bad_v2 = WORK / "cache" / "mistral-7b-instruct__short_a20_bad" / "sciq"
    bad_v2.mkdir(parents=True)
    json.dump({"train": tr + [f"{sealed_list[0]}__v2s1"], "val": sb["val"], "test": []}, open(bad_v2 / "split.json", "w"))
    fake_config(out / "sneaky_v2", (0, 1), "short_a20_bad", like=like)
    run_main(probes, ["--dataset", "sciq", "--config", CFG, "--override",
                      *ovs("a17_baselines7k5", "cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer"), "--methods", "saplma"])
    run_main(probes, ["--dataset", "sciq", "--config", CFG, "--override",
                      *ovs("sp_renamed", "cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer"), "--methods", "saplma"])

    # ---------------- C5 declaration (validation only)
    md, js, acc = WORK / "fc20.md", WORK / "fc20.json", WORK / "acc.jsonl"
    acc.write_text("")
    kw = dict(o=out, c=WORK / "cache", md=md, js=js, seal=sealf, pool=poolf, acc=acc, extra=TN.overrides())
    rec = MF.main(["--write"], **kw)
    v = {k: json.load(open(out / MF.CONF[k][2] / "eval" / "sciq" / "summary_val.json"))["val_auroc"] for k in MF.CONF}
    exp = MF.rule1({k: {"mean": v[k]["mean"], "std": v[k]["std"]} for k in v})["final"]
    txt = md.read_text()
    check("C5 declaration: Rule 1 on the validation summaries; UNSEAL sciq_fresh_a20 <sha16>; HARD RULE audit of all 9 configurations "
          "with 0 fresh_a20 questions; the 'carved from former training data' statement; .json written",
          rec["final"] == exp and f"UNSEAL sciq_fresh_a20 {json.load(open(sealf))['ids_sha256'][:16]}" in txt
          and set(rec["hard_rule_audit"]) == set(MF.CONF) | set(MF.REFS)
          and all(p["fresh_a20_overlap"] == 0 for x in rec["hard_rule_audit"].values() for p in x)
          and "carved from former training data" in txt and js.exists(), rec["final"])
    check("C5 written once", _raises(lambda: MF.main(["--write"], **kw), SystemExit))
    md.rename(WORK / "fc20.md.keep"); js.rename(WORK / "fc20.json.keep")
    acc.write_text(json.dumps({"dataset": "sciq", "fresh_set": "fresh_a20"}) + "\n")
    r1 = _raises(lambda: MF.main([], **kw), SystemExit)
    acc.write_text("")
    MF.REFS["FT7k5"] = ("FT", "t", "a18_ft_g40k_7k5", "cache_tag=short_a17_5k graph.token_scope=answer features.store_scope=answer " + MF.FS)
    (out / "a18_ft_g40k_7k5" / "eval" / "sciq").mkdir(parents=True)        # a validation summary, so only the HARD RULE can stop it
    shutil.copy(out / "a20_b" / "eval" / "sciq" / "summary_val.json", out / "a18_ft_g40k_7k5" / "eval" / "sciq" / "summary_val.json")
    r2 = _raises(lambda: MF.main([], **kw), a20.HardRuleError)
    del MF.REFS["FT7k5"]
    shutil.rmtree(out / "a18_ft_g40k_7k5" / "eval")
    (WORK / "fc20.md.keep").rename(md); (WORK / "fc20.json.keep").rename(js)
    check("C5 refuses after any fresh_a20 access-log line, and refuses to declare a configuration that trained on fresh_a20 (FT7k5)", r1 and r2)

    # ---------------- J7: the sealed cache, only through the (stubbed) seal
    opened = []

    def stub(ds, purpose, fset="fresh"):
        opened.append((ds, fset)); return {"ids": list(sealed_list), "ids_sha256": _ids_sha256(sealed_list)}
    a20.require_unsealed = stub; E.require_unsealed = stub; FL.require_unsealed = stub
    from src.utils.config import fresh_overrides
    jc = load_config(CFG, "sciq", TN.overrides(["cache_tag=short_a20_6k5", MF.FS]))
    fcfg = load_config(CFG, "sciq", TN.overrides(["cache_tag=short_a20_6k5", MF.FS]) + fresh_overrides(jc))
    dF = a20.build_fresh(fcfg, jc, log=lambda *_: None)
    fr = [json.loads(l) for l in open(dF / "generations.jsonl")]
    mrows = {json.loads(l)["id"]: json.loads(l) for l in open(M / "generations.jsonl")}
    check("J7 fresh_a20 cache = short_fresh_a20, opened through the seal (sciq, fresh_a20) only; rows = the master rows, in seal order; "
          "all in test; labels = master; built once",
          dF.parent.name == "mistral-7b-instruct__short_fresh_a20" and opened == [("sciq", "fresh_a20")]
          and [r["id"] for r in fr] == sealed_list and all(r == mrows[r["id"]] for r in fr)
          and json.load(open(dF / "split.json"))["test"] == sealed_list
          and _raises(lambda: a20.build_fresh(fcfg, jc, log=lambda *_: None), FileExistsError))
    (dF / "features").mkdir(exist_ok=True)                           # J7's extract stand-in: FULL records
    for i in sealed_list:
        torch.save(FULL[i], dF / "features" / f"{i}.pt")
    json.dump({"n": 1000, "top_k": K3, "store_dtype": "float32", "store_scope": "all",
               "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in sealed_list]}, open(dF / "index.json", "w"))
    write_plus(dF, sealed_list)
    H.main(["after"], before=hb, after=ha, fresh=dF, seal=sealf, **hk)
    hres = json.load(open(ha))
    check("C6 hashes: A17 master and views unchanged; fresh_a20 rows / labels / ids = master and seal", hres["ok"] and hres["differences"] == [])

    # ---------------- J8 scoring (each once) + HARD RULE refusals before the seal opens
    opened.clear()
    fc = json.load(open(js))
    for name, (t, kind, run, ov) in {**fc["configs"], **fc["refs"]}.items():
        if kind == "t":
            run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs(run, ov), "--fresh"])
        else:
            FL.main(["--dataset", "sciq", "--config", CFG, "--override", *ovs("x", ov), "--spec", f"{run}/plus_probes:saplma"])
    sm = {n: json.load(open(out / c[2] / "eval" / "sciq_fresh_a20" / "summary.json")) for n, c in {**fc["configs"], **fc["refs"]}.items() if c[1] == "t"}
    check("J8: B, V2, V1, G5k, ZS, R/SCE/PROP 0.7k scored once on the 1,000 fresh_a20 answers (eval/sciq_fresh_a20), SP5k by "
          "fresh_linear; the seal asked for (sciq, fresh_a20) only",
          len(sm) == 8 and all(s["n_test"] == 1000 for s in sm.values()) and set(opened) == {("sciq", "fresh_a20")} and len(opened) == 9
          and (out / "a17_baselines5k" / "plus_probes" / "fresh_a20" / "summary_test.json").exists())
    check("J8: a second scoring is refused (each configuration ONCE)",
          _raises(lambda: run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs("a20_b", MF.CONF["B"][3]), "--fresh"]), FileExistsError))
    n0 = len(opened)
    ref = {}
    A = "graph.token_scope=answer features.store_scope=answer " + MF.FS
    for run, tag in (("a18_ft_g40k_7k5", "short_a17_7k5"), ("a18_ft_g40k_7k5", "short_a17_5k"), ("sneaky_7k5", "short_a17_5k"),
                     ("sneaky_master", "short_a17_5k"), ("sneaky_init", "short_a17_5k"), ("sneaky_v2", "short_a17_5k"),
                     ("a20_b", "short_a17_7k5")):
        ref[f"{run}@{tag}"] = _raises(lambda: run_main(E, ["--dataset", "sciq", "--config", CFG, "--override",
                                                           *ovs(run, f"cache_tag={tag} {A}"), "--fresh"]), a20.HardRuleError)
    for run in ("a17_baselines7k5", "sp_renamed"):
        ref[f"{run} (linear)"] = _raises(lambda: FL.main(["--dataset", "sciq", "--config", CFG, "--override", *ovs("x", f"cache_tag=short_a17_5k {A}"),
                                                          "--spec", f"{run}/plus_probes:saplma"]), a20.HardRuleError)
    check("HARD RULE in the scoring code: FT7k5 (deny list, 7k5 cache, either eval cache), a renamed 7k5 run, a master-trained run, "
          "an init chain through a 7k5 run, a V2 view holding a sealed question's sample, a job pointing B at the 7k5 cache, SP7k5 "
          "and a renamed 7k5 probe are all refused BEFORE the seal is opened",
          all(ref.values()) and len(opened) == n0 and not (out / "a18_ft_g40k_7k5" / "eval" / "sciq_fresh_a20").exists(), ref)

    # ---------------- C7 hashes after; change detection
    raw = (M / "generations.jsonl").read_bytes()
    first = json.loads(raw.split(b"\n", 1)[0]); first["answer"] += " x"
    (M / "generations.jsonl").write_bytes((json.dumps(first) + "\n").encode() + raw.split(b"\n", 1)[1])
    det = H.main(["check"], before=hb, after=ha, **hk) == 1
    (M / "generations.jsonl").write_bytes(raw)
    lraw = (M / "labels" / "fuzzy.json").read_bytes()
    lf = json.loads(lraw); k0 = next(iter(lf["labels"])); lf["labels"][k0] = 1 - lf["labels"][k0]
    json.dump(lf, open(M / "labels" / "fuzzy.json", "w"))
    det2 = H.main(["check"], before=hb, after=ha, **hk) == 1
    (M / "labels" / "fuzzy.json").write_bytes(lraw)
    check("hashes detect a changed master answer and a changed label (restored byte for byte; after passes again)",
          det and det2 and H.main(["after"], before=hb, after=ha, fresh=dF, seal=sealf, **hk) == 0)

    # ---------------- C8 tables
    FTA.O = out.parent / "triviaqa"; FTA.SEEDS = [0, 1]
    MF.O, MF.SEAL = out, sealf
    res = F20.main([], fc_path=js, out_json=WORK / "fr20.json", extra=TN.overrides())
    final, tab, pr = res["final"], res["table"], res["paired"]
    G = [list(csv.DictReader(open(out / "a20_b" / "eval" / "sciq_fresh_a20" / f"seed{s}_predictions.csv"))) for s in (0, 1)]
    from sklearn.metrics import roc_auc_score
    yb = np.array([int(r["label"]) for r in G[0]])
    hand = np.mean([roc_auc_score(yb, [float(r["p"]) for r in g]) for g in G])
    want = {"V2 - B", "V1 - B", "B - G5k", f"{final} - PROP0.7k", f"{final} - SP5k"}
    pk = next(k for k in res["claims"] if k.startswith("variant_improves_sciq"))
    prim = res["claims"][pk]
    check("C8 tables: 9 rows; B's AUROC = by hand; pairs V2 - B, V1 - B, B - G5k, final - PROP0.7k, final - SP5k; primary claim = "
          "CI low of (final - B) > 0, or 'B is final: no improvement'; the md states how fresh_a20 was made",
          len(tab) == 9 and np.isclose(tab["B"]["auroc"], hand) and want <= set(pr)
          and (prim == (pr[f"{final} - B"]["auroc_ci95"][0] > 0) if final != "B" else str(prim).startswith("B is final"))
          and "carved from the A17 training block t7k5_add" in (WORK / "fr20.md").read_text(), final)
    fake_p = {"V2 - B": {"auroc_ci95": [0.001, 0.02]}, "V1 - B": {"auroc_ci95": [-0.01, 0.01]}, "B - G5k": {}, "V2 - PROP0.7k": {}, "V2 - SP5k": {},
              "B - PROP0.7k": {}, "B - SP5k": {}}
    ft = {"V2": {"auroc": .8, "auroc_ci95": [.78, .82], "f1_valthr": .6, "f1_ci95": [.5, .7]}, "B": {"auroc": .79, "auroc_ci95": [.77, .81], "f1_valthr": .6, "f1_ci95": [.5, .7]}}
    c_v2, c_b = F20.claims_of("V2", ft, fake_p), F20.claims_of("B", ft, fake_p)
    check("claims logic: final V2 with CI (V2 - B) = [0.001, 0.02] -> True; final B -> 'no improvement' text",
          next(v for k, v in c_v2.items() if k.startswith("variant_improves")) is True
          and str(next(v for k, v in c_b.items() if k.startswith("variant_improves"))).startswith("B is final"))


def main():
    torch.set_num_threads(4)
    acc0 = acc_text()
    real_checks()
    synthetic()
    check("no access-log line was written by the tests (seal stubbed everywhere)", acc_text() == acc0)
    print(f"\n{len(TN.FAILS)} failure(s)")
    sys.exit(1 if TN.FAILS else 0)


if __name__ == "__main__":
    main()
