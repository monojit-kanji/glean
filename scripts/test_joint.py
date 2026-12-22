"""§24 CPU test (2026-11-23). Writes only under <WORK>. Real files read: configs, the §20 development caches
cache/<preset>__mllm (split.json, index.json, labels, a few feature files, pooled_last.npy), the TruthfulQA CV fold definition
(through plus_split, as every §20 TruthfulQA run), docs/mllm_validation_<preset>.json, the waiter / PBS scripts.
No sealed path is touched (checked by recording every file opened).

    nice -n 19 env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_joint.py <WORK dir>
"""
from __future__ import annotations

import builtins
import copy
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
WORK = Path(sys.argv[1]).resolve()
FAILS = []
ACC = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
WAITER = ROOT / "scripts" / "joint_waiter.sh"
PBS = ROOT / "run_joint.pbs"
PRESETS = ["qwen2-7b-instruct", "llama2-7b-chat", "mistral-7b-instruct"]
DATASETS = ["triviaqa", "sciq", "halueval", "truthfulqa"]
OPENED: list[str] = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- file-access recorder (no sealed path may be touched)
def install_recorder():
    import numpy
    import torch
    o_open, o_io, o_np, o_t = builtins.open, io.open, numpy.load, torch.load

    def rec(p):
        if isinstance(p, (str, os.PathLike)):
            OPENED.append(str(Path(p).resolve()) if not str(p).startswith("<") else str(p))
    def b_open(f, *a, **k):
        rec(f); return o_open(f, *a, **k)
    def n_load(f, *a, **k):
        rec(f); return o_np(f, *a, **k)
    def t_load(f, *a, **k):
        rec(f); return o_t(f, *a, **k)
    builtins.open, io.open, numpy.load, torch.load = b_open, b_open, n_load, t_load
    import pathlib
    o_popen = pathlib.Path.open
    def p_open(self, *a, **k):                       # Path.read_text / read_bytes / open (pathlib's own accessor in 3.10)
        rec(self); return o_popen(self, *a, **k)
    pathlib.Path.open = p_open
    import src.plus.protocol as P
    def refuse(*a, **k):
        raise AssertionError("require_unsealed called in §24")
    P.require_unsealed = refuse
    P.open_cv_test = refuse


def sealed_hits():
    bad = []
    for p in OPENED:
        if "_sealed" in p or re.search(r"__\w*fresh", p) or (("/docs/fresh_test_ids/" in p) and not p.endswith("truthfulqa_cv_folds.json")):
            bad.append(p)
    return sorted(set(bad))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    acc0 = ACC.read_text()
    install_recorder()
    for t in (test_union, test_dataset_index, test_sampler, test_model, test_smoke, test_pass_rule, test_argv, test_structure):
        print(f"-- {t.__name__}")
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            check(f"{t.__name__} ran without an exception", False, repr(e))
    hits = sealed_hits()
    check(f"no sealed path touched ({len(set(OPENED))} distinct files opened: no *_sealed / *fresh* cache, nothing under "
          "docs/fresh_test_ids except the TruthfulQA CV fold definition); require_unsealed never called; access log unchanged",
          not hits and ACC.read_text() == acc0 and any(p.endswith("truthfulqa_cv_folds.json") for p in OPENED),
          {"hits": hits[:5], "cv": any(p.endswith("truthfulqa_cv_folds.json") for p in OPENED), "acc": ACC.read_text() == acc0})
    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    sys.exit(1 if FAILS else 0)


# ---------------------------------------------------------------- union = exactly the §20 train ids
def test_union():
    import src.plus.joint as J
    folds = json.loads((ROOT / "docs" / "fresh_test_ids" / "truthfulqa_cv_folds.json").read_text())["folds"]
    ok, info = True, {}
    for P in PRESETS:
        for k in range(5):
            Pp = J.parts(P, k)
            for ds in DATASETS:
                tr, va = set(Pp[ds]["train"]), set(Pp[ds]["val"])
                if ds == "truthfulqa":
                    want_tr, want_va, test = set(folds[k]["train"]), set(folds[k]["val"]), set(folds[k]["test"])
                    ok &= tr == want_tr and va == want_va and not (tr | va) & test and len(Pp[ds]["labels"]) == 817
                else:
                    s = json.loads((ROOT / "cache" / f"{P}__mllm" / ds / "split.json").read_text())
                    pool = json.loads((ROOT / "data" / "plus" / f"{ds}_mllm_ids.json").read_text())["blocks"]
                    ok &= tr == set(s["train"]) == set(pool["train"]) and va == set(s["val"]) == set(pool["val"]) and not s["test"]
                    ok &= len(tr) == {"triviaqa": 1200, "sciq": 1200, "halueval": 600}[ds]
                ok &= not tr & va and Pp[ds]["dir"].parent.name == f"{P}__mllm"
            u = J.JointGraphDataset(Pp, "train")
            pairs = {(ds, u.sub[ds].ids[j]) for ds, j in u.items}
            ok &= pairs == {(ds, i) for ds in DATASETS for i in Pp[ds]["train"]} and len(u) == sum(len(Pp[ds]["train"]) for ds in DATASETS)
            info[f"{P} f{k}"] = len(u)
    check("union = exactly the §20 train ids per dataset (TriviaQA 1,200 / SciQ 1,200 / HaluEval 600 = pool train blocks; TruthfulQA "
          "= fold-k train part), no val id, the TruthfulQA fold-k test part excluded; 3 LLMs x 5 folds; caches <preset>__mllm only",
          ok, info)
    check("TruthfulQA labels are the §20 ones (bleurt_diff set; the others generation-time labels from index.json)",
          J.parts("qwen2-7b-instruct", 0)["truthfulqa"]["cfg"]["labels"]["set"] == "bleurt_diff")


# ---------------------------------------------------------------- the dataset embedding index of every item
def test_dataset_index():
    import torch
    import src.plus.joint as J
    Pp = J.parts("qwen2-7b-instruct", 2)
    u = J.JointGraphDataset(Pp, "train")
    ok_all = all(J.DS_INDEX[ds] == J.DATASETS.index(ds) for ds in J.DATASETS) and J.DATASETS == DATASETS
    rng = np.random.default_rng(0)
    pick = [int(rng.choice(u.by_ds[ds])) for ds in DATASETS for _ in range(2)]
    items = [u[i] for i in pick]
    ok_items = all(x["ds"] == J.DS_INDEX[u.items[i][0]] and x["id"] in set(Pp[u.items[i][0]]["train"]) for i, x in zip(pick, items))
    b = J.collate_joint(items)
    ok_b = b["ds"].tolist() == [x["ds"] for x in items] and b["ids"] == [x["id"] for x in items]
    m = J.JointG(__import__("src.models.tracklgd", fromlist=["TrackLGD"]).TrackLGD.from_config(Pp["sciq"]["cfg"], b["hidden"].shape[-1]))
    with torch.no_grad():
        m.ds_emb.weight.copy_(torch.arange(4, dtype=torch.float32)[:, None].expand(4, m.ds_emb.weight.shape[1]))
    ok_e = torch.equal(m.ds_emb(b["ds"])[:, 0], b["ds"].float())
    check("dataset embedding index = each item's dataset (triviaqa 0, sciq 1, halueval 2, truthfulqa 3), kept through collate "
          "and looked up per item", ok_all and ok_items and ok_b and ok_e)


# ---------------------------------------------------------------- balanced sampling
def test_sampler():
    import src.plus.joint as J
    sizes = {"triviaqa": 1200, "sciq": 1200, "halueval": 600, "truthfulqa": 572}
    off, by = 0, {}
    for ds, n in sizes.items():
        by[ds] = list(range(off, off + n)); off += n
    owner = {i: ds for ds, v in by.items() for i in v}
    s1, s2, s3 = J.BalancedBatchSampler(by, 1, 7), J.BalancedBatchSampler(by, 1, 7), J.BalancedBatchSampler(by, 1, 8)
    B1, B2, B3 = list(s1), list(s2), list(s3)
    one_each = all(sorted(owner[i] for i in b) == sorted(sizes) and len(b) == 4 for b in B1)
    cnt = {ds: sum(owner[i] == ds for b in B1 for i in b) for ds in sizes}
    cover = {ds: len({i for b in B1 for i in b if owner[i] == ds}) for ds in sizes}
    check("balanced sampling: every micro-batch holds exactly ONE question per dataset; ceil(N/4) batches per epoch; equal counts "
          "per dataset; small datasets fully covered (recycled), large ones without repeats; seeded and reproducible",
          one_each and len(B1) == math.ceil(sum(sizes.values()) / 4) and len(set(cnt.values())) == 1
          and cover["halueval"] == 600 and cover["truthfulqa"] == 572 and cover["triviaqa"] == cnt["triviaqa"]
          and B1 == B2 and B1 != B3, {"counts": cnt, "cover": cover})
    s8 = J.BalancedBatchSampler(by, 8, 0)
    B8 = list(s8)
    check("balanced sampling (joint SAPLMA, 8 per dataset): every batch 8 + 8 + 8 + 8",
          all(sorted({owner[i] for i in b}) == sorted(sizes) and all(sum(owner[i] == ds for i in b) == 8 for ds in sizes) for b in B8))
    e1, e2 = list(s1), list(s1)
    check("balanced sampling: a new order every epoch (the generator carries over)", e1 != e2 and e1 != B1)


# ---------------------------------------------------------------- JOINT = G + embedding (composition)
def test_model():
    import torch
    import src.plus.joint as J
    from src.models.tracklgd import TrackLGD
    Pp = J.parts("qwen2-7b-instruct", 0)
    vd = J.JointGraphDataset(Pp, "val")
    b = J.collate_joint([vd[vd.by_ds[ds][0]] for ds in DATASETS])
    torch.manual_seed(0)
    base = TrackLGD.from_config(Pp["sciq"]["cfg"], b["hidden"].shape[-1]).eval()
    m = J.JointG(base).eval()
    with torch.no_grad():
        g = base(b["hidden"].float(), b["nbr_idx"], b["nbr_w"], b["nbr_mask"], b["node_mask"], answer_mask=b["answer_mask"])["logits"]
        j0 = J.fwd(m, b)["logits"]
        torch.nn.init.normal_(m.ds_emb.weight, std=0.5)
        j1 = J.fwd(m, b)["logits"]
        b2 = {**b, "ds": torch.zeros_like(b["ds"])}
        j2 = J.fwd(m, b2)["logits"]
    check("JOINT with a zero dataset embedding computes exactly G (same logits as TrackLGD.forward on a real batch)",
          torch.equal(g, j0), (g - j0).abs().max().item())
    check("a learned embedding changes the logits, through the dataset index only (same graphs, other index -> other logits)",
          not torch.equal(j0, j1) and not torch.equal(j1, j2) and torch.equal(j1[0], j2[0]))
    check("JOINT params = G params + 4 x d_gnn (the embedding)",
          sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in base.parameters()) + 4 * base.proj.out_features)


# ---------------------------------------------------------------- smoke: the real training loop and joint SAPLMA on a tiny subset
def test_smoke():
    import src.plus.joint as J
    Pp = J.parts("qwen2-7b-instruct", 1)
    small = {}
    for ds in DATASETS:
        lab = Pp[ds]["labels"]
        pick = lambda ids, n: [i for i in ids if lab[i] == 1][:n] + [i for i in ids if lab[i] == 0][:n]
        cfg = copy.deepcopy(Pp[ds]["cfg"]); cfg["train"]["num_workers"] = 0
        small[ds] = {**Pp[ds], "train": pick(Pp[ds]["train"], 3), "val": pick(Pp[ds]["val"], 3), "cfg": cfg}
    out = WORK / "smoke"
    shutil.rmtree(out, ignore_errors=True)
    d = J.train_seed("qwen2-7b-instruct", 1, 0, small, out_root=out, max_epochs=2, log=lambda s: None)
    sd = J.run_dir("qwen2-7b-instruct", 1, out) / "seed0"
    rows = (sd / "val_predictions.csv").read_text().splitlines()
    check("smoke: the JOINT loop trains 2 epochs on CPU, keeps the best (mean of 4 val AUROCs), writes per-dataset val predictions "
          "and done.json; a finished seed is skipped",
          (sd / "done.json").exists() and (sd / "best.pt").exists() and len(rows) == 1 + 24 and set(d["val"]) == set(DATASETS)
          and J.train_seed("qwen2-7b-instruct", 1, 0, small, out_root=out, log=lambda s: None) == json.loads((sd / "done.json").read_text()))
    s = J.run_saplma("qwen2-7b-instruct", 1, [0, 1], small, out_root=out, log=lambda s: None)
    check("smoke: joint SAPLMA (one-hot appended, union-train standardised) runs over the SAPLMA layers (Qwen2: 14, 18, 21, 24, 28) "
          "and picks one by the mean-of-4 criterion",
          sorted(s["mean4_by_layer"]) == [14, 18, 21, 24, 28] and s["layer"] in s["mean4_by_layer"]
          and set(s["datasets"]) == set(DATASETS) and len(s["datasets"]["sciq"]["val_auroc"]["values"]) == 2)
    Xtr, ytr, dtr, va = J.saplma_data(small, 13)
    check("joint SAPLMA input: last-token state (3,584) + the 4-dim one-hot matching each row's dataset",
          Xtr.shape[1] == 3584 + 4 and all(np.argmax(Xtr[r, -4:]) == dtr[r] for r in range(len(dtr)))
          and all((va[ds][0][:, -4:].argmax(1) == J.DS_INDEX[ds]).all() for ds in DATASETS))


# ---------------------------------------------------------------- PASS rule from the stored validation JSONs
def test_pass_rule():
    import joint_table as JT
    docs = WORK / "docs"; docs.mkdir(exist_ok=True)
    base = {}
    for P in PRESETS:
        shutil.copy(ROOT / "docs" / f"mllm_validation_{P}.json", docs)
        v = json.loads((docs / f"mllm_validation_{P}.json").read_text())
        base[P] = {ds: {m: v[ds]["full"][m]["mean"] for m in ("G", "SAPLMA")} for ds in DATASETS}

    def fake(out, deltas, trivia_dG):
        rng = np.random.default_rng(3)
        for P in PRESETS:
            for k in range(5):
                for sub in ("", "saplma"):
                    d = out / P / "joint" / f"joint_g_f{k}" / sub
                    d.mkdir(parents=True, exist_ok=True)
                    S = {}
                    for ds in DATASETS:
                        tgt = (base[P]["triviaqa"]["G"] + trivia_dG[P] if ds == "triviaqa" else
                               max(base[P][ds].values()) + deltas[P].get(ds, -0.05))
                        jit = (k - 2) * 0.004 if ds == "truthfulqa" else 0.0            # fold-to-fold spread, mean 0
                        vals = list(tgt + jit + np.array([-.002, -.001, 0, .001, .002]))
                        S[ds] = {"val_auroc": {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}, "n_val": 10}
                    (d / "summary_val.json").write_text(json.dumps({"datasets": S}))
    cases = {
        "2 LLMs gain on SciQ / TruthfulQA, TriviaQA ok -> PASS": ({PRESETS[0]: {"sciq": .0201}, PRESETS[1]: {"truthfulqa": .025}, PRESETS[2]: {}},
                                                                 {P: 0.0 for P in PRESETS}, "PASS", [True, True, False]),
        "only 1 LLM gains -> FAIL": ({PRESETS[0]: {"sciq": .03}, PRESETS[1]: {"sciq": .0199}, PRESETS[2]: {}}, {P: 0.0 for P in PRESETS},
                                     "FAIL", [True, False, False]),
        "3 LLMs gain but one TriviaQA < G − 0.01 -> FAIL": ({P: {"sciq": .05} for P in PRESETS},
                                                            {PRESETS[0]: 0.0, PRESETS[1]: -0.0101, PRESETS[2]: 0.0}, "FAIL", [True] * 3),
        "TriviaQA exactly within tolerance (−0.0099) -> PASS": ({P: {"truthfulqa": .03} for P in PRESETS},
                                                                {P: -0.0099 for P in PRESETS}, "PASS", [True] * 3),
        "gains on HaluEval only do not count -> FAIL": ({P: {"halueval": .05} for P in PRESETS}, {P: 0.0 for P in PRESETS}, "FAIL", [False] * 3),
    }
    ok, info = True, {}
    for name, (deltas, tdg, want, per) in cases.items():
        out = WORK / f"rule_{abs(hash(name)) % 10**6}"
        shutil.rmtree(out, ignore_errors=True)
        fake(out, deltas, tdg)
        dec = JT.main(out=out, docs=docs, write=False)
        got = [dec["per_llm"][P]["pass"] for P in PRESETS]
        ok &= dec["overall"] == want and got == per
        info[name] = (dec["overall"], got)
    check("PASS rule from the stored validation JSONs (base = max(per-dataset G, SAPLMA) of docs/mllm_validation_<preset>.json; "
          "+0.02 on SciQ OR TruthfulQA in >= 2 of 3 LLMs; TriviaQA >= G − 0.01 in every LLM; TruthfulQA fold mean)", ok, info)
    dec = JT.main(out=out, docs=docs, write=True)
    md = (docs / "joint_killtest.md").read_text()
    check("table: PASS / FAIL printed per LLM and overall; md + json written", "## Overall: **FAIL**" in md and all(P in md for P in PRESETS)
          and json.loads((docs / "joint_killtest.json").read_text())["decision"]["overall"] == "FAIL")


# ---------------------------------------------------------------- qsub argv: one argument per -v value
def test_argv():
    st, rec = WORK / "qsub_stub.sh", WORK / "qsub_argv.bin"
    st.write_text(f"#!/bin/bash\nprintf '%s\\0' \"$@\" > '{rec}'\necho 99999.stub\n"); st.chmod(0o755)
    argv = lambda: [a.decode() for a in rec.read_bytes().split(b"\0")[:-1]] if rec.exists() else []
    r = subprocess.run(["bash", str(WAITER), "--argv-test"], env={**os.environ, "JOINT_QSUB": str(st), "JOINT_LOGDIR": str(WORK / "alogs")},
                       capture_output=True, text=True, timeout=60)
    a = argv()
    v = a[a.index("-v") + 1] if "-v" in a else ""
    print("   qsub argv:", a)
    check("qsub argv: a -v value with spaces (FOLDS=0 1 2 3 4, EXTRA_OVERRIDES=a b) reaches qsub as ONE argument (5 args in all)",
          r.returncode == 0 and len(a) == 5 and a[-1] == "run_joint.pbs" and "FOLDS=0 1 2 3 4" in v
          and "EXTRA_OVERRIDES=graph.token_scope=answer dataset.split.mode=cv" in v, a)
    rec.unlink(missing_ok=True)
    subprocess.run(["bash", "-c", f'fo=",FOLDS=0 1 2 3 4"; "{st}" -v LLM=x$fo run_joint.pbs'])
    check("negative control: the unquoted form splits the same value into several arguments", len(argv()) > 3)
    w = WAITER.read_text()
    q = [l for l in w.splitlines() if '"$QSUB"' in l and not l.lstrip().startswith("#")]
    joined = re.sub(r"\\\n\s*", " ", w)
    jobs = [l.strip() for l in joined.splitlines() if l.strip().startswith('job "')]
    check("the waiter calls qsub in ONE place with -v \"$vars\" quoted; its job passes the -v value as one quoted string",
          len(q) == 1 and '-v "$vars"' in q[0] and len(jobs) == 1 and re.search(r'run_joint\.pbs\s+03:00:00\s+"LLM=\$P,FOLD=\$k"$', jobs[0]))


# ---------------------------------------------------------------- structure
def test_structure():
    w, p = WAITER.read_text(), PBS.read_text()
    check("waiter: starts when the queue is empty; 3 LLMs x 5 folds, one job at a time; table last; no sealed stage or UNSEAL",
          "wait_queue_empty" in w and 'PRESETS="qwen2-7b-instruct llama2-7b-chat mistral-7b-instruct"' in w and "for k in 0 1 2 3 4" in w
          and w.index("for P in $PRESETS") < w.index('"TB kill-test') and not re.search(r"UNSEAL|sealed_gen|--fresh|fresh_linear|eval_test", w))
    check("run_joint.pbs: fixed MIG slice policy, runs src.plus.joint for one LLM and fold; no sealed step",
          "pbs_gpu_policy.sh" in p and 'python -m src.plus.joint run --preset "$LLM" --fold "$FOLD"' in p
          and not re.search(r"--fresh|fresh_linear|eval_test|UNSEAL", p))
    check("bash -n: joint_waiter.sh and run_joint.pbs", all(subprocess.run(["bash", "-n", str(f)]).returncode == 0 for f in (WAITER, PBS)))


if __name__ == "__main__":
    main()
