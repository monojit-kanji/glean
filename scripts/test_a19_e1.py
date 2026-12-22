"""A19 / E1 CPU test (2026-11-20; beat_plan.md §18, §18.1, §18.2). Synthetic caches and runs under <WORK>; the seal is
STUBBED wherever code would ask for it (src.evaluate, src.plus.fresh_linear, src.plus.sampling), so no access-log line is
written. The real part only READS: the A17 view split and FT7k5 validation ids, configs, the first fresh set's settings
record and seal file (hash check, nothing written), the 13 Nov SciQ predictions (published table reproduced) and the
TruthfulQA label files (coverage only; no AUROC printed). fresh_a17 is never read.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_a19_e1.py <WORK dir>
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import test_nsr_pipeline as TN  # noqa: E402
from test_a15_pipeline import add_generations, run_main  # noqa: E402
from test_a16_pipeline import compact_cache, write_plus  # noqa: E402

WORK, check = TN.WORK, TN.check
CFG = str(ROOT / "configs" / "experiments" / "plus_short.yaml")
WAITER = (ROOT / "scripts" / "a19_e1_waiter.sh").read_text()


def wvar(name):
    line = next(l for l in WAITER.splitlines() if l.startswith(f"{name}="))
    return line.split("=", 1)[1].strip().strip('"')


def acc_lines():
    return (ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl").read_text().count("\n")


def write_csv(p, header, rows_):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows_)


def main():
    torch.set_num_threads(4)
    acc0 = acc_lines()
    real_checks()
    synthetic_sampling_relabel()
    synthetic_hashes()
    synthetic_e1()
    synthetic_a19()
    check("no access-log line was written by the tests (seal stubbed everywhere)", acc_lines() == acc0)
    print(f"\n{len(TN.FAILS)} failure(s)")
    sys.exit(1 if TN.FAILS else 0)


# ======================================================================== real (read only)
def real_checks():
    from src.plus import protocol as P
    from src.plus.sampling import sampling_settings, val_ids
    from src.utils.config import a17_overrides, dataset_cache_dir, fresh_overrides, label_set_file, load_config, processed_file
    import final_tables_a19 as F19
    import make_final_config_a19 as MF

    M17OV, FT_OV, FRESHOV, OFF = wvar("M17OV"), wvar("FT_OV"), wvar("FRESHOV"), wvar("OFF")
    base = load_config(CFG, "sciq")
    check("waiter M17OV == a17_overrides(plus_short) (the A17 master cache, as in a16_gen's relabel_sets)",
          M17OV.split() == a17_overrides(base))
    for s, m in (("match_or_rouge", "match_or_rouge"), ("rouge_diff", "rouge_diff"), ("bleurt", "bleurt")):
        c = load_config(CFG, "sciq", M17OV.split() + [f"labels.set={s}", f"labels.method={m}"])
        ok = (str(label_set_file(c)).endswith(f"mistral-7b-instruct__short_a17/sciq/labels/{s}.json")
              and processed_file(c).exists() and c["generation"]["rouge_threshold"] == 0.5
              and c["labels"]["bleurt_threshold"] == 0.5 and c["labels"]["bleurt_model"] == "lucadiliello/BLEURT-20")
        check(f"J1 {s}: writes short_a17/sciq/labels/{s}.json only; processed questions exist; 13 Nov settings (ROUGE 0.5, BLEURT-20 0.5)", ok)
    c13 = load_config(CFG, "sciq", ["cache_tag=short"])
    check("J1 label settings equal the 13 Nov SciQ short ones (generation + labels blocks)",
          c13["generation"] == load_config(CFG, "sciq", M17OV.split())["generation"] and c13["labels"]["bleurt_model"] == base["labels"]["bleurt_model"])

    vov = ["cache_tag=short_a17_7k5", "graph.token_scope=answer", "features.store_scope=answer", "sampling.dev_split=val",
           "sampling.batch_questions=6"] + OFF.split()
    cv = load_config(CFG, "sciq", vov)
    vdir = dataset_cache_dir(cv)
    vid = val_ids(cv, vdir)
    pool = json.load(open(ROOT / "data" / "plus" / "sciq_a17_ids.json"))
    ftv = [r["id"] for r in csv.DictReader(open(MF.O / MF.FT_RUN / "eval" / "sciq" / "val_predictions.csv"))]
    check("REAL J2: sampling.dev_split=val on view short_a17_7k5 = the 1,000 A17 val ids = FT7k5's validation ids",
          vid == sorted(pool["blocks"]["val"]) == sorted(ftv) and len(vid) == 1000)
    fr = json.load(open(MF.FRESH / "plus" / "consistency.json"))
    st = sampling_settings(cv)
    check("REAL J2: sampling settings == the first fresh set's recorded 13 Nov settings except batch_questions (2 -> 6); forced offload",
          {k: v for k, v in st.items() if k != "batch_questions"} == {k: v for k, v in fr["settings"].items() if k != "batch_questions"}
          and st["batch_questions"] == 6 and fr["settings"]["batch_questions"] == 2 and fr["features"] == MF.FEATURES
          and cv["llm"]["offload_gpu_gib"] == 8 and cv["protocol"] == "plus")

    cx = load_config(CFG, "sciq", FRESHOV.split())
    check("REAL J3: extract overrides == fresh_overrides(plus_short) -> cache short_fresh/sciq, store_scope all (its index has no key = all)",
          FRESHOV.split() == fresh_overrides(base) and str(dataset_cache_dir(cx)).endswith("mistral-7b-instruct__short_fresh/sciq")
          and cx["features"]["store_scope"] == "all"
          and json.load(open(MF.FRESH / "index.json")).get("store_scope", "all") == "all")
    cf = load_config(CFG, "sciq", FT_OV.split())
    fcf = load_config(CFG, "sciq", FT_OV.split() + fresh_overrides(cf))
    check("REAL J4: FT7k5 overrides (A17 CONF with fresh_set=fresh) -> fresh cache short_fresh/sciq; nothing names fresh_a17",
          str(dataset_cache_dir(fcf)).endswith("mistral-7b-instruct__short_fresh/sciq") and cf["dataset"]["fresh_set"] == "fresh"
          and all(l.lstrip().startswith("#") or "grep -c" in l or l.startswith("N17=") for l in WAITER.splitlines() if "fresh_a17" in l)
          and not any("fresh_a17" in wvar(v) for v in ("M17OV", "FT_OV", "FRESHOV", "OFF")))
    fc17 = json.load(open(ROOT / "docs" / "final_config_a17.json"))["configs"]["FT7k5"][4]
    check("REAL J4: FT_OV = the A17 FT7k5 overrides with fresh_a17 -> fresh", FT_OV == fc17.replace("fresh_a17", "fresh") == MF.FT_OV)

    pc = MF.protocol_check()
    check("REAL protocol: the first sealed set opens through the EXISTING 'UNSEAL sciq 175162f759cdb317' (final_config_plus.md); "
          "no new UNSEAL line", pc["line_present"] and pc["matches_declared"] and pc["n_ids"] == 1000 and P._seal_key("sciq", "fresh") == "sciq")
    check("REAL make_final_config_a19 guards: nothing scored / extracted / written yet", MF.guards() == [])
    check("REAL 13 Nov SciQ: the A17 scoring core reproduces the published table (10 configurations; AUROC, CI, F1)", F19.selftest_13nov())

    import a19_fresh_hashes as H
    s = H.snapshot()
    check("REAL first sealed set cache (read only, nothing written): 1,000 answers, ids = the seal's ids, index labels = "
          "generation labels, no feature files yet", s["n"] == 1000 and s["ids_match_seal"]
          and s["id_label_generations"] == s["id_label_index"] and s["n_feature_files"] == 0)

    tq = ROOT / "cache" / "mistral-7b-instruct__short" / "truthfulqa"
    folds = [[r for r in csv.DictReader(open(ROOT / "outputs" / "mistral-7b-instruct" / "truthfulqa" / f"plus_short_ref_f{k}" / "eval"
                                              / "truthfulqa" / "seed0_predictions.csv"))] for k in range(5)]
    ids = [r["id"] for f in folds for r in f]
    bd = json.load(open(tq / "labels" / "bleurt_diff.json"))["labels"]
    cover = {f.stem: len(set(ids) & set(json.load(open(f))["labels"])) for f in (tq / "labels").glob("*.json")}
    check(f"REAL E1 TruthfulQA: R's 5 test folds cover 817 answers once; saved labels = bleurt_diff; label-set coverage {cover}",
          len(ids) == len(set(ids)) == 817 and all(int(bd[r["id"]]) == int(r["label"]) for f in folds for r in f))


# ======================================================================== synthetic: sampling dev_split + relabel
def synthetic_sampling_relabel():
    import src.plus.sampling as S
    import src.data.relabel as RL
    from src.data.labeling import label_answer
    from src.utils.config import load_config

    d, ids, z, tr, va, te = TN.build("sciq", "short_a17_7k5", n=260, seed=21)
    json.dump({"train": tr + te, "val": va, "test": []}, open(d / "split.json", "w"))
    add_generations(d, ids)
    (d / "plus" / "consistency.json").unlink()
    with open(d / "plus" / "samples.jsonl", "w") as f:
        for i in va:
            f.write(json.dumps({"id": i, "samples": [f"answer {i}"] * 6 + ["other thing"] * 4, "seed": 1}) + "\n")
    ov = TN.overrides(["cache_tag=short_a17_7k5", "sampling.dev_split=val", "sampling.batch_questions=6"])
    run_main(S, ["--dataset", "sciq", "--config", CFG, "--override", *ov, "--features-only"])
    rec = json.load(open(d / "plus" / "consistency.json"))
    check("sampling.dev_split=val: consistency.json holds exactly the validation ids, ids_scope 'val', settings batch_questions 6",
          sorted(rec["consistency"]) == sorted(va) and rec["ids_scope"] == "val" and rec["settings"]["batch_questions"] == 6
          and abs(rec["consistency"][va[0]]["c_agree"] - 0.6) < 1e-12)
    try:
        run_main(S, ["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(["cache_tag=short_a17_7k5"]), "--features-only"])
        check("default (no dev_split) still = train + val (fails here: training ids have no samples)", False)
    except FileNotFoundError:
        check("default (no dev_split) still = train + val (fails here: training ids have no samples)", True)
    try:
        run_main(S, ["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(["cache_tag=short_a17_7k5", "sampling.dev_split=train"]), "--features-only"])
        check("sampling.dev_split other than val refused", False)
    except ValueError:
        check("sampling.dev_split other than val refused", True)
    real_req = S.require_unsealed
    S.require_unsealed = lambda *a, **k: {"ids": []}
    try:
        (WORK / "cache" / "mistral-7b-instruct__short_a17_7k5_fresh" / "sciq" / "plus").mkdir(parents=True, exist_ok=True)
        run_main(S, ["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(["cache_tag=short_a17_7k5", "sampling.dev_split=val"]),
                     "--features-only", "--pool", "fresh"])
        check("sampling.dev_split with --pool fresh refused (seal stubbed)", False)
    except ValueError:
        check("sampling.dev_split with --pool fresh refused (seal stubbed)", True)
    finally:
        S.require_unsealed = real_req

    # relabel on a synthetic A17 master cache with the waiter's exact M17OV
    m, mids, *_ = TN.build("sciq", "short_a17", n=90, seed=22)
    json.dump({"train": mids, "val": [], "test": []}, open(m / "split.json", "w"))
    for f in (m / "labels").glob("*.json"):
        if f.name != "fuzzy.json":
            f.unlink()
    rng = np.random.default_rng(5)
    gold = {i: "carbon dioxide" if rng.random() < 0.5 else "mitochondria" for i in mids}
    ans = {i: (gold[i] if rng.random() < 0.6 else "nucleus of the cell") for i in mids}
    with open(m / "generations.jsonl", "w") as f:
        for i in mids:
            f.write(json.dumps({"id": i, "question": f"What is {i}?", "answer": ans[i], "label": int(ans[i] != gold[i])}) + "\n")
    pq = WORK / "proc" / "sciq__short_a17"; pq.mkdir(parents=True, exist_ok=True)
    with open(pq / "questions.jsonl", "w") as f:
        for i in mids:
            f.write(json.dumps({"id": i, "dataset": "sciq", "question": f"What is {i}?", "gold_answers": [gold[i]], "incorrect_answers": []}) + "\n")
    fz = hashlib.sha256((m / "labels" / "fuzzy.json").read_bytes()).hexdigest()
    M17OV = wvar("M17OV").split()
    cfg0 = load_config(CFG, "sciq", TN.overrides(M17OV))
    ok = True
    for s in ("match_or_rouge", "rouge_diff"):
        run_main(RL, ["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(M17OV + [f"labels.set={s}", f"labels.method={s}"]),
                      "--ids", "all"])
        r = json.load(open(m / "labels" / f"{s}.json"))
        q = {i: {"gold_answers": [gold[i]], "incorrect_answers": [], "question": f"What is {i}?"} for i in mids}
        want = {i: label_answer(ans[i], q[i], s, cfg0["generation"]["rouge_threshold"], cfg0["generation"]["fuzzy_recall"])[0] for i in mids}
        ok &= r["n"] == len(mids) and r["method"] == s and r["labels"] == want
    check("J1 relabel (CPU methods) with the waiter's M17OV on a synthetic A17 master: every answer labelled by label_answer; "
          "fuzzy.json untouched", ok and hashlib.sha256((m / "labels" / "fuzzy.json").read_bytes()).hexdigest() == fz)


# ======================================================================== synthetic: hashes around a re-extraction
def synthetic_hashes():
    import a19_fresh_hashes as H
    from src.plus.protocol import _ids_sha256
    d = WORK / "hash" / "cache" / "sciq"; (d / "plus").mkdir(parents=True)
    ids = [f"f{i:04d}" for i in range(1000)]
    rng = np.random.default_rng(3)
    lab = {i: int(rng.random() < 0.4) for i in ids}
    with open(d / "generations.jsonl", "w") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "question": f"q {i}", "answer": f"a {i}", "label": lab[i]}) + "\n")
    json.dump({"train": [], "val": [], "test": ids}, open(d / "split.json", "w"))
    json.dump({"n": 1000, "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]}, open(d / "index.json", "w"))
    for f in ("samples.jsonl", "consistency.json", "pooled_ids.json", "signals.json"):
        (d / "plus" / f).write_text(f"{f}\n")
    np.save(d / "plus" / "pooled_last.npy", np.zeros((3, 2)))
    proc = WORK / "hash" / "questions.jsonl"; proc.write_text("questions\n")
    seal = WORK / "hash" / "seal.json"; json.dump({"ids": ids, "ids_sha256": _ids_sha256(ids)}, open(seal, "w"))
    out = {"before": WORK / "hash" / "before.json", "after": WORK / "hash" / "after.json"}
    call = lambda mode: H.main([mode], d, proc, seal, out)

    def code(mode):
        try:
            call(mode); return 0
        except SystemExit as e:
            return 1 if e.code else 0
    (d / "features").mkdir(); (d / "features" / "x.pt").write_bytes(b"")
    check("hashes 'before' refused once feature files exist", code("before") == 1 and not out["before"].exists())
    (d / "features" / "x.pt").unlink()
    check("hashes 'before' written (ids = seal ids, no features)", code("before") == 0 and out["before"].exists())
    check("hashes 'before' written once (second call refused)", code("before") == 1)
    for i in ids:                                   # what extract does: 1,000 feature files + a new index with store_scope
        (d / "features" / f"{i}.pt").write_bytes(b"x")
    json.dump({"n": 1000, "top_k": 3, "llm": "m", "store_dtype": "bfloat16", "store_scope": "all",
               "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]}, open(d / "index.json", "w"))
    check("hashes 'after' a faithful re-extraction: identical (index.json bytes changed, its (id, label) list did not)",
          code("after") == 0 and json.load(open(out["after"]))["differences"] == [])
    g0 = (d / "generations.jsonl").read_text()
    (d / "generations.jsonl").write_text(g0.replace('"answer": "a f0007"', '"answer": "a f0007!"'))
    check("hashes 'after' detects a changed answer", code("after") == 1 and "id_answer" in json.load(open(out["after"]))["differences"])
    (d / "generations.jsonl").write_text(g0)
    i0 = json.load(open(d / "index.json")); i0["examples"][5]["label"] = 1 - i0["examples"][5]["label"]
    json.dump(i0, open(d / "index.json", "w"))
    check("hashes 'after' refuses an index whose labels differ from the answers' labels", code("after") == 1)
    i0["examples"][5]["label"] = 1 - i0["examples"][5]["label"]; json.dump(i0, open(d / "index.json", "w"))
    s0 = (d / "split.json").read_text(); json.dump({"train": [ids[0]], "val": [], "test": ids[1:]}, open(d / "split.json", "w"))
    check("hashes 'after' detects a changed split.json", code("after") == 1)
    (d / "split.json").write_text(s0)
    (d / "features" / f"{ids[3]}.pt").unlink()
    check("hashes 'after' requires all 1,000 feature files", code("after") == 1)
    (d / "features" / f"{ids[3]}.pt").write_bytes(b"x")
    check("hashes 'after' identical again once restored", code("after") == 0)


# ======================================================================== synthetic: E1 report
def synthetic_e1():
    import e1_label_sensitivity as E1
    from sklearn.metrics import roc_auc_score
    E1.SEEDS = [0, 1]
    o, c = WORK / "e1" / "out", WORK / "e1" / "cache"
    rng = np.random.default_rng(9)
    val = [f"v{i:04d}" for i in range(300)]
    y = (rng.random(300) < 0.4).astype(int); n_ans = rng.integers(1, 20, 300)
    view = c / "mistral-7b-instruct__short_a17_7k5" / "sciq"; master = c / "mistral-7b-instruct__short_a17" / "sciq"
    (view / "labels").mkdir(parents=True); (master / "labels").mkdir(parents=True)
    json.dump({"train": [], "val": val, "test": []}, open(view / "split.json", "w"))
    fz = {i: int(t) for i, t in zip(val, y)}
    json.dump({"labels": fz}, open(view / "labels" / "fuzzy.json", "w")); json.dump({"labels": fz}, open(master / "labels" / "fuzzy.json", "w"))
    alt = {}
    for s in ("match_or_rouge", "rouge_diff", "bleurt"):
        alt[s] = {i: int(t if rng.random() < 0.85 else 1 - t) for i, t in fz.items()}
        json.dump({"method": s, "n": 300, "ids_scope": "all", "labels": alt[s]}, open(master / "labels" / f"{s}.json", "w"))
    P = {m: np.clip(y * 0.3 + rng.random((2, 300)) * 0.7, 0, 1) for m in ("FT7k5", "G7k5", "SP7k5")}
    for m, (rel, col) in E1.SCIQ_MODELS.items():
        hdr = ["id", "label"] + (["n_answer"] if m != "SP7k5" else []) + [col.format(s=s) for s in (0, 1)]
        write_csv(o / "sciq" / rel, hdr, [[i, int(t)] + ([int(n)] if m != "SP7k5" else []) + list(P[m][:, j])
                                          for j, (i, t, n) in enumerate(zip(val, y, n_ans))])
    tids = [f"t{i:03d}" for i in range(817)]
    ty = {i: int(rng.random() < 0.45) for i in tids}
    tq = c / "mistral-7b-instruct__short" / "truthfulqa"; (tq / "labels").mkdir(parents=True)
    with open(tq / "generations.jsonl", "w") as f:
        for i in tids:
            f.write(json.dumps({"id": i, "label": int(ty[i] if rng.random() < 0.7 else 1 - ty[i])}) + "\n")
    json.dump({"method": "bleurt_diff", "labels": ty}, open(tq / "labels" / "bleurt_diff.json", "w"))
    jd = {i: int(t if rng.random() < 0.8 else 1 - t) for i, t in ty.items()}
    json.dump({"method": "strict_judge", "labels": jd}, open(tq / "labels" / "strict_judge.json", "w"))
    json.dump({"method": "judge", "labels": dict(list(jd.items())[:500])}, open(tq / "labels" / "judge.json", "w"))
    TP = {}
    for k in range(5):
        fi = tids[k::5]
        for s in (0, 1):
            p = np.clip(np.array([ty[i] for i in fi]) * 0.3 + rng.random(len(fi)) * 0.7, 0, 1)
            TP[(k, s)] = p
            write_csv(o / "truthfulqa" / f"plus_short_ref_f{k}" / "eval" / "truthfulqa" / f"seed{s}_predictions.csv",
                      ["id", "label", "p", "n_answer"], [[i, ty[i], p[j], 5 + j % 7] for j, i in enumerate(fi)])
    res = E1.main([], o, c, WORK / "e1" / "label_sensitivity_sciq.md")
    S, Q = res["sciq"]["sets"], res["truthfulqa"]["sets"]
    yb = np.array([alt["bleurt"][i] for i in val])
    man = [roc_auc_score(yb, P["G7k5"][s]) for s in (0, 1)]
    jy = np.array([jd[i] for k in range(5) for i in tids[k::5]])
    fm = np.mean([np.mean([roc_auc_score([jd[i] for i in tids[k::5]], TP[(k, s)]) for s in (0, 1)]) for k in range(5)])
    check("E1 SciQ: fuzzy row agreement 1 / kappa 1; bleurt row AUROC (G7k5) = by-hand seed mean; length-only = AUROC(n_answer)",
          S["fuzzy"]["agreement_with_primary"] == 1 and abs(S["fuzzy"]["kappa_with_primary"] - 1) < 1e-12
          and np.allclose(S["bleurt"]["auroc"]["G7k5"]["values"], man) and abs(S["bleurt"]["length_only_auroc"] - roc_auc_score(yb, n_ans)) < 1e-12
          and abs(S["rouge_diff"]["pos_rate"] - np.mean([alt["rouge_diff"][i] for i in val])) < 1e-12)
    check("E1 TruthfulQA: bleurt_diff primary first; strict_judge fold-mean AUROC = by-hand; partial label set reported, not scored; "
          "generation row present", list(Q)[0] == "bleurt_diff" and abs(Q["strict_judge"]["auroc"]["R (13 Nov)"]["fold_mean"] - fm) < 1e-12
          and "note" in Q["judge"] and "generation" in Q and abs(Q["strict_judge"]["pos_rate"] - jy.mean()) < 1e-12)
    md = (WORK / "e1" / "label_sensitivity_sciq.md").read_text()
    check("E1 report: one table with both datasets (.md + .json)", "| SciQ (A17 val) | bleurt |" in md and "| TruthfulQA (817, CV) | strict_judge |" in md
          and (WORK / "e1" / "label_sensitivity_sciq.json").exists())
    bad = dict(json.load(open(view / "labels" / "fuzzy.json"))["labels"]); bad[val[0]] = 1 - bad[val[0]]
    json.dump({"labels": bad}, open(view / "labels" / "fuzzy.json", "w"))
    try:
        E1.sciq(o, c); check("E1 refuses when view and master fuzzy labels differ", False)
    except AssertionError:
        check("E1 refuses when view and master fuzzy labels differ", True)


# ======================================================================== synthetic: A19 end to end (seal stubbed)
def synthetic_a19():
    import src.evaluate as E
    import src.plus.fresh_linear as FL
    import src.plus.sampling as S
    import src.train as T
    from src.plus import probes
    from src.utils.config import load_config
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import make_final_config_a19 as MF
    import final_tables_a16 as FTA
    import final_tables_a19 as F19
    from src.evaluate import val_thresholds

    out = WORK / "out" / "mistral-7b-instruct" / "sciq"
    FT_OV = wvar("FT_OV").split()
    ovs = lambda run, a=(): TN.overrides([f"train.run_name={run}", *FT_OV, *a])
    # view short_a17_7k5 (compact, no test), consistency on its validation ids via the real sampling code
    d, ids, z, tr, va, te = TN.build("sciq", "short_a17_7k5", n=260, seed=31)
    json.dump({"train": tr + te, "val": va, "test": []}, open(d / "split.json", "w"))
    add_generations(d, ids)
    lab = {e["id"]: e["label"] for e in json.load(open(d / "index.json"))["examples"]}
    for f in (d / "labels").glob("*.json"):
        f.unlink()
    json.dump({"set": "fuzzy", "method": "fuzzy_match", "labels": {i: int(v) for i, v in lab.items()}}, open(d / "labels" / "fuzzy.json", "w"))
    compact_cache(d, ids); write_plus(d, ids)
    rng = np.random.default_rng(4)
    with open(d / "plus" / "samples.jsonl", "w") as f:
        for i in va:
            k = int(rng.integers(3, 11)) if lab[i] == 0 else int(rng.integers(0, 7))
            f.write(json.dumps({"id": i, "samples": [f"answer {i}"] * k + [f"other {j}" for j in range(10 - k)], "seed": 1}) + "\n")
    run_main(S, ["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(["cache_tag=short_a17_7k5", "sampling.dev_split=val",
                                                                                     "sampling.batch_questions=6"]), "--features-only"])
    # FT7k5 stand-in under its real run name, trained and validated with the waiter's FT_OV
    c7 = load_config(CFG, "sciq", ovs(MF.FT_RUN))
    for s in c7["train"]["seeds"]:
        T.train_one_seed(c7, s)
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs(MF.FT_RUN), "--splits", "val"])
    # a 13 Nov-style 't' run (symlinked seeds) and an 'l' run (SAPLMA) for the comparison rows
    for s in (0, 1):
        (out / "nov_r" / f"seed{s}").mkdir(parents=True)
        for f in ("best.pt", "done.json"):
            (out / "nov_r" / f"seed{s}" / f).symlink_to(out / MF.FT_RUN / f"seed{s}" / f)
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs("nov_r"), "--splits", "val"])
    probes.SAPLMA_LAYERS = [2, 3]
    run_main(probes, ["--dataset", "sciq", "--config", CFG, "--override", *ovs("nov_base"), "--methods", "saplma"])

    # the first sealed set stand-in: cache short_fresh (FULL records), 1,000 questions, consistency with 13 Nov settings
    dF, idsF, zF, *_ = TN.build("sciq", "short_fresh", n=1000, seed=32)
    add_generations(dF, idsF)
    idx = json.load(open(dF / "index.json"))
    json.dump({**idx, "n": 1000, "examples": [{**e, "file": e["id"] + ".pt"} for e in idx["examples"]]}, open(dF / "index.json", "w"))
    json.dump({"train": [], "val": [], "test": idsF}, open(dF / "split.json", "w"))
    shutil.rmtree(dF / "labels"); write_plus(dF, idsF)
    labF = {e["id"]: int(e["label"]) for e in idx["examples"]}
    smpF = {}
    for i in idsF:
        k = int(rng.integers(3, 11)) if labF[i] == 0 else int(rng.integers(0, 7))
        smpF[i] = [f"answer {i}"] * k + [f"other {j}" for j in range(10 - k)]
    st13 = {**S.sampling_settings(load_config(CFG, "sciq", TN.overrides())), "batch_questions": 2}
    json.dump({"settings": st13, "features": S.FEATURES, "n": 1000,
               "consistency": {i: S.consistency_features(f"answer {i}", smpF[i], f"question {i}?") for i in idsF}},
              open(dF / "plus" / "consistency.json", "w"))
    calls = []

    def stub(ds, purpose, fset="fresh"):
        calls.append((ds, fset)); return {"ids": list(idsF)}
    E.require_unsealed = stub; FL.require_unsealed = stub

    # declaration (validation only), BEFORE any fresh scoring
    MF.SEEDS = [0, 1]
    md, js = WORK / "fc19.md", WORK / "fc19.json"
    (dF / "features").rename(dF / "features_hold")          # the real order: declaration BEFORE the re-extraction
    rec = MF.main(["--write"], out, d, dF, md, js)
    (dF / "features_hold").rename(dF / "features")
    v = MF.load_validation(out, d)
    man_ok = True
    for k, s in enumerate((0, 1)):
        X = np.column_stack([np.log(np.clip(v["P"][k], 1e-6, 1 - 1e-6) / (1 - np.clip(v["P"][k], 1e-6, 1 - 1e-6))),
                             [[v["cons"][i][f] for f in S.FEATURES] for i in v["ids"]]])
        mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
        lr = LogisticRegression(max_iter=1000).fit((X - mu) / sd, v["y"])
        m = rec["models"]["FT7k5+CONS"][f"seed{s}"]
        man_ok &= np.allclose(m["coef"], lr.coef_[0]) and np.isclose(m["intercept"], lr.intercept_[0])
        e = lr.predict_proba((X - mu) / sd)[:, 1]
        man_ok &= np.isclose(rec["validation"]["FT7k5+CONS"]["val_maxf1_thresholds"][k], val_thresholds(v["y"], e)["max_f1"])
    check("declaration: per-seed LR on [logit(p clipped 1e-6), 5 consistency features], validation-standardised, "
          "LogisticRegression(max_iter=1000) = by-hand sklearn fit; thresholds = validation max-F1; .md + .json written",
          man_ok and md.exists() and js.exists() and rec["settings_check"]["differences_except_batch_questions"] == {}
          and len(rec["validation"]["FT7k5+CONS"]["val_auroc_cv5_descriptive"]["values"]) == 2 and calls == [])
    try:
        MF.main(["--write"], out, d, dF, md, js); check("declaration written once", False)
    except SystemExit as e:
        check("declaration written once", "REFUSED" in str(e))
    vraw = (d / "plus" / "consistency.json").read_bytes()
    vc = json.loads(vraw)
    bad = {**vc, "settings": {**vc["settings"], "temperature": 0.7}}
    json.dump(bad, open(d / "plus" / "consistency.json", "w"))
    try:
        MF.main([], out, d, dF, WORK / "x.md", WORK / "x.json"); check("declaration refuses validation samples with other settings (T 0.7)", False)
    except SystemExit as e:
        check("declaration refuses validation samples with other settings (T 0.7)", "REFUSED" in str(e))
    (d / "plus" / "consistency.json").write_bytes(vraw)      # restored byte for byte

    # J4: FT7k5 on the FULL first-fresh stand-in with the waiter's exact overrides; comparison runs; seal stubbed
    for run in (MF.FT_RUN, "nov_r"):
        run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs(run), "--fresh"])
    FL.main(["--dataset", "sciq", "--config", CFG, "--override", *ovs("x"), "--spec", "nov_base/plus_probes:saplma"])
    sm = json.load(open(out / MF.FT_RUN / "eval" / "sciq_fresh" / "summary.json"))
    check("J4 evaluate --fresh (FT_OV, fresh_set=fresh) on the FULL short_fresh cache: 1,000 questions into eval/sciq_fresh; "
          "seal asked for (sciq, fresh) only", sm["n_test"] == 1000 and set(calls) == {("sciq", "fresh")}
          and not (out / MF.FT_RUN / "eval" / "sciq_fresh_a17").exists())
    check("after scoring, the declaration refuses to be rewritten (FT7k5 already scored)",
          any("already scored" in b for b in MF.guards(out, dF, WORK / "y.md", WORK / "y.json")))

    # tables
    FTA.O = out.parent / "triviaqa"; FTA.SEEDS = [0, 1]
    users = {i: int(labF[i] if rng.random() < 0.9 else 1 - labF[i]) for i in idsF[:50]}
    uf = WORK / "user50.json"; json.dump({"labels": users}, open(uf, "w"))
    nov = {"13Nov R": ("t", "nov_r"), "13Nov saplma": ("l", "nov_base", "plus_probes", "saplma")}
    res = F19.main([], out, d, dF, js, WORK / "fr19.json", nov, uf, WORK / "none.json")
    tab, pr = res["table"], res["paired"]
    G = [list(csv.DictReader(open(out / MF.FT_RUN / "eval" / "sciq_fresh" / f"seed{s}_predictions.csv"))) for s in (0, 1)]
    fid = [r["id"] for r in G[0]]; yF = np.array([int(r["label"]) for r in G[0]])
    hand = []
    consF = json.load(open(dF / "plus" / "consistency.json"))["consistency"]
    for k, s in enumerate((0, 1)):
        m = rec["models"]["FT7k5+CONS"][f"seed{s}"]
        p = np.clip(np.array([float(r["p"]) for r in G[k]]), 1e-6, 1 - 1e-6)
        X = np.column_stack([np.log(p / (1 - p)), [[consF[i][f] for f in S.FEATURES] for i in fid]])
        z_ = ((X - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"]
        hand.append(roc_auc_score(yF, 1 / (1 + np.exp(-z_))))
    check("tables: FT7k5+CONS fresh AUROC = declared models applied by hand (no refit); rows FT7k5 / FT7k5+CONS / CONS / 13 Nov",
          np.isclose(tab["FT7k5+CONS"]["auroc"], np.mean(hand)) and set(tab) == {"FT7k5", "FT7k5+CONS", "CONS", "13Nov R", "13Nov saplma"})
    want_pairs = {"FT7k5+CONS - FT7k5", "CONS - FT7k5", "FT7k5+CONS - CONS", "FT7k5+CONS - 13Nov R", "FT7k5 - 13Nov R",
                  "FT7k5+CONS - 13Nov saplma", "FT7k5 - 13Nov saplma"}
    cl = res["claims"]
    check("tables: paired differences (primary, CONS, every 13 Nov row for FT7k5+CONS and FT7k5); claim = CI low of the primary > 0",
          set(pr) == want_pairs and cl["consistency_helps (95% CI of FT7k5+CONS - FT7k5 AUROC > 0)"] == (pr["FT7k5+CONS - FT7k5"]["auroc_ci95"][0] > 0)
          and set(cl["vs_paper_descriptive"]) == {"FT7k5", "FT7k5+CONS"})
    d4 = res["d4"]
    check("tables: D4 on 50 user labels (AUROC + CI per configuration; FT7k5+CONS - FT7k5 on them)",
          d4["n"] == 50 and set(d4["auroc_user_labels"]) == set(tab) and "FT7k5+CONS - FT7k5 (user labels)" in d4
          and (WORK / "fr19.md").exists())
    cv = json.load(open(d / "plus" / "consistency.json"))
    cv["consistency"][va[0]]["c_agree"] += 0.01
    json.dump(cv, open(d / "plus" / "consistency.json", "w"))
    try:
        F19.main([], out, d, dF, js, WORK / "fr19b.json", nov, uf, WORK / "none.json"); check("tables refuse changed validation inputs", False)
    except AssertionError:
        check("tables refuse changed validation inputs", True)
    try:
        F19.declared(WORK / "missing.json"); check("tables refuse without the declaration", False)
    except SystemExit as e:
        check("tables refuse without the declaration", "REFUSED" in str(e))


if __name__ == "__main__":
    main()
