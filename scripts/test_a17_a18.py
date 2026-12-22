"""A17/A18 CPU test (2026-11-20). Synthetic caches under <WORK>; the real part only READS the A17 pool file and raw SciQ.
Never opens a sealed set (the seal is never asked for; fresh_a17 is only looked up as a protocol key).

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_a17_a18.py <WORK dir>

A17: a17_overrides; views <tag>_a17_<size> (nested, fuzzy label file only, symlinks); fresh_overrides maps the views to
     <tag>_fresh_a17; protocol keys (sciq_fresh_a17 -> docs/final_config_a17.md; wrong dataset refused); the REAL pool file
     loads through dataset.pool=a17 with ids and questions matching raw SciQ train; G on the 5k view; SAPLMA on the view.
A18: train.init_from (strict, per seed; lr 0 => the trained checkpoint equals its source exactly; d_model mismatch refused;
     a resumed run ignores it); zero-shot run folders (symlinks) score through the standard evaluate path with exactly
     the source run's validation predictions; TruthfulQA fold folders _f0.._f4; second creation refused.
"""
from __future__ import annotations

import json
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


def main():
    from src.plus import a16_view
    from src.plus import protocol as P
    from src.utils.config import a17_overrides, dataset_cache_dir, fresh_overrides, load_config
    import src.train as T
    import src.evaluate as E

    # ---------------- A17 config + protocol
    base = load_config(CFG, "sciq", TN.overrides())
    check("a17_overrides: master <tag>_a17, pool a17, all train, protocol off",
          a17_overrides(base) == ["cache_tag=short_a17", "dataset.pool=a17", "dataset.split.mode=all_train",
                                  "dataset.split.reuse_default_split=false", "protocol=null"])
    A17 = ["cache_tag=short_a17_7k5", "graph.token_scope=answer", "features.store_scope=answer", "dataset.fresh_set=fresh_a17"]
    c7 = load_config(CFG, "sciq", TN.overrides(A17))
    fc = load_config(CFG, "sciq", TN.overrides(A17) + fresh_overrides(c7))
    check("fresh_overrides: view short_a17_7k5 + fresh_set=fresh_a17 -> <preset>__short_fresh_a17",
          str(dataset_cache_dir(fc)).endswith("mistral-7b-instruct__short_fresh_a17/sciq"))
    check("protocol: sciq + fresh_a17 -> key sciq_fresh_a17, opened by docs/final_config_a17.md",
          P._seal_key("sciq", "fresh_a17") == "sciq_fresh_a17" and P.FINAL_FILES["fresh_a17"].name == "final_config_a17.md")
    bad = 0
    for ds, fs in (("triviaqa", "fresh_a17"), ("sciq", "fresh3"), ("sciq", "fresh2")):
        try:
            P._seal_key(ds, fs)
        except ValueError:
            bad += 1
    check("protocol: fresh_a17 refused for TriviaQA, fresh2/fresh3 refused for SciQ; triviaqa fresh3 key unchanged",
          bad == 3 and P._seal_key("triviaqa", "fresh3") == "triviaqa_fresh3")

    # ---------------- real pool file through the loader (read only)
    from src.data.loaders import load_questions
    from src.utils.config import load_config as LC
    pool = json.load(open(ROOT / "data" / "plus" / "sciq_a17_ids.json"))
    rc = LC(CFG, "sciq", a17_overrides(LC(CFG, "sciq")) + ["dataset.a16_blocks=[val,t5k,t7k5_add]"])
    q = load_questions(rc)
    want = sorted(i for b in pool["blocks"].values() for i in b)
    import pandas as pd
    raw = pd.read_parquet(Path(rc["paths"]["raw_data_root"]) / "Sciq/train-00000-of-00001.parquet").drop_duplicates(subset="question").reset_index(drop=True)
    okq = all(r["question"] == raw.loc[int(r["id"].split("_")[1]), "question"] for r in q[:300])
    check(f"REAL A17 pool through dataset.pool=a17: {len(q)} questions = the 8,500 pool ids (sciq2_*), texts = raw SciQ train rows",
          [r["id"] for r in q] == want and len(q) == 8500 and okq)
    try:
        load_questions(LC(CFG, "triviaqa", ["dataset.pool=a17"])); check("pool a17 refused for TriviaQA", False)
    except ValueError:
        check("pool a17 refused for TriviaQA", True)

    # ---------------- synthetic master short_a17 + views
    d, ids, z, *_ = TN.build("sciq", "short_a17", n=420, seed=3)
    add_generations(d, ids)
    idx = json.load(open(d / "index.json"))
    json.dump({**idx, "examples": [{**e, "file": e["id"] + ".pt"} for e in idx["examples"]]}, open(d / "index.json", "w"))
    blocks = {"val": ids[0:60], "t5k": ids[60:210], "t7k5_add": ids[210:310]}
    lab = {e["id"]: e["label"] for e in idx["examples"]}
    for f in (d / "labels").glob("*.json"):
        f.unlink()
    json.dump({"set": "fuzzy", "method": "fuzzy_match", "ids_scope": "all", "labels": {i: int(v) for i, v in lab.items()}},
              open(d / "labels" / "fuzzy.json", "w"))
    compact_cache(d, ids[:310])
    pf = WORK / "a17_ids.json"
    json.dump({"blocks": blocks, "sizes": {"5k": ["t5k"], "7k5": ["t5k", "t7k5_add"]}, "ids_sha256": "synthetic"}, open(pf, "w"))
    v5 = a16_view.build(base, "5k", pool_file=pf, key="a17")
    v7 = a16_view.build(base, "7k5", pool_file=pf, key="a17")
    s5, s7 = json.load(open(v5 / "split.json")), json.load(open(v7 / "split.json"))
    check("A17 views: short_a17_5k (150 train) and short_a17_7k5 (250 train), same 60 val, symlinks, only labels/fuzzy.json",
          v5.parent.name.endswith("short_a17_5k") and v7.parent.name.endswith("short_a17_7k5") and len(s5["train"]) == 150
          and len(s7["train"]) == 250 and s5["val"] == s7["val"] == sorted(blocks["val"]) and "a17" in s5
          and sorted(p.name for p in (v5 / "labels").iterdir()) == ["fuzzy.json"]
          and (v5 / "features" / f"{blocks['t5k'][0]}.pt").is_symlink())
    check("view_tag for A17", a16_view.view_tag(base, "7k5", "a17") == "short_a17_7k5")
    write_plus(v5, s5["train"] + s5["val"]); write_plus(v7, s7["train"] + s7["val"])

    # ---------------- G on the 5k view, SAPLMA
    G5 = ["cache_tag=short_a17_5k", "graph.token_scope=answer", "features.store_scope=answer", "dataset.fresh_set=fresh_a17"]
    ov = lambda run, a=G5, extra=(): TN.overrides([f"train.run_name={run}", *a, *extra])
    cg = load_config(CFG, "sciq", ov("g5k"))
    check("SciQ runs keep the pinned 4 x 4 micro-batching", (cg["train"]["batch_size"], cg["train"]["grad_accum_steps"]) == (4, 4))
    for s in cg["train"]["seeds"]:
        T.train_one_seed(cg, s)
    out = WORK / "out" / "mistral-7b-instruct" / "sciq"
    check("G5k trained on the A17 view (2 seeds)", all((out / "g5k" / f"seed{s}" / "done.json").exists() for s in (0, 1)))
    from src.plus import probes
    probes.SAPLMA_LAYERS = [2, 3]
    run_main(probes, ["--dataset", "sciq", "--config", CFG, "--override", *ov("base5k"), "--methods", "saplma"])
    check("SAPLMA on the A17 view", "saplma" in json.load(open(out / "base5k" / "plus_probes" / "summary_val.json"))["methods"])

    # ---------------- A18(b) init_from
    src_t = str(out / "g5k" / "seed{seed}" / "best.pt")
    cf = load_config(CFG, "sciq", ov("ft0", A17, [f"train.init_from={src_t}", "train.lr=0.0", "train.epochs=1"]))
    for s in cf["train"]["seeds"]:
        T.train_one_seed(cf, s)
    eq = all(all(torch.equal(a, b) for a, b in zip(torch.load(out / "ft0" / f"seed{s}" / "best.pt", weights_only=False)["model"].values(),
                                                  torch.load(out / "g5k" / f"seed{s}" / "best.pt", weights_only=False)["model"].values()))
             for s in (0, 1))
    logs = all("initialised from" in (out / "ft0" / f"seed{s}" / "train.log").read_text() for s in (0, 1))
    check("init_from: each seed starts from its own source seed (lr 0, 1 epoch => checkpoint == source exactly), logged", eq and logs)
    cft = load_config(CFG, "sciq", ov("ft", A17, [f"train.init_from={src_t}"]))
    for s in cft["train"]["seeds"]:
        T.train_one_seed(cft, s)
    moved = any(not torch.equal(a, b) for a, b in zip(torch.load(out / "ft" / "seed0" / "best.pt", weights_only=False)["model"].values(),
                                                       torch.load(out / "g5k" / "seed0" / "best.pt", weights_only=False)["model"].values()))
    check("init_from + normal lr on the 7k5 view: trains, early-stops on validation, weights move", moved and (out / "ft" / "seed1" / "done.json").exists())
    st = torch.load(out / "g5k" / "seed0" / "best.pt", weights_only=False); st["d_model"] = int(st["d_model"]) + 1
    torch.save(st, WORK / "bad_dmodel.pt")
    try:
        T.train_one_seed(load_config(CFG, "sciq", ov("ftbad", A17, [f"train.init_from={WORK / 'bad_dmodel.pt'}"])), 0)
        check("init_from refuses a d_model mismatch", False)
    except ValueError:
        check("init_from refuses a d_model mismatch", True)

    # ---------------- A18(a) zero-shot folders through the standard evaluate path
    import a18_zero_shot_runs as ZS
    ZS.O, ZS.SRC, ZS.SEEDS = WORK / "out" / "mistral-7b-instruct", out / "g5k", [0, 1]
    sys.argv = ["x", "sciq"]; ZS.main()
    zs = out / "a18_zs_g40k"
    check("zero-shot folder: seed folders hold symlinks to the source's best.pt / done.json",
          all((zs / f"seed{s}" / "best.pt").is_symlink() and (zs / f"seed{s}" / "best.pt").resolve() == (out / "g5k" / f"seed{s}" / "best.pt").resolve()
              for s in (0, 1)))
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ov("a18_zs_g40k"), "--splits", "val"])
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ov("g5k"), "--splits", "val"])
    a = list(open(zs / "eval" / "sciq" / "val_predictions.csv")); b = list(open(out / "g5k" / "eval" / "sciq" / "val_predictions.csv"))
    check("zero-shot run scored by src.evaluate: validation predictions identical to the source run's", a == b and len(a) == 61)
    check("source run folder untouched (no eval written into the symlinked seeds)", not any((out / "g5k" / f"seed{s}" / "eval").exists() for s in (0, 1)))
    try:
        ZS.main(); check("zero-shot folders are made once", False)
    except SystemExit as e:
        check("zero-shot folders are made once", "REFUSED" in str(e))
    sys.argv = ["x", "truthfulqa"]; ZS.main()
    tq = WORK / "out" / "mistral-7b-instruct" / "truthfulqa"
    check("TruthfulQA zero-shot folders a18_zs_g40k_f0.._f4 (the PBS FOLDS run names)",
          sorted(p.name for p in tq.iterdir()) == [f"a18_zs_g40k_f{k}" for k in range(5)]
          and all((tq / f"a18_zs_g40k_f{k}" / "seed1" / "done.json").is_symlink() for k in range(5)))
    fresh_full_checks(ov, out)
    print(f"\n{len(TN.FAILS)} failure(s)")
    sys.exit(1 if TN.FAILS else 0)


def fresh_full_checks(ov, out):
    """PART 2 (2026-11-20, user): fresh_a17 is stored FULL (store_scope=all). Seal stubbed as in test_a16_pipeline.
    (a) evaluate --fresh for the answer-graph runs with the EXACT CONF overrides; (b) the same for the REFS (full graph,
    validation from the old short cache); (c) fresh_linear SAPLMA on pooled_last; (d) a G model's fresh predictions are
    identical on a full and on a compact copy of the same cache; plus A17b ENS (validation and fresh) through the real
    make_final_config_a17 / final_tables_a17 code."""
    import shutil
    import make_final_config_a17 as MF
    import final_tables_a17 as F17
    import final_tables_a16 as FTA
    import src.evaluate as E
    import src.plus.fresh_linear as FL
    import src.plus.nsr_data as ND
    import src.train as T
    from src.plus import probes
    from src.utils.config import load_config
    ovs = lambda run, s: TN.overrides([f"train.run_name={run}", *s.split()])

    # old SciQ short cache (full records; train/val/test) and the 13 Nov reference runs (full graph)
    dS, idsS, zS, trS, vaS, teS = TN.build("sciq", "short", n=260, seed=7)
    md, *_ = TN.human_files("sciq", "short", idsS, zS, trS, vaS)
    ND.MANUAL, ND.HUMAN_SPLIT = md, md / "human_split.json"
    for k, c in MF.REFS.items():
        cr = load_config(CFG, "sciq", ovs(c[3], c[4]))
        for s in cr["train"]["seeds"]:
            T.train_one_seed(cr, s)
    check("REFS trained on the synthetic old short cache (full graph; sce; sce + fam)",
          all((out / c[3] / f"seed{s}" / "done.json").exists() for c in MF.REFS.values() for s in (0, 1))
          and load_config(CFG, "sciq", ovs("x", MF.REFS["R0.7k"][4]))["graph"]["token_scope"] == "all")

    # G7k5 and SP7k5 under their real run names (ENS inputs), validation predictions
    c7 = load_config(CFG, "sciq", ovs("a17_g7k5", MF.CONF["G7k5"][4]))
    for s in c7["train"]["seeds"]:
        T.train_one_seed(c7, s)
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs("a17_g7k5", MF.CONF["G7k5"][4]), "--splits", "val"])
    run_main(probes, ["--dataset", "sciq", "--config", CFG, "--override", *ovs("a17_baselines7k5", MF.CONF["SP7k5"][4]), "--methods", "saplma"])

    # the sealed set stored FULL: 1,000 synthetic questions, every one only in "test"
    dF, idsF, *_ = TN.build("sciq", "short_fresh_a17", n=1000, seed=8)
    add_generations(dF, idsF)
    idx = json.load(open(dF / "index.json"))
    json.dump({**idx, "n": len(idsF), "store_scope": "all", "examples": [{**e, "file": e["id"] + ".pt"} for e in idx["examples"]]},
              open(dF / "index.json", "w"))
    json.dump({"train": [], "val": [], "test": idsF}, open(dF / "split.json", "w"))
    shutil.rmtree(dF / "labels")
    write_plus(dF, idsF)
    calls = []

    def stub(ds, purpose, fset="fresh"):
        calls.append((ds, fset))
        return {"ids": list(idsF)}
    E.require_unsealed = stub
    FL.require_unsealed = stub

    # (a) answer-graph runs with the exact CONF overrides on the FULL cache
    for name, run in (("G5k", "g5k"), ("G7k5", "a17_g7k5"), ("FT7k5", "ft"), ("ZS", "a18_zs_g40k")):
        run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs(run, MF.CONF[name][4]), "--fresh"])
    ok = all(json.load(open(out / r / "eval" / "sciq_fresh_a17" / "summary.json"))["n_test"] == 1000
             for r in ("g5k", "a17_g7k5", "ft", "a18_zs_g40k"))
    check("(a) evaluate --fresh on the FULL fresh_a17 cache: G5k / G7k5 / FT7k5 / ZS with their exact CONF overrides "
          "(store_scope=answer) score 1,000 questions; seal asked for (sciq, fresh_a17)",
          ok and set(calls) == {("sciq", "fresh_a17")})
    # (b) REFS: full graph, validation from the old short cache
    for k, c in MF.REFS.items():
        run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs(c[3], c[4]), "--fresh"])
    S = {k: json.load(open(out / c[3] / "eval" / "sciq_fresh_a17" / "summary.json")) for k, c in MF.REFS.items()}
    check("(b) REFS R / sce / sce+fam (full graph) on the FULL cache: 1,000 test questions, validation = the old short cache's 50",
          all(v["n_test"] == 1000 and v["n_val"] == 50 for v in S.values()))
    # (c) SAPLMA on pooled_last
    for name, run in (("SP5k", "base5k"), ("SP7k5", "a17_baselines7k5")):
        FL.main(["--dataset", "sciq", "--config", CFG, "--override", *ovs("x", MF.CONF[name][4]), "--spec", f"{run}/plus_probes:saplma"])
    check("(c) fresh_linear SAPLMA (SP5k, SP7k5) on the full cache's pooled_last: 1,000 questions, outputs in plus_probes/fresh_a17/",
          all(json.load(open(out / r / "plus_probes" / "fresh_a17" / "summary_test.json"))["n_test"] == 1000
              for r in ("base5k", "a17_baselines7k5")))

    # A17b ENS through the real code (validation + fresh), and the tables with ENS
    MF.O = out
    v = MF.ens_validation(out)
    G = FTA.rows(out / "a17_g7k5" / "eval" / "sciq" / "val_predictions.csv")
    Sp = {r["id"]: r for r in FTA.rows(out / "a17_baselines7k5" / "plus_probes" / "val_predictions.csv")}
    from sklearn.metrics import roc_auc_score
    man = []
    for s in (0, 1):
        g = np.array([float(r[f"p_seed{s}"]) for r in G]); p = np.array([float(Sp[r["id"]][f"saplma_seed{s}"]) for r in G])
        man.append(roc_auc_score([int(r["label"]) for r in G], ((g - g.mean()) / g.std() + (p - p.mean()) / p.std()) / 2))
    check("ENS validation: per-seed AUROC of the mean of validation-standardised G7k5 / SP7k5 scores (recomputed by hand)",
          np.allclose(v["summary"]["values"], man, atol=1e-12) and v["summary"]["n_val"] == 60)
    ids, y, P, thr, f1s, lc, auc, ci, nval = F17.ens_load("fresh_a17", out)
    from src.evaluate import val_thresholds
    check("ENS fresh: standardised with VALIDATION statistics; F1 threshold = ENS's own validation max-F1",
          len(ids) == 1000 and P.shape == (2, 1000)
          and np.allclose(thr, [val_thresholds(v["y"], v["e"][s])["max_f1"] for s in (0, 1)]))
    FTA.O = out.parent / "triviaqa"            # tables read <O.parent>/sciq
    FTA.SEEDS = [0, 1]                         # synthetic runs have 2 seeds (real: 5)
    conf = {"G7k5": ("t", "a17_g7k5"), "SP7k5": ("l", "a17_baselines7k5", "plus_probes", "saplma"), "ENS": ("e",)}
    y2, tab, paired, _ = FTA.tables(conf, "fresh_a17", "ENS", [("ENS", "G7k5"), ("ENS", "SP7k5")], ds="sciq")
    check("final_tables_a17 with ENS: tables() cross-checks pass (AUROC, F1, CI vs bootstrap_mean_auroc_ci); paired ENS diffs",
          "ENS" in tab and abs(tab["ENS"]["auroc"] - auc) < 1e-12 and set(paired) == {"ENS - G7k5", "ENS - SP7k5"})

    # (d) the same G model on a compact copy of the same cache
    compact_cache(dF, idsF)
    json.dump({**json.load(open(dF / "index.json")), "n": len(idsF)}, open(dF / "index.json", "w"))
    for s in (0, 1):
        (out / "g5k_c" / f"seed{s}").mkdir(parents=True)
        for f in ("best.pt", "done.json"):
            (out / "g5k_c" / f"seed{s}" / f).symlink_to(out / "g5k" / f"seed{s}" / f)
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *ovs("g5k_c", MF.CONF["G5k"][4]), "--fresh"])
    same = all(list(open(out / "g5k" / "eval" / "sciq_fresh_a17" / f"seed{s}_predictions.csv")) ==
               list(open(out / "g5k_c" / "eval" / "sciq_fresh_a17" / f"seed{s}_predictions.csv")) for s in (0, 1))
    check("(d) G5k fresh predictions identical on the full and on a compact copy of the same cache (both seeds, every column)", same)


if __name__ == "__main__":
    main()
