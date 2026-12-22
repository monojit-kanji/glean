"""CPU test of the sealed-test pipeline (Step 5) on SYNTHETIC caches. No real cache, output, docs or seal
file is read or written: every path points to WORK, and protocol.require_unsealed is replaced by a stub
in each module that calls it (the real access log must stay unchanged; checked at the end).

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_fresh_pipeline.py <WORK dir>

Covers: utils.config.fresh_overrides; loaders dataset.pool=fresh (sealed order, missing ids, HaluEval label
counts, TruthfulQA refused); evaluate --fresh (TrackLGD checkpoints, test = the fresh pool, run once);
plus.fresh_linear (probes, SEP and nsr_linear models reloaded, validation reproduced BEFORE the seal is
opened, refusal on a mismatch and on a second run, test predictions = direct recomputation).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_nsr_pipeline as TN  # noqa: E402  (synthetic cache builder; WORK = sys.argv[1])

WORK, ROOT = TN.WORK, TN.ROOT
check, FAILS = TN.check, TN.FAILS
CFG = str(ROOT / "configs" / "experiments" / "plus_base.yaml")
ACCESS_LOG = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"


def run_main(mod, argv):
    old = sys.argv
    sys.argv = ["x", *argv]
    try:
        return mod.main()
    finally:
        sys.argv = old


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(4)
    log_before = ACCESS_LOG.read_bytes() if ACCESS_LOG.exists() else None
    from src.utils.config import dataset_cache_dir, fresh_overrides, load_config

    # ---------------- fresh_overrides (config only, no data)
    cfg = load_config(str(ROOT / "configs" / "experiments" / "plus_short.yaml"), "sciq")
    fo = fresh_overrides(cfg)
    fcfg = load_config(str(ROOT / "configs" / "experiments" / "plus_short.yaml"), "sciq", fo)
    check("fresh_overrides: cache <preset>__short_fresh, pool fresh, all_test, protocol off",
          str(dataset_cache_dir(fcfg)).endswith("mistral-7b-instruct__short_fresh/sciq") and fcfg["dataset"]["pool"] == "fresh"
          and fcfg["dataset"]["split"]["mode"] == "all_test" and fcfg.get("protocol") is None, str(fo))
    h = load_config(CFG, "halueval")
    check("fresh_overrides: HaluEval (no cache tag) -> cache_tag=fresh", fresh_overrides(h)[0] == "cache_tag=fresh"
          if not h.get("cache_tag") else fresh_overrides(h)[0] == f"cache_tag={h['cache_tag']}_fresh")
    try:
        fresh_overrides(load_config(CFG, "truthfulqa")); check("fresh_overrides refuses TruthfulQA", False)
    except ValueError:
        check("fresh_overrides refuses TruthfulQA", True)
    # the sampling stage's fresh folder is the same folder
    import src.plus.sampling as SM
    SM.require_unsealed = lambda ds, purpose, *a: {"ids": []}
    check("sampling --pool fresh uses the same cache folder", SM.pool_dir(cfg, "fresh") == dataset_cache_dir(fcfg))

    # ---------------- loaders, dataset.pool=fresh (stubbed seal and raw loader)
    import src.data.loaders as LD
    import src.plus.protocol as PR
    real_req, real_loader = PR.require_unsealed, LD.LOADERS["triviaqa"]
    calls = []
    PR.require_unsealed = lambda ds, purpose, *a: (calls.append(ds), {"ids": ["t3", "t1", "t2"]})[1]
    LD.LOADERS["triviaqa"] = lambda root, cfg: [{"id": f"t{i}", "question": f"q{i}", "provided_label": None} for i in range(6)]
    tq = load_config(None, "triviaqa", ["dataset.pool=fresh"])
    out = LD.load_questions(tq)
    check("pool=fresh: exactly the sealed ids, in sealed order, seal opened", [r["id"] for r in out] == ["t3", "t1", "t2"]
          and calls == ["triviaqa"])
    PR.require_unsealed = lambda ds, purpose, *a: {"ids": ["t1", "t9"]}
    try:
        LD.load_questions(tq); check("pool=fresh: a sealed id missing from the raw data stops the run", False)
    except ValueError:
        check("pool=fresh: a sealed id missing from the raw data stops the run", True)
    real_h = LD.LOADERS["halueval"]
    PR.require_unsealed = lambda ds, purpose, *a: {"ids": ["h0", "h1"], "provided_label_counts": {"hallucinated": 1, "right": 1}}
    LD.LOADERS["halueval"] = lambda root, cfg: [{"id": "h0", "provided_label": 1}, {"id": "h1", "provided_label": 1}]
    try:
        LD.load_questions(load_config(None, "halueval", ["dataset.pool=fresh"]))
        check("pool=fresh: HaluEval provided labels must match the sealed counts", False)
    except ValueError:
        check("pool=fresh: HaluEval provided labels must match the sealed counts", True)
    try:
        LD.load_questions(load_config(None, "truthfulqa", ["dataset.pool=fresh"])); check("pool=fresh refuses TruthfulQA", False)
    except ValueError:
        check("pool=fresh refuses TruthfulQA", True)
    PR.require_unsealed, LD.LOADERS["triviaqa"], LD.LOADERS["halueval"] = real_req, real_loader, real_h

    # ---------------- synthetic development cache + models (probes, SEP, nsr_linear, TrackLGD)
    import src.plus.nsr_data as ND
    d, ids, z, tr, va, te = TN.build("sciq", "hs", n=400)
    md, anchor, ev = TN.human_files("sciq", "hs", ids, z, tr, va)
    ND.MANUAL, ND.HUMAN_SPLIT = md, md / "human_split.json"
    ov = TN.overrides(["train.run_name=base"])
    from src.plus import nsr_linear, probes
    probes.SAPLMA_LAYERS = [2, 3, 4]          # the synthetic cache has 4 layers (real: 16, 20, 24, 28, 32)
    run_main(probes, ["--dataset", "sciq", "--config", CFG, "--override", *ov, "--methods",
                      "signals_lr", "linear_last", "linear_mean", "saplma", "haloscope"])
    run_main(probes, ["--dataset", "sciq", "--config", CFG, "--override", *ov, "--methods", "sep", "--out-name", "plus_sep"])
    nsr_linear.main(["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(["train.run_name=nsr"]),
                     "--variants", "fam", "bce", "--epochs", "20"])
    import src.train as T
    tcfg = load_config(CFG, "sciq", TN.overrides(["train.run_name=tlgd"]))
    for s in tcfg["train"]["seeds"]:
        T.train_one_seed(tcfg, s)

    # ---------------- synthetic fresh pool: its own cache <preset>__hs_fresh, every id in "test". Built by the
    # same generator (same planted directions) and restricted to the dev cache's held-out ids, which no model
    # saw in training or validation.
    fd, *_ = TN.build("sciq", "hs_fresh", n=400, seed=0)
    fids = list(te)
    keep = set(fids)
    for p in (fd / "features").glob("*.pt"):
        if p.stem not in keep:
            p.unlink()
    idx = json.load(open(fd / "index.json"))
    idx["examples"] = [e for e in idx["examples"] if e["id"] in keep]
    json.dump(idx, open(fd / "index.json", "w"))
    json.dump({"train": [], "val": [], "test": fids}, open(fd / "split.json", "w"))
    shutil.rmtree(fd / "labels")
    seal = {"ids": list(fids)}
    events = []

    def stub(ds, purpose, *a):
        events.append(("unseal", purpose))
        return seal

    # ---------------- evaluate --fresh
    import src.evaluate as E
    E.require_unsealed = stub
    run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(["train.run_name=tlgd"]), "--fresh"])
    sf = WORK / "out" / "mistral-7b-instruct" / "sciq" / "tlgd" / "eval" / "sciq_fresh" / "summary.json"
    s = json.load(open(sf)) if sf.exists() else {}
    check("evaluate --fresh: summary in eval/sciq_fresh, n_test = fresh pool, test_pool recorded",
          s.get("n_test") == len(fids) and "fresh" in s.get("test_pool", ""), f"n_test {s.get('n_test')}, AUROC "
          f"{s.get('test_auroc', {}).get('mean')}")
    check("evaluate --fresh: length-controlled AUROC and seed-mean CI present",
          "length_controlled_auroc" in s and len(s.get("test_auroc_ci95_seedmean", [])) == 2)
    try:
        run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(["train.run_name=tlgd"]), "--fresh"])
        check("evaluate --fresh refuses a second test", False)
    except FileExistsError:
        check("evaluate --fresh refuses a second test", True)
    seal["ids"] = fids[:-1]
    try:
        run_main(E, ["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(["train.run_name=tlgd2"]), "--fresh"])
        check("evaluate --fresh: cache must hold exactly the sealed ids", False)
    except (ValueError, FileNotFoundError) as e:
        check("evaluate --fresh: cache must hold exactly the sealed ids", isinstance(e, ValueError), type(e).__name__)
    seal["ids"] = list(fids)

    # ---------------- fresh_linear
    import src.plus.fresh_linear as FL
    real_check = FL.check_val

    def wrapped_check(*a):
        events.append(("valcheck", a[0]))
        return real_check(*a)
    FL.check_val, FL.require_unsealed = wrapped_check, stub
    specs = ["base/plus_probes=signals_lr+linear_last+linear_mean+saplma+haloscope", "base/plus_sep=sep", "nsr/nsr_linear=fam+bce"]
    # (a) a corrupted validation file must stop the run BEFORE the seal is opened
    vp = WORK / "out" / "mistral-7b-instruct" / "sciq" / "nsr" / "nsr_linear" / "val_predictions.csv"
    good = vp.read_text()
    rows = list(csv.DictReader(open(vp)))
    rows[0]["fam_seed0"] = str(float(rows[0]["fam_seed0"]) + 0.01)
    with open(vp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    events.clear()
    try:
        FL.main(["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(), "--spec", *specs])
        check("fresh_linear: a validation mismatch stops the run", False)
    except RuntimeError:
        check("fresh_linear: a validation mismatch stops the run, seal NOT opened", not any(e[0] == "unseal" for e in events))
    vp.write_text(good)
    # (b) the real run
    events.clear()
    FL.main(["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(), "--spec", *specs])
    kinds = [e[0] for e in events]
    check("fresh_linear: every method's validation reproduced before the seal is opened",
          "unseal" in kinds and kinds.index("unseal") == 8 and kinds.count("valcheck") == 8, str(kinds))
    base = WORK / "out" / "mistral-7b-instruct" / "sciq"
    S = {f: json.load(open(base / f / "fresh" / "summary_test.json")) for f in ("base/plus_probes", "base/plus_sep", "nsr/nsr_linear")}
    ok = all(S[f]["n_test"] == len(fids) for f in S) and set(S["base/plus_probes"]["methods"]) == \
        {"signals_lr", "linear_last", "linear_mean", "saplma", "haloscope"}
    check("fresh_linear: one summary per folder, all requested methods, n_test = fresh pool", ok)
    a = {f"{f}:{m}": round(v["test_auroc"]["mean"], 3) for f in S for m, v in S[f]["methods"].items()}
    check("fresh_linear: state-based detectors find the planted signal on the fresh pool (AUROC > 0.75)",
          all(a[k] > 0.75 for k in a if any(t in k for t in ("linear_mean", "saplma", "fam", "bce"))), str(a))
    # test predictions = direct recomputation from models.pt on the fresh cache
    src_f = FL.Source(fd, need_cons=True)
    saved = torch.load(base / "nsr" / "nsr_linear" / "models.pt", weights_only=False)
    P = FL.score_nsr("fam", saved, "sciq", src_f, fids)
    tp = list(csv.DictReader(open(base / "nsr" / "nsr_linear" / "fresh" / "test_predictions.csv")))
    check("fresh_linear: saved test predictions = recomputation", np.allclose(P[0], [float(r["fam_seed0"]) for r in tp], atol=1e-6))
    m = S["nsr/nsr_linear"]["methods"]["fam"]
    check("fresh_linear: F1 at the val threshold, length-controlled AUROC, seed-mean CI reported",
          all(k in m for k in ("test_f1_valthr_maxf1", "test_length_controlled_auroc", "test_auroc_ci95_seedmean")))
    try:
        FL.main(["--dataset", "sciq", "--config", CFG, "--override", *TN.overrides(), "--spec", specs[2]])
        check("fresh_linear refuses a second test", False)
    except FileExistsError:
        check("fresh_linear refuses a second test", True)

    log_after = ACCESS_LOG.read_bytes() if ACCESS_LOG.exists() else None
    check("the real fresh-test access log is unchanged (no real seal opened)", log_before == log_after)
    print(f"\n{len(FAILS)} failure(s)" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
