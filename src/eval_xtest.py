"""Step 5 (GPU): score a FINISHED run on an extra held-out test pool without caching features.

    python -m src.eval_xtest --dataset sciq --config configs/experiments/short.yaml

Why: the paper's split leaves ~150 test questions, so test AUROC has a 95% CI of about +-0.05.
Training (700) and validation (150) stay exactly as in the paper; this adds up to 1,000 more
test questions that the main pool never used (src/data/loaders.py, dataset.pool=extra_test).
Their answers and labels are produced by the PBS stage `xtest_gen` with the SAME generation and
labeling settings as the run. Features (17 GB per 1,000 questions on our disk) are computed on
the fly in chunks and discarded, so nothing large is written.

Thresholds, calibrators and length bins are fitted on the run's validation split, as in
src/evaluate.py. Run it once per final configuration, like eval_test.

Writes outputs/<llm>/<dataset>/<run>/eval/<dataset>/summary_xtest.json, seed<k>_xtest_predictions.csv.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.data.graph_dataset import collate_graphs, graph_item
from src.evaluate import length_analysis, val_thresholds
from src.features.extract import build_sequences, forward_features
from src.features.llm import load_llm
from src.models.tracklgd import TrackLGD
from src.train import build_loaders, predict, to_device
from src.utils.checkpoint import load_checkpoint
from src.utils.config import (add_common_args, dataset_cache_dir, label_set_file, load_config, run_dir,
                              xtest_overrides)
from src.utils.logging_utils import get_logger, read_json, write_csv, write_json
from src.utils.metrics import binary_metrics, bootstrap_auroc_ci, bootstrap_mean_auroc_ci


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    if cfg.get("protocol") == "plus":
        raise SystemExit("protocol: plus forbids the reproduction's extra test pools (already scored)")
    xcfg = load_config(args.config, args.dataset, list(args.override or []) + xtest_overrides(cfg))
    ev, g = cfg["eval"], cfg["graph"]
    base = run_dir(cfg)
    out = base / "eval" / args.dataset
    log = get_logger("eval_xtest", out / "eval_xtest.log")
    seeds = cfg["train"]["seeds"]
    missing = [s for s in seeds if not (run_dir(cfg, s) / "done.json").exists()]
    if missing:
        raise FileNotFoundError(f"seeds {missing} not finished under {base}; all {len(seeds)} are required")

    xdir = dataset_cache_dir(xcfg)
    gpath = xdir / "generations.jsonl"
    if not gpath.exists():
        raise FileNotFoundError(f"{gpath} missing: run the xtest_gen stage first")
    with open(gpath, encoding="utf-8") as f:
        rows = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    lfile = label_set_file(xcfg)
    labels = ({k: int(v) for k, v in read_json(lfile)["labels"].items()} if lfile is not None
              else {i: int(r["label"]) for i, r in rows.items()})
    examples = [{**rows[i], "label": labels[i]} for i in sorted(rows)]
    if not examples:
        raise ValueError(f"no extra test questions for {args.dataset} (TruthfulQA has none: all 817 are used)")
    log.info(f"run {base} | extra test pool {xdir} | {len(examples)} questions | "
             f"pos rate {np.mean([e['label'] for e in examples]):.3f} | labels {lfile or 'generation'}")

    dev = torch.device("cuda")
    bf16 = cfg["train"]["bf16"]
    models, vals = {}, {}
    val_loader = build_loaders(cfg, shuffle_train=False)["val"]
    for s in seeds:
        st = load_checkpoint(run_dir(cfg, s) / "best.pt", map_location=dev, restore_rng=False)
        m = TrackLGD.from_config(cfg, st["d_model"]).to(dev)
        m.load_state_dict(st["model"])
        m.eval()
        models[s] = m
        vals[s] = predict(m, val_loader, dev, bf16)

    llm, tok = load_llm(xcfg)
    seqs = build_sequences(tok, xcfg, examples)
    preds = {s: [] for s in seeds}
    ys, ids, n_ans = [], [], []
    bs, t0 = cfg["features"]["batch_size"], time.time()
    for c in range(0, len(seqs), bs):
        chunk = seqs[c:c + bs]
        recs = forward_features(llm, tok, xcfg, chunk)
        items = [graph_item(r, e["id"], e["label"], g["layers"], g["token_scope"], g["drop_bos"])
                 for (e, _, _), r in zip(chunk, recs)]
        batch = collate_graphs(items)
        b = to_device(batch, dev)
        with torch.no_grad():
            for s, m in models.items():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                    o = m(b["hidden"], b["nbr_idx"], b["nbr_w"], b["nbr_mask"], b["node_mask"])
                preds[s].append(torch.softmax(o["logits"].float(), -1)[:, 1].cpu())
        ys.append(batch["label"]); ids += batch["ids"]; n_ans.append(batch["n_answer"])
        del recs, items, batch, b
        if (c // bs) % 10 == 0:
            log.info(f"  {min(c + bs, len(seqs))}/{len(seqs)} scored ({time.time() - t0:.0f}s)")
    y = torch.cat(ys).numpy()
    na = torch.cat(n_ans).numpy()
    P = np.stack([torch.cat(preds[s]).numpy() for s in seeds])          # [seeds, n]

    rows_out = []
    for k, s in enumerate(seeds):
        test = {"y": y, "p": P[k], "n_answer": na}
        thr = val_thresholds(vals[s]["y"], vals[s]["p"])
        mtr = binary_metrics(y, P[k], ev["threshold"], ev["ece_bins"])
        mtr["auroc_ci95"] = bootstrap_auroc_ci(y, P[k], ev["bootstrap"], seed=s)
        mtr["f1_valthr_maxf1"] = float(f1_score(y, (P[k] >= thr["max_f1"]).astype(int), zero_division=0))
        rows_out.append({"seed": s, "xtest": mtr, "length": length_analysis(vals[s], test, ev["length_bins"])})
        write_csv(out / f"seed{s}_xtest_predictions.csv",
                  [{"id": i, "label": int(a), "p": float(p), "n_answer": int(n)} for i, a, p, n in zip(ids, y, P[k], na)])
        log.info(f"seed {s}: xtest AUROC {mtr['auroc']:.4f} CI95 {mtr['auroc_ci95']}")

    def agg(get):
        v = np.array([get(r) for r in rows_out], dtype=float)
        return {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "values": v.tolist()}

    summary = {"llm": cfg["llm"]["repo_id"], "experiment": cfg["train"]["run_name"], "cache_tag": cfg.get("cache_tag"),
               "label_set": (cfg.get("labels") or {}).get("set"), "xtest_cache": str(xdir), "seeds": seeds,
               "n_xtest": int(len(y)), "xtest_pos_rate": float(y.mean()),
               "xtest_auroc": agg(lambda r: r["xtest"]["auroc"]),
               "xtest_auroc_ci95_seedmean": bootstrap_mean_auroc_ci(y, P, ev["bootstrap"], seed=0),
               "xtest_f1_valthr_maxf1": agg(lambda r: r["xtest"]["f1_valthr_maxf1"]),
               "xtest_accuracy": agg(lambda r: r["xtest"]["accuracy"]),
               "xtest_length_only_auroc": rows_out[0]["length"]["length_only_auroc"],
               "xtest_length_controlled_auroc": agg(lambda r: r["length"]["length_controlled_auroc"])}
    write_json(out / "summary_xtest.json", summary)
    log.info("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "seeds"}))


if __name__ == "__main__":
    main()
