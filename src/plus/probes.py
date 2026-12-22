"""TrackLGD+ baselines on our exact answers, labels, splits and seeds (validation only).

    python -m src.plus.probes --dataset sciq --config configs/experiments/plus_base.yaml
    python -m src.plus.probes --dataset truthfulqa --config ... --override dataset.split.mode=cv dataset.split.cv_fold=0

Inputs: cache/.../<dataset>/plus/{signals.json, pooled_last.npy, pooled_mean.npy} (src.plus.pool_features)
and the protocol split (src.plus.protocol: old test never loaded). Every model is fitted on TRAIN;
every choice (layer, C, k, direction) is made on VALIDATION. Methods:

  length, neg_mean_logprob, neg_min_logprob, mean_entropy, max_entropy
        one signal, mapped to a probability by a 1-feature logistic regression fitted on train
  signals_lr      logistic regression on all five signals (+ log length)
  linear_<pool>   logistic regression on one layer's pooled hidden state (pool = last | mean),
                  layer and C chosen on val (Alain & Bengio 2016-style linear probe)
  saplma          Azaria & Mitchell (2023): MLP 4096-256-128-64-1 (ReLU) on the last token's
                  hidden state; their layer set {16, 20, 24, 28, 32}, chosen on val; Adam 1e-3, bs 32;
                  epochs: early stopping on val AUROC (patience 5, max 50; SAPLMA used a fixed 5)
  sep             Semantic Entropy Probes (Kossen et al. 2024; src/plus/sep.py): linear probe on the last
                  token's state predicting best-split-binarised semantic entropy (chain 3 c_entropy,
                  lexical clusters: a reported deviation); layer and C on val. Not in the default list:
                  run with --methods sep --out-name plus_sep (needs plus/consistency.json)
  haloscope       Du et al. (NeurIPS 2024), reimplemented from the paper (their code is not run):
                  membership score = mean_j sigma_j <f - mu, v_j>^2 over the top-k singular vectors of
                  the centred UNLABELLED train embeddings (last token, one layer); layer, k and sign
                  chosen on val; stage 2 trains a 2-layer MLP on train pseudo-labels (top q of scores,
                  q = val positive rate)

Deterministic methods give identical results for the 5 seeds (std 0); they are still run per seed
so every row has the same format. Writes outputs/<llm>/<dataset>/<run>/plus_probes/summary_val.json,
val_predictions.csv and models.pt (fitted models, for the sealed final evaluation only).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from src.evaluate import length_analysis, val_thresholds
from src.plus.protocol import is_plus, plus_split
from src.train import _labels, load_signals
from src.utils.config import add_common_args, dataset_cache_dir, load_config, run_dir
from src.utils.logging_utils import get_logger, read_json, write_csv, write_json
from src.utils.metrics import binary_metrics, bootstrap_mean_auroc_ci

SIGNALS = ["log_n_answer", "mean_logprob", "min_logprob", "mean_entropy", "max_entropy"]
SINGLE = {"length": ("n_answer", 1), "neg_mean_logprob": ("mean_logprob", -1), "neg_min_logprob": ("min_logprob", -1),
          "mean_entropy": ("mean_entropy", 1), "max_entropy": ("max_entropy", 1)}
SAPLMA_LAYERS = [16, 20, 24, 28, 32]  # 1-indexed transformer blocks (SAPLMA Sec. 4)
SAPLMA_DEFAULT = list(SAPLMA_LAYERS)


def saplma_layers(n_layers: int) -> list[int]:
    """§20 (2026-11-22): SAPLMA_LAYERS for a 32-layer LLM (Mistral: unchanged) or when overridden; for another depth the
    same fractions of it, rounded (Qwen2 28 -> 14, 18, 21, 24, 28; Gemma-2 42 -> 21, 26, 32, 37, 42)."""
    if SAPLMA_LAYERS != SAPLMA_DEFAULT or n_layers == 32:
        return list(SAPLMA_LAYERS)
    return [round(x * n_layers / 32) for x in SAPLMA_DEFAULT]


def auc(y, s):
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def sig_matrix(sig, ids, names):
    X = np.array([[np.nan if sig[i].get(n) is None else float(sig[i][n]) for n in names] for i in ids], float)
    return X


def standardise(Xtr, *rest):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    f = lambda X: np.nan_to_num((X - mu) / sd, nan=0.0)
    return [f(Xtr)] + [f(X) for X in rest], (mu, sd)


class MLP(nn.Module):
    def __init__(self, d, hidden=(256, 128, 64)):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.net = nn.Sequential(*layers, nn.Linear(prev, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xva, yva, seed, hidden, dev, max_epochs=50, patience=5, lr=1e-3, bs=32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = MLP(Xtr.shape[1], hidden).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32, device=dev), torch.tensor(ytr, dtype=torch.float32, device=dev)
    Xv = torch.tensor(Xva, dtype=torch.float32, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad = -1.0, None, 0
    for _ in range(max_epochs):
        m.train()
        for idx in torch.randperm(len(Xt), generator=g).split(bs):
            idx = idx.to(dev)
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            a = auc(yva, torch.sigmoid(m(Xv)).cpu().numpy())
        if a > best:
            best, best_state, bad = a, {k: v.detach().clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        return m, torch.sigmoid(m(Xv)).cpu().numpy()


def haloscope_score(F, mu, V, S, k):
    Z = (F - mu) @ V[:, :k]                       # projections on the top-k singular vectors
    return (Z ** 2 * S[:k]).mean(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--out-name", default="plus_probes",
                    help="output folder under the run; use a new one for added methods (e.g. plus_sep) so an "
                         "existing plus_probes summary is never overwritten")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    if not is_plus(cfg):
        raise SystemExit("src.plus.probes runs only under protocol: plus (old test never loaded)")
    ddir = dataset_cache_dir(cfg)
    split = plus_split(cfg, read_json(ddir / "split.json"))
    assert not split["test"], "protocol: validation only"
    out = run_dir(cfg) / args.out_name
    if args.out_name != "plus_probes" and (out / "summary_val.json").exists():
        raise FileExistsError(f"{out}/summary_val.json exists; pick another --out-name")
    log = get_logger("probes", out / "probes.log")
    labels = _labels(cfg, ddir, None)
    sig = load_signals(ddir)
    pid = read_json(ddir / "plus" / "pooled_ids.json")["ids"]
    pos = {i: j for j, i in enumerate(pid)}
    tr, va = list(split["train"]), list(split["val"])
    ytr, yva = np.array([labels[i] for i in tr]), np.array([labels[i] for i in va])
    na_va = np.array([sig[i]["n_answer"] for i in va])
    seeds = cfg["train"]["seeds"]
    ev = cfg["eval"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"{ddir} | train {len(tr)} ({ytr.mean():.3f} pos) | val {len(va)} ({yva.mean():.3f} pos) | "
             f"fold {split.get('cv_fold')}")
    pooled = {k: np.load(ddir / "plus" / f"pooled_{k}.npy", mmap_mode="r") for k in ("last", "mean")
              if (ddir / "plus" / f"pooled_{k}.npy").exists()}   # A16 views store pooled_last only
    rows_tr, rows_va = [pos[i] for i in tr], [pos[i] for i in va]
    get = lambda pool, layer, rows: np.asarray(pooled[pool][rows, layer], dtype=np.float32)

    methods = args.methods or (list(SINGLE) + ["signals_lr", "linear_last", "linear_mean", "saplma", "haloscope"])
    preds, chosen, fitted = {}, {}, {}
    for name in methods:
        P = []
        if name in SINGLE:
            key, sgn = SINGLE[name]
            (Xt, Xv), stats = standardise(sgn * sig_matrix(sig, tr, [key]), sgn * sig_matrix(sig, va, [key]))
            lr = LogisticRegression(max_iter=1000).fit(Xt, ytr)
            P = [lr.predict_proba(Xv)[:, 1]] * len(seeds)
            fitted[name] = {"lr": lr, "stats": stats, "key": key, "sign": sgn}
        elif name == "signals_lr":
            (Xt, Xv), stats = standardise(sig_matrix(sig, tr, SIGNALS), sig_matrix(sig, va, SIGNALS))
            lr = LogisticRegression(max_iter=1000).fit(Xt, ytr)
            P = [lr.predict_proba(Xv)[:, 1]] * len(seeds)
            fitted[name] = {"lr": lr, "stats": stats, "names": SIGNALS}
        elif name.startswith("linear_"):
            pool, best = name.split("_", 1)[1], (-1.0, None)
            for layer in range(pooled[pool].shape[1]):
                (Xt, Xv), stats = standardise(get(pool, layer, rows_tr), get(pool, layer, rows_va))
                for C in (0.01, 0.1, 1.0):
                    lr = LogisticRegression(C=C, max_iter=2000).fit(Xt, ytr)
                    pv = lr.predict_proba(Xv)[:, 1]
                    a = auc(yva, pv)
                    if a > best[0]:
                        best = (a, {"layer": layer + 1, "C": C}, pv, lr, stats)
            P = [best[2]] * len(seeds)
            chosen[name] = best[1]
            fitted[name] = {"lr": best[3], "stats": best[4], **best[1], "pool": pool}
        elif name == "saplma":
            per_layer = {}
            for L1 in saplma_layers(pooled["last"].shape[1]):
                (Xt, Xv), stats = standardise(get("last", L1 - 1, rows_tr), get("last", L1 - 1, rows_va))
                runs = [train_mlp(Xt, ytr, Xv, yva, s, (256, 128, 64), dev) for s in seeds]
                per_layer[L1] = (np.mean([auc(yva, p) for _, p in runs]), runs, stats)
            L1 = max(per_layer, key=lambda k: per_layer[k][0])  # layer by MEAN val AUROC over seeds
            P = [p for _, p in per_layer[L1][1]]
            chosen[name] = {"layer": L1, "val_auroc_by_layer": {k: v[0] for k, v in per_layer.items()}}
            fitted[name] = {"layer": L1, "stats": per_layer[L1][2],
                            "state_dicts": [m.state_dict() for m, _ in per_layer[L1][1]]}
        elif name == "haloscope":
            best = (-1.0, None)
            for layer in range(pooled["last"].shape[1]):
                Ft, Fv = get("last", layer, rows_tr), get("last", layer, rows_va)
                mu = Ft.mean(0)
                _, S, Vt = np.linalg.svd(Ft - mu, full_matrices=False)   # unlabelled train only
                V = Vt[:10].T
                for k in range(1, 11):
                    sv = haloscope_score(Fv, mu, V, S, k)
                    for sgn in (1, -1):
                        a = auc(yva, sgn * sv)
                        if a > best[0]:
                            best = (a, {"layer": layer + 1, "k": k, "sign": sgn}, mu, V, S)
            c = best[1]
            Ft, Fv = get("last", c["layer"] - 1, rows_tr), get("last", c["layer"] - 1, rows_va)
            st = c["sign"] * haloscope_score(Ft, best[2], best[3], best[4], c["k"])
            q = float(yva.mean())                                   # pseudo-label share = val positive rate
            pseudo = (st >= np.quantile(st, 1 - q)).astype(int)
            (Xt, Xv), stats = standardise(Ft, Fv)
            runs = [train_mlp(Xt, pseudo, Xv, yva, s, (1024,), dev) for s in seeds]
            P = [p for _, p in runs]
            chosen[name] = {**c, "stage1_val_auroc": best[0], "pseudo_positive_share": q}
            fitted[name] = {**c, "mu": best[2], "V": best[3], "S": best[4], "stats": stats,
                            "state_dicts": [m.state_dict() for m, _ in runs]}
        elif name == "sep":
            from src.plus.sampling import load_consistency
            from src.plus.sep import fit_sep
            cons = load_consistency(ddir)
            se_tr = np.array([cons[i]["c_entropy"] for i in tr])        # label-free targets (train only)

            class _L:                                                    # lazy per-layer access
                def __init__(self, rows):
                    self.rows, self.layers = rows, range(pooled["last"].shape[1])

                def __call__(self, layer):
                    return get("last", layer, self.rows)
            best = fit_sep(_L(rows_tr), _L(rows_va), se_tr, yva, standardise=standardise, auc=auc)
            P = [best[2]] * len(seeds)
            chosen[name] = {**best[1], "deviation": "lexical-cluster semantic entropy (no NLI model)"}
            fitted[name] = {"lr": best[3], "stats": best[4], **best[1], "pool": "last"}
        else:
            raise ValueError(f"unknown method {name}")
        preds[name] = np.stack(P)
        a = [auc(yva, p) for p in P]
        log.info(f"{name:18s} val AUROC {np.mean(a):.4f} ± {np.std(a):.4f} {chosen.get(name, '')}")

    summary = {"dataset": args.dataset, "run": cfg["train"]["run_name"], "cv_fold": split.get("cv_fold"),
               "n_train": len(tr), "n_val": len(va), "val_pos_rate": float(yva.mean()), "seeds": seeds,
               "chosen_on_val": chosen, "methods": {}}
    for name, P in preds.items():
        per = []
        for p in P:
            m = binary_metrics(yva, p, ev["threshold"], ev["ece_bins"])
            thr = val_thresholds(yva, p)
            m["f1_maxf1_insample"] = float(f1_score(yva, (p >= thr["max_f1"]).astype(int), zero_division=0))
            m["length_controlled_auroc"] = length_analysis({"y": yva, "p": p, "n_answer": na_va},
                                                           {"y": yva, "p": p, "n_answer": na_va},
                                                           ev["length_bins"])["length_controlled_auroc"]
            per.append(m)
        agg = lambda k: {"mean": float(np.nanmean([m[k] for m in per])), "std": float(np.nanstd([m[k] for m in per]))}
        summary["methods"][name] = {**{f"val_{k}": agg(k) for k in ("auroc", "f1", "aupr", "f1_maxf1_insample",
                                                                    "length_controlled_auroc")},
                                    "val_auroc_ensemble": auc(yva, P.mean(0)),
                                    "val_auroc_ci95_seedmean": bootstrap_mean_auroc_ci(yva, P, ev["bootstrap"], seed=0)}
    write_json(out / "summary_val.json", summary)
    write_csv(out / "val_predictions.csv", [{"id": i, "label": int(y), **{f"{n}_seed{s}": float(preds[n][k][j])
                                             for n in preds for k, s in enumerate(seeds)}}
                                            for j, (i, y) in enumerate(zip(va, yva))])
    torch.save(fitted, out / "models.pt")
    log.info("SUMMARY " + json.dumps({n: round(v["val_auroc"]["mean"], 4) for n, v in summary["methods"].items()}))


if __name__ == "__main__":
    main()
