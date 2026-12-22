"""§24 KILL TEST (2026-11-23; docs/beat_plan.md §24): one JOINT detector per LLM on all four datasets. VALIDATION ONLY.

    python -m src.plus.joint run --preset <P> --fold <k> [--seeds 0 1 2 3 4] [--what both|g|saplma]

JOINT  the §20 G (TrackLGD, configs/experiments/mllm.yaml, graph.token_scope=answer), reused by COMPOSITION (its modules,
       called in TrackLGD.forward's order) + a learned dataset embedding nn.Embedding(4, d_gnn), zero-initialised, added to
       every node's features after message passing and before the readout (LA2 + max pool). Zero embedding = exactly G.
Data   the union of the §20 1.2k-arm training sets of one LLM: TriviaQA 1,200 / SciQ 1,200 / HaluEval 600 (train splits of
       cache/<P>__mllm) and the TruthfulQA fold-k TRAIN part (plus_split, bleurt_diff labels); validation = the §20 val sets and
       the TruthfulQA fold-k val part. No sealed set is opened (no UNSEAL, no sealed cache; the TruthfulQA test part unused).
       Balanced sampling: each micro-batch of 4 holds one question per dataset; accumulation 4 (16 per step).
Select checkpoint / early stopping on the unweighted mean of the 4 per-dataset validation AUROCs.
Joint SAPLMA  probes.MLP (256-128-64) on one SAPLMA layer's last-token state (union-train standardised) + the dataset one-hot;
       balanced batches of 32; Adam 1e-3; early stopping (patience 5, max 50) and layer on the same mean-of-4 criterion.
Outputs outputs/<P>/joint/joint_g_f<k>/: seed<s>/{history.csv, best.pt, val_predictions.csv, done.json}, summary_val.json,
       saplma/summary_val.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

DATASETS = ["triviaqa", "sciq", "halueval", "truthfulqa"]
DS_INDEX = {d: i for i, d in enumerate(DATASETS)}
CFG = "configs/experiments/mllm.yaml"
PRESETS = ["qwen2-7b-instruct", "llama2-7b-chat", "mistral-7b-instruct"]
SEALED_MARKERS = ("_sealed", "_fresh")


# ---------------------------------------------------------------- data
def ds_cfg(preset: str, ds: str, fold: int) -> dict:
    from src.utils.config import PROJECT_ROOT, load_config
    ov = [f"llm.preset={preset}", "graph.token_scope=answer"]
    if ds == "truthfulqa":
        ov += ["dataset.split.mode=cv", f"dataset.split.cv_fold={int(fold)}"]
    return load_config(str(PROJECT_ROOT / CFG), ds, ov)


def parts(preset: str, fold: int, cache_root: Path | None = None) -> dict:
    """ds -> {dir, train, val, labels}: the §20 train / val splits (TruthfulQA: fold k), labels as §20. No test ids."""
    from src.plus.protocol import plus_split
    from src.train import _labels
    from src.utils.config import dataset_cache_dir
    from src.utils.logging_utils import read_json
    out = {}
    for ds in DATASETS:
        cfg = ds_cfg(preset, ds, fold)
        d = dataset_cache_dir(cfg)
        if cache_root is not None:
            d = Path(cache_root) / d.parent.name / d.name
        if d.parent.name != f"{preset}__mllm" or any(m in d.parent.name for m in SEALED_MARKERS):
            raise ValueError(f"{d}: §24 reads the §20 development caches <preset>__mllm only")
        sp = plus_split(cfg, read_json(d / "split.json"), ds)
        if sp["test"]:
            raise ValueError(f"{ds}: a test part reached §24")
        out[ds] = {"dir": d, "train": list(sp["train"]), "val": list(sp["val"]), "labels": _labels(cfg, d, ds), "cfg": cfg}
    return out


class JointGraphDataset(Dataset):
    """Items (dataset, id) over several caches; each item is graph_dataset's sample plus "ds" (the dataset index)."""

    def __init__(self, P: dict, part: str, datasets=DATASETS, layers=None, token_scope="answer", drop_bos=False):
        from src.data.graph_dataset import MultiplexGraphDataset
        self.items, self.sub = [], {}
        for ds in datasets:
            ids = P[ds][part]
            self.sub[ds] = MultiplexGraphDataset(P[ds]["dir"] / "features", ids, P[ds]["labels"], layers, token_scope, drop_bos)
            self.items += [(ds, j) for j in range(len(ids))]
        self.by_ds = {ds: [i for i, (d, _) in enumerate(self.items) if d == ds] for ds in datasets}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ds, j = self.items[i]
        x = self.sub[ds][j]
        x["ds"] = DS_INDEX[ds]
        return x


def collate_joint(batch):
    from src.data.graph_dataset import collate_graphs
    out = collate_graphs(batch)
    out["ds"] = torch.tensor([b["ds"] for b in batch], dtype=torch.long)
    return out


class BalancedBatchSampler(Sampler):
    """Each batch: `per` items from EVERY dataset (seeded per-dataset permutations, recycled when exhausted).
    Batches per epoch = ceil(N_union / (per * n_datasets)). The generator carries over between epochs."""

    def __init__(self, by_ds: dict, per: int, seed: int):
        self.by_ds, self.per = {k: list(v) for k, v in by_ds.items() if v}, int(per)
        self.g = np.random.default_rng(seed)
        self.n = math.ceil(sum(len(v) for v in self.by_ds.values()) / (self.per * len(self.by_ds)))
        self.queue = {k: [] for k in self.by_ds}

    def _take(self, k):
        out = []
        while len(out) < self.per:
            if not self.queue[k]:
                self.queue[k] = list(self.g.permutation(self.by_ds[k]))
            out.append(int(self.queue[k].pop()))
        return out

    def __len__(self):
        return self.n

    def __iter__(self):
        for _ in range(self.n):
            yield [i for k in self.by_ds for i in self._take(k)]


# ---------------------------------------------------------------- model
class JointG(nn.Module):
    """TrackLGD (the §20 G) + a dataset embedding added to the node features before the readout. Composition: the base
    model's own modules are called in TrackLGD.forward's order (mean_rep / side features are not used by G)."""

    def __init__(self, base, n_datasets: int = len(DATASETS)):
        super().__init__()
        if base.mean_rep != "none" or base.n_side:
            raise ValueError("JointG composes the plain G (no mean_rep, no side features)")
        self.base = base
        self.ds_emb = nn.Embedding(n_datasets, base.proj.out_features)
        nn.init.zeros_(self.ds_emb.weight)

    def forward(self, hidden, nbr_idx, nbr_w, nbr_mask, node_mask, answer_mask=None, ds=None):
        from torch.utils.checkpoint import checkpoint
        b = self.base
        x = b.proj(b.norm(hidden))
        node_f = node_mask[:, None, :, None].to(x.dtype)
        x = x * node_f
        for conv in b.convs:
            if b.grad_ckpt and self.training:
                x, _ = checkpoint(conv, x, nbr_idx, nbr_w, nbr_mask, node_mask, b.inter_w, use_reentrant=False)
            else:
                x, _ = conv(x, nbr_idx, nbr_w, nbr_mask, node_mask, b.inter_w)
        x = x + self.ds_emb(ds).to(x.dtype)[:, None, None, :] * node_f        # §24: the dataset embedding
        B, L, N, Fd = x.shape
        ro = node_mask
        if b.readout_scope == "answer":
            ro = answer_mask & node_mask
            ro = torch.where(ro.any(-1, keepdim=True), ro, node_mask)
        m = ro[:, None, :].expand(B, L, N)
        if b.use_la2:
            omega, beta = b.la2(x, ro)
        else:
            omega = m.float() / m.float().sum((1, 2), keepdim=True)
            beta = omega.sum(-1)
        weighted = (omega.unsqueeze(-1).to(x.dtype) * x).sum((1, 2))
        maxpool = x.masked_fill(~m.unsqueeze(-1), torch.finfo(x.dtype).min).amax((1, 2))
        hid = b.classifier[:-1](torch.cat([weighted, maxpool], dim=-1))
        return {"logits": b.classifier[-1](hid).float(), "omega": omega, "beta": beta, "hidden": hid}


def fwd(model, b):
    if b["hidden"].device.type != "cuda" and b["hidden"].dtype != torch.float32:
        b = {**b, "hidden": b["hidden"].float()}     # CPU (tests): no bf16 autocast; on the GPU autocast handles bf16 as in src.train
    return model(b["hidden"], b["nbr_idx"], b["nbr_w"], b["nbr_mask"], b["node_mask"], answer_mask=b.get("answer_mask"), ds=b["ds"])


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


@torch.no_grad()
def predict(model, loader, dev, bf16):
    from src.train import to_device
    model.eval()
    ids, ys, ps = [], [], []
    for batch in loader:
        b = to_device(batch, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            out = fwd(model, b)
        ps.append(torch.softmax(out["logits"].float(), -1)[:, 1].cpu()); ys.append(batch["label"]); ids += batch["ids"]
    p = torch.cat(ps).numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError("non-finite validation predictions")
    return ids, torch.cat(ys).numpy(), p


def run_dir(preset: str, fold: int, root: Path | None = None) -> Path:
    from src.utils.config import PROJECT_ROOT
    return Path(root or PROJECT_ROOT / "outputs") / preset / "joint" / f"joint_g_f{int(fold)}"


def train_seed(preset: str, fold: int, seed: int, P: dict | None = None, out_root: Path | None = None,
               max_epochs: int | None = None, log=print) -> dict:
    from src.models.tracklgd import TrackLGD, classification_loss, tracklgd_loss
    from src.train import to_device
    from src.utils.checkpoint import load_checkpoint, save_checkpoint
    from src.utils.seed import seed_everything, worker_init_fn
    out = run_dir(preset, fold, out_root) / f"seed{seed}"
    if (out / "done.json").exists():
        log(f"{out}: done, skipped")
        return json.loads((out / "done.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for f in ("history.csv",):
        (out / f).unlink(missing_ok=True)                       # an interrupted seed restarts from scratch
    P = P or parts(preset, fold)
    cfg = P["sciq"]["cfg"]                                      # the pinned 4 x 4 batch; every other setting is shared
    t, g = cfg["train"], cfg["graph"]
    seed_everything(seed, t["deterministic"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = t["bf16"] and dev.type == "cuda"
    tr = JointGraphDataset(P, "train", layers=g["layers"], token_scope=g["token_scope"], drop_bos=g["drop_bos"])
    bs = BalancedBatchSampler(tr.by_ds, 1, seed)               # 1 per dataset = micro-batch of 4 (= train.batch_size)
    assert len(DATASETS) == t["batch_size"]
    nw = int(t["num_workers"])
    tl = DataLoader(tr, batch_sampler=bs, num_workers=nw, collate_fn=collate_joint, worker_init_fn=worker_init_fn,
                    pin_memory=dev.type == "cuda", persistent_workers=nw > 0)
    vls = {ds: DataLoader(JointGraphDataset(P, "val", [ds], g["layers"], g["token_scope"], g["drop_bos"]), batch_size=t["batch_size"],
                          shuffle=False, num_workers=nw, collate_fn=collate_joint, persistent_workers=nw > 0) for ds in DATASETS}
    d_model = next(iter(vls["sciq"]))["hidden"].shape[-1]
    model = JointG(TrackLGD.from_config(cfg, d_model)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=t["lr_factor"], patience=t["lr_patience"])
    ce_fn = lambda lg, y: classification_loss(lg, y, "ce")
    accum, nb_ep = max(1, int(t["grad_accum_steps"])), len(bs)
    best, bad, hist = -float("inf"), 0, []
    for epoch in range(int(max_epochs or t["epochs"])):
        model.train(); t0, tot = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(tl):
            b = to_device(batch, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                o = fwd(model, b)
            loss, ce, ent = tracklgd_loss(o, b["label"], t["entropy_lambda"], t["entropy_eps"], t.get("entropy_norm", "none"),
                                          b["node_mask"], ce_fn=ce_fn)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, step {step}")
            gs = min(accum, nb_ep - (step // accum) * accum)    # micro-batches in this accumulation group
            (loss / gs).backward()
            if (step + 1) % accum == 0 or step + 1 == nb_ep:
                opt.step(); opt.zero_grad(set_to_none=True)
            tot += loss.item()
        va = {ds: auc(*predict(model, vl, dev, bf16)[1:]) for ds, vl in vls.items()}
        score = float(np.mean(list(va.values())))
        score = -1.0 if not np.isfinite(score) else score
        sched.step(score)
        improved = score > best
        if improved:
            best, bad = score, 0
            save_checkpoint(out / "best.pt", model=model.state_dict(), epoch=epoch, best=best, d_model=d_model)
        else:
            bad += 1
        row = {"epoch": epoch, "loss": tot / nb_ep, **{f"val_auroc_{k}": v for k, v in va.items()}, "val_mean4": score,
               "lr": opt.param_groups[0]["lr"], "time_s": round(time.time() - t0, 1)}
        hist.append(row)
        with open(out / "history.csv", "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row)); (w.writeheader() if epoch == 0 else None); w.writerow(row)
        log(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()) + (" *" if improved else ""))
        if bad >= t["early_stop_patience"]:
            log(f"early stopping at epoch {epoch}")
            break
    st = load_checkpoint(out / "best.pt", map_location=dev, restore_rng=False)
    model.load_state_dict(st["model"])
    res, rows = {}, []
    for ds, vl in vls.items():
        ids, y, p = predict(model, vl, dev, bf16)
        res[ds] = {"val_auroc": auc(y, p), "n_val": len(ids)}
        rows += [{"dataset": ds, "id": i, "label": int(a), "p": float(b_)} for i, a, b_ in zip(ids, y, p)]
    with open(out / "val_predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "id", "label", "p"]); w.writeheader(); w.writerows(rows)
    done = {"seed": seed, "best_epoch": st["epoch"], "best_mean4": best, "val": res}
    (out / "done.json").write_text(json.dumps(done, indent=1))
    return done


def summarise(rows: dict, seeds: list[int]) -> dict:
    """rows: seed -> {ds: {val_auroc, n_val}} -> per dataset mean / std / values over seeds."""
    out = {}
    for ds in DATASETS:
        v = [rows[s][ds]["val_auroc"] for s in seeds]
        out[ds] = {"val_auroc": {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": v}, "n_val": rows[seeds[0]][ds]["n_val"]}
    return out


# ---------------------------------------------------------------- joint SAPLMA
def saplma_data(P: dict, layer0: int):
    """(Xtr, ytr, dtr, {ds: (Xva, yva)}): last-token state at 0-based layer, union-train standardised, + dataset one-hot."""
    from src.plus.probes import standardise
    from src.utils.logging_utils import read_json
    X, Y, D = {}, {}, {}
    for ds in DATASETS:
        pid = read_json(P[ds]["dir"] / "plus" / "pooled_ids.json")["ids"]
        pos = {i: j for j, i in enumerate(pid)}
        arr = np.load(P[ds]["dir"] / "plus" / "pooled_last.npy", mmap_mode="r")
        for part in ("train", "val"):
            ids = P[ds][part]
            X[(ds, part)] = np.asarray(arr[[pos[i] for i in ids], layer0], dtype=np.float32)
            Y[(ds, part)] = np.array([int(P[ds]["labels"][i]) for i in ids])
    Xtr = np.concatenate([X[(ds, "train")] for ds in DATASETS])
    std, _ = standardise(Xtr, *[X[(ds, "val")] for ds in DATASETS])
    oh = lambda ds, n: np.tile(np.eye(len(DATASETS), dtype=np.float32)[DS_INDEX[ds]], (n, 1))
    dtr = np.concatenate([np.full(len(Y[(ds, "train")]), DS_INDEX[ds]) for ds in DATASETS])
    Xtr = np.concatenate([std[0], np.concatenate([oh(ds, len(Y[(ds, "train")])) for ds in DATASETS])], 1)
    ytr = np.concatenate([Y[(ds, "train")] for ds in DATASETS])
    va = {ds: (np.concatenate([std[1 + k], oh(ds, len(Y[(ds, "val")]))], 1), Y[(ds, "val")]) for k, ds in enumerate(DATASETS)}
    return Xtr, ytr, dtr, va


def train_saplma(Xtr, ytr, dtr, va, seed, dev, max_epochs=50, patience=5, lr=1e-3, per=8):
    from src.plus.probes import MLP
    torch.manual_seed(seed); np.random.seed(seed)
    m = MLP(Xtr.shape[1], (256, 128, 64)).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(ytr, dtype=torch.float32, device=dev)
    Xv = {ds: torch.tensor(x, device=dev) for ds, (x, _) in va.items()}
    bs = BalancedBatchSampler({ds: list(np.where(dtr == DS_INDEX[ds])[0]) for ds in DATASETS}, per, seed)
    best, state, bad = -1.0, None, 0

    def evaluate():
        m.eval()
        with torch.no_grad():
            p = {ds: torch.sigmoid(m(Xv[ds])).cpu().numpy() for ds in va}
        return float(np.mean([auc(va[ds][1], p[ds]) for ds in va])), p
    for _ in range(max_epochs):
        m.train()
        for idx in bs:
            idx = torch.tensor(idx, device=dev)
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        a, _ = evaluate()
        if a > best:
            best, state, bad = a, {k: v.detach().clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state)
    return evaluate()


def run_saplma(preset: str, fold: int, seeds: list[int], P: dict | None = None, out_root: Path | None = None, log=print) -> dict:
    from src.plus.probes import saplma_layers
    out = run_dir(preset, fold, out_root) / "saplma"
    if (out / "summary_val.json").exists():
        return json.loads((out / "summary_val.json").read_text())
    P = P or parts(preset, fold)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nl = int(np.load(P["sciq"]["dir"] / "plus" / "pooled_last.npy", mmap_mode="r").shape[1])
    per_layer = {}
    for L1 in saplma_layers(nl):
        Xtr, ytr, dtr, va = saplma_data(P, L1 - 1)
        runs = [train_saplma(Xtr, ytr, dtr, va, s, dev) for s in seeds]
        per_layer[L1] = (float(np.mean([r[0] for r in runs])), runs, va)
        log(f"joint SAPLMA layer {L1}: mean-of-4 val AUROC {per_layer[L1][0]:.4f}")
    L1 = max(per_layer, key=lambda k: per_layer[k][0])
    _, runs, va = per_layer[L1]
    rows = {s: {ds: {"val_auroc": auc(va[ds][1], r[1][ds]), "n_val": len(va[ds][1])} for ds in DATASETS} for s, r in zip(seeds, runs)}
    summ = {"preset": preset, "fold": fold, "method": "joint SAPLMA", "layer": L1,
            "mean4_by_layer": {k: v[0] for k, v in per_layer.items()}, "seeds": seeds, "datasets": summarise(rows, seeds)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary_val.json").write_text(json.dumps(summ, indent=1))
    return summ


def run(preset: str, fold: int, seeds: list[int], what: str = "both", out_root: Path | None = None, log=print) -> None:
    P = parts(preset, fold)
    log(f"§24 joint: {preset} fold {fold}: " + ", ".join(f"{ds} train {len(P[ds]['train'])} val {len(P[ds]['val'])}" for ds in DATASETS))
    rd = run_dir(preset, fold, out_root)
    if what in ("both", "g") and not (rd / "summary_val.json").exists():
        rows = {s: train_seed(preset, fold, s, P, out_root, log=log)["val"] for s in seeds}
        (rd / "summary_val.json").write_text(json.dumps({"preset": preset, "fold": fold, "method": "JOINT", "seeds": seeds,
                                                          "datasets": summarise(rows, seeds)}, indent=1))
    if what in ("both", "saplma"):
        run_saplma(preset, fold, seeds, P, out_root, log=log)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run"])
    ap.add_argument("--preset", required=True, choices=PRESETS)
    ap.add_argument("--fold", type=int, required=True, choices=range(5))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--what", default="both", choices=["both", "g", "saplma"])
    a = ap.parse_args(argv)
    run(a.preset, a.fold, a.seeds, a.what, log=lambda s: print(time.strftime("%F %T"), s, flush=True))


if __name__ == "__main__":
    main()
