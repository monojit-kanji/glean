"""Step 4 (GPU): train the TrackLGD probe on cached features.

    python -m src.train --dataset triviaqa [--config extra.yaml] [--seed 0] [--override k=v ...]

Without --seed every seed in train.seeds is trained in turn (paper: five independent runs).
Each seed writes to outputs/<llm>/<dataset>/<run_name>/seed<k>/:
    train.log  history.csv  last.pt  best.pt  metrics.json  done.json
A killed job resumes from last.pt; finished seeds (done.json) are skipped.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch initialises CUDA

import argparse
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from src.data.graph_dataset import MultiplexGraphDataset, collate_graphs
from src.models.tracklgd import TrackLGD, classification_loss, tracklgd_loss
from src.plus.protocol import check_pinned, extra_train_ids, is_plus, plus_split, side_feature_names
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import (PROJECT_ROOT, add_common_args, config_hash, dataset_cache_dir, label_set_file,
                              load_config, run_dir)
from src.utils.logging_utils import append_csv, get_logger, read_json, write_csv, write_json
from src.utils.metrics import binary_metrics
from src.utils.seed import seed_everything, worker_init_fn

_STOP = {"flag": False}


def _on_sigterm(signum, frame):  # PBS sends SIGTERM shortly before killing at walltime
    _STOP["flag"] = True


def _labels(cfg: dict, ddir, dataset: str | None) -> dict:
    index = read_json(ddir / "index.json")
    labels = {e["id"]: e["label"] for e in index["examples"]}
    lfile = label_set_file(cfg, dataset)
    if lfile is not None:
        if lfile.exists():
            labels = {k: int(v) for k, v in read_json(lfile)["labels"].items()}
        else:
            raise FileNotFoundError(f"label set {lfile} missing: run src.data.relabel for {dataset or cfg['dataset']['name']}")
    return labels


def load_signals(ddir) -> dict:
    """Per-answer signals written by src.plus.pool_features (length, token log-probs, entropy)."""
    f = ddir / "plus" / "signals.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run the plus_feats stage first")
    return read_json(f)["signals"]


def side_table(names: list[str], sig: dict, train_ids: list[str]) -> dict:
    """Side features standardised with TRAIN statistics only; missing values -> train mean (0)."""
    X = np.array([[np.nan if sig[i].get(n) is None else float(sig[i][n]) for n in names] for i in sig], float)
    ids = list(sig)
    tr = np.isin(ids, train_ids)
    mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Z = np.nan_to_num((X - mu) / sd, nan=0.0)
    return {i: Z[k].tolist() for k, i in enumerate(ids)}


def length_balanced_weights(train_ids: list[str], labels: dict, sig: dict, n_bins: int) -> list[float]:
    """Each (answer-length bin, label) cell gets the same total sampling weight, so the probe cannot
    lower its loss by learning 'long answer = hallucination' (bins = train length quantiles)."""
    n = np.array([float(sig[i]["n_answer"]) for i in train_ids])
    edges = np.unique(np.quantile(n, np.linspace(0, 1, n_bins + 1)[1:-1]))
    cell = [(int(b), int(labels[i])) for b, i in zip(np.digitize(n, edges), train_ids)]
    cnt = {c: cell.count(c) for c in set(cell)}
    return [1.0 / cnt[c] for c in cell]


def nsr_modes(cfg: dict) -> tuple[str, str | None]:
    """TrackLGD+ robust detection (src/plus/robust.py): (noise, adversary); ("none", None) = off (default)."""
    ns = cfg.get("nsr") or {}
    adv = ns.get("adversary")
    adv = None if adv in (None, "none", "null", "") else str(adv)
    return str(ns.get("noise") or "none"), adv


def build_loaders(cfg: dict, dataset: str | None = None, seed: int = 0, shuffle_train: bool = True,
                  parts: tuple = ("train", "val", "test")):
    """parts: the splits to build (A16, 2026-11-18): evaluation builds ("val", "test") only, so it never needs the
    TRAINING feature files (deleted for disk space for pool5k train; possibly A16 train blocks later)."""
    ddir = dataset_cache_dir(cfg, dataset)
    split = read_json(ddir / "split.json")
    labels = _labels(cfg, ddir, dataset)
    if is_plus(cfg):  # TrackLGD+: old test split never loaded; CV folds for TruthfulQA; oof folds
        split = plus_split(cfg, split, dataset, labels)
    g = cfg["graph"]
    t = cfg["train"]
    m = cfg["model"]
    names = side_feature_names(m)
    noise_mode, adv_mode = nsr_modes(cfg)
    nsr_on = is_plus(cfg) and (noise_mode != "none" or adv_mode is not None)
    need_sig = bool(names) or t.get("sampler", "none") != "none" or nsr_on
    sig = load_signals(ddir) if need_sig else None
    # optional extra training questions (item 7): their own cache folder, generation-time labels
    xtr, xdir = [], None
    if is_plus(cfg) and int(cfg["dataset"]["split"].get("extra_train") or 0) > 0:
        xcfg = {**cfg, "cache_tag": cfg["dataset"]["split"]["extra_train_cache_tag"], "labels": {"set": None}}
        xdir = dataset_cache_dir(xcfg, dataset)
        xlab = _labels(xcfg, xdir, dataset)
        xtr = [i for i in extra_train_ids(dataset or cfg["dataset"]["name"]) if i in xlab]
        xtr = xtr[: int(cfg["dataset"]["split"]["extra_train"])]
        labels = {**labels, **{i: xlab[i] for i in xtr}}
        if sig is not None:
            sig = {**sig, **load_signals(xdir)}
    side = side_table(names, sig, list(split["train"]) + xtr) if names else None
    loaders = {}
    nsr_tab = None
    if nsr_on and "train" in parts:  # robust detection: labeller labels, human anchors and length for TRAIN items only
        if xtr:
            raise ValueError("nsr cannot be combined with extra_train")
        from src.plus.nsr_data import nsr_table
        nsr_tab, loaders["nsr_report"] = nsr_table(cfg, ddir, list(split["train"]), sig)
        loaders["nsr_table"] = nsr_tab
        loaders["train_ids"] = list(split["train"])
    for part in tuple(parts) + (("oof",) if "oof" in split and "train" in parts else ()):
        ds = MultiplexGraphDataset(ddir / "features", split[part], labels, g["layers"], g["token_scope"],
                                   g["drop_bos"], side=side, nsr=nsr_tab if part == "train" else None,
                                   include_prompt_last=bool(g.get("include_prompt_last", False)))
        if part == "train" and xtr:
            ds = ConcatDataset([ds, MultiplexGraphDataset(xdir / "features", xtr, labels, g["layers"],
                                                          g["token_scope"], g["drop_bos"], side=side,
                                                          include_prompt_last=bool(g.get("include_prompt_last", False)))])
        gen = torch.Generator().manual_seed(seed)
        sampler = None
        if part == "train" and shuffle_train and t.get("sampler", "none") == "length_balanced":
            w = length_balanced_weights(list(split["train"]) + xtr, labels, sig, int(t.get("sampler_bins", 3)))
            sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True, generator=gen)
        elif part == "train" and t.get("sampler", "none") not in ("none", "length_balanced"):
            raise ValueError(f"unknown train.sampler {t['sampler']!r}")
        loaders[part] = DataLoader(
            ds, batch_size=t["batch_size"], shuffle=(part == "train" and shuffle_train and sampler is None),
            sampler=sampler, num_workers=t["num_workers"], pin_memory=t["pin_memory"] and torch.cuda.is_available(),
            collate_fn=collate_graphs, worker_init_fn=worker_init_fn, generator=gen,
            persistent_workers=t["num_workers"] > 0 and len(ds) > 0, drop_last=False)
    loaders["train_labels"] = [int(labels[i]) for i in list(split["train"]) + xtr]
    return loaders


def forward_batch(model, b: dict) -> dict:
    return model(b["hidden"], b["nbr_idx"], b["nbr_w"], b["nbr_mask"], b["node_mask"],
                 answer_mask=b.get("answer_mask"), side=b.get("side"))


def to_device(batch: dict, dev) -> dict:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, dev, bf16: bool, collect_beta: bool = False):
    model.eval()
    ids, ys, ps, betas, n_ans, n_tok = [], [], [], [], [], []
    for batch in loader:
        b = to_device(batch, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            out = forward_batch(model, b)
        ps.append(torch.softmax(out["logits"].float(), -1)[:, 1].cpu())
        ys.append(batch["label"])
        ids += batch["ids"]
        n_ans.append(batch["n_answer"]); n_tok.append(batch["n_tokens"])
        if collect_beta:
            betas.append(out["beta"].float().cpu())
    res = {"ids": ids, "y": torch.cat(ys).numpy(), "p": torch.cat(ps).numpy(),
           "n_answer": torch.cat(n_ans).numpy(), "n_tokens": torch.cat(n_tok).numpy()}
    bad = [i for i, p in zip(ids, res["p"]) if not np.isfinite(p)]
    if bad:   # A16f NaN guard: never score or select on non-finite predictions
        raise FloatingPointError(f"{len(bad)} non-finite predictions (e.g. {bad[:5]})")
    if collect_beta:
        res["beta"] = torch.cat(betas).numpy()
    return res


def train_one_seed(cfg: dict, seed: int, force: bool = False) -> None:
    out = run_dir(cfg, seed)
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"train.seed{seed}", out / "train.log")
    if (out / "done.json").exists() and not force:
        log.info(f"seed {seed} already finished ({out / 'done.json'}); skipping")
        return
    t = cfg["train"]
    check_pinned(cfg)
    seed_everything(seed, t["deterministic"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        log.info(f"device: {torch.cuda.get_device_name(0)}; "
                 f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    loaders = build_loaders(cfg, seed=seed)
    d_model = next(iter(loaders["val"]))["hidden"].shape[-1]
    model = TrackLGD.from_config(cfg, d_model).to(dev)
    init = t.get("init_from")
    if init and not (out / "last.pt").exists():
        # A18 (2026-11-20): fine-tuning. Seed s starts from another run's best checkpoint ("{seed}" in the path), loaded
        # strictly (same architecture and feature width) and WITHOUT that run's RNG state; everything after this line
        # (optimizer, schedule, early stopping on this run's validation set) is the normal training. A resumed run
        # continues from its own last.pt instead.
        src = Path(str(init).format(seed=seed))
        src = src if src.is_absolute() else PROJECT_ROOT / src
        st0 = load_checkpoint(src, map_location=dev, restore_rng=False)
        if int(st0["d_model"]) != int(d_model):
            raise ValueError(f"init_from {src}: d_model {st0['d_model']} != {d_model}")
        model.load_state_dict(st0["model"], strict=True)
        log.info(f"initialised from {src} (its epoch {st0.get('epoch')}, its best {st0.get('best')})")
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"TrackLGD params: {n_params/1e3:.1f}K | train {len(loaders['train'].dataset)} "
             f"val {len(loaders['val'].dataset)} test {len(loaders['test'].dataset)}")
    # TrackLGD+ robust detection (A10-A12): labeller-noise model + length adversary; off by default
    ns = cfg.get("nsr") or {}
    noise_mode, adv_mode = nsr_modes(cfg)
    head, n_lab = None, 0
    if "nsr_report" in loaders:
        from src.plus.nsr_data import families as nsr_families, labeller_names, unpack
        from src.plus.robust import NSRHead, dann_lambda, nsr_objective, ramp_progress
        if noise_mode != "none":
            n_lab = len(labeller_names(cfg["dataset"]["name"]))
        head = NSRHead(int(cfg["model"]["mlp_hidden"]), n_lab,
                       nsr_families(cfg["dataset"]["name"], noise_mode) if n_lab else None,
                       bool(ns.get("length_noise", True)), adv_mode, int(ns.get("adv_hidden", 32)),
                       adv_kind=str(ns.get("adv_kind", "mse")), adv_norm=bool(ns.get("adv_norm", False)),
                       cuts=torch.quantile(torch.tensor([loaders["nsr_table"][i][0] for i in loaders["train_ids"]]),
                                           torch.tensor([1 / 3, 2 / 3]))).to(dev)
        rep_ = loaders["nsr_report"]
        if n_lab and ns.get("init_from_anchors", True):
            V = torch.tensor([loaders["nsr_table"][i] for i in loaders["train_ids"]], dtype=torch.float32, device=dev)
            _, Ha, Hma, Ya, Ma = unpack(V, n_lab)
            if Hma.sum() > 0:
                head.noise.init_from_anchors(Ya, Ma, Ha, Hma)
        log.info(f"nsr: noise={noise_mode} (length-dependent={bool(ns.get('length_noise', True))}) "
                 f"adversary={adv_mode} labellers={rep_.get('names')} families={rep_.get('families')} "
                 f"anchors={(rep_.get('anchors') or {}).get('n_anchors', 0)}")
    groups = [{"params": list(model.parameters())}]
    if head is not None:
        if head.noise is not None:
            groups.append({"params": list(head.noise.parameters()), "weight_decay": 0.0})  # own prior only
        if head.adv is not None:
            groups.append({"params": list(head.adv.parameters())})
    opt = torch.optim.AdamW(groups, lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=t["lr_factor"],
                                                       patience=t["lr_patience"])
    start_epoch, best, bad_epochs = 0, -float("inf"), 0
    chash = config_hash(cfg)
    if (out / "last.pt").exists() and not force:
        st = load_checkpoint(out / "last.pt", map_location=dev)
        if st.get("config_hash") != chash:
            log.warning("config changed since last.pt was written; resuming anyway")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        if head is not None:
            head.load_state_dict(st["nsr_head"])
        sched.load_state_dict(st["scheduler"])
        start_epoch, best, bad_epochs = st["epoch"] + 1, st["best"], st["bad_epochs"]
        log.info(f"resumed from epoch {st['epoch']} (best {t['monitor']}={best:.4f})")
        if st.get("stopped_early"):
            start_epoch = t["epochs"]
    write_json(out / "config.json", cfg)

    bf16 = t["bf16"] and dev.type == "cuda"
    accum = max(1, int(t["grad_accum_steps"]))
    # TrackLGD+ loss options (defaults reproduce the paper: plain cross-entropy)
    cw = None
    if t.get("class_weight", "none") == "balanced":
        y_tr = np.array(loaders["train_labels"])
        cw = torch.tensor([len(y_tr) / (2.0 * max(1, (y_tr == c).sum())) for c in (0, 1)], dtype=torch.float32)
        log.info(f"class weights (fact, hallucination) = {cw.tolist()}")
    elif t.get("class_weight", "none") != "none":
        raise ValueError(f"unknown train.class_weight {t['class_weight']!r}")
    ce_fn = lambda lg, y: classification_loss(lg, y, t.get("loss", "ce"), float(t.get("label_smoothing", 0.0)),
                                              cw, float(t.get("sce_alpha", 1.0)), float(t.get("sce_beta", 1.0)))
    stopped_early = False
    lam_max = float(ns.get("lam_max", 1.0))
    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        if head is not None:
            head.train()
        lam = (dann_lambda(ramp_progress(epoch, int(ns.get("ramp_epochs", 10))), lam_max)
               if head is not None and head.adv is not None else 0.0)
        in_ramp = head is not None and head.adv is not None and lam < float(ns.get("select_after_ramp", 0.9)) * lam_max
        t0, tot, tot_ce, tot_ent, nb = time.time(), 0.0, 0.0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(loaders["train"]):
            b = to_device(batch, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                outp = forward_batch(model, b)
            loss, ce, ent = tracklgd_loss(outp, b["label"], t["entropy_lambda"], t["entropy_eps"],
                                          t.get("entropy_norm", "none"), b["node_mask"], ce_fn=ce_fn)
            if head is not None:  # replace the classification term; TrackLGD's entropy term is kept
                ell, Hb, Hmb, Yb, Mb = unpack(b["nsr"], n_lab)
                lg = outp["logits"].float()
                obj, _ = nsr_objective(lg[:, 1] - lg[:, 0], outp["hidden"], head.noise, head.adv, ell, lam,
                                       Yb, Mb, Hb, Hmb, use_noise=n_lab > 0, reg=float(ns.get("reg", 1e-2)),
                                       anchor_weight=float(ns.get("anchor_weight", 1.0)), base_loss=ce,
                                       y_primary=b["label"])
                loss = obj + (loss - ce)
            if not torch.isfinite(loss):   # A16f NaN guard: stop at the FIRST non-finite loss, before it reaches the weights
                raise FloatingPointError(f"non-finite training loss ({float(loss)}) at epoch {epoch}, step {step}; "
                                         f"batch ids {b['ids']}. Training stopped; the weights were not updated.")
            # Weight = this micro-batch's share of its accumulation group, so each optimizer step
            # uses the mean over the same graphs as one batch of batch_size * accum (also for the
            # smaller last group of an epoch). With accum = 1 the weight is exactly 1.
            n_train = len(loaders["train"].dataset)
            group_start = (step // accum) * accum * t["batch_size"]
            group_size = min(accum * t["batch_size"], n_train - group_start)
            (loss * (b["label"].shape[0] / group_size)).backward()
            if (step + 1) % accum == 0 or step + 1 == len(loaders["train"]):
                if t.get("grad_clip"):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                    if head is not None:
                        torch.nn.utils.clip_grad_norm_(head.parameters(), t["grad_clip"])
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot += loss.item(); tot_ce += ce.item(); tot_ent += ent.item(); nb += 1
            if _STOP["flag"]:
                break
        if _STOP["flag"]:
            log.warning("SIGTERM received: discarding the partial epoch, last.pt holds the previous one")
            raise SystemExit(143)

        vp = predict(model, loaders["val"], dev, bf16)
        vm = binary_metrics(vp["y"], vp["p"], cfg["eval"]["threshold"], cfg["eval"]["ece_bins"])
        score = vm[t["monitor"].replace("val_", "")]
        score = -1.0 if np.isnan(score) else score
        sched.step(score)
        improved = (not in_ramp) and score > best   # robust detection: no checkpoint while the adversary ramps up
        if in_ramp:
            pass
        elif improved:
            best, bad_epochs = score, 0
            save_checkpoint(out / "best.pt", model=model.state_dict(), epoch=epoch, best=best,
                            config_hash=chash, d_model=d_model,
                            **({"nsr_head": head.state_dict()} if head is not None else {}))
        else:
            bad_epochs += 1
        stopped_early = bad_epochs >= t["early_stop_patience"]
        row = {"epoch": epoch, "loss": tot / nb, "ce": tot_ce / nb, "entropy": tot_ent / nb,
               "val_auroc": vm["auroc"], "val_f1": vm["f1"], "val_ece": vm["ece"], "val_brier": vm["brier"],
               "lr": opt.param_groups[0]["lr"], "best": best, "time_s": round(time.time() - t0, 1)}
        if head is not None:
            row["nsr_lam"] = round(lam, 4)
        append_csv(out / "history.csv", row)
        log.info(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
                 + (" *" if improved else ""))
        save_checkpoint(out / "last.pt", model=model.state_dict(), optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(), epoch=epoch, best=best, bad_epochs=bad_epochs,
                        stopped_early=stopped_early, config_hash=chash, d_model=d_model,
                        **({"nsr_head": head.state_dict()} if head is not None else {}))
        if stopped_early:
            log.info(f"early stopping at epoch {epoch} (patience {t['early_stop_patience']})")
            break

    # final quick metrics with the best checkpoint: VALIDATION ONLY. The test split is scored
    # only by src.evaluate, and only for configurations chosen on validation.
    st = load_checkpoint(out / "best.pt", map_location=dev, restore_rng=False)
    model.load_state_dict(st["model"])
    res = {}
    for part in ("val",):
        pr = predict(model, loaders[part], dev, bf16)
        res[part] = binary_metrics(pr["y"], pr["p"], cfg["eval"]["threshold"], cfg["eval"]["ece_bins"])
    res["best_epoch"] = st["epoch"]
    if head is not None:
        res["nsr"] = {k: v for k, v in loaders["nsr_report"].items()}
        if head.noise is not None:
            head.load_state_dict(st["nsr_head"])
            grid = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=dev)
            res["nsr"]["noise_rates_grid"] = head.noise.rates(grid).detach().cpu().numpy().round(4).tolist()
    if "oof" in loaders:  # stacking: predictions for the held-out TRAIN fold (never used for any choice)
        pr = predict(model, loaders["oof"], dev, bf16)
        write_csv(out / "oof_predictions.csv", [{"id": i, "label": int(y), "n_answer": int(n), "p": float(p)}
                                                for i, y, n, p in zip(pr["ids"], pr["y"], pr["n_answer"], pr["p"])])
        res["oof"] = {"n": len(pr["ids"]), "fold": cfg["dataset"]["split"]["oof_fold"]}
    write_json(out / "metrics.json", res)
    write_json(out / "done.json", {"best_epoch": st["epoch"], "best": best, "seed": seed})
    if not t.get("keep_last", True) and (out / "last.pt").exists():
        (out / "last.pt").unlink()  # disk: last.pt only serves resuming, and this seed is finished
    log.info(f"seed {seed} done: best epoch {st['epoch']}, val AUROC {res['val']['auroc']:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--seed", type=int, default=None, help="train only this seed")
    ap.add_argument("--force", action="store_true", help="ignore existing checkpoints and retrain")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    signal.signal(signal.SIGTERM, _on_sigterm)
    seeds = [args.seed] if args.seed is not None else cfg["train"]["seeds"]
    for s in seeds:
        train_one_seed(cfg, s, args.force)


if __name__ == "__main__":
    main()
