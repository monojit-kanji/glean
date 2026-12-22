"""TrackLGD+ (GPU, reads the existing feature cache; no LLM forward pass): per-answer signals and
pooled hidden states.

    python -m src.plus.pool_features --dataset sciq --config configs/experiments/plus_base.yaml

For every cached example of the run's cache (cache/<preset>[__tag]/<dataset>/features/<id>.pt):

signals.json   (a few hundred KB; used as TrackLGD+ side features and as simple baselines)
    n_answer        answer tokens (the length baseline)
    log_n_answer    log(1 + n_answer)
    mean_logprob    mean log p(token | prefix) over the answer tokens        (Kadavath et al. 2022;
    min_logprob     the least likely answer token                             Manakul et al. 2023)
    mean_entropy    mean predictive entropy of the next-token distribution over the answer
    max_entropy     its maximum                                               (Malinin & Gales 2021)
  The log-probabilities come from the cached last-layer hidden state: in transformers' Mistral the
  last element of hidden_states is taken AFTER the final RMSNorm (modeling_mistral.py, 4.46.3), so
  logits = lm_head(h^(32)). Only lm_head.weight is read from the local checkpoint. Token ids are
  rebuilt with the same tokenizer and prompt as src.features.extract, and checked against the
  cached token count.

pooled_last.npy / pooled_mean.npy  (float16 [n, L, D]; ~0.26 GB each per 1,000 answers)
    the last token's hidden state at every layer (SAPLMA, HaloScope) and the mean over answer
    tokens (the "mean pooling over the answer" option). ids in pooled_ids.json.

Outputs: cache/<preset>[__tag]/<dataset>/plus/. Old test ids are included in the files (the cache
holds them) but no TrackLGD+ code reads them: protocol.plus_split drops them.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from src.utils.config import add_common_args, dataset_cache_dir, load_config, setup_hf_env
from src.utils.logging_utils import get_logger, read_json, write_json


def load_lm_head(cfg: dict, device):
    setup_hf_env(cfg)
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    llm = cfg["llm"]
    root = Path(llm["local_path"]) if llm.get("local_path") else Path(
        snapshot_download(llm["repo_id"], revision=llm.get("revision", "main"), local_files_only=True))
    wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    # §20 (2026-11-22): a model with tied embeddings (Gemma-2) has no lm_head.weight: its output matrix is the embedding
    name = "lm_head.weight" if "lm_head.weight" in wm else "model.embed_tokens.weight"
    with safe_open(str(root / wm[name]), framework="pt") as f:
        w = f.get_tensor(name)
    return w.to(device=device, dtype=torch.float32)  # [vocab, D]


def logit_softcap(cfg: dict):
    """§20: Gemma-2's final_logit_softcapping (logits -> cap * tanh(logits / cap)); None for every other model."""
    from huggingface_hub import snapshot_download
    llm = cfg["llm"]
    root = Path(llm["local_path"]) if llm.get("local_path") else Path(
        snapshot_download(llm["repo_id"], revision=llm.get("revision", "main"), local_files_only=True))
    return json.loads((root / "config.json").read_text()).get("final_logit_softcapping")


def answer_signals(h_last, ids: list[int], ans_start: int, W, softcap=None) -> dict:
    """h_last [N, D] (post-norm last layer), ids the N token ids, answer = ids[ans_start:]."""
    import torch

    n = len(ids)
    n_ans = n - ans_start
    out = {"n_answer": int(n_ans), "log_n_answer": float(np.log1p(n_ans))}
    if n_ans <= 0 or ans_start < 1:
        return {**out, "mean_logprob": None, "min_logprob": None, "mean_entropy": None, "max_entropy": None}
    pos = torch.arange(ans_start - 1, n - 1, device=W.device)       # logits at t-1 predict token t
    logits = h_last.to(W.device, torch.float32)[pos] @ W.T          # [n_ans, vocab]
    if softcap:                                                     # §20: Gemma-2 only
        logits = softcap * torch.tanh(logits / softcap)
    logp = torch.log_softmax(logits, -1)
    tgt = torch.tensor(ids[ans_start:], device=W.device)
    tok_lp = logp.gather(1, tgt[:, None]).squeeze(1)
    ent = -(logp.exp() * logp).sum(-1)
    return {**out, "mean_logprob": float(tok_lp.mean()), "min_logprob": float(tok_lp.min()),
            "mean_entropy": float(ent.mean()), "max_entropy": float(ent.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--pools", nargs="*", default=["last", "mean"], choices=["last", "mean", "max"])
    ap.add_argument("--limit", type=int, default=None, help="first N examples only (debugging)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    setup_hf_env(cfg)
    import torch
    from transformers import AutoTokenizer

    from src.features.extract import build_sequences

    ddir = dataset_cache_dir(cfg)
    odir = ddir / "plus"
    odir.mkdir(parents=True, exist_ok=True)
    log = get_logger("pool_features", odir / "pool_features.log")
    if (odir / "signals.json").exists() and all((odir / f"pooled_{k}.npy").exists() for k in args.pools) \
            and args.limit is None:
        log.info(f"{odir} already complete: skipped")
        return
    index = read_json(ddir / "index.json")["examples"][: args.limit]
    with open(ddir / "generations.jsonl", encoding="utf-8") as f:
        gens = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    L, D = cfg["llm"]["num_layers"], cfg["llm"]["hidden_size"]
    need_gb = len(index) * L * D * 2 * len(args.pools) / 1e9
    free_gb = shutil.disk_usage(odir).free / 1e9
    log.info(f"{ddir}: {len(index)} examples; pooled arrays need {need_gb:.2f} GB, free {free_gb:.1f} GB")
    if free_gb - need_gb < 3.0:
        raise RuntimeError(f"not enough disk for pooled features (need {need_gb:.1f} GB + 3 GB margin)")

    llm = cfg["llm"]
    src = llm.get("local_path") or llm["repo_id"]
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True,
                                        **({} if llm.get("local_path") else {"revision": llm.get("revision", "main")}))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W = load_lm_head(cfg, dev)
    cap = logit_softcap(cfg)
    pooled = {k: np.lib.format.open_memmap(odir / f"pooled_{k}.npy.tmp", mode="w+", dtype=np.float16,
                                           shape=(len(index), L, D)) for k in args.pools}
    signals, t0 = {}, time.time()
    for j, e in enumerate(index):
        d = torch.load(ddir / "features" / e["file"], map_location="cpu", weights_only=True)
        g = gens[e["id"]]
        (_, ids, ans_start), = build_sequences(tok, cfg, [g])
        if len(ids) != int(d["n_tokens"]) or ans_start != int(d["answer_start"]):
            raise RuntimeError(f"{e['id']}: rebuilt sequence ({len(ids)} tokens, answer at {ans_start}) does not "
                               f"match the cache ({d['n_tokens']}, {d['answer_start']}): wrong config for this cache")
        h = d["hidden"]                                           # [L, N, D] bf16 (A16 compact: tokens >= offset)
        off = int(d.get("offset", 0))
        ids, ans_start = ids[off:], ans_start - off
        if len(ids) != h.shape[1]:
            raise RuntimeError(f"{e['id']}: {h.shape[1]} stored tokens, expected {len(ids)} (offset {off})")
        signals[e["id"]] = answer_signals(h[-1], ids, ans_start, W, cap)
        a = h[:, ans_start:] if ans_start < h.shape[1] else h[:, -1:]
        for k, arr in pooled.items():
            v = {"last": h[:, -1], "mean": a.float().mean(1), "max": a.float().amax(1)}[k]
            arr[j] = v.float().numpy().astype(np.float16)
        if j % 100 == 0:
            log.info(f"  {j + 1}/{len(index)} ({time.time() - t0:.0f}s)")
    for k, arr in pooled.items():
        arr.flush()
        del arr
        Path(odir / f"pooled_{k}.npy.tmp").replace(odir / f"pooled_{k}.npy")
    write_json(odir / "pooled_ids.json", {"ids": [e["id"] for e in index], "pools": args.pools,
                                          "shape": [len(index), L, D], "dtype": "float16"})
    write_json(odir / "signals.json", {"cache": str(ddir), "lm_head_from": llm["repo_id"], "signals": signals})
    log.info(f"done in {time.time() - t0:.0f}s -> {odir}")


if __name__ == "__main__":
    main()
