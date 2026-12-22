"""Step 3 (GPU): one forward pass per QA pair -> cached multiplex-graph features.

    python -m src.features.extract --dataset triviaqa

For every example the full sequence (prompt + question + answer) is run through the LLM with
output_hidden_states and output_attentions. Per layer l we store
  * hidden states h^(l) of all N tokens                              (node features, Sec. 3.1.1)
  * A^(l) = mean over heads of the attention map, reduced to the top-k
    keys per query token (k = 10)                                    (intra-layer edges, Eq. 2)
Files are written atomically to cache/<llm>/<dataset>/features/<id>.pt and skipped if present,
so a killed job resumes where it stopped. index.json summarises the cache.

A16 (2026-11-17): features.store_scope=answer stores a COMPACT record (compact_record): only the tokens from
answer_start - 1 on (the answer plus the last prompt token, whose last-layer state gives the first answer token's
log-probability), positions relative to that token ("offset"), edges into dropped tokens masked. With
graph.token_scope=answer, src.data.graph_dataset.graph_item returns exactly the same sample as from the full
record, and src.plus.pool_features the same signals and pooled states (scripts/test_a16_pipeline.py).
--ids-json FILE --keys k ... restricts extraction to the ids listed under those keys of FILE (e.g. the A16 blocks).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

from src.utils.config import add_common_args, dataset_cache_dir, load_config
from src.utils.logging_utils import get_logger, write_json


def topk_edges(attn_mean, n: int, k: int):
    """attn_mean [L, T, T] (query rows, key cols) of one sequence -> idx/w/mask [L, n, k].

    Edge j -> i exists iff A[i, j] is among the k largest causal weights of row i.
    """
    import torch

    a = attn_mean[:, :n, :n].float()
    causal = torch.ones(n, n, dtype=torch.bool, device=a.device).tril()
    a = a.masked_fill(~causal, float("-inf"))
    kk = min(k, n)
    w, idx = a.topk(kk, dim=-1)
    mask = torch.isfinite(w)
    w = torch.where(mask, w, torch.zeros_like(w))
    if kk < k:  # very short sequences: pad to k
        L, pad = a.shape[0], k - kk
        w = torch.cat([w, w.new_zeros(L, n, pad)], -1)
        idx = torch.cat([idx, idx.new_zeros(L, n, pad)], -1)
        mask = torch.cat([mask, mask.new_zeros(L, n, pad)], -1)
    return idx, w, mask


def compact_record(rec: dict) -> dict:
    """Full cache record -> compact record (store_scope=answer). Keeps tokens >= offset = max(answer_start - 1, 0)."""
    import torch

    off = max(int(rec["answer_start"]) - 1, 0)
    if off == 0:
        return {**rec, "offset": 0}
    idx = rec["nbr_idx"][:, off:].long()
    m = rec["nbr_mask"][:, off:] & (idx >= off)
    return {**rec, "hidden": rec["hidden"][:, off:].contiguous(),
            "nbr_idx": (idx - off).clamp(min=0).to(torch.int16).contiguous(),
            "nbr_w": rec["nbr_w"][:, off:].contiguous(), "nbr_mask": m.contiguous(), "offset": off}


def stored_tokens(n: int, answer_start: int, scope: str) -> int:
    return n - max(answer_start - 1, 0) if scope == "answer" else n


def build_sequences(tok, cfg: dict, examples: list[dict]) -> list[tuple]:
    """(example, token ids, answer_start) per example: prompt + " " + answer, last max_seq_len tokens."""
    from src.features.llm import build_prompt_ids

    max_len = cfg["features"]["max_seq_len"]
    seqs = []
    for e in examples:
        p = build_prompt_ids(tok, cfg, e["question"], e.get("context"))
        a = tok(" " + e["answer"] if e["answer"] else "", add_special_tokens=False)["input_ids"]
        ids = (p + a)[-max_len:]
        seqs.append((e, ids, max(0, len(ids) - len(a))))
    return seqs


def forward_features(model, tok, cfg: dict, chunk: list[tuple]) -> list[dict]:
    """One LLM forward pass over a chunk of sequences -> one cache record per example (on CPU,
    in the stored dtypes, so features computed on the fly equal the cached ones)."""
    import torch

    fcfg = cfg["features"]
    store_dtype, k, dev = getattr(torch, fcfg["store_dtype"]), fcfg["top_k"], model.device
    T = max(len(c[1]) for c in chunk)
    pad = tok.pad_token_id
    ids = torch.tensor([c[1] + [pad] * (T - len(c[1])) for c in chunk], device=dev)  # right pad
    att = torch.tensor([[1] * len(c[1]) + [0] * (T - len(c[1])) for c in chunk], device=dev)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=att, output_hidden_states=True,
                    output_attentions=True, use_cache=False)
    hs = out.hidden_states[1:] if fcfg["hidden_source"] == "layer_output" else out.hidden_states[:-1]
    hs = torch.stack(hs, dim=1)                                   # [B, L, T, D]
    attn = torch.stack([a.float().mean(1) for a in out.attentions], dim=1)  # [B, L, T, T]
    recs = []
    for b, (e, seq, ans_start) in enumerate(chunk):
        n = len(seq)
        idx, w, m = topk_edges(attn[b], n, k)
        recs.append({"hidden": hs[b, :, :n].to(store_dtype).cpu().contiguous(),
                     "nbr_idx": idx.to(torch.int16).cpu(),
                     "nbr_w": w.to(torch.float16).cpu(),
                     "nbr_mask": m.cpu(),
                     "label": int(e["label"]), "n_tokens": n, "answer_start": int(ans_start)})
    del out, hs, attn
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--limit", type=int, default=None, help="only the first N examples (debugging)")
    ap.add_argument("--ids-json", default=None, help="A16: JSON file whose 'blocks' (or top level) holds id lists")
    ap.add_argument("--keys", nargs="*", default=None, help="A16: the keys of --ids-json to extract (e.g. val t10k)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    ddir = dataset_cache_dir(cfg)
    fdir = ddir / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    log = get_logger("extract", ddir / "extract.log")
    fcfg = cfg["features"]

    gpath = ddir / "generations.jsonl"
    if not gpath.exists():
        raise FileNotFoundError(f"{gpath} missing: run src.features.generate first")
    rows = {}
    with open(gpath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    examples = [rows[i] for i in sorted(rows)][: args.limit]
    scope = fcfg.get("store_scope", "all")
    if scope not in ("all", "answer"):
        raise ValueError(f"features.store_scope={scope!r} (all | answer)")
    idx_file = ddir / "index.json"
    if idx_file.exists():
        prev = json.loads(idx_file.read_text()).get("store_scope", "all")
        if prev != scope:
            raise ValueError(f"{ddir} holds store_scope={prev} features; this run asks for {scope}")
    want = None
    if args.ids_json:
        src = json.loads(open(args.ids_json, encoding="utf-8").read())
        src = src.get("blocks", src)
        if not args.keys:
            raise ValueError("--ids-json needs --keys")
        want = {i for k in args.keys for i in src[k]}
        missing = want - set(rows)
        if missing:
            raise ValueError(f"{len(missing)} requested ids have no answer in {gpath}")
    sel = examples if want is None else [e for e in examples if e["id"] in want]
    todo = [e for e in sel if not (fdir / f"{e['id']}.pt").exists()]
    log.info(f"{len(examples)} answers, {len(sel)} selected, {len(todo)} to extract (store_scope={scope}) -> {fdir}")

    import torch
    from src.features.llm import load_llm

    store_dtype = getattr(torch, fcfg["store_dtype"])
    k = fcfg["top_k"]
    if todo:
        model, tok = load_llm(cfg)
        dev = model.device
        L, D = model.config.num_hidden_layers, model.config.hidden_size

        seqs = build_sequences(tok, cfg, todo)
        n_tok = sum(stored_tokens(len(s[1]), s[2], scope) for s in seqs)
        est_gb = n_tok * L * (D * store_dtype.itemsize + k * (2 + 2 + 1)) / 1e9
        free_gb = shutil.disk_usage(fdir).free / 1e9
        log.info(f"model: L={L} D={D}; {n_tok} tokens; estimated cache size {est_gb:.1f} GB; free {free_gb:.1f} GB")
        if free_gb - est_gb < fcfg["min_free_disk_gb"]:
            raise RuntimeError(f"Not enough disk for the feature cache (need ~{est_gb:.0f} GB, "
                               f"free {free_gb:.0f} GB). Set paths.cache_dir to a bigger disk.")

        bs, t0 = fcfg["batch_size"], time.time()
        for s in range(0, len(seqs), bs):
            chunk = seqs[s:s + bs]
            for (e, _, _), rec in zip(chunk, forward_features(model, tok, cfg, chunk)):
                if scope == "answer":
                    rec = compact_record(rec)
                tmp = fdir / f".{e['id']}.pt.tmp"
                torch.save(rec, tmp)
                os.replace(tmp, fdir / f"{e['id']}.pt")
            log.info(f"  {min(s + bs, len(seqs))}/{len(seqs)} extracted ({time.time() - t0:.0f}s)")

    index = []
    for e in examples:
        p = fdir / f"{e['id']}.pt"
        if p.exists():
            index.append({"id": e["id"], "label": int(e["label"]), "file": p.name})
    write_json(ddir / "index.json", {"n": len(index), "top_k": k, "llm": cfg["llm"]["repo_id"],
                                     "store_dtype": fcfg["store_dtype"], "store_scope": scope, "examples": index})
    log.info(f"index.json written with {len(index)} examples")


if __name__ == "__main__":
    main()
