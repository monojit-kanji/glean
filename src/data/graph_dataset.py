"""Multiplex-graph dataset reading the per-example feature cache written by src.features.extract.

Each cached file <cache>/features/<id>.pt holds
    hidden    [L, N, D]  hidden states of every token at every layer (bf16)
    nbr_idx   [L, N, k]  for query token i at layer l, the k key tokens j with the largest
                         head-averaged attention A^(l)[i, j]   (edge j -> i, Sec. 3.1.1)
    nbr_w     [L, N, k]  the corresponding attention weights a_ij
    nbr_mask  [L, N, k]  False where row i has fewer than k causal keys (i < k)
    label, n_tokens, answer_start
Inter-layer identity edges n_i^(l) -> n_i^(l+1) are implicit (built in the model).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


class MultiplexGraphDataset(Dataset):
    def __init__(self, feature_dir: str | Path, ids: list[str], labels: dict[str, int],
                 layers: list[int] | None = None, token_scope: str = "all", drop_bos: bool = False,
                 side: dict[str, list[float]] | None = None, nsr: dict[str, list[float]] | None = None,
                 include_prompt_last: bool = False):
        self.dir = Path(feature_dir)
        self.side = side  # TrackLGD+ side features per id (standardised), or None
        self.nsr = nsr    # TrackLGD+ robust-detection inputs per TRAIN id (src.plus.nsr_data.nsr_table), or None
        self.ids = list(ids)
        self.labels = labels
        self.layers = layers
        self.token_scope = token_scope
        self.drop_bos = drop_bos
        self.include_prompt_last = bool(include_prompt_last)   # E3 V8 (graph.include_prompt_last); default off
        missing = [i for i in self.ids if not (self.dir / f"{i}.pt").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} feature files missing in {self.dir} (first: {missing[0]}). "
                                    "Run src.features.extract first.")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        ex_id = self.ids[i]
        d = torch.load(self.dir / f"{ex_id}.pt", map_location="cpu", weights_only=True)
        item = graph_item(d, ex_id, int(self.labels[ex_id]), self.layers, self.token_scope, self.drop_bos,
                          **({"include_prompt_last": True} if self.include_prompt_last else {}))
        if self.side is not None:
            item["side"] = torch.tensor(self.side[ex_id], dtype=torch.float32)
        if self.nsr is not None:
            item["nsr"] = torch.tensor(self.nsr[ex_id], dtype=torch.float32)
        return item


def graph_item(d: dict, ex_id: str, label: int, layers=None, token_scope: str = "all",
               drop_bos: bool = False, include_prompt_last: bool = False) -> dict:
    """One cache record (from disk or computed on the fly) -> one graph sample.
    include_prompt_last (E3 V8, docs/beat_plan.md §31; default False = unchanged): with token_scope=answer, also keep
    the last prompt token P (the token before the answer; compact records store it) as a node for NON-empty answers.
    P is not an answer token (answer_mask excludes it). Empty answers already have P as their single node."""
    h, idx, w, m = d["hidden"], d["nbr_idx"].long(), d["nbr_w"].float(), d["nbr_mask"].bool()
    if layers is not None:
        sel = torch.as_tensor(layers, dtype=torch.long)
        h, idx, w, m = h[sel], idx[sel], w[sel], m[sel]
    n = h.shape[1]
    off = int(d.get("offset", 0))          # A16 compact record: stored positions start at token `off`
    if off and token_scope != "answer":
        raise ValueError(f"{ex_id}: compact (answer-only) cache record; it needs graph.token_scope=answer")
    n_full = int(d["n_tokens"]) if off else n
    n_ans = int(n_full - int(d["answer_start"]))
    start = int(d["answer_start"]) - off if token_scope == "answer" else (1 if drop_bos else 0)
    if include_prompt_last:
        if token_scope != "answer":
            raise ValueError("graph.include_prompt_last needs graph.token_scope=answer")
        if n_ans > 0 and start > 0:
            start -= 1          # E3 V8: P joins the node set (empty answers are handled below, as before)
    if token_scope == "answer" and n_ans == 0 and start > 0:
        # A16f (2026-11-19): an EMPTY answer has no answer token, and the answer-only graph would have 0 nodes
        # (NaN readout -> NaN loss). Keep the token before the answer (the last prompt token; compact records always
        # store it) as a single node, so full and compact records give the same 1-node graph. Samples with at least
        # one answer token are unchanged; answer_mask stays empty (the model then reads all nodes, i.e. this one).
        start -= 1
    if start > 0:
        # keep tokens >= start, remap neighbour indices, drop edges from removed tokens
        keep = torch.arange(start, n)
        remap = torch.full((n,), -1, dtype=torch.long)
        remap[keep] = torch.arange(len(keep))
        h, idx, w, m = h[:, keep], idx[:, keep], w[:, keep], m[:, keep]
        new = remap[idx]
        m = m & (new >= 0)
        idx = new.clamp(min=0)
    n_kept = h.shape[1]
    ans_mask = torch.zeros(n_kept, dtype=torch.bool)
    ans_mask[max(0, n_kept - n_ans):] = True  # answer tokens are the last n_ans kept tokens
    return {"id": ex_id, "hidden": h, "nbr_idx": idx, "nbr_w": w, "nbr_mask": m, "answer_mask": ans_mask,
            "label": int(label), "n_answer": n_ans, "n_tokens": int(n_full)}


def collate_graphs(batch: list[dict]) -> dict:
    B = len(batch)
    L, _, D = batch[0]["hidden"].shape
    K = batch[0]["nbr_idx"].shape[-1]
    N = max(b["hidden"].shape[1] for b in batch)
    hidden = torch.zeros(B, L, N, D, dtype=batch[0]["hidden"].dtype)
    nbr_idx = torch.zeros(B, L, N, K, dtype=torch.long)
    nbr_w = torch.zeros(B, L, N, K, dtype=torch.float32)
    nbr_mask = torch.zeros(B, L, N, K, dtype=torch.bool)
    node_mask = torch.zeros(B, N, dtype=torch.bool)
    answer_mask = torch.zeros(B, N, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["hidden"].shape[1]
        hidden[i, :, :n] = b["hidden"]
        nbr_idx[i, :, :n] = b["nbr_idx"]
        nbr_w[i, :, :n] = b["nbr_w"]
        nbr_mask[i, :, :n] = b["nbr_mask"]
        node_mask[i, :n] = True
        answer_mask[i, :n] = b["answer_mask"]
    out = {"hidden": hidden, "nbr_idx": nbr_idx, "nbr_w": nbr_w, "nbr_mask": nbr_mask,
            "node_mask": node_mask, "label": torch.tensor([b["label"] for b in batch]),
            "ids": [b["id"] for b in batch], "n_answer": torch.tensor([b["n_answer"] for b in batch]),
            "n_tokens": torch.tensor([b["n_tokens"] for b in batch]), "answer_mask": answer_mask}
    if "side" in batch[0]:
        out["side"] = torch.stack([b["side"] for b in batch])
    if "nsr" in batch[0]:
        out["nsr"] = torch.stack([b["nsr"] for b in batch])
    return out
