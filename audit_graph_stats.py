"""Phase 3 cluster helper (CPU only). Reads train/val feature records, reports truncation counts and retained
intra-layer in-edges per node (GLEAN answer scope; R all-token scope where the record is full). No scores, no labels."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
sys.path.insert(0, str(Path.cwd()))
from src.data.graph_dataset import graph_item  # noqa: E402


def summarise(hists, k):
    if not hists:
        return {}
    h = np.sum(hists, axis=0).astype(float); n = h.sum(); v = np.arange(len(h)); cdf = np.cumsum(h) / n
    qv = lambda p: int(v[np.searchsorted(cdf, p)])
    return {"node_layers": int(n), "mean": float((h * v).sum() / n), "median_lower": qv(.5),
            "share_zero": float(h[0] / n), "share_full_k": float(h[k] / n) if k < len(h) else 0.0,
            "quantiles_10_25_75_90": [qv(p) for p in (.1, .25, .75, .9)], "histogram": h.astype(int).tolist()}


def one_dir(d, ids, max_len):
    out = {"n": 0, "n_truncated": 0, "n_answer_truncated": 0, "n_compact_records": 0}
    acc = {("answer", "layer1"): [], ("answer", "layers2plus"): [], ("all", "layer1"): [], ("all", "layers2plus"): []}
    k = None
    for i in ids:
        f = d / "features" / f"{i}.pt"
        if not f.exists():
            out["missing"] = out.get("missing", 0) + 1; continue
        r = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
        L_, N_ = r["hidden"].shape[:2]
        r = dict(r); r["hidden"] = torch.zeros(L_, N_, 1)   # hidden states are not needed: never read them
        out["n"] += 1
        n_tok, a_start = int(r["n_tokens"]), int(r["answer_start"])
        if n_tok >= max_len:
            out["n_truncated"] += 1
            if a_start == 0:
                out["n_answer_truncated"] += 1
        compact = int(r.get("offset", 0)) > 0
        out["n_compact_records"] += int(compact)
        k = int(r["nbr_idx"].shape[-1])
        for scope in (("answer",) if compact else ("answer", "all")):
            g = graph_item(r, i, 0, None, scope)
            m = g["nbr_mask"].sum(-1).numpy()
            acc[(scope, "layer1")].append(np.bincount(m[0].ravel(), minlength=k + 1))
            acc[(scope, "layers2plus")].append(np.bincount(m[1:].ravel(), minlength=k + 1))
    out["k"] = k
    out["edges_per_node"] = {f"{s}/{l}": summarise(v, k or 0) for (s, l), v in acc.items() if v}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--include-sealed", action="store_true")
    ap.add_argument("--out", default="audit_graph_stats.json")
    a = ap.parse_args()
    res = {}
    for run in a.runs:
        for ds in a.datasets:
            d = Path(a.cache) / run / ds
            if not (d / "split.json").exists():
                continue
            sp = json.loads((d / "split.json").read_text())
            for p in ["train", "val"] + (["test"] if a.include_sealed else []):
                ids = sp.get(p, [])
                if ids:
                    res[f"{run}/{ds}/{p}"] = one_dir(d, ids, a.max_seq_len)
                    print(f"{run}/{ds}/{p}", json.dumps(res[f'{run}/{ds}/{p}'])[:400], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
