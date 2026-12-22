"""Exact parameter counts of candidate TrackLGD architectures (CPU, builds the models only).

    python scripts/count_params.py            # table used in docs/architecture_reconstruction.md

Every candidate keeps what the paper states: d_model = 4096, LN + learnable projection to
d_gnn = 256 (Eq. 1, Sec. 4.1), one GATv2 layer with edge encoder and partitioned softmax
(Eqs. 3-4), LA2 scorer (Eq. 6), [weighted sum || max pool] readout (Eq. 8), two-layer MLP.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.tracklgd import TrackLGD  # noqa: E402

BASE = dict(d_gnn=256, heads=4, edge_dim=16, la2_hidden=128, mlp_hidden=256, head_dim=None,
            head_reduce="concat", share_weights=False, residual="linear")

CANDIDATES = [
    ("A  ours (current default)", {}),
    ("B  PyG-style: shared W_src/W_dst", dict(share_weights=True)),
    ("C  B + identity residual", dict(share_weights=True, residual="identity")),
    ("D  C + small LA2/MLP (32/16)", dict(share_weights=True, residual="identity", la2_hidden=32, mlp_hidden=16)),
    ("E  C + LA2 32, MLP 32", dict(share_weights=True, residual="identity", la2_hidden=32, mlp_hidden=32)),
    ("F  minimal with W in Eq.5 kept", dict(share_weights=True, la2_hidden=16, mlp_hidden=16, edge_dim=4)),
    ("G  4 heads x 256 ch, mean (Table 6 memory)", dict(heads=4, head_dim=256, head_reduce="mean")),
    ("H  G + LA2 256", dict(heads=4, head_dim=256, head_reduce="mean", la2_hidden=256)),
    ("I  G + shared W", dict(heads=4, head_dim=256, head_reduce="mean", share_weights=True)),
    ("J  1 head x 256", dict(heads=1)),
]


def count(over: dict) -> dict:
    kw = {**BASE, **over}
    return TrackLGD(4096, **kw).param_counts()


def main():
    print(f"{'candidate':44s} {'total':>10s} {'after_proj':>11s} {'proj':>10s}")
    for name, over in CANDIDATES:
        c = count(over)
        print(f"{name:44s} {c['total']:10,d} {c['after_projection']:11,d} {c['projection']:10,d}")


if __name__ == "__main__":
    main()
