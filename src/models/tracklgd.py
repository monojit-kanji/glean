"""TrackLGD probe (Kong et al., Information Sciences 758, 2027), pure PyTorch.

Pipeline (paper Sec. 3, Sec. 4.1 "Implementation Details"):
  1. x_i^(l) = f_phi(LN(h_i^(l)))                          Eq. 1, d_model -> d_gnn = 256
  2. one multiplex GATv2 layer over intra-layer top-k attention edges and
     inter-layer identity edges n_i^(l-1) -> n_i^(l)       Eqs. 3-5
     - edge-attribute encoder phi(a_ij) tells the two edge types apart
     - partitioned softmax with learnable gamma on inter-layer edges   Eq. 4
     - z_i = GELU(Concat_m sum_j alpha_ij^m W_h^m x_j + W x_i)         Eq. 5
  3. LA2: omega_i^(l) = softmax over all nodes of w^T LeakyReLU(W z_i^(l))   Eq. 6
     layer score beta^(l) = sum_i omega_i^(l)                                  Eq. 7
  4. Z = [sum_{l,i} omega_i^(l) z_i^(l) || GlobalMaxPool(Z)]                  Eq. 8
  5. two-layer MLP -> 2 logits
  Loss: CE + lambda * H(omega), H = -sum omega log(omega + eps)               Eqs. 9-10

E3 ablation switches (docs/beat_plan.md §31; ALL default OFF = the model above, unchanged):
  ablate_intra  (graph.ablate_intra)   drop the intra-layer attention edges; keep the inter-layer identity edges
  ablate_inter  (graph.ablate_inter)   drop the inter-layer identity edges; keep the intra-layer attention edges
  node_wise     (model.node_wise)      replace each GATv2 layer by NodeWiseLayer: z = GELU(Linear(x) + x) (no message passing)
  gamma_fixed   (model.gamma_fixed)    gamma is a constant buffer (= gamma_init), not a learnable parameter
  (lambda = 0 is train.entropy_lambda; uniform [mean || max] read-out is the existing model.use_la2=false;
   the last-prompt-token node is graph.include_prompt_last in src/data/graph_dataset.py)

Graphs use a dense padded neighbour layout instead of scatter ops: every node has exactly
k intra-layer in-edges (masked where fewer exist) plus one inter-layer in-edge. This keeps
the computation deterministic on GPU and needs no torch_geometric.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.plus.protocol import side_feature_names

NEG_INF = -1e9


class MultiplexGATv2Layer(nn.Module):
    def __init__(self, dim: int, heads: int = 4, edge_dim: int = 16, dropout: float = 0.1,
                 gamma_init: float = 1.0, negative_slope: float = 0.2, head_dim: int | None = None,
                 head_reduce: str = "concat", share_weights: bool = False, residual: str = "linear",
                 ablate_intra: bool = False, ablate_inter: bool = False, gamma_fixed: bool = False):
        """Architecture options (defaults = the original implementation):
        head_dim     channels per head (default dim // heads)
        head_reduce  concat (Eq. 5, heads*head_dim must equal dim) | mean (head_dim must equal dim)
        share_weights one matrix for W_src and W_dst (PyG GATv2Conv share_weights=True)
        residual     linear (W x_i, W in R^{d x d}, Eq. 5) | identity (x_i, no parameters)
        E3 switches (default False = unchanged): ablate_intra / ablate_inter remove one edge type from the
        attention softmax (its alpha is 0); gamma_fixed makes gamma a constant buffer instead of a parameter.
        """
        super().__init__()
        c = head_dim or dim // heads
        out = heads * c if head_reduce == "concat" else c
        assert head_reduce in ("concat", "mean") and out == dim, \
            f"heads={heads} head_dim={c} head_reduce={head_reduce} gives {out} != d_gnn={dim}"
        assert residual in ("linear", "identity")
        self.h, self.c, self.reduce = heads, c, head_reduce
        # GATv2: s(x_i, x_j) = v^T LeakyReLU(W [x_i || x_j || phi(a_ij)])
        # W[x_i||x_j||e] is split into W_dst x_i + W_src x_j + W_e e (identical function).
        self.lin_src = nn.Linear(dim, heads * c, bias=share_weights)    # also the message transform W_h
        self.lin_dst = self.lin_src if share_weights else nn.Linear(dim, heads * c, bias=True)
        # phi: edge-attribute encoder over [weight, is_intra, is_inter]
        self.edge_enc = nn.Linear(3, edge_dim)
        self.lin_edge = nn.Linear(edge_dim, heads * c, bias=False)
        self.att = nn.Parameter(torch.empty(1, 1, 1, 1, heads, self.c))
        if gamma_fixed:   # E3 V5: same value, not learnable (a buffer: not in parameters(), not updated)
            self.register_buffer("log_gamma", torch.tensor(float(gamma_init)).log())
        else:
            self.log_gamma = nn.Parameter(torch.tensor(float(gamma_init)).log())  # gamma > 0
        self.ablate_intra, self.ablate_inter = bool(ablate_intra), bool(ablate_inter)
        self.res = nn.Linear(dim, dim, bias=False) if residual == "linear" else nn.Identity()  # W x_i, Eq. 5
        self.bias = nn.Parameter(torch.zeros(dim))
        self.slope = negative_slope
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.att)

    def forward(self, x, nbr_idx, nbr_w, nbr_mask, node_mask, inter_weight: float = 1.0,
                return_attention: bool = False):
        # x [B,L,N,F]; nbr_* [B,L,N,K]; node_mask [B,N]
        B, L, N, Fd = x.shape
        K = nbr_idx.shape[-1]
        H, C = self.h, self.c
        xs = self.lin_src(x).view(B, L, N, H, C)
        xd = self.lin_dst(x).view(B, L, N, H, C)

        # gather source features of the k intra-layer neighbours: [B,L,N,K,H,C]
        gidx = nbr_idx.reshape(B, L, N * K, 1, 1).expand(-1, -1, -1, H, C)
        xs_intra = torch.gather(xs, 2, gidx).view(B, L, N, K, H, C)
        # inter-layer source: the same token one layer below (none for the first layer)
        xs_inter = torch.cat([torch.zeros_like(xs[:, :1]), xs[:, :-1]], dim=1).unsqueeze(3)
        xs_all = torch.cat([xs_intra, xs_inter], dim=3)                       # [B,L,N,K+1,H,C]

        # edge attributes
        ones = torch.ones_like(nbr_w)
        e_intra = torch.stack([nbr_w, ones, torch.zeros_like(nbr_w)], dim=-1)            # [B,L,N,K,3]
        e_inter = torch.tensor([inter_weight, 0.0, 1.0], device=x.device, dtype=nbr_w.dtype)
        e_inter = e_inter.view(1, 1, 1, 1, 3).expand(B, L, N, 1, 3)
        e = self.lin_edge(self.edge_enc(torch.cat([e_intra, e_inter], dim=3).to(x.dtype)))
        e = e.view(B, L, N, K + 1, H, C)

        s = F.leaky_relu(xd.unsqueeze(3) + xs_all + e, self.slope)
        s = (s * self.att).sum(-1).float()                                     # [B,L,N,K+1,H]

        # masks: intra from nbr_mask, inter exists for layers >= 1; only real nodes
        inter_mask = torch.zeros(B, L, N, 1, dtype=torch.bool, device=x.device)
        if not self.ablate_inter:
            inter_mask[:, 1:] = True
        if self.ablate_intra:     # E3 V2: no intra-layer edge enters the softmax
            nbr_mask = torch.zeros_like(nbr_mask)
        valid = torch.cat([nbr_mask, inter_mask], dim=3) & node_mask[:, None, :, None]
        # partitioned softmax (Eq. 4): exp(s) on intra, gamma*exp(s) on inter edges
        part = torch.zeros(K + 1, device=x.device)
        part[K] = self.log_gamma
        s = s + part.view(1, 1, 1, K + 1, 1)
        s = s.masked_fill(~valid.unsqueeze(-1), NEG_INF)
        alpha = torch.softmax(s, dim=3) * valid.unsqueeze(-1)                 # zero for empty rows
        alpha_d = self.drop(alpha).to(xs_all.dtype)

        msg = (alpha_d.unsqueeze(-1) * xs_all).sum(3)                          # [B,L,N,H,C]
        msg = msg.reshape(B, L, N, Fd) if self.reduce == "concat" else msg.mean(3)  # Concat (Eq. 5) or mean
        z = F.gelu(msg + self.res(x) + self.bias)
        z = z * node_mask[:, None, :, None].to(z.dtype)
        return (z, alpha) if return_attention else (z, None)


class NodeWiseLayer(nn.Module):
    """E3 V4 (model.node_wise): no message passing. z = GELU(Linear(x) + x), Linear d_gnn -> d_gnn with bias;
    the same call signature as MultiplexGATv2Layer (the edges are accepted and ignored)."""

    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x, nbr_idx, nbr_w, nbr_mask, node_mask, inter_weight: float = 1.0,
                return_attention: bool = False):
        z = F.gelu(self.lin(x) + x)
        z = z * node_mask[:, None, :, None].to(z.dtype)
        return (z, None) if return_attention else (z, None)


class LA2(nn.Module):
    """Adaptive layer-wise attention awareness (Eqs. 6-8)."""

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.W = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1, bias=False)

    def forward(self, z, node_mask):
        B, L, N, Fd = z.shape
        score = self.w(F.leaky_relu(self.W(z), 0.2)).squeeze(-1).float()     # [B,L,N]
        m = node_mask[:, None, :].expand(B, L, N)
        score = score.masked_fill(~m, NEG_INF)
        omega = torch.softmax(score.view(B, -1), dim=-1).view(B, L, N) * m    # softmax over all nodes
        return omega, omega.sum(-1)                                           # omega, beta [B,L]


class TrackLGD(nn.Module):
    def __init__(self, d_model: int, d_gnn: int = 256, gnn_layers: int = 1, heads: int = 4,
                 edge_dim: int = 16, gamma_init: float = 1.0, la2_hidden: int = 128,
                 mlp_hidden: int = 256, dropout: float = 0.1, use_la2: bool = True,
                 grad_checkpointing: bool = False, inter_layer_weight: float = 1.0,
                 head_dim: int | None = None, head_reduce: str = "concat", share_weights: bool = False,
                 residual: str = "linear", readout_scope: str = "all", n_side: int = 0,
                 mean_rep: str = "none", mean_rep_layer: int | None = None, n_layers: int = 32,
                 ablate_intra: bool = False, ablate_inter: bool = False, node_wise: bool = False,
                 gamma_fixed: bool = False):
        """TrackLGD+ options (defaults = the reproduction):
        readout_scope  all (paper: LA2 + max pool over every node) | answer (message passing still
                       over all tokens; LA2 and max pool only over answer-token nodes)
        n_side         number of per-answer side features (length, token log-probs, entropy)
                       concatenated to the pooled graph vector before the MLP (0 = none)
        mean_rep       none | mix | layer: also feed the mean of the ANSWER tokens' hidden states
                       (the linear_mean probe's input) to the MLP, alongside the graph readout.
                       mix = softmax-weighted sum over all layers, weights learned on train
                       (scalar mix, Peters et al. 2018: no validation choice); layer = one fixed
                       1-indexed layer (mean_rep_layer). Projected LayerNorm -> Linear(d_model, d_gnn).
        E3 switches (§31; default False = unchanged): ablate_intra, ablate_inter, gamma_fixed (passed to every
        GATv2 layer) and node_wise (NodeWiseLayer instead of MultiplexGATv2Layer; refuses the other three).
        """
        super().__init__()
        assert readout_scope in ("all", "answer")
        assert mean_rep in ("none", "mix", "layer")
        if mean_rep == "layer" and not (mean_rep_layer and 1 <= int(mean_rep_layer) <= n_layers):
            raise ValueError("model.mean_rep=layer needs model.mean_rep_layer in 1..num_layers")
        self.readout_scope, self.n_side = readout_scope, int(n_side)
        self.mean_rep, self.mean_rep_layer = mean_rep, mean_rep_layer
        if mean_rep != "none":
            self.mix_w = nn.Parameter(torch.zeros(n_layers)) if mean_rep == "mix" else None
            self.mean_norm = nn.LayerNorm(d_model)
            self.mean_proj = nn.Linear(d_model, d_gnn)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_gnn)
        if node_wise:
            if ablate_intra or ablate_inter or gamma_fixed:
                raise ValueError("model.node_wise has no edges or gamma: do not combine it with the other E3 switches")
            self.convs = nn.ModuleList([NodeWiseLayer(d_gnn) for _ in range(gnn_layers)])
        else:
            self.convs = nn.ModuleList([MultiplexGATv2Layer(d_gnn, heads, edge_dim, dropout, gamma_init,
                                                            head_dim=head_dim, head_reduce=head_reduce,
                                                            share_weights=share_weights, residual=residual,
                                                            ablate_intra=ablate_intra, ablate_inter=ablate_inter,
                                                            gamma_fixed=gamma_fixed)
                                        for _ in range(gnn_layers)])
        self.use_la2 = use_la2
        self.la2 = LA2(d_gnn, la2_hidden) if use_la2 else None
        n_rep = 3 if mean_rep != "none" else 2
        self.classifier = nn.Sequential(nn.Linear(n_rep * d_gnn + self.n_side, mlp_hidden), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(mlp_hidden, 2))
        self.grad_ckpt = grad_checkpointing
        self.inter_w = inter_layer_weight

    @classmethod
    def from_config(cls, cfg: dict, d_model: int) -> "TrackLGD":
        m = cfg["model"]
        return cls(d_model=d_model, d_gnn=m["d_gnn"], gnn_layers=m["gnn_layers"], heads=m["heads"],
                   edge_dim=m["edge_dim"], gamma_init=m["gamma_init"], la2_hidden=m["la2_hidden"],
                   mlp_hidden=m["mlp_hidden"], dropout=m["dropout"], use_la2=m["use_la2"],
                   grad_checkpointing=m["grad_checkpointing"],
                   inter_layer_weight=cfg["graph"]["inter_layer_weight"],
                   head_dim=m.get("head_dim"), head_reduce=m.get("head_reduce", "concat"),
                   share_weights=m.get("share_weights", False), residual=m.get("residual", "linear"),
                   readout_scope=m.get("readout_scope", "all"), n_side=len(side_feature_names(m)),
                   mean_rep=m.get("mean_rep", "none"), mean_rep_layer=m.get("mean_rep_layer"),
                   n_layers=len(cfg["graph"]["layers"] or []) or cfg["llm"]["num_layers"],
                   ablate_intra=bool(cfg["graph"].get("ablate_intra", False)),
                   ablate_inter=bool(cfg["graph"].get("ablate_inter", False)),
                   node_wise=bool(m.get("node_wise", False)), gamma_fixed=bool(m.get("gamma_fixed", False)))

    def param_counts(self) -> dict:
        """Trainable parameters, total and without LayerNorm + 4096->d_gnn projection (see
        docs/architecture_reconstruction.md: the paper's 86K cannot include that projection)."""
        n = lambda mod: sum(p.numel() for p in mod.parameters() if p.requires_grad)
        tot = n(self)
        return {"total": tot, "projection": n(self.norm) + n(self.proj),
                "after_projection": tot - n(self.norm) - n(self.proj)}

    def answer_mean(self, hidden, node_mask, answer_mask):
        """Mean over answer tokens of the raw hidden states, mixed over layers -> [B, d_gnn]."""
        am = node_mask if answer_mask is None else (answer_mask & node_mask)
        am = torch.where(am.any(-1, keepdim=True), am, node_mask).to(hidden.dtype)    # empty answer: all
        mean = torch.einsum("blnd,bn->bld", hidden, am) / am.sum(-1).clamp(min=1)[:, None, None]
        if self.mean_rep == "mix":
            mean = torch.einsum("bld,l->bd", mean.float(), torch.softmax(self.mix_w.float(), 0))
        else:
            mean = mean[:, int(self.mean_rep_layer) - 1].float()
        return self.mean_proj(self.mean_norm(mean.to(self.mean_norm.weight.dtype)))

    def forward(self, hidden, nbr_idx, nbr_w, nbr_mask, node_mask, return_attention: bool = False,
                answer_mask=None, side=None):
        rep = self.answer_mean(hidden, node_mask, answer_mask) if self.mean_rep != "none" else None
        x = self.proj(self.norm(hidden))                                      # Eq. 1
        node_f = node_mask[:, None, :, None].to(x.dtype)
        x = x * node_f
        for conv in self.convs:
            if self.grad_ckpt and self.training:
                x, _ = checkpoint(conv, x, nbr_idx, nbr_w, nbr_mask, node_mask, self.inter_w,
                                  use_reentrant=False)
            else:
                x, _ = conv(x, nbr_idx, nbr_w, nbr_mask, node_mask, self.inter_w)
        B, L, N, Fd = x.shape
        ro = node_mask
        if self.readout_scope == "answer":
            if answer_mask is None:
                raise ValueError("readout_scope=answer needs answer_mask (graph_dataset.collate_graphs)")
            ro = answer_mask & node_mask
            ro = torch.where(ro.any(-1, keepdim=True), ro, node_mask)  # empty answer: fall back to all nodes
        m = ro[:, None, :].expand(B, L, N)
        if self.use_la2:
            omega, beta = self.la2(x, ro)
        else:  # "TrackLGD w/o LA2": plain mean pooling
            omega = m.float() / m.float().sum((1, 2), keepdim=True)
            beta = omega.sum(-1)
        weighted = (omega.unsqueeze(-1).to(x.dtype) * x).sum((1, 2))         # [B,F]
        maxpool = x.masked_fill(~m.unsqueeze(-1), torch.finfo(x.dtype).min).amax((1, 2))
        feats = [weighted, maxpool]
        if rep is not None:
            feats.append(rep.to(weighted.dtype))
        if self.n_side:
            if side is None or side.shape[-1] != self.n_side:
                raise ValueError(f"model expects {self.n_side} side features")
            feats.append(side.to(weighted.dtype))
        hid = self.classifier[:-1](torch.cat(feats, dim=-1))   # same ops as self.classifier(...), split so
        logits = self.classifier[-1](hid).float()               # the TrackLGD+ hook can read the hidden layer
        return {"logits": logits, "omega": omega, "beta": beta, "hidden": hid}


def classification_loss(logits: torch.Tensor, labels: torch.Tensor, kind: str = "ce",
                        label_smoothing: float = 0.0, class_weight: torch.Tensor | None = None,
                        sce_alpha: float = 1.0, sce_beta: float = 1.0) -> torch.Tensor:
    """TrackLGD+ classification term (default "ce" = the paper's cross-entropy).
    ce   cross-entropy, optionally with label smoothing (Szegedy et al. 2016) and class weights
    sce  symmetric cross-entropy (Wang et al., ICCV 2019): alpha * CE + beta * reverse CE, with
         log(0) clipped to -4 as in the paper; robust to label noise."""
    w = class_weight.to(logits.device, logits.dtype) if class_weight is not None else None
    ce = F.cross_entropy(logits, labels, weight=w, label_smoothing=label_smoothing)
    if kind == "ce":
        return ce
    if kind == "sce":
        p = torch.softmax(logits.float(), -1).clamp(1e-7, 1.0)
        onehot = F.one_hot(labels, logits.shape[-1]).float().clamp(1e-4, 1.0)
        rce = -(p * torch.log(onehot)).sum(-1)
        if w is not None:
            rce = rce * w[labels]
            rce = rce.sum() / w[labels].sum()
        else:
            rce = rce.mean()
        return sce_alpha * ce + sce_beta * rce
    raise ValueError(f"unknown train.loss {kind!r}")


def tracklgd_loss(out: dict, labels: torch.Tensor, lam: float = 1.0, eps: float = 1e-9,
                  norm: str = "none", node_mask: torch.Tensor | None = None, ce_fn=None) -> tuple:
    """L = CE + lambda * H(omega)   (Eqs. 9-10). H is summed over nodes, averaged over graphs.

    norm="log_nodes" divides each graph's H by ln(#nodes) so it lies in [0, 1] whatever the
    graph size (the paper does not say whether H is normalised; with ~3,000 nodes the raw H
    starts near 8 and dwarfs the cross-entropy).
    """
    ce = ce_fn(out["logits"], labels) if ce_fn is not None else F.cross_entropy(out["logits"], labels)
    om = out["omega"].float()
    ent = -(om * torch.log(om + eps)).sum((1, 2))
    if norm == "log_nodes":
        n = om.shape[1] * (node_mask.sum(-1).float() if node_mask is not None else om.shape[2])
        ent = ent / torch.log(n.clamp(min=2.0))
    elif norm != "none":
        raise ValueError(f"unknown entropy_norm {norm!r}")
    ent = ent.mean()
    return ce + lam * ent, ce.detach(), ent.detach()
