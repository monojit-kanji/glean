"""Noise- and shortcut-robust detection (amendments A10, A11 / D6).

One latent true label z per answer (1 = hallucination). The detector p(z | x) is learned jointly with a
model of each automatic labeller's errors, and the errors may depend on answer length:

    P(y_l = 1 | z, len) = sigmoid(a[l, z] + b[l, z] * len)        len = standardised log(1 + n_answer)

With b = 0 this is the Dawid-Skene / Raykar et al. (2010) "learning from crowds" model. The length
terms let a labeller be biased against long answers (e.g. ROUGE: Janiak et al. 2025) without that bias
leaking into z. Training maximises the marginal likelihood over z:

    sum_i log sum_z p(z | x_i) prod_l P(y_il | z, len_i)          (missing labels are skipped)

Human ANCHOR labels (docs/manual_labels/human_split.json, "anchor" half only, D3) fix z for their items:
the term becomes log p(z = h_i | x_i) + log prod_l P(y_il | h_i, len_i).

Conditional length removal: a length adversary sits behind a gradient-reversal layer (Ganin & Lempitsky
2015) on the detector's representation h. It predicts length WITHIN each latent class (one head per z,
weighted by the detached posterior over z), so h is pushed towards h independent of len given z. Length
information that z itself carries is kept. `adversary="marginal"` is the plain (unconditional) ablation.

Correlated labellers (optional, `families=`): labellers sharing a mechanism form a family with one joint
distribution over its label patterns (FamilyNoise); families are assumed conditionally independent given
z. The hidden state x is a further view of z, which is what makes the model usable with few families.

At inference only the detector is used: score = p(z = 1 | x). No labeller, length or human label is needed.

Ablations (A10): noise model on/off (off = plain BCE on the dataset's primary labels), length-dependent
noise on/off (b = 0), adversary conditional / marginal / off.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ gradient reversal
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Identity forward; multiplies the gradient by -lam backward."""
    return _GradReverse.apply(x, lam)


def dann_lambda(progress: float, lam_max: float) -> float:
    """Ganin et al. (2016) ramp: 0 at the start, -> lam_max; progress in [0, 1]."""
    return lam_max * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)


def ramp_progress(epoch: int, ramp_epochs: int) -> float:
    return min(1.0, epoch / max(1, ramp_epochs))


class NSRHead(nn.Module):
    """The method's extra parts for an EXTERNAL detector (the TrackLGD+ hook): labeller-noise model and
    length adversary. The detector itself is unchanged; only its loss changes (nsr_objective)."""

    def __init__(self, d_h: int, n_labellers: int, families: list[list[int]] | None, length_dependent: bool,
                 adversary: str | None, adv_hidden: int = 32, init_acc: float = 0.85, adv_kind: str = "mse",
                 adv_norm: bool = False, cuts=None):
        super().__init__()
        if adversary not in (None, "conditional", "marginal"):
            raise ValueError(f"adversary must be None, 'conditional' or 'marginal', got {adversary!r}")
        if not n_labellers:
            self.noise = None
        elif families is None:
            self.noise = LabellerNoise(n_labellers, length_dependent, init_acc)
        else:
            self.noise = FamilyNoise(families, n_labellers, length_dependent, init_acc)
        self.adv = (LengthAdversary(d_h, adv_hidden, adversary == "conditional", adv_kind, adv_norm, cuts)
                    if adversary else None)


# ------------------------------------------------------------------ labeller noise
def _logit(p: float) -> float:
    return math.log(p / (1 - p))


class LabellerNoise(nn.Module):
    """Per labeller l and latent class z: P(y_l = 1 | z, len) = sigmoid(a[l, z] + b[l, z] * len).
    Column z = 0 is the false-positive rate, z = 1 the true-positive rate. Initialised diagonally dominant
    (accuracy init_acc for every labeller), which fixes the orientation of z together with the anchors."""

    def __init__(self, n_labellers: int, length_dependent: bool = True, init_acc: float = 0.85):
        super().__init__()
        a0 = torch.tensor([[_logit(1 - init_acc), _logit(init_acc)]] * n_labellers)
        self.register_buffer("a0", a0.clone())
        self.a = nn.Parameter(a0)
        self.length_dependent = length_dependent
        if length_dependent:
            self.b = nn.Parameter(torch.zeros(n_labellers, 2))
        else:
            self.register_buffer("b", torch.zeros(n_labellers, 2))

    def logits(self, ell: torch.Tensor) -> torch.Tensor:                    # (N, L, 2)
        return self.a[None] + self.b[None] * ell[:, None, None]

    def log_lik(self, Y: torch.Tensor, M: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        """log P(Y_i | z, len_i) for z = 0, 1 -> (N, 2). Y, M: (N, L); M = 1 where the label exists."""
        lg = self.logits(ell)
        y = Y[:, :, None].expand_as(lg)
        ll = -F.binary_cross_entropy_with_logits(lg, y, reduction="none")
        return (ll * M[:, :, None]).sum(1)

    def rates(self, ell: torch.Tensor) -> torch.Tensor:                     # (N, L, 2) = P(y=1 | z, len)
        return torch.sigmoid(self.logits(ell))

    def penalty(self) -> torch.Tensor:
        """Weak Gaussian prior: a towards its (accurate) init, b towards 0."""
        return ((self.a - self.a0) ** 2).sum() + (self.b ** 2).sum()

    @torch.no_grad()
    def init_from_anchors(self, Y, M, H, Hm, smooth: float = 1.0):
        """a[l, z] = logit of the Laplace-smoothed P(y_l = 1 | z) on the human-anchored items; b stays 0.
        This anchors the orientation of z (which class is 'hallucination') to the human labels."""
        for z in (0, 1):
            sel = Hm.bool() & (H.long() == z)
            for l in range(self.a.shape[0]):
                s_ = sel & (M[:, l] > 0)
                p = (Y[s_, l].sum() + smooth) / (s_.sum() + 2 * smooth)
                self.a[l, z] = torch.log(p / (1 - p))
        self.a0.copy_(self.a.detach())


class FamilyNoise(nn.Module):
    """Labellers that share a mechanism (e.g. fuzzy match, match_or_rouge and rouge_diff all score lexical
    overlap with the same references) make correlated errors, and the per-labeller model above, which
    assumes conditional independence given z, then counts them as independent votes. Here each FAMILY of
    k labellers has one categorical distribution over its 2^k label patterns:

        P(pattern | z, len) = softmax_patterns(A[f][:, z] + B[f][:, z] * len)

    so errors are free to be correlated inside a family; families are conditionally independent given z
    (and of x given z). A family of one labeller is the per-labeller model. Missing labels inside a family
    are marginalised over the patterns that agree with the observed ones."""

    def __init__(self, families: list[list[int]], n_labellers: int, length_dependent: bool = True,
                 init_acc: float = 0.85):
        super().__init__()
        flat = sorted(i for f in families for i in f)
        if flat != list(range(n_labellers)):
            raise ValueError(f"families {families} must partition labellers 0..{n_labellers - 1} exactly once")
        if max(len(f) for f in families) > 4:
            raise ValueError("families of more than 4 labellers are not supported (2^k patterns)")
        self.families, self.length_dependent = [list(f) for f in families], length_dependent
        self.A, self.B = nn.ParameterList(), nn.ParameterList() if length_dependent else None
        self._pat = []
        for k, f in enumerate(self.families):
            pats = torch.tensor([[(p >> j) & 1 for j in range(len(f))] for p in range(2 ** len(f))], dtype=torch.float32)
            self.register_buffer(f"pat{k}", pats)
            self._pat.append(f"pat{k}")
            # independent, diagonally dominant init: log P(pattern | z) = sum_j log P(bit_j | z)
            q = torch.tensor([1 - init_acc, init_acc])                       # P(y = 1 | z)
            init = (pats[:, :, None] * torch.log(q) + (1 - pats[:, :, None]) * torch.log(1 - q)).sum(1)   # (P, 2)
            self.A.append(nn.Parameter(init.clone()))
            if length_dependent:
                self.B.append(nn.Parameter(torch.zeros_like(init)))
        self.register_buffer("_A0", torch.cat([a.detach().flatten() for a in self.A]))

    def _logp(self, k: int, ell: torch.Tensor) -> torch.Tensor:              # (N, P, 2) log P(pattern | z)
        lg = self.A[k][None] + (self.B[k][None] * ell[:, None, None] if self.length_dependent else 0)
        return torch.log_softmax(lg, 1)

    def log_lik(self, Y: torch.Tensor, M: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(len(Y), 2, device=Y.device)
        for k, f in enumerate(self.families):
            pats = getattr(self, self._pat[k])                                # (P, k)
            y, m = Y[:, f], M[:, f]                                           # (N, k)
            ok = ((pats[None] == y[:, None]) | (m[:, None] == 0)).all(-1)     # (N, P) patterns consistent
            lp = self._logp(k, ell).masked_fill(~ok[:, :, None], float("-inf"))
            out = out + torch.logsumexp(lp, 1)
        return out

    def rates(self, ell: torch.Tensor) -> torch.Tensor:                      # (N, L, 2) marginal P(y_l=1|z,len)
        L = sum(len(f) for f in self.families)
        out = torch.zeros(len(ell), L, 2, device=ell.device)
        for k, f in enumerate(self.families):
            p = self._logp(k, ell).exp()                                      # (N, P, 2)
            pats = getattr(self, self._pat[k])
            for j, l in enumerate(f):
                out[:, l, :] = (p * pats[None, :, j, None]).sum(1)
        return out

    def penalty(self) -> torch.Tensor:
        a = torch.cat([x.flatten() for x in self.A])
        pen = ((a - self._A0) ** 2).sum()
        if self.length_dependent:
            pen = pen + sum((x ** 2).sum() for x in self.B)
        return pen

    @torch.no_grad()
    def init_from_anchors(self, Y, M, H, Hm, smooth: float = 1.0):
        """Pattern frequencies per class on the human-anchored items (Laplace-smoothed); slopes stay 0."""
        for k, f in enumerate(self.families):
            pats = getattr(self, self._pat[k])
            for z in (0, 1):
                sel = (Hm.bool() & (H.long() == z) & (M[:, f] > 0).all(1))
                cnt = ((Y[sel][:, f][:, None] == pats[None]).all(-1)).sum(0).float()   # (P,)
                self.A[k][:, z] = torch.log((cnt + smooth) / (cnt.sum() + smooth * len(pats)))
        self._A0.copy_(torch.cat([a.detach().flatten() for a in self.A]))


# ------------------------------------------------------------------ length adversary
class LengthAdversary(nn.Module):
    """Predicts answer length from h, behind gradient reversal. conditional=True: one head per latent class,
    weighted by the (detached) posterior over z, so only length information beyond z is removed.

    kind="mse" (A12 as first implemented): regresses standardised length. Found on 2026-11-13 to be
    unbounded on real data: the detector maximises the adversary's squared error by scaling or flipping h
    (TrackLGD loss -> thousands; linear backbone: a fresh probe recovers length BETTER, R2 0.63 -> 0.87).
    kind="bins" with norm=True (A14 proposal): h is layer-normalised (no affine) before the adversary,
    so its scale can't be exploited, and the adversary classifies length into the train tertiles with
    cross-entropy, as the domain classifier of Ganin et al. (2016)."""

    def __init__(self, d: int, hidden: int = 32, conditional: bool = True, kind: str = "mse", norm: bool = False,
                 cuts=None):
        super().__init__()
        if kind not in ("mse", "bins"):
            raise ValueError(f"adversary kind must be 'mse' or 'bins', got {kind!r}")
        self.conditional, self.kind, self.norm = conditional, kind, norm
        k = 1 if kind == "mse" else 3
        # not saved in checkpoints (persistent=False): N2a's saved models predate it and must still load
        self.register_buffer("cuts", torch.as_tensor(cuts if cuts is not None else [-0.43, 0.43], dtype=torch.float32),
                             persistent=False)
        mk = lambda: nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, k))
        self.heads = nn.ModuleList([mk() for _ in range(2 if conditional else 1)])

    def _per_item(self, hd, h, ell):
        if self.kind == "mse":
            return (hd(h).squeeze(-1) - ell) ** 2
        y = torch.bucketize(ell, self.cuts.to(ell.device))
        return F.cross_entropy(hd(h), y, reduction="none")

    def loss(self, h: torch.Tensor, ell: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.norm:
            h = F.layer_norm(h, h.shape[-1:])
        if not self.conditional:
            return self._per_item(self.heads[0], h, ell).mean()
        se = torch.stack([self._per_item(hd, h, ell) for hd in self.heads], 1)     # (N, 2)
        return (w * se).sum(1).mean()


# ------------------------------------------------------------------ model
class LinearEncoder(nn.Module):
    """Linear-probe backbone: h = W x (the whole detector stays linear in x)."""

    def __init__(self, d_in: int, d_h: int = 64):
        super().__init__()
        self.lin = nn.Linear(d_in, d_h)

    def forward(self, x):
        return self.lin(x)


class NSRModel(nn.Module):
    """encoder -> h -> logit of p(z = 1 | x); plus the labeller-noise model and the length adversary.
    Any encoder returning (N, d_h) works (the TrackLGD+ graph readout is the other backbone)."""

    def __init__(self, encoder: nn.Module, d_h: int, n_labellers: int, length_dependent: bool = True,
                 adversary: str | None = "conditional", adv_hidden: int = 32, init_acc: float = 0.85,
                 families: list[list[int]] | None = None, adv_kind: str = "mse", adv_norm: bool = False, cuts=None):
        super().__init__()
        if adversary not in (None, "conditional", "marginal"):
            raise ValueError(f"adversary must be None, 'conditional' or 'marginal', got {adversary!r}")
        self.encoder, self.head = encoder, nn.Linear(d_h, 1)
        if not n_labellers:
            self.noise = None
        elif families is None:                     # one confusion model per labeller (D6 as specified)
            self.noise = LabellerNoise(n_labellers, length_dependent, init_acc)
        else:                                      # correlated labellers grouped by mechanism
            self.noise = FamilyNoise(families, n_labellers, length_dependent, init_acc)
        self.adv = (LengthAdversary(d_h, adv_hidden, adversary == "conditional", adv_kind, adv_norm, cuts)
                    if adversary else None)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h).squeeze(-1)

    @torch.no_grad()
    def score(self, x) -> torch.Tensor:
        return torch.sigmoid(self.forward(x)[1])


@dataclass
class Batch:
    x: torch.Tensor                       # (N, d) inputs of the encoder
    ell: torch.Tensor                     # (N,) standardised log length
    Y: torch.Tensor | None = None         # (N, L) labeller labels in {0, 1}
    M: torch.Tensor | None = None         # (N, L) 1 = label present
    H: torch.Tensor | None = None         # (N,) human anchor label (any value where Hm = 0)
    Hm: torch.Tensor | None = None        # (N,) 1 = anchor present
    y_primary: torch.Tensor | None = None # (N,) labels for the noise-model-OFF ablation


def nsr_objective(f: torch.Tensor, h: torch.Tensor, noise, adv, ell: torch.Tensor, lam: float,
                  Y=None, M=None, H=None, Hm=None, use_noise: bool = True, reg: float = 1e-2,
                  anchor_weight: float = 1.0, base_loss: torch.Tensor | None = None, y_primary=None):
    """Loss of the method for ANY detector: f = logit of p(z = 1 | x) (N,), h = the representation the
    detector's last linear layer reads (N, d). Shared by the linear driver and the TrackLGD+ hook.
      use_noise=True : marginal likelihood over z with the labeller-noise model (+ human anchors)
      use_noise=False: base_loss (the detector's usual loss on y_primary) is the main term
    plus the length adversary behind gradient reversal (weights = detached posterior over z, or the
    one-hot y_primary without the noise model). Returns (loss, parts)."""
    f = f.float()
    logp = torch.stack([F.logsigmoid(-f), F.logsigmoid(f)], 1)              # log p(z | x), (N, 2)
    parts = {}
    anchored = Hm is not None and bool(Hm.any())
    if use_noise:
        joint = logp + noise.log_lik(Y, M, ell)
        marg = torch.logsumexp(joint, 1)
        if anchored:
            anch = joint.gather(1, H.long().clamp(0, 1)[:, None]).squeeze(1)
            w = torch.where(Hm.bool(), torch.full_like(marg, anchor_weight), torch.ones_like(marg))
            nll = -(w * torch.where(Hm.bool(), anch, marg)).sum() / w.sum()
        else:
            nll = -marg.mean()
        post = torch.softmax(joint, 1)
        if anchored:
            post = torch.where(Hm.bool()[:, None], F.one_hot(H.long().clamp(0, 1), 2).float(), post)
        loss = nll + reg * noise.penalty() / max(1, len(f))
        parts["nll"] = float(nll)
    else:
        if base_loss is None:
            base_loss = F.binary_cross_entropy_with_logits(f, y_primary.float())
        loss = base_loss
        post = F.one_hot(y_primary.long(), 2).float()
        parts["base"] = float(base_loss)
    if adv is not None and lam > 0:
        a = adv.loss(grad_reverse(h.float(), lam), ell.float(), post.detach())
        loss = loss + a
        parts["adv_mse"] = float(a)
    return loss, parts


def nsr_loss(model: NSRModel, b: Batch, lam: float, use_noise: bool = True, reg: float = 1e-2,
             anchor_weight: float = 1.0):
    """NSRModel wrapper of nsr_objective. With use_noise=False the detector is trained by plain BCE on
    b.y_primary (the dataset's current labels), and the adversary's class weights are those labels."""
    h, f = model(b.x)
    return nsr_objective(f, h, model.noise, model.adv, b.ell, lam, b.Y, b.M, b.H, b.Hm, use_noise, reg,
                         anchor_weight, None, b.y_primary)


@dataclass
class FitConfig:
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    lam_max: float = 1.0
    use_noise: bool = True
    patience: int = 10
    seed: int = 0
    reg: float = 1e-2
    anchor_weight: float = 1.0
    init_from_anchors: bool = True    # noise rates start from the anchored items' confusion (if any anchors)
    select_after_ramp: float = 0.9    # with an adversary: checkpoints count only once lam >= this * lam_max
    ramp_epochs: int | None = None    # lam reaches lam_max over this many epochs (None = the whole run)
    log_every: int = 0
    extra: dict = field(default_factory=dict)


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def fit_nsr(model: NSRModel, train: Batch, val_x: torch.Tensor, val_y: np.ndarray, cfg: FitConfig, log=None):
    """Mini-batch Adam. The checkpoint is chosen by val AUROC against the dataset's evaluation labels
    (as every TrackLGD+ run), so validation is used for the checkpoint only, never for the noise model."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if (cfg.use_noise and cfg.init_from_anchors and model.noise is not None and train.Hm is not None
            and train.Hm.sum() > 0):
        model.noise.init_from_anchors(train.Y, train.M, train.H, train.Hm)
    noise_params = {id(p) for p in model.noise.parameters()} if model.noise is not None else set()
    groups = [{"params": [p for p in model.parameters() if id(p) not in noise_params]},
              {"params": [p for p in model.parameters() if id(p) in noise_params], "weight_decay": 0.0}]
    opt = torch.optim.Adam(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)   # noise params: own prior only
    n = len(train.x)
    g = torch.Generator().manual_seed(cfg.seed)
    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(cfg.epochs):
        model.train()
        lam = dann_lambda(ramp_progress(ep, cfg.ramp_epochs or max(1, cfg.epochs - 1)), cfg.lam_max)
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            sub = Batch(**{k: (v[idx] if isinstance(v, torch.Tensor) else v) for k, v in train.__dict__.items()})
            loss, parts = nsr_loss(model, sub, lam, cfg.use_noise, cfg.reg, cfg.anchor_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        a = _auc(val_y, model.score(val_x).numpy())
        hist.append({"epoch": ep, "lam": lam, "val_auroc": a, **parts})
        if log and cfg.log_every and ep % cfg.log_every == 0:
            log(f"  epoch {ep:3d} lam {lam:.2f} val AUROC {a:.4f} {parts}")
        if model.adv is not None and cfg.lam_max > 0 and lam < cfg.select_after_ramp * cfg.lam_max:
            continue                      # adversary still ramping up: not a candidate checkpoint yet
        if a > best:
            best, bad = a, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_val_auroc": best, "history": hist}


# ------------------------------------------------------------------ diagnostics
@torch.no_grad()
def posterior(model: NSRModel, b: Batch) -> np.ndarray:
    """p(z = 1 | x, labels, len) on items with labeller labels (training-set diagnostic)."""
    _, f = model(b.x)
    logp = torch.stack([F.logsigmoid(-f), F.logsigmoid(f)], 1)
    return torch.softmax(logp + model.noise.log_lik(b.Y, b.M, b.ell), 1)[:, 1].numpy()


def length_leakage(h_tr, ell_tr, z_tr, h_te, ell_te, z_te) -> dict:
    """Removal check with a FRESH probe (Elazar & Goldberg 2018: the adversary itself under-reports
    leakage): R^2 of a ridge regression predicting length from h, marginal and within each class."""
    from sklearn.linear_model import Ridge
    out = {}
    r = Ridge(alpha=1.0).fit(h_tr, ell_tr)
    out["r2_marginal"] = float(r.score(h_te, ell_te))
    for c in (0, 1):
        mt, me = z_tr == c, z_te == c
        if mt.sum() > 5 and me.sum() > 5:
            out[f"r2_within_z{c}"] = float(Ridge(alpha=1.0).fit(h_tr[mt], ell_tr[mt]).score(h_te[me], ell_te[me]))
    return out
