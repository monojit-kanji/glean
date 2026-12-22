"""Semantic Entropy Probes (Kossen et al. 2024, arXiv 2406.15927), reimplemented from the paper.

A linear probe on one layer's hidden state predicts whether an answer's SEMANTIC ENTROPY is high; its
probability of "high" is the hallucination score. Training needs no correctness labels: the targets
come from sampling. Following the paper, entropy is binarised at the "best split" threshold, the
gamma that minimises the within-group sum of squared deviations of the two resulting groups.

Deviation from the paper, reported with every result: the entropy is the chain 3 `c_entropy`, i.e.
discrete semantic entropy over LEXICAL clusters (src/plus/sampling.py), not NLI clusters, because no
NLI model is on disk (beat_plan.md §9). Hidden state: the pooled last answer token (our nearest to the
paper's second-last-token position). Layer and C are chosen on validation AUROC against the
correctness labels, exactly like the other linear probes in src/plus/probes.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def best_split(se: np.ndarray) -> float:
    """Threshold gamma minimising SSE(low) + SSE(high); high = se >= gamma. Ties -> the smallest gamma."""
    v = np.sort(np.asarray(se, float))
    cands = np.unique(v)[1:]                         # every split leaving both groups non-empty
    if len(cands) == 0:
        raise ValueError("semantic entropy is constant: no split")
    best, g = np.inf, None
    for c in cands:
        lo, hi = v[v < c], v[v >= c]
        sse = ((lo - lo.mean()) ** 2).sum() + ((hi - hi.mean()) ** 2).sum()
        if sse < best - 1e-12:
            best, g = sse, float(c)
    return g


def sep_targets(se_train: np.ndarray) -> tuple[np.ndarray, float]:
    g = best_split(se_train)
    return (np.asarray(se_train) >= g).astype(int), g


def fit_sep(X_layers_tr, X_layers_va, se_tr, y_va, Cs=(0.01, 0.1, 1.0), standardise=None, auc=None):
    """X_layers_*: callables layer -> (N, d) arrays (or lists indexed by layer). Returns the best
    (val AUROC, {"layer", "C", "gamma", "high_share"}, val scores, fitted LR, scaler stats)."""
    t, g = sep_targets(se_tr)
    best = (-1.0, None, None, None, None)
    n_layers = len(X_layers_tr) if not callable(X_layers_tr) else None
    layers = range(n_layers) if n_layers is not None else X_layers_tr.layers
    for layer in layers:
        Xt = X_layers_tr[layer] if n_layers is not None else X_layers_tr(layer)
        Xv = X_layers_va[layer] if n_layers is not None else X_layers_va(layer)
        (Xt, Xv), stats = standardise(Xt, Xv)
        for C in Cs:
            lr = LogisticRegression(C=C, max_iter=2000).fit(Xt, t)
            pv = lr.predict_proba(Xv)[:, 1]
            a = auc(y_va, pv)
            if a > best[0]:
                best = (a, {"layer": layer + 1, "C": C, "gamma": g, "high_share": float(t.mean())}, pv, lr, stats)
    return best
