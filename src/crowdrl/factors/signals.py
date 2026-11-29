"""Shared signal -> weight functions.

The *same* functions are used by the synthetic market (to generate the crowd's
mechanical trades) and by the real-data factor builder (to build canonical
factor portfolios from CRSP/Compustat).  Keeping one implementation guarantees
that what the simulator calls "the momentum crowd" is computed exactly the way
the empirical pipeline computes it.
"""
from __future__ import annotations

import numpy as np


def cross_sectional_rank(x: np.ndarray) -> np.ndarray:
    """Rank-transform a cross-section to (-0.5, 0.5); NaN stays NaN.

    Ties get the average rank.  Works on the last axis.
    """
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    flat_x = x.reshape(-1, x.shape[-1])
    flat_o = out.reshape(-1, x.shape[-1])
    for row in range(flat_x.shape[0]):
        v = flat_x[row]
        ok = np.isfinite(v)
        n = ok.sum()
        if n == 0:
            continue
        order = v[ok].argsort(kind="mergesort")
        ranks = np.empty(n)
        ranks[order] = np.arange(n, dtype=float)
        # average ties
        vals = v[ok]
        _, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
        if (counts > 1).any():
            sums = np.bincount(inv, weights=ranks)
            ranks = sums[inv] / counts[inv]
        flat_o[row, ok] = (ranks + 0.5) / n - 0.5
    return out


def long_short_weights(signal: np.ndarray, mode: str = "rank", quantile: float | None = None) -> np.ndarray:
    """Dollar-neutral, unit-gross long-short weights from a cross-sectional signal.

    mode="rank":   weights proportional to centred ranks (academic "rank-weighted").
    mode="linear": weights proportional to the demeaned signal.
    quantile:      if given (e.g. 0.3), only the top/bottom quantile is held,
                   equal weighted within each leg (Fama-French style sorts).

    Missing signal -> weight 0 and the stock is excluded from normalisation.
    Returns weights with sum(w) == 0 and sum(|w|) == 1 on the last axis.
    """
    s = np.asarray(signal, dtype=float)
    if quantile is not None:
        r = cross_sectional_rank(s)
        w = np.where(r >= 0.5 - quantile, 1.0, 0.0) - np.where(r < -0.5 + quantile, 1.0, 0.0)
        w = np.where(np.isfinite(r), w, 0.0)
        longs = (w > 0).sum(-1, keepdims=True)
        shorts = (w < 0).sum(-1, keepdims=True)
        w = np.where(w > 0, w / np.maximum(longs, 1), np.where(w < 0, w / np.maximum(shorts, 1), 0.0))
    else:
        if mode == "rank":
            w = cross_sectional_rank(s)
        elif mode == "linear":
            w = s - np.nanmean(s, axis=-1, keepdims=True)
        else:
            raise ValueError(f"unknown mode {mode}")
        w = np.where(np.isfinite(w), w, 0.0)
        w = w - w.mean(-1, keepdims=True) * (w != 0)  # keep zeros for missing names
    gross = np.abs(w).sum(-1, keepdims=True)
    return np.where(gross > 0, w / np.where(gross > 0, gross, 1.0), 0.0)


def drifted_weights(w_prev: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Weights after one period of buy-and-hold drift (long-short convention).

    w_{t-1} (1 + r_t) / (1 + r_p,t) with r_p = sum(w r).  For a dollar-neutral
    book r_p is a return on gross capital; we guard the denominator.
    Missing returns are treated as zero drift for that name (the weight is kept,
    not dropped), which is what a fund that cannot observe a price would hold.
    """
    r = np.where(np.isfinite(r), r, 0.0)
    rp = (w_prev * r).sum(-1, keepdims=True)
    return w_prev * (1.0 + r) / np.maximum(1.0 + rp, 1e-6)


def zscore(x: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Cross-sectional z-score on the last axis (NaN-aware), clipped."""
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x, axis=-1, keepdims=True)
    s = np.nanstd(x, axis=-1, keepdims=True)
    z = (x - m) / np.where(s > 0, s, 1.0)
    return np.clip(z, -clip, clip)
