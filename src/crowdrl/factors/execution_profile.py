"""Execution profile omega_s: how a rebalance is spread over s = 0..S days.

Estimated from the event-time pattern of order imbalance around formation
dates in the first part of the sample, then frozen (walk-forward safe).
"""
from __future__ import annotations

import numpy as np


def default_profile(S: int = 4, decay: float = 0.6) -> np.ndarray:
    w = decay ** np.arange(S + 1)
    return w / w.sum()


def estimate_profile(order_imbalance: np.ndarray, trade_vec: np.ndarray, formation: np.ndarray,
                     S: int = 4, min_events: int = 3, shrink_events: float = 12.0) -> np.ndarray:
    """Estimate omega by regressing OI_{t+s} on d_t cross-sectionally, event by event.

    order_imbalance: (T, N) signed dollar order imbalance (NaN = missing, dropped)
    trade_vec:       (T, N) per-dollar trade vector d_t (non-zero on formation dates)
    formation:       (T,) bool
    The slope at lag s is proportional to kappa * omega_s; normalising the
    non-negative slopes to sum to one removes kappa.  Falls back to the default
    profile when there are too few events or the slopes are all non-positive.
    """
    T = order_imbalance.shape[0]
    events = np.flatnonzero(formation)
    slopes = np.zeros(S + 1)
    counts = np.zeros(S + 1)
    for t0 in events:
        d = trade_vec[t0]
        for s in range(S + 1):
            t = t0 + s
            if t >= T:
                break
            y = order_imbalance[t]
            ok = np.isfinite(y) & np.isfinite(d) & (d != 0)
            if ok.sum() < 5:
                continue
            x = d[ok]
            slopes[s] += (x @ y[ok]) / (x @ x)
            counts[s] += 1
    if (counts >= min_events).sum() < S + 1:
        return default_profile(S)
    slopes = np.maximum(slopes / np.maximum(counts, 1), 0.0)
    if slopes.sum() <= 0:
        return default_profile(S)
    est = slopes / slopes.sum()
    # with few formation events the estimate is mostly noise: shrink toward the default profile
    n = counts.min()
    lam = n / (n + shrink_events)
    w = lam * est + (1 - lam) * default_profile(S)
    return w / w.sum()
