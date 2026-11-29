"""Mechanical trade vectors of canonical factor portfolios.

d^{(k)}_{i,t} = w^{(k)}_{i,t} - w^{(k)}_{i,t-1} (1 + r_{i,t}) / (1 + r^{(k)}_{p,t})

Between formation dates the strategy holds (w_t = drifted w_{t-1}) and the trade
vector is exactly zero.  On formation dates it is target minus drifted.
"""
from __future__ import annotations

import numpy as np

from .signals import drifted_weights


def trade_vectors(targets: np.ndarray, returns: np.ndarray, formation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute held weights and trade vectors for one strategy.

    targets:   (T, N) target weights (only rows with formation[t] are used)
    returns:   (T, N) returns r_t realised from t-1 to t
    formation: (T,) bool, True on formation (rebalance) dates
    Returns (held weights after trading at t, trade vector d_t), both (T, N).
    """
    T, N = targets.shape
    held = np.zeros((T, N))
    d = np.zeros((T, N))
    w = np.zeros(N)
    for t in range(T):
        w_drift = drifted_weights(w, returns[t]) if t > 0 else w
        if formation[t]:
            tgt = np.where(np.isfinite(targets[t]), targets[t], 0.0)
            d[t] = tgt - w_drift
            w = tgt
        else:
            w = w_drift
        held[t] = w
    return held, d


def apply_execution_profile(d: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Spread trades over days: out_t = sum_s omega_s d_{t-s}.  omega sums to 1."""
    T = d.shape[0]
    out = np.zeros_like(d)
    for s, w in enumerate(omega):
        if s >= T:
            break
        out[s:] += w * d[: T - s]
    return out


def monthly_formation(dates, day: str = "last") -> np.ndarray:
    """Formation flag on the last trading day of each month for a DatetimeIndex."""
    import pandas as pd

    idx = pd.DatetimeIndex(dates)
    per = idx.to_period("M")
    flag = np.zeros(len(idx), dtype=bool)
    if day == "last":
        flag[:-1] = per[:-1] != per[1:]
        flag[-1] = False  # month not known to be over
    else:
        flag[1:] = per[1:] != per[:-1]
    return flag


def annual_june_formation(dates) -> np.ndarray:
    """Formation flag on the last trading day of June (Fama-French timing)."""
    import pandas as pd

    idx = pd.DatetimeIndex(dates)
    m = monthly_formation(idx)
    return m & (idx.month == 6)
