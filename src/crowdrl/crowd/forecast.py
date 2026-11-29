"""Forecast of crowd flow over the next h days.

q_hat_{t+h} = sum_k kappa_hat_k sum_s omega_s d^{(k)}_{t+h-s}   (formations <= t only)
            - p_unwind * c * kappa_hat_k * w^{(k)}_t              (expected liquidation)
            + FIP_hat
Trade vectors formed at or before t are public information at t, so the part of
the execution profile that falls after t is genuinely forecastable.
"""
from __future__ import annotations

import numpy as np


def forecast_path(t: int, d: np.ndarray, held: np.ndarray, omega: np.ndarray, kappa_hat: np.ndarray,
                  p_unwind: float, unwind_speed: float, horizon: int = 5, fip: np.ndarray | None = None):
    """d, held: (K, T, N) per-dollar trade vectors / held weights.  Returns (horizon, N)."""
    K, T, N = d.shape
    S = len(omega)
    out = np.zeros((horizon, N))
    for h in range(horizon):
        tt = t + h
        for s in range(S):
            src = tt - s
            if src < 0 or src > t:   # only formations already known at t
                continue
            out[h] += omega[s] * np.einsum("k,kn->n", kappa_hat, d[:, src])
        out[h] += -p_unwind * unwind_speed * np.einsum("k,kn->n", kappa_hat, held[:, t])
        if fip is not None:
            out[h] += fip
    return out
