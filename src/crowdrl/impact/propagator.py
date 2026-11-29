"""Power-law propagator G(tau) = (1 + tau)^(-beta) and carried dislocation D."""
from __future__ import annotations

import numpy as np


def kernel(T: int, beta: float) -> np.ndarray:
    """G(tau) for tau = 1..T (index 0 <-> tau = 1)."""
    return (1.0 + np.arange(1, T + 1, dtype=float)) ** (-beta)


def carried_dislocation(I_hist: np.ndarray, beta: float) -> np.ndarray:
    """D_t = sum_{s<t} G(t-s) I_s for every t.  I_hist: (T, N) -> (T, N)."""
    T = I_hist.shape[0]
    G = kernel(T, beta)
    D = np.zeros_like(I_hist)
    for t in range(1, T):
        D[t] = G[:t][::-1] @ I_hist[:t]
    return D


def exp_fit(beta: float, horizon: int = 20) -> tuple[float, float]:
    """Fit D_{t+1} = a D_t + g I_t to the power law (for the linear oracle).

    g = G(1); a chosen so the geometric tail matches the power-law mass over
    `horizon` days:  g / (1 - a) ~= sum_{tau=1..horizon} G(tau).
    """
    G = kernel(horizon, beta)
    g = G[0]
    a = 1.0 - g / G.sum()
    return float(np.clip(a, 0.0, 0.99)), float(g)
