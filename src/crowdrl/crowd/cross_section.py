"""Daily weighted cross-sectional regression of order imbalance on crowd regressors.

OI_{i,t} = sum_k kappa_k X^{(k)}_{i,t} + controls + e_{i,t}

The coefficients on the profile-smoothed trade vectors are noisy daily readings
of kappa (squared standard errors = measurement variance for the IMM filter).
Missing values are DROPPED for the day (never imputed as zero).
"""
from __future__ import annotations

import numpy as np


def wls(y: np.ndarray, X: np.ndarray, w: np.ndarray | None = None, ridge: float = 0.0,
        prior: np.ndarray | None = None):
    """Weighted least squares with optional ridge shrinkage toward `prior`.

    Returns (beta, se, n_obs) or (None, None, n) if not identified.
    Rows with any missing value are dropped.
    """
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if w is not None:
        ok &= np.isfinite(w) & (w > 0)
    n, p = int(ok.sum()), X.shape[1]
    if n <= p + 1:
        return None, None, n
    y, X = y[ok], X[ok]
    sw = np.sqrt(w[ok]) if w is not None else np.ones(n)
    Xw, yw = X * sw[:, None], y * sw
    prior = np.zeros(p) if prior is None else prior
    XtX = Xw.T @ Xw + ridge * np.eye(p)
    if np.linalg.cond(XtX) > 1e12:
        return None, None, n
    beta = np.linalg.solve(XtX, Xw.T @ yw + ridge * prior)
    resid = yw - Xw @ beta
    s2 = resid @ resid / max(n - p, 1)
    cov = s2 * np.linalg.inv(XtX)
    return beta, np.sqrt(np.maximum(np.diag(cov), 0)), n


def daily_kappa_readings(oi: np.ndarray, regressors: np.ndarray, controls: np.ndarray | None = None,
                         weights: np.ndarray | None = None, min_abs: float = 1e-10):
    """One day: oi (N,), regressors (N, K) [$ per $ of capital], controls (N, C).

    Returns (beta_k (K,), se_k (K,), active mask (K,)).  A regressor that is
    identically zero today (no rebalance in the execution window) is inactive:
    it carries no information and is excluded rather than estimated as zero.
    """
    K = regressors.shape[1]
    active = np.nanmax(np.abs(regressors), axis=0) > min_abs
    beta = np.full(K, np.nan)
    se = np.full(K, np.nan)
    if not active.any():
        return beta, se, active
    X = regressors[:, active]
    if controls is not None:
        X = np.concatenate([X, controls], axis=1)
    b, s, _ = wls(oi, X, weights)
    if b is None:
        return beta, se, np.zeros(K, bool)
    beta[active] = b[: active.sum()]
    se[active] = s[: active.sum()]
    return beta, se, active


def vif(X: np.ndarray) -> np.ndarray:
    """Variance inflation factors of the columns of X (rows with NaN dropped)."""
    X = X[np.isfinite(X).all(1)]
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        A = np.column_stack([np.ones(len(X)), others])
        coef, *_ = np.linalg.lstsq(A, X[:, j], rcond=None)
        r = X[:, j] - A @ coef
        ss = ((X[:, j] - X[:, j].mean()) ** 2).sum()
        r2 = 1 - (r @ r) / ss if ss > 0 else 0.0
        out[j] = 1.0 / max(1 - r2, 1e-12)
    return out
