"""Daily weighted cross-sectional regression of order imbalance on crowd regressors.

OI_{i,t} = sum_k kappa_k X^{(k)}_{i,t} + controls + e_{i,t}

The coefficients on the profile-smoothed trade vectors are noisy daily readings
of kappa (squared standard errors = measurement variance for the IMM filter).
Missing values are DROPPED for the day (never imputed as zero).
"""
from __future__ import annotations

import numpy as np


def wls(y: np.ndarray, X: np.ndarray, w: np.ndarray | None = None, ridge: float = 0.0,
        prior: np.ndarray | None = None, info: dict | None = None, max_cond: float = 1e10):
    """Weighted least squares with optional ridge shrinkage toward `prior`.

    Columns are scaled to unit norm before the solvability check and the solve, so wildly different
    units (per-dollar weights ~1e-3 next to market caps ~1e6) cannot be mistaken for collinearity.
    Returns (beta, se, n_obs) or (None, None, n) if not identified; `info` (if given) gets the reason.
    Rows with any missing value are dropped.
    """
    info = {} if info is None else info
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if w is not None:
        ok &= np.isfinite(w) & (w > 0)
    n, p = int(ok.sum()), X.shape[1]
    info.update(n=n, p=p)
    if n <= p + 1:
        info["reason"] = "too few usable rows"
        return None, None, n
    y, X = y[ok], X[ok]
    sw = np.sqrt(w[ok]) if w is not None else np.ones(n)
    Xw, yw = X * sw[:, None], y * sw
    norms = np.sqrt((Xw * Xw).sum(0))
    info["col_norms"] = norms
    if (norms == 0).any():
        info["reason"] = "a regressor is zero on every usable row"
        return None, None, n
    Z = Xw / norms
    prior = np.zeros(p) if prior is None else prior
    ZtZ = Z.T @ Z + ridge * np.diag(1.0 / norms ** 2)
    c = float(np.linalg.cond(ZtZ))
    info["cond"] = c
    if not np.isfinite(c) or c > max_cond:
        info["reason"] = "regressors collinear"
        return None, None, n
    bz = np.linalg.solve(ZtZ, Z.T @ yw + ridge * prior / norms)
    resid = yw - Z @ bz
    s2 = resid @ resid / max(n - p, 1)
    cov_z = s2 * np.linalg.inv(ZtZ)
    info["reason"] = "ok"
    return bz / norms, np.sqrt(np.maximum(np.diag(cov_z), 0)) / norms, n


def daily_kappa_readings(oi: np.ndarray, regressors: np.ndarray, controls: np.ndarray | None = None,
                         weights: np.ndarray | None = None, min_abs: float = 1e-10, rows: np.ndarray | None = None,
                         info: dict | None = None):
    """One day: oi (N,), regressors (N, K) [$ per $ of capital], controls (N, C).

    rows: optional mask of stocks to use (the investable universe).
    Returns (beta_k (K,), se_k (K,), active mask (K,)).  A regressor that is identically zero on the
    usable rows today (no rebalance in the execution window) is inactive: it carries no information and
    is excluded rather than estimated as zero.  `info` (if given) receives the outcome and its reason.
    """
    info = {} if info is None else info
    K = regressors.shape[1]
    beta = np.full(K, np.nan)
    se = np.full(K, np.nan)
    ok = np.isfinite(oi) & np.isfinite(regressors).all(1)
    if weights is not None:
        ok &= np.isfinite(weights) & (weights > 0)
    if rows is not None:
        ok &= rows
    info["n_rows"] = int(ok.sum())
    if ok.sum() == 0:
        info["reason"] = "no usable rows"
        return beta, se, np.zeros(K, bool)
    # a regressor that is zero on every usable row today carries no information: exclude it
    active = np.abs(regressors[ok]).max(axis=0) > min_abs
    info["active"] = active
    if not active.any():
        info["reason"] = "no active regressors"
        return beta, se, active
    X = regressors[:, active]
    if controls is not None:
        C = np.where(np.isfinite(controls), controls, 0.0)
        keep = np.abs(C[ok]).max(axis=0) > 0          # an all-zero control would make the fit singular
        info["controls_kept"] = keep
        if keep.any():
            X = np.concatenate([X, C[:, keep]], axis=1)
    yy = np.where(ok, oi, np.nan)
    b, s, _ = wls(yy, X, weights, info=info)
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
