"""Statistical tools: stationary block bootstrap (Politis-White block length),
Ledoit-Wolf (2008)-style HAC Sharpe-difference test, Holm correction."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def politis_white_block(x: np.ndarray) -> float:
    """Optimal expected block length for the stationary bootstrap (Politis & White 2004,
    with the Patton-Politis-White 2009 correction)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return 1.0
    x = x - x.mean()
    kn = max(5, int(np.sqrt(np.log10(n))))
    mmax = int(np.ceil(np.sqrt(n))) + kn
    bmax = np.ceil(min(3 * np.sqrt(n), n / 3))
    c = 2.0
    acov = np.array([x[: n - k] @ x[k:] / n for k in range(mmax + 1)])
    rho = acov / acov[0]
    crit = c * np.sqrt(np.log10(n) / n)
    mhat = 1
    for m in range(1, mmax - kn + 1):
        if np.all(np.abs(rho[m:m + kn]) < crit):
            mhat = m
            break
    else:
        mhat = mmax - kn
    M = min(2 * mhat, mmax)
    k = np.arange(-M, M + 1)
    lam = np.where(np.abs(k / M) <= 0.5, 1.0, 2 * (1 - np.abs(k / M)))
    ac = acov[np.abs(k)]
    G = (lam * np.abs(k) * ac).sum()
    g0 = (lam * ac).sum()
    D = 4.0 / 3.0 * g0 ** 2
    b = (2 * G ** 2 / D) ** (1 / 3) * n ** (1 / 3) if D > 0 else 1.0
    return float(np.clip(b, 1.0, bmax))


def stationary_bootstrap_idx(n: int, block: float, rng) -> np.ndarray:
    p = 1.0 / block
    idx = np.empty(n, int)
    idx[0] = rng.integers(n)
    for i in range(1, n):
        idx[i] = rng.integers(n) if rng.random() < p else (idx[i - 1] + 1) % n
    return idx


def paired_bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Bootstrap CI and p-value for mean(a - b) on paired daily series."""
    d = np.asarray(a) - np.asarray(b)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    block = politis_white_block(d)
    boots = np.array([d[stationary_bootstrap_idx(len(d), block, rng)].mean() for _ in range(n_boot)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"mean_diff": float(d.mean()), "ci95": (float(np.quantile(boots, .025)), float(np.quantile(boots, .975))),
            "p_value": float(max(p, 1.0 / n_boot)), "block": block}


def sharpe_diff_test(a: np.ndarray, b: np.ndarray, lags: int | None = None):
    """HAC delta-method test of SR_a - SR_b (Ledoit & Wolf 2008, Newey-West kernel).

    LW recommend a studentised bootstrap for small samples; the HAC version is
    their asymptotic baseline and is what we report by default.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    mu1, mu2 = a.mean(), b.mean()
    g1, g2 = (a ** 2).mean(), (b ** 2).mean()
    s1, s2 = np.sqrt(g1 - mu1 ** 2), np.sqrt(g2 - mu2 ** 2)
    diff = mu1 / s1 - mu2 / s2
    Y = np.column_stack([a - mu1, b - mu2, a ** 2 - g1, b ** 2 - g2])
    L = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    Psi = Y.T @ Y / n
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        C = Y[l:].T @ Y[:-l] / n
        Psi += w * (C + C.T)
    grad = np.array([g1 / (g1 - mu1 ** 2) ** 1.5, -g2 / (g2 - mu2 ** 2) ** 1.5,
                     -0.5 * mu1 / (g1 - mu1 ** 2) ** 1.5, 0.5 * mu2 / (g2 - mu2 ** 2) ** 1.5])
    se = np.sqrt(max(grad @ Psi @ grad / n, 1e-300))
    z = diff / se
    return {"sharpe_diff_daily": float(diff), "se": float(se), "z": float(z), "p_value": float(2 * sps.norm.sf(abs(z)))}


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj
