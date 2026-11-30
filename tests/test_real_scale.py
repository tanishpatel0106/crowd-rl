"""Regressions at real-data scales: ~1,800 stocks, market caps from $50M to $2.5T (in $M), per-dollar factor
weights ~1e-3, flows in $M. A solvability check on unscaled columns rejected these as 'singular'."""
import numpy as np
import pandas as pd

from crowdrl.crowd.cross_section import daily_kappa_readings
from crowdrl.crowd.pipeline import quarterly_13f_anchor


def _universe(seed=0, N=1763):
    rng = np.random.default_rng(seed)
    size = np.exp(rng.normal(8.0, 1.6, N)).clip(50, 2.5e6)           # $M market cap, heavy right tail
    V = 0.004 * size * np.exp(0.3 * rng.standard_normal(N))         # $M daily volume
    return rng, N, size, V


def test_daily_readings_at_real_scale():
    rng, N, size, V = _universe()
    K = 6
    kappa = np.array([20000, 30000, 5000, 10000, 10000, 10000.0])
    X = rng.standard_normal((N, K)) * 1e-3 * (rng.random((N, K)) < 0.6)      # smoothed per-$ trade vectors
    Hd = rng.standard_normal((N, K)) * 2e-3                                 # held weights (change readings)
    dk = np.array([50, -80, 10, 0, 20, -5.0])                               # capital changes today ($M)
    fip = rng.standard_normal(N) * 5
    market = 0.3 * size / size.sum() * N
    oi = X @ kappa + Hd @ dk + 0.5 * fip + 40 * market + 0.02 * V * rng.standard_normal(N)
    C = np.column_stack([fip, np.ones(N), size / size.sum() * N])
    beta, se, active = daily_kappa_readings(oi, np.concatenate([X, Hd], 1), C, 1 / V ** 2)
    assert active.all()
    z = (beta[:K] - kappa) / se[:K]
    assert np.all(np.isfinite(z)) and np.abs(z).max() < 4


def test_13f_anchor_at_real_scale():
    rng, N, size, V = _universe(1)
    q = pd.Timestamp("2021-03-31")
    names = ["value", "momentum", "low_risk"]
    tilt = np.log(size)
    W = {k: np.where(tilt + rng.normal(0, 1.5, N) > np.quantile(tilt, 0.7), 1 / (0.3 * N), 0.0)
         for k in names}
    true = {"value": 20000.0, "momentum": 30000.0, "low_risk": 10000.0}
    inst = 0.7 * size * (1 + 0.05 * rng.standard_normal(N)) + sum(true[k] * W[k] for k in names)
    a = quarterly_13f_anchor(pd.DataFrame([inst], index=[q]), {k: pd.DataFrame([W[k]], index=[q]) for k in names},
                             pd.Series([q], index=[q]), size=pd.DataFrame([size], index=[q]))
    assert len(a) == 1, "anchor regression was skipped"
    for k in names:
        assert abs(a[f"kappa_{k}"][0] - true[k]) < 4 * a[f"se_{k}"][0] + 0.1 * true[k]


def test_daily_readings_with_non_universe_microcaps():
    """Real cross-sections include thousands of stocks outside the investable universe (no factor weights,
    tiny dollar volume). With 1/V^2 weights they dominate the fit and swamp the factor columns."""
    rng, N, size, V = _universe(2)
    M = 2300                                                         # microcaps with OI data, outside universe
    size_m = np.exp(rng.normal(3.0, 1.0, M))
    V_m = 0.002 * size_m * np.exp(0.5 * rng.standard_normal(M))      # as low as a few thousand dollars a day
    K = 6
    kappa = np.array([20000, 30000, 5000, 10000, 10000, 10000.0])
    X = np.vstack([rng.standard_normal((N, K)) * 1e-3 * (rng.random((N, K)) < 0.6), np.zeros((M, K))])
    Hd = np.vstack([rng.standard_normal((N, K)) * 2e-3, np.zeros((M, K))])
    S = np.concatenate([size, size_m]); VV = np.concatenate([V, V_m])
    fip = np.concatenate([rng.standard_normal(N) * 5, np.zeros(M)])
    oi = X @ kappa + 0.5 * fip + 0.02 * VV * rng.standard_normal(N + M)
    C = np.column_stack([fip, np.ones(N + M), S / S.sum() * (N + M)])
    univ = np.concatenate([np.ones(N, bool), np.zeros(M, bool)])
    beta, se, active = daily_kappa_readings(oi, np.concatenate([X, Hd], 1), C, 1 / VV ** 2, rows=univ)
    assert active[:K].all(), "readings skipped"
    assert np.abs((beta[:K] - kappa) / se[:K]).max() < 4
