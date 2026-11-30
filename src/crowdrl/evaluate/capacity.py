"""Capacity: AUM at which net information ratio falls to half its small-AUM value."""
from __future__ import annotations

import numpy as np


def net_ir(daily_pnl: np.ndarray, aum: float) -> float:
    r = np.asarray(daily_pnl, float).ravel() / aum
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan


def capacity_from_curve(aums, irs, frac: float = 0.5) -> float:
    """Log-linear interpolation of the first crossing of frac * IR(smallest AUM).

    Returns np.inf when the IR never falls below the threshold on the grid
    (report as "> max grid").
    """
    aums, irs = np.asarray(aums, float), np.asarray(irs, float)
    o = np.argsort(aums)
    aums, irs = aums[o], irs[o]
    if not np.isfinite(irs[0]) or irs[0] <= 0:
        return float("nan")          # no positive net IR to halve: capacity undefined
    thr = frac * irs[0]
    for i in range(1, len(aums)):
        if irs[i] <= thr:
            la0, la1 = np.log(aums[i - 1]), np.log(aums[i])
            w = (irs[i - 1] - thr) / max(irs[i - 1] - irs[i], 1e-12)
            return float(np.exp(la0 + w * (la1 - la0)))
    return float("inf")


def bootstrap_capacity(pnl_by_aum: dict, n_boot: int = 500, seed: int = 0, block: int = 10):
    """Bootstrap band for capacity: resample episodes-days in blocks jointly across AUM.

    pnl_by_aum: {aum: (episodes, T) daily net pnl on common paths}.
    """
    rng = np.random.default_rng(seed)
    aums = sorted(pnl_by_aum)
    E, T = pnl_by_aum[aums[0]].shape
    caps = []
    for _ in range(n_boot):
        ei = rng.integers(0, E, E)
        irs = [net_ir(pnl_by_aum[a][ei], a) for a in aums]
        caps.append(capacity_from_curve(aums, irs))
    caps = np.array(caps)
    defined = caps[~np.isnan(caps)]
    if not len(defined):
        return {"median": float("nan"), "p10": float("nan"), "p90": float("nan"), "share_beyond_grid": 0.0,
                "share_undefined": 1.0}
    fin = defined[np.isfinite(defined)]
    return {"median": float(np.median(defined)), "p10": float(np.quantile(defined, .1)),
            "p90": float(np.quantile(defined, .9)), "share_beyond_grid": float(1 - len(fin) / len(defined)),
            "share_undefined": float(1 - len(defined) / len(caps))}
