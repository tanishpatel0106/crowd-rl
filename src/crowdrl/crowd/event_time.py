"""Event-time diagnostic: does signed order imbalance move with factor rebalancing around formation dates?

For every formation date t0 of a strategy with trade vector d (per dollar of capital), and each lag s:

    b_s = sum_i w_i d_i (OI_i,t0+s - base_i) / sum_i w_i d_i^2        ($M of capital the imbalance implies)

with base_i each stock's own average imbalance over t0-25..t0-6 (so slow-moving flows cancel), leaving out the
execution days (0..4) of every real formation of that strategy when at least 5 other days remain, and WLS
weights 1/V^2 (capped at the 1st percentile of volume).  Standard errors are Newey-West across events in date
order (consecutive events of weekly strategies overlap).  The same statistic at placebo dates t0+shift
(same d, no rebalancing) is the control: real rebalancing shows up as a spike in the first days after t0
at the real dates and nothing at the placebo dates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _profile(oi, V, univ, d_rows, t0s, lags, exec_days, base_win=(25, 6)):
    T = oi.shape[0]
    per_event = []
    for t0, d in zip(t0s, d_rows):
        lo, hi = t0 - base_win[0], t0 - base_win[1]
        if lo < 0 or t0 + max(lags) >= T or t0 + min(lags) < 0:
            continue
        days = np.arange(lo, hi)
        clean = days[~exec_days[lo:hi]]
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            base = np.nanmean(oi[clean if len(clean) >= 5 else days], axis=0)
        Vt = V[t0]
        rows = univ[t0] & np.isfinite(d) & (d != 0) & np.isfinite(base) & np.isfinite(Vt) & (Vt > 0)
        if rows.sum() < 20:
            continue
        cap = np.nanpercentile(Vt[rows], 1)
        w = 1.0 / np.maximum(Vt, cap) ** 2
        b = np.full(len(lags), np.nan)
        for j, s in enumerate(lags):
            y = oi[t0 + s] - base
            m = rows & np.isfinite(y)
            den = (w[m] * d[m] ** 2).sum()
            if m.sum() >= 20 and den > 0:
                b[j] = (w[m] * d[m] * y[m]).sum() / den
        per_event.append(b)
    return np.array(per_event) if per_event else np.zeros((0, len(lags)))


def _nw_se(x, L=5):
    """Newey-West standard error of the mean of x (in event order), Bartlett weights, L lags."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(L, n - 1) + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(max(v, 0) / n))


def _summary(B, lags, window):
    if not len(B):
        return {"n_events": 0}
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(B, 0)
    se = np.array([_nw_se(B[:, j]) for j in range(B.shape[1])])
    widx = [lags.index(s) for s in range(window[0], window[1] + 1) if s in lags]
    W = np.nansum(B[:, widx], 1)
    w_se = _nw_se(W)
    return {"n_events": int(len(B)), "mean": mean.tolist(), "se": se.tolist(),
            "window": {"from": window[0], "to": window[1], "mean": float(W.mean()), "se": float(w_se),
                       "t": float(W.mean() / w_se) if w_se and np.isfinite(w_se) and w_se > 0 else None}}


def event_time(oi: np.ndarray, V: np.ndarray, univ: np.ndarray, trade: dict, formation: dict, dates,
               lags=tuple(range(-5, 11)), window=(0, 4), placebo_shift: int = 10) -> dict:
    """oi, V: (T, N) on `dates` x stocks; univ: (T, N) bool; trade[k]: factor trade panel (any date index, same
    columns); formation[k]: bool Series.  Returns {factor: {lags, real: {...}, placebo: {...}}}."""
    lags = list(lags)
    out = {}
    for k, tr in trade.items():
        f = formation[k].reindex(dates).fillna(False).to_numpy(bool)
        t0s = np.flatnonzero(f)
        pos = tr.index.get_indexer(dates[t0s])
        a = tr.to_numpy(copy=False)
        d_rows = [np.nan_to_num(np.asarray(a[p], np.float64)) if p >= 0 else np.zeros(oi.shape[1]) for p in pos]
        exec_days = np.zeros(oi.shape[0], bool)
        for s in range(window[0], window[1] + 1):
            exec_days[np.clip(t0s + s, 0, oi.shape[0] - 1)] = True
        real = _profile(oi, V, univ, d_rows, t0s, lags, exec_days)
        plac = _profile(oi, V, univ, d_rows, t0s + placebo_shift, lags, exec_days)
        out[k] = {"lags": lags, "placebo_shift_days": placebo_shift, "window": list(window),
                  "real": _summary(real, lags, window), "placebo": _summary(plac, lags, window)}
    return out
