"""Known crowding episodes in public order flow (the design's event studies: the August 2007 quant unwind, the
2009 momentum crash, March 2020, November 2020, ...).

Gate A asks whether crowd flow can be FORECAST day by day.  This asks whether crowding is VISIBLE when it
unwinds: on each day, how much signed order imbalance lines up with each factor's existing holdings,

    b_t = sum_i w_i h_i,t-1 OI_i,t / sum_i w_i h_i,t-1^2      ($M of capital-equivalent flow; < 0 = unwinding)

(weights 1/V^2, V capped at the 1st percentile; investable universe), alongside the factor's own long-short
return.  Each day's b_t is scored against the factor's full-sample distribution (median / MAD), and each
episode's mean score is ranked against every window of the same length in the sample, which does not assume
days are independent.  Run after `crowdrl build-features`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline_real import _f, _finite, _peak_gb, market_panels

EPISODES = [
    {"name": "Quant meltdown", "start": "2007-08-06", "end": "2007-08-10"},
    {"name": "Momentum crash (2009 rebound)", "start": "2009-03-09", "end": "2009-05-29"},
    {"name": "Momentum unwind (Sep 2019)", "start": "2019-09-09", "end": "2019-09-13"},
    {"name": "COVID crash", "start": "2020-02-24", "end": "2020-03-23"},
    {"name": "Vaccine-day momentum reversal", "start": "2020-11-09", "end": "2020-11-13"},
    {"name": "Retail short squeeze (Jan 2021)", "start": "2021-01-25", "end": "2021-01-29"},
]


def holdings_flow(oi: np.ndarray, V: np.ndarray, rows: np.ndarray, H: np.ndarray, R: np.ndarray):
    """Per day: flow along lagged holdings b_t ($M) and the long-short return f_t (per $ gross).  H[t] are the
    holdings at the end of day t; day t uses H[t-1]."""
    T = oi.shape[0]
    b, f = np.full(T, np.nan), np.full(T, np.nan)
    for t in range(1, T):
        h = H[t - 1]
        m = rows[t] & np.isfinite(h) & (h != 0) & np.isfinite(V[t]) & (V[t] > 0)
        if m.sum() < 20:
            continue
        v = np.maximum(V[t][m], np.percentile(V[t][m], 1))
        w = 1.0 / v ** 2
        hm, y = h[m], oi[t][m]
        ok = np.isfinite(y)
        den = (w[ok] * hm[ok] ** 2).sum()
        if ok.sum() >= 20 and den > 0:
            b[t] = (w[ok] * hm[ok] * y[ok]).sum() / den
        r = R[t][m]
        okr = np.isfinite(r)
        g = np.abs(hm[okr]).sum()
        if g > 0:
            f[t] = (hm[okr] * r[okr]).sum() / g
    return b, f


def episode_stats(dates: pd.DatetimeIndex, b: np.ndarray, f: np.ndarray, start, end) -> dict | None:
    med = np.nanmedian(b)
    mad = 1.4826 * np.nanmedian(np.abs(b - med))
    if not np.isfinite(mad) or mad <= 0:
        return None
    z = (b - med) / mad
    sel = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    zs = z[sel]
    n = int(np.isfinite(zs).sum())
    if n == 0:
        return None
    mz = float(np.nanmean(zs))
    roll = pd.Series(z).rolling(n, min_periods=max(1, n // 2)).mean().to_numpy()
    roll = roll[np.isfinite(roll)]
    fr = f[sel]
    return {"days": n, "mean_z": mz, "sum_z_over_sqrt_n": float(np.nansum(zs) / np.sqrt(n)),
            "rank_low_pct": float((roll <= mz).mean()) if len(roll) else None,       # share of windows as low
            "rank_high_pct": float((roll >= mz).mean()) if len(roll) else None,
            "flow_sum_musd": float(np.nansum(b[sel])), "min_z": float(np.nanmin(zs)), "max_z": float(np.nanmax(zs)),
            "factor_return": float(np.nanprod(1 + fr[np.isfinite(fr)]) - 1) if np.isfinite(fr).any() else None}


def crowding_episodes(cfg: dict, raw: Path, feat: Path, verbose: bool = True) -> dict:
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    t0 = [time.time()]

    def lap():
        dt, t0[0] = time.time() - t0[0], time.time()
        return f"{dt:.0f}s, peak memory {_peak_gb():.1f} GB"

    from .factors.index_events import INDEX_STRATEGIES

    facs = [k for k in cfg.get("factors", []) if k not in INDEX_STRATEGIES]
    M = market_panels({**cfg, "factors": facs}, raw, log, lap)
    oi = pd.read_parquet(feat / "oi.parquet")
    V = pd.read_parquet(feat / "adv.parquet")
    dates, cols = oi.index, oi.columns
    rows = M["univ"].reindex(index=dates, columns=cols).fillna(False).to_numpy(bool)
    R = M["ret"].reindex(index=dates, columns=cols).to_numpy(np.float64)
    oi_np, V_np = oi.to_numpy(np.float64), V.to_numpy(np.float64)
    episodes = [e for e in cfg.get("crowding_episodes", EPISODES)
                if pd.Timestamp(e["end"]) >= dates[0] and pd.Timestamp(e["start"]) <= dates[-1]]
    out = {"episodes": [dict(e, factors={}) for e in episodes], "series": {}, "dates": None}
    zs = {}
    for k in facs:
        if k not in M["factors"] or M["factors"][k].get("held") is None:
            continue
        H = M["factors"][k]["held"].reindex(index=dates, columns=cols).to_numpy(np.float64)
        b, f = holdings_flow(oi_np, V_np, rows, H, R)
        del H
        med = np.nanmedian(b)
        mad = 1.4826 * np.nanmedian(np.abs(b - med))
        zs[k] = (b - med) / mad if mad > 0 else b * np.nan
        for e in out["episodes"]:
            st = episode_stats(dates, b, f, e["start"], e["end"])
            if st:
                e["factors"][k] = st
        log(f"factor {k}: flow along holdings scored on {int(np.isfinite(b).sum())} days  [{lap()}]")
    # weekly series of the score for the chart (5-day mean)
    wk = pd.DataFrame(zs, index=dates).rolling(5, min_periods=3).mean().iloc[::5]
    out["dates"] = [str(d.date()) for d in wk.index]
    out["series"] = {k: np.round(wk[k].to_numpy(), 2).tolist() for k in wk.columns}
    for e in out["episodes"]:
        log(f"{e['name']} ({e['start']} .. {e['end']}):")
        for k, st in e["factors"].items():
            tail = st["rank_low_pct"] if st["mean_z"] < 0 else st["rank_high_pct"]
            log(f"   {k:<14} mean score {st['mean_z']:+6.2f}  ({'lowest' if st['mean_z'] < 0 else 'highest'} "
                f"{tail:.1%} of {st['days']}-day windows)  flow {st['flow_sum_musd']:+,.0f} $M  "
                f"factor return {_f(100 * st['factor_return'] if st['factor_return'] is not None else None, '+.1f')}%")
    (feat / "crowding_episodes.json").write_text(json.dumps(_finite(out), indent=1, default=str))
    log(f"written {feat / 'crowding_episodes.json'}  [{lap()}]")
    return out
