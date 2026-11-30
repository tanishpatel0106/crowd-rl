"""Real-data crowd estimation: trade vectors + OI + FIP + 13F -> IMM filter -> crowd features.

All inputs are wide panels (date x permno) on a common index/columns.
Outputs are causal: the features stored for date t use information up to t-1
(the manager trades during day t before observing day t's imbalance).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cross_section import daily_kappa_readings
from .imm_filter import IMMConfig, IMMFilter


def quarterly_13f_anchor(inst_dollars: pd.DataFrame, held: dict[str, pd.DataFrame], date_available: pd.Series,
                         ridge: float = 0.0, size: pd.DataFrame | None = None,
                         universe: pd.DataFrame | None = None, info: dict | None = None) -> pd.DataFrame:
    """Capital level per strategy from aggregate institutional (13F) holdings.

    inst_{i,q} = a + c * size_{i,q} + sum_k kappa_k * max(w^{(k)}_{i,q}, 0) + e
    Institutions hold most stocks roughly in proportion to market cap (passive and benchmark money);
    without the size term any factor that tilts to large caps absorbs that money as "capital".
    13F is long-only, so only the long leg of each strategy is visible.  WLS with weights 1/size
    (dollar holdings are noisier in bigger names), on the investable universe only.  Readings enter
    the filter at date_available[q].  `info` (if given) collects why quarters were skipped.
    """
    from collections import Counter

    from .cross_section import wls

    info = {} if info is None else info
    reasons: Counter = Counter()
    rows = []
    names = list(held)
    for q in inst_dollars.index:
        y = inst_dollars.loc[q]
        W = np.column_stack([np.maximum(held[k].reindex(index=[q]).iloc[0].reindex(y.index).values, 0.0) for k in names])
        sz = size.reindex(index=[q]).iloc[0].reindex(y.index).values if size is not None else None
        ok = np.isfinite(y.values) & np.isfinite(W).all(1)
        if sz is not None:
            ok &= np.isfinite(sz) & (sz > 0)
        if universe is not None:
            ok &= universe.reindex(index=[q]).iloc[0].reindex(y.index).fillna(False).values.astype(bool)
        if ok.sum() < 50:
            reasons["fewer than 50 stocks with holdings, weights and size"] += 1
            continue
        act = np.abs(W[ok]).sum(0) > 1e-12          # strategies not yet formed carry no information
        if not act.any():
            reasons["no strategy formed yet"] += 1
            continue
        base = [np.ones(ok.sum())] + ([sz[ok]] if sz is not None else [])
        XX = np.column_stack(base + [W[ok][:, act]])
        yy = y.values[ok]
        if sz is None:                               # legacy: no size control (biased; kept for tests)
            XX, yy = XX[:, 1:], yy - yy.mean()
        wt = 1.0 / sz[ok] if sz is not None else None
        nb = XX.shape[1] - act.sum()
        qi = {}
        coef, se_all, _ = wls(yy, XX, wt, info=qi)
        if coef is None:
            reasons[qi.get("reason", "unknown")] += 1
            continue
        b = np.full(len(names), np.nan)
        se = np.full(len(names), np.nan)
        b[act] = coef[nb:]
        se[act] = se_all[nb:]
        rows.append({"quarter": q, "date_available": date_available[q], **{f"kappa_{k}": v for k, v in zip(names, b)},
                     **{f"se_{k}": v for k, v in zip(names, se)}})
    info["skip_reasons"] = dict(reasons)
    return pd.DataFrame(rows)


def run_crowd_filter(trade: dict[str, pd.DataFrame], held: dict[str, pd.DataFrame], oi: pd.DataFrame,
                     V: pd.DataFrame, omega: np.ndarray, kappa0: np.ndarray, fip: pd.DataFrame | None = None,
                     beta_mkt: pd.DataFrame | None = None, anchors: pd.DataFrame | None = None,
                     rw_frac: float = 0.004, unwind_speed: float = 0.08, horizon: int = 5, progress: bool = False,
                     size: pd.DataFrame | None = None, adapt_noise: bool = True,
                     universe: pd.DataFrame | None = None, qhat_out: np.ndarray | None = None,
                     change_readings: bool = False, fip_scale: float = 1.0) -> dict:
    """Run the IMM filter day by day (causal).

    size:        lagged market cap panel; with it each daily regression controls for market-wide flow
                 (intercept + size-proportional flow).
    adapt_noise: OLS standard errors ignore cross-stock correlation in order imbalance and understate
                 measurement noise; scale R by a causal running estimate of the innovation variance.
    qhat_out:    optional (T, H, N) array (e.g. a memory-mapped .npy) the crowd forecasts are written into.
    fip_scale:   multiplies FIP in the crowd forecast only (estimated psi / configured psi); FIP stays a full
                 control in the daily regressions.
    change_readings: also use the daily coefficient on current holdings as a reading of the capital *change*.
                 Off by default: persistent holdings-aligned order flow that is not rebalancing (e.g. trend-chasing
                 investors) biases that coefficient every day, and the filter integrates the bias into a drift in
                 capital over long samples.  Holdings stay in each regression as controls, which absorbs that flow;
                 capital is measured from rebalance-window readings and 13F anchors, as in the research design.
    Memory: rebalance trades are kept only on formation dates, execution-smoothed trades are built day by day,
    and holdings are read in place from the factor panels, so the full sample fits on a laptop.
    """
    names = list(trade)
    K = len(names)
    dates, permnos = oi.index, oi.columns
    T, N = len(dates), len(permnos)
    # execution profile: one shared (S,) profile or one row per strategy (K, S) - index funds trade on day 0
    Om = np.asarray(omega, float)
    Om = np.broadcast_to(Om, (K, Om.shape[-1])) if Om.ndim == 1 else Om
    S = Om.shape[1]

    def _arr(df, dtype=np.float64):
        """(T, N) values aligned to dates x permnos without copying when already aligned."""
        if df is None:
            return None
        if isinstance(df, np.ndarray):
            return df
        if df.index.equals(dates) and df.columns.equals(permnos):
            return df.to_numpy(dtype=dtype, copy=False)
        return df.reindex(index=dates, columns=permnos).to_numpy(dtype=dtype)

    def _rows(df):
        """Factor panel values (any date index) + row position of each sample date (-1 = missing)."""
        if not df.columns.equals(permnos):
            df = df.reindex(columns=permnos)
        a = df.to_numpy(copy=False)
        return a, df.index.get_indexer(dates)

    # rebalance trades are non-zero only on formation dates: keep those rows only (sparse in time)
    d_rows: dict = {}
    for k, name in enumerate(names):
        a, pos = _rows(trade[name])
        for t in np.flatnonzero(pos >= 0):
            row = np.nan_to_num(a[pos[t]])
            if np.any(row != 0):
                d_rows.setdefault(t, np.zeros((K, N)))[k] = row
    held_src = [_rows(held[name]) if held.get(name) is not None else None for name in names]   # None: passive
    zeros_kn = np.zeros((K, N))

    def d_at(t):
        return d_rows.get(t, zeros_kn)

    def h_at(t):
        out = np.zeros((K, N))
        if t < 0:
            return out
        for k, src in enumerate(held_src):
            if src is not None and src[1][t] >= 0:
                out[k] = np.nan_to_num(src[0][src[1][t]])
        return out

    def X_at(t):
        x = np.zeros((K, N))
        for s_ in range(S):
            if t - s_ >= 0 and (t - s_) in d_rows:
                x += Om[:, s_, None] * d_rows[t - s_]
        return x

    imm = IMMFilter(IMMConfig(K=K, q_normal=(rw_frac * kappa0) ** 2, q_unwind=4 * (rw_frac * kappa0) ** 2,
                              unwind_speed=unwind_speed), kappa0=kappa0, var0=(0.5 * kappa0) ** 2)
    anchors = anchors.sort_values("date_available") if anchors is not None and len(anchors) else None
    a_ptr = 0
    out_k = np.zeros((T, K))
    out_v = np.zeros((T, K))
    out_p = np.zeros(T)
    qhat = qhat_out if qhat_out is not None else np.zeros((T, horizon, N), np.float32)
    readings = []
    oi_v = _arr(oi)
    Vv = _arr(V)
    fip_v = None
    if fip is not None:
        fip_v = fip if isinstance(fip, np.ndarray) else np.nan_to_num(_arr(fip))
    size_v = _arr(size) if size is not None else None
    univ_v = None
    if universe is not None:
        univ_v = universe if isinstance(universe, np.ndarray) else _arr(universe.fillna(False).astype(bool), bool)
    from collections import Counter

    skip_reasons: Counter = Counter()
    skip_examples: list = []
    active_days = np.zeros(K, int)
    col_names = [f"trade:{k}" for k in names] + [f"held:{k}" for k in names]
    r_scale, ew, n_innov = 1.0, 1.0, 0
    r_hist = np.ones(T)
    from tqdm import tqdm

    for t in tqdm(range(T), desc="  crowd filter", unit="day", disable=not progress, dynamic_ncols=True):
        s = imm.summary()
        out_k[t], out_v[t], out_p[t] = s["kappa_mean"], s["kappa_var"], s["p_unwind"]
        f_t = fip_v[t] if fip_v is not None else None
        # crowd-flow forecast for days t..t+H-1 from formations already known at t; capital floored at zero
        kap = np.maximum(s["kappa_mean"], 0.0)
        unwind = -s["p_unwind"] * unwind_speed * (kap @ h_at(t))
        for hh in range(horizon):
            acc = unwind.copy()
            for s_ in range(S):
                src = t + hh - s_
                if 0 <= src <= t and src in d_rows:
                    acc += (kap * Om[:, s_]) @ d_rows[src]
            if f_t is not None and fip_scale:
                acc += fip_scale * f_t
            qhat[t, hh] = acc
        # today's measurements (enter the filter after trading)
        y = oi_v[t]
        Xt = X_at(t)
        regs = np.concatenate([Xt.T, h_at(t - 1).T], axis=1)
        controls = []
        if fip is not None:
            controls.append(fip_v[t])
        if size_v is not None:
            sz = np.where(np.isfinite(size_v[t]), size_v[t], 0.0)
            controls.append(np.ones(N))                              # market-wide flow per name
            controls.append(sz / max(sz.sum(), 1e-12) * N)           # size-proportional (passive) flow
        if beta_mkt is not None:
            controls.append(beta_mkt.reindex(index=[dates[t]], columns=permnos).values[0] * np.nanmean(y))
        C = np.column_stack(controls) if controls else None
        rows = univ_v[t] if univ_v is not None else None
        Vt = np.where(np.isfinite(Vv[t]) & (Vv[t] > 0), Vv[t], np.nan)
        ref = Vt[rows] if rows is not None else Vt
        if np.isfinite(ref).any():                      # cap the 1/V^2 weights of the least liquid names
            Vt = np.maximum(Vt, np.nanpercentile(ref, 1))
        w = 1.0 / Vt ** 2
        use = rows if rows is not None else np.ones(N, bool)
        active_days += (np.abs(Xt[:, use]).max(axis=1) > 1e-10) if use.any() else 0
        info = {}
        beta, se, active = daily_kappa_readings(y, regs, C, w, rows=rows, info=info)
        reason = info.get("reason", "ok")
        if reason != "ok":
            skip_reasons[reason] += 1
            if len(skip_examples) < 3 and reason not in ("no active regressors",):
                names_x = [c for c, a in zip(col_names, info.get("active", np.zeros(2 * K, bool))) if a]
                ctl = ["fip", "market", "size_flow"] if size_v is not None else ["fip"]
                names_x += [c for c, kp in zip(ctl, info.get("controls_kept", [])) if kp]
                skip_examples.append({"date": str(dates[t].date()), "reason": reason, "rows": info.get("n_rows"),
                                      "cond": info.get("cond"),
                                      "col_norms": dict(zip(names_x, np.round(info.get("col_norms", []), 6).tolist()))})
        meas = []
        lv = active[:K] & np.isfinite(beta[:K]) & np.isfinite(se[:K])
        if lv.any():
            idx = np.flatnonzero(lv)
            meas.append((imm.H_level(idx), beta[:K][lv], se[:K][lv] ** 2))
        ch = active[K:] & np.isfinite(beta[K:]) & np.isfinite(se[K:])
        if change_readings and ch.any():
            idx = np.flatnonzero(ch)
            meas.append((imm.H_change(idx), beta[K:][ch], se[K:][ch] ** 2))
        while anchors is not None and a_ptr < len(anchors) and anchors["date_available"].iloc[a_ptr] <= dates[t]:
            r = anchors.iloc[a_ptr]
            z = np.array([r.get(f"kappa_{k}", np.nan) for k in names], float)    # passive strategies: no 13F
            R = np.array([r.get(f"se_{k}", np.nan) for k in names], float) ** 2
            okz = np.isfinite(z) & np.isfinite(R)
            if okz.any():
                meas.append((imm.H_level(np.flatnonzero(okz)), z[okz], R[okz]))
            a_ptr += 1
        imm.step(meas, r_scale=r_scale)
        r_hist[t] = r_scale
        if adapt_noise and meas and len(imm.innovations) > n_innov:
            z = imm.innovations[-1]
            n_innov = len(imm.innovations)
            ew = 0.97 * ew + 0.03 * float(np.mean(z * z))
            r_scale = float(np.clip(r_scale * np.clip(ew, 0.5, 2.0) ** 0.05, 1.0, 1e4))
        readings.append({"date": dates[t], **{f"beta_{k}": b for k, b in zip(names, beta[:K])}})
    return {"kappa_mean": pd.DataFrame(out_k, index=dates, columns=names),
            "kappa_var": pd.DataFrame(out_v, index=dates, columns=names),
            "p_unwind": pd.Series(out_p, index=dates), "q_hat": qhat, "dates": dates, "permnos": permnos,
            "readings": pd.DataFrame(readings), "r_scale": pd.Series(r_hist, index=dates),
            "active_days": dict(zip(names, active_days.tolist())), "skip_reasons": dict(skip_reasons),
            "skip_examples": skip_examples,
            "innovations": np.concatenate(imm.innovations) if imm.innovations else np.zeros(0),
            "innovations_by_day": imm.innovations}
