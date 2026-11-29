"""Real-data crowd estimation: trade vectors + OI + FIP + 13F -> IMM filter -> crowd features.

All inputs are wide panels (date x permno) on a common index/columns.
Outputs are causal: the features stored for date t use information up to t-1
(the manager trades during day t before observing day t's imbalance).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors.trade_vectors import apply_execution_profile
from .cross_section import daily_kappa_readings
from .forecast import forecast_path
from .imm_filter import IMMConfig, IMMFilter


def quarterly_13f_anchor(inst_dollars: pd.DataFrame, held: dict[str, pd.DataFrame], date_available: pd.Series,
                         ridge: float = 0.0, size: pd.DataFrame | None = None) -> pd.DataFrame:
    """Capital level per strategy from aggregate institutional (13F) holdings.

    inst_{i,q} = a + c * size_{i,q} + sum_k kappa_k * max(w^{(k)}_{i,q}, 0) + e
    Institutions hold most stocks roughly in proportion to market cap (passive and benchmark money);
    without the size term any factor that tilts to large caps absorbs that money as "capital".
    13F is long-only, so only the long leg of each strategy is visible.  WLS with weights 1/size
    (dollar holdings are noisier in bigger names).  Readings enter the filter at date_available[q].
    """
    rows = []
    names = list(held)
    for q in inst_dollars.index:
        y = inst_dollars.loc[q]
        W = np.column_stack([np.maximum(held[k].reindex(index=[q]).iloc[0].reindex(y.index).values, 0.0) for k in names])
        sz = size.reindex(index=[q]).iloc[0].reindex(y.index).values if size is not None else None
        ok = np.isfinite(y.values) & np.isfinite(W).all(1)
        if sz is not None:
            ok &= np.isfinite(sz) & (sz > 0)
        if ok.sum() < 50:
            continue
        act = np.abs(W[ok]).sum(0) > 1e-12          # strategies not yet formed carry no information
        if not act.any():
            continue
        base = [np.ones(ok.sum())] + ([sz[ok]] if sz is not None else [])
        XX = np.column_stack(base + [W[ok][:, act]])
        yy = y.values[ok]
        if sz is None:                               # legacy: no size control (biased; kept for tests)
            XX, yy = XX[:, 1:], yy - yy.mean()
        sw = 1.0 / np.sqrt(sz[ok]) if sz is not None else np.ones(ok.sum())
        Xw, yw = XX * sw[:, None], yy * sw
        nb = XX.shape[1] - act.sum()
        XtX = Xw.T @ Xw + ridge * np.diag([0.0] * nb + [1.0] * int(act.sum()))
        if np.linalg.cond(XtX) > 1e14:
            continue
        coef = np.linalg.solve(XtX, Xw.T @ yw)
        e = yw - Xw @ coef
        cov = e @ e / max(len(yw) - XX.shape[1], 1) * np.linalg.inv(XtX)
        b = np.full(len(names), np.nan)
        se = np.full(len(names), np.nan)
        b[act] = coef[nb:]
        se[act] = np.sqrt(np.maximum(np.diag(cov)[nb:], 0))
        rows.append({"quarter": q, "date_available": date_available[q], **{f"kappa_{k}": v for k, v in zip(names, b)},
                     **{f"se_{k}": v for k, v in zip(names, se)}})
    return pd.DataFrame(rows)


def run_crowd_filter(trade: dict[str, pd.DataFrame], held: dict[str, pd.DataFrame], oi: pd.DataFrame,
                     V: pd.DataFrame, omega: np.ndarray, kappa0: np.ndarray, fip: pd.DataFrame | None = None,
                     beta_mkt: pd.DataFrame | None = None, anchors: pd.DataFrame | None = None,
                     rw_frac: float = 0.004, unwind_speed: float = 0.08, horizon: int = 5, progress: bool = False,
                     size: pd.DataFrame | None = None, adapt_noise: bool = True) -> dict:
    """Run the IMM filter day by day (causal).

    size:        lagged market cap panel; with it each daily regression controls for market-wide flow
                 (intercept + size-proportional flow).
    adapt_noise: OLS standard errors ignore cross-stock correlation in order imbalance and understate
                 measurement noise; scale R by a causal running estimate of the innovation variance.
    """
    names = list(trade)
    K = len(names)
    dates, permnos = oi.index, oi.columns
    T, N = len(dates), len(permnos)
    d = np.stack([trade[k].reindex(index=dates, columns=permnos).fillna(0.0).values for k in names])
    h = np.stack([held[k].reindex(index=dates, columns=permnos).fillna(0.0).values for k in names])
    X = np.stack([apply_execution_profile(d[k], omega) for k in range(K)])
    imm = IMMFilter(IMMConfig(K=K, q_normal=(rw_frac * kappa0) ** 2, q_unwind=4 * (rw_frac * kappa0) ** 2,
                              unwind_speed=unwind_speed), kappa0=kappa0, var0=(0.5 * kappa0) ** 2)
    anchors = anchors.sort_values("date_available") if anchors is not None and len(anchors) else None
    a_ptr = 0
    out_k = np.zeros((T, K))
    out_v = np.zeros((T, K))
    out_p = np.zeros(T)
    qhat = np.zeros((T, horizon, N))
    readings = []
    Vv = V.reindex(index=dates, columns=permnos).values
    fip_v = fip.reindex(index=dates, columns=permnos).fillna(0.0).values if fip is not None else None
    size_v = size.reindex(index=dates, columns=permnos).values if size is not None else None
    r_scale, ew, n_innov = 1.0, 1.0, 0
    r_hist = np.ones(T)
    from tqdm import tqdm

    for t in tqdm(range(T), desc="  crowd filter", unit="day", disable=not progress, dynamic_ncols=True):
        s = imm.summary()
        out_k[t], out_v[t], out_p[t] = s["kappa_mean"], s["kappa_var"], s["p_unwind"]
        f_t = fip_v[t] if fip_v is not None else None
        # capital cannot be negative: forecasts use the posterior mean floored at zero
        qhat[t] = forecast_path(t, d, h, omega, np.maximum(s["kappa_mean"], 0.0), s["p_unwind"], unwind_speed,
                                horizon, f_t)
        # today's measurements (enter the filter after trading)
        y = oi.values[t]
        regs = np.concatenate([X[:, t].T, h[:, t - 1].T if t > 0 else np.zeros((N, K))], axis=1)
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
        w = 1.0 / np.where(np.isfinite(Vv[t]) & (Vv[t] > 0), Vv[t], np.nan) ** 2
        beta, se, active = daily_kappa_readings(y, regs, C, w)
        meas = []
        lv = active[:K] & np.isfinite(beta[:K]) & np.isfinite(se[:K])
        if lv.any():
            idx = np.flatnonzero(lv)
            meas.append((imm.H_level(idx), beta[:K][lv], se[:K][lv] ** 2))
        ch = active[K:] & np.isfinite(beta[K:]) & np.isfinite(se[K:])
        if ch.any():
            idx = np.flatnonzero(ch)
            meas.append((imm.H_change(idx), beta[K:][ch], se[K:][ch] ** 2))
        while anchors is not None and a_ptr < len(anchors) and anchors["date_available"].iloc[a_ptr] <= dates[t]:
            r = anchors.iloc[a_ptr]
            z = np.array([r[f"kappa_{k}"] for k in names])
            R = np.array([r[f"se_{k}"] for k in names]) ** 2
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
            "innovations": np.concatenate(imm.innovations) if imm.innovations else np.zeros(0),
            "innovations_by_day": imm.innovations}
