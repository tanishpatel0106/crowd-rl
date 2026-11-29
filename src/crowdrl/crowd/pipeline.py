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
                         ridge: float = 0.0) -> pd.DataFrame:
    """Capital level per strategy from aggregate institutional holdings levels.

    inst_dollars: (quarter_end x permno) aggregate 13F $ holdings (demeaned cross-sectionally
    inside the regression);  held[k]: strategy weights at quarter end.
    Regress holdings on the LONG leg of each weight vector (13F reports long positions only,
    so the short leg is invisible) -> kappa readings, available at date_available[q].
    """
    rows = []
    names = list(held)
    for q in inst_dollars.index:
        y = inst_dollars.loc[q]
        X = np.column_stack([np.maximum(held[k].reindex(index=[q]).iloc[0].reindex(y.index).values, 0.0) for k in names])
        ok = np.isfinite(y.values) & np.isfinite(X).all(1)
        if ok.sum() < 50:
            continue
        yy = y.values[ok] - y.values[ok].mean()
        act = np.abs(X[ok]).sum(0) > 1e-12          # strategies not yet formed carry no information
        b = np.full(len(names), np.nan)
        se = np.full(len(names), np.nan)
        if not act.any():
            continue
        XX = X[ok][:, act]
        XtX = XX.T @ XX + ridge * np.eye(act.sum())
        if np.linalg.cond(XtX) > 1e12:
            continue
        b[act] = np.linalg.solve(XtX, XX.T @ yy)
        e = yy - XX @ b[act]
        se[act] = np.sqrt(np.diag(e @ e / max(len(yy) - act.sum(), 1) * np.linalg.inv(XtX)))
        rows.append({"quarter": q, "date_available": date_available[q], **{f"kappa_{k}": v for k, v in zip(names, b)},
                     **{f"se_{k}": v for k, v in zip(names, se)}})
    return pd.DataFrame(rows)


def run_crowd_filter(trade: dict[str, pd.DataFrame], held: dict[str, pd.DataFrame], oi: pd.DataFrame,
                     V: pd.DataFrame, omega: np.ndarray, kappa0: np.ndarray, fip: pd.DataFrame | None = None,
                     beta_mkt: pd.DataFrame | None = None, anchors: pd.DataFrame | None = None,
                     rw_frac: float = 0.004, unwind_speed: float = 0.08, horizon: int = 5, progress: bool = False) -> dict:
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
    from tqdm import tqdm

    for t in tqdm(range(T), desc="  crowd filter", unit="day", disable=not progress, dynamic_ncols=True):
        s = imm.summary()
        out_k[t], out_v[t], out_p[t] = s["kappa_mean"], s["kappa_var"], s["p_unwind"]
        f_t = fip_v[t] if fip_v is not None else None
        qhat[t] = forecast_path(t, d, h, omega, s["kappa_mean"], s["p_unwind"], unwind_speed, horizon, f_t)
        # today's measurements (enter the filter after trading)
        y = oi.values[t]
        regs = np.concatenate([X[:, t].T, h[:, t - 1].T if t > 0 else np.zeros((N, K))], axis=1)
        controls = []
        if fip is not None:
            controls.append(fip_v[t])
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
        imm.step(meas)
        readings.append({"date": dates[t], **{f"beta_{k}": b for k, b in zip(names, beta[:K])}})
    return {"kappa_mean": pd.DataFrame(out_k, index=dates, columns=names),
            "kappa_var": pd.DataFrame(out_v, index=dates, columns=names),
            "p_unwind": pd.Series(out_p, index=dates), "q_hat": qhat, "dates": dates, "permnos": permnos,
            "readings": pd.DataFrame(readings), "innovations": np.concatenate(imm.innovations) if imm.innovations else np.zeros(0)}
