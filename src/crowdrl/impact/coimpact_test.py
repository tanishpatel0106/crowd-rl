"""Gate A: does co-impact show up in public data?

r_{i,t} = a + b1 OI/V + b2 qhat/V + b3 (OI/V)(qhat/V) + controls + e

Standard errors are clustered by date (cross-sectional correlation is the main
concern for daily stock returns).  Out-of-sample: fit on the training window,
evaluate the sign/significance of b2 in the test window and the OOS R^2 gain.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ols_cluster(y, X, groups):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    codes, uniq = pd.factorize(groups)
    S = pd.DataFrame(X * e[:, None]).groupby(codes).sum().to_numpy()   # per-cluster score sums
    meat = S.T @ S
    G = len(uniq)
    n, k = X.shape
    adj = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    cov = adj * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.maximum(np.diag(cov), 0)), e


def build_panel(ret: pd.DataFrame, oi: pd.DataFrame, qhat: pd.DataFrame, V: pd.DataFrame,
                controls: dict[str, pd.DataFrame] | None = None, transform: str = "linear",
                rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Stock-day regression panel (built with numpy: tens of millions of stock-days fit in memory).

    transform="linear" is the spec's regression; "sqrt" uses sign(z)sqrt|z| for both flows, matching
    the square-root impact model.  With concave impact and lumpy crowd flow the linear version can
    understate the crowd effect (large crowd trades sit on the flat part of the curve), so report both.
    rows: optional boolean panel (e.g. the investable universe) restricting which stock-days enter.
    Stock-days with any missing input are dropped, never imputed.
    """
    f = (lambda z: np.sign(z) * np.sqrt(np.abs(z))) if transform == "sqrt" else (lambda z: z)
    idx, cols = ret.index, ret.columns
    al = lambda df: df.reindex(index=idx, columns=cols).to_numpy(dtype=np.float64)
    Vv = al(V)
    with np.errstate(divide="ignore", invalid="ignore"):
        data = {"r": al(ret), "oi_v": f(al(oi) / Vv), "q_v": f(al(qhat) / Vv)}
    del Vv
    for k, v in (controls or {}).items():
        data[k] = al(v)
    ok = np.ones(data["r"].shape, bool)
    for v in data.values():
        ok &= np.isfinite(v)
    if rows is not None:
        ok &= rows.reindex(index=idx, columns=cols).fillna(False).to_numpy(dtype=bool)
    ti, ci = np.nonzero(ok)
    out = pd.DataFrame({"date": idx.to_numpy()[ti], "permno": cols.to_numpy()[ci]})
    for k, v in data.items():
        out[k] = v[ok]
    out["inter"] = out["oi_v"] * out["q_v"]
    return out


def coimpact_regression(panel: pd.DataFrame, control_cols: list[str] | None = None) -> dict:
    control_cols = control_cols or []
    names = ["const", "oi_v", "q_v", "inter"] + control_cols
    X = np.column_stack([np.ones(len(panel))] + [panel[c].values for c in names[1:]])
    beta, se, _ = _ols_cluster(panel["r"].values, X, panel["date"].values)
    return {n: {"coef": float(b), "se": float(s), "t": float(b / s) if s > 0 else np.nan} for n, b, s in zip(names, beta, se)}


def gate_a(panel: pd.DataFrame, split_date, control_cols=None, t_crit: float = 1.96) -> dict:
    """Fit in-sample and out-of-sample; premise survives if b2 > 0 and significant OOS."""
    split_date = pd.Timestamp(split_date)
    ins = panel[panel["date"] < split_date]
    oos = panel[panel["date"] >= split_date]
    res_in = coimpact_regression(ins, control_cols)
    res_oos = coimpact_regression(oos, control_cols)
    b2 = res_oos["q_v"]
    passed = bool(b2["coef"] > 0 and b2["t"] > t_crit)
    return {"in_sample": res_in, "out_of_sample": res_oos, "gate_A_passed": passed,
            "decision": "continue" if passed else "STOP: crowd not forecastable enough - report negative result",
            "n_in": int(len(ins)), "n_oos": int(len(oos))}
