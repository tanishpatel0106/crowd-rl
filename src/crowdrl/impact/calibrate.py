"""Impact calibration from daily panels (CRSP + Intraday Indicators).

All panels are wide DataFrames: index = date, columns = permno.  Missing stays NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Frazzini-Israel-Moskowitz-style prior for the square-root coefficient (order one);
# the cross-sectional slope below is a cross-check, not the cost level.
Y_PRIOR = {"center": 1.0, "band": (0.6, 1.4)}
BETA_BAND = (0.3, 0.7)


def ewma_vol(ret: pd.DataFrame, halflife: int = 30, min_periods: int = 20) -> pd.DataFrame:
    """EWMA daily vol, lagged one day (known at t)."""
    return np.sqrt((ret ** 2).ewm(halflife=halflife, min_periods=min_periods).mean()).shift(1)


def median_dollar_volume(dollar_vol: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """20-day median dollar volume, lagged one day."""
    return dollar_vol.rolling(window, min_periods=window // 2).median().shift(1)


def sqrt_law_slope(ret_oc: pd.DataFrame, oi: pd.DataFrame, V: pd.DataFrame, sigma: pd.DataFrame) -> dict:
    """Pooled slope of r / sigma on sign(z) sqrt|z|, z = OI / V (daily, NaN dropped).

    Daily data mixes informed and uninformed flow, so this is a cross-check of the
    ranking of Y sigma / sqrt(V) rather than a cost level.
    """
    z = oi / V
    x = (np.sign(z) * np.sqrt(z.abs())).stack()
    y = (ret_oc / sigma).stack()
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    df = df[np.isfinite(df).all(1)]
    if len(df) < 100:
        return {"Y_slope": np.nan, "n": len(df)}
    b = float((df.x * df.y).sum() / (df.x ** 2).sum())
    resid = df.y - b * df.x
    se = float(np.sqrt((resid ** 2).sum() / (len(df) - 1) / (df.x ** 2).sum()))
    return {"Y_slope": b, "se": se, "n": int(len(df))}


def kyle_lambda_rank_check(kyle_lambda: pd.DataFrame, sigma: pd.DataFrame, V: pd.DataFrame) -> float:
    """Average daily Spearman correlation between Kyle's lambda and Y sigma / sqrt(V)."""
    proxy = sigma / np.sqrt(V)
    rows = []
    for d in kyle_lambda.index.intersection(proxy.index):
        a, b = kyle_lambda.loc[d], proxy.loc[d]
        ok = a.notna() & b.notna()
        if ok.sum() > 20:
            rows.append(a[ok].rank().corr(b[ok].rank()))
    return float(np.nanmean(rows)) if rows else np.nan


def theta_from_forced_events(event_ret: np.ndarray, own_part: np.ndarray, crowd_part: np.ndarray) -> dict:
    """Co-impact share from forced-flow events (index changes, extreme fund flows).

    Regress event-window return on own signed participation and known crowd
    participation (both square-root transformed); theta ~ b_crowd / b_own.
    """
    X = np.column_stack([np.ones_like(own_part), np.sign(own_part) * np.sqrt(np.abs(own_part)),
                         np.sign(crowd_part) * np.sqrt(np.abs(crowd_part))])
    ok = np.isfinite(X).all(1) & np.isfinite(event_ret)
    if ok.sum() < 10:
        return {"theta": np.nan, "n": int(ok.sum())}
    coef, *_ = np.linalg.lstsq(X[ok], event_ret[ok], rcond=None)
    return {"theta": float(coef[2] / coef[1]) if coef[1] != 0 else np.nan, "b_own": float(coef[1]),
            "b_crowd": float(coef[2]), "n": int(ok.sum())}
