"""Canonical factor portfolios from CRSP / Compustat panels, with information-set dates.

Inputs are long DataFrames read from data/raw (see wrds_io).  Outputs are wide
panels (date x permno).  Every signal is lagged so that the value used on date t
was knowable at t:
  * accounting data enter 6 months after fiscal year end (annual factors);
  * market data enter after the close of the day they are computed on.
The same `long_short_weights` used by the simulator builds the weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .signals import long_short_weights
from .trade_vectors import annual_june_formation, monthly_formation, trade_vectors

ACCOUNTING_LAG_MONTHS = 6


# ---------------------------------------------------------------- universe
def daily_panels(dsf: pd.DataFrame, names: pd.DataFrame, delist: pd.DataFrame | None = None) -> dict:
    """Pivot CRSP daily file to wide panels with share-code / exchange filters.

    Delisting returns are compounded into the last return when available.
    """
    d = dsf.copy()
    d["prc"] = d["prc"].abs()
    if delist is not None and len(delist):
        dl = delist.rename(columns={"dlstdt": "date"})[["permno", "date", "dlret"]]
        d = d.merge(dl, on=["permno", "date"], how="left")
        d["ret"] = np.where(d["dlret"].notna(), (1 + d["ret"].fillna(0)) * (1 + d["dlret"]) - 1, d["ret"])
    nm = names[["permno", "namedt", "nameendt", "shrcd", "exchcd"]]
    d = d.merge(nm, on="permno", how="left")
    d = d[(d["date"] >= d["namedt"]) & (d["date"] <= d["nameendt"])]
    d = d[d["shrcd"].isin([10, 11]) & d["exchcd"].isin([1, 2, 3])]
    d["me"] = d["prc"] * d["shrout"] / 1e3            # $M (shrout in thousands)
    d["dollar_vol"] = d["prc"] * d["vol"] / 1e6        # $M
    piv = lambda c: d.pivot_table(index="date", columns="permno", values=c, aggfunc="last")
    return {"ret": piv("ret"), "prc": piv("prc"), "me": piv("me"), "dollar_vol": piv("dollar_vol")}


def universe_mask(me: pd.DataFrame, prc: pd.DataFrame, top_n: int = 3000, min_price: float = 5.0,
                  min_age_days: int = 252) -> pd.DataFrame:
    """Investable universe on each date, using only information up to t-1."""
    me_l, prc_l = me.shift(1), prc.shift(1)
    age = me.notna().cumsum().shift(1)
    rank = me_l.rank(axis=1, ascending=False)
    return (rank <= top_n) & (prc_l > min_price) & (age >= min_age_days)


# ---------------------------------------------------------------- signals
def momentum_signal(ret: pd.DataFrame) -> pd.DataFrame:
    """12-1 month momentum: compounded return over t-252..t-21 (known after close t)."""
    lr = np.log1p(ret)
    s = lr.rolling(231, min_periods=200).sum().shift(21)
    return s


def reversal_signal(ret: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    return -np.log1p(ret).rolling(window, min_periods=window).sum()


def low_risk_signal(ret: pd.DataFrame, mkt: pd.Series, window: int = 252) -> pd.DataFrame:
    """Betting-against-beta style: minus rolling market beta."""
    cov = ret.rolling(window, min_periods=window // 2).cov(mkt)
    var = mkt.rolling(window, min_periods=window // 2).var()
    return -(cov.div(var, axis=0))


def book_equity(funda: pd.DataFrame) -> pd.DataFrame:
    """Fama-French book equity: SE + TXDITC - PS, SE = SEQ | CEQ + PSTK | AT - LT; PS = PSTKRV|PSTKL|PSTK."""
    f = funda.copy()
    ps = f["pstkrv"].fillna(f["pstkl"]).fillna(f["pstk"]).fillna(0)
    se = f["seq"].fillna(f["ceq"] + f["pstk"].fillna(0)).fillna(f["at"] - f["lt"])
    f["be"] = se + f["txditc"].fillna(0) - ps
    f.loc[f["be"] <= 0, "be"] = np.nan
    f["op"] = (f["revt"] - f["cogs"].fillna(0) - f["xsga"].fillna(0) - f["xint"].fillna(0)) / f["be"]
    f = f.sort_values(["gvkey", "datadate"])
    f["inv"] = f.groupby("gvkey")["at"].pct_change(fill_method=None)
    f["date_available"] = f["datadate"] + pd.DateOffset(months=ACCOUNTING_LAG_MONTHS)
    return f


def accounting_panel(f_linked: pd.DataFrame, col: str, dates: pd.DatetimeIndex, permnos) -> pd.DataFrame:
    """As-of panel: on each date, the latest value whose date_available <= date (no look-ahead)."""
    out = pd.DataFrame(np.nan, index=dates, columns=permnos)
    g = f_linked.dropna(subset=[col]).sort_values("date_available")
    for p, rows in g.groupby("permno"):
        if p not in out.columns:
            continue
        s = pd.Series(rows[col].values, index=pd.DatetimeIndex(rows["date_available"].values))
        s = s[~s.index.duplicated(keep="last")]
        out[p] = s.reindex(dates, method="ffill")
    return out


# ---------------------------------------------------------------- portfolios
FACTOR_SPECS = {
    "value": {"formation": "june", "sign": +1},
    "momentum": {"formation": "monthly", "sign": +1},
    "profitability": {"formation": "june", "sign": +1},
    "investment": {"formation": "june", "sign": -1},
    "low_risk": {"formation": "monthly", "sign": +1},
    "reversal": {"formation": "weekly", "sign": +1},
}


def formation_flags(dates, kind: str) -> np.ndarray:
    if kind == "monthly":
        return monthly_formation(dates)
    if kind == "june":
        return annual_june_formation(dates)
    if kind == "weekly":
        idx = pd.DatetimeIndex(dates)
        wk = idx.to_period("W")
        f = np.zeros(len(idx), bool)
        f[:-1] = wk[:-1] != wk[1:]
        return f
    raise ValueError(kind)


def build_factor(signal: pd.DataFrame, ret: pd.DataFrame, universe: pd.DataFrame, kind: str, sign: int = 1,
                 quantile: float | None = 0.3) -> dict:
    """Target weights (on formation dates), held weights and trade vectors (date x permno)."""
    sig = (sign * signal).where(universe)
    form = formation_flags(signal.index, kind)
    targets = np.full(sig.shape, np.nan)
    for t in np.flatnonzero(form):
        row = sig.values[t]
        if np.isfinite(row).sum() >= 20:
            targets[t] = long_short_weights(row, quantile=quantile)
        else:
            form[t] = False
    held, d = trade_vectors(targets, ret.reindex_like(sig).values, form)
    mk = lambda a: pd.DataFrame(a, index=sig.index, columns=sig.columns)
    return {"target": mk(targets), "held": mk(held), "trade": mk(d), "formation": pd.Series(form, index=sig.index)}


def sp500_index_trades(sp: pd.DataFrame, me: pd.DataFrame) -> pd.DataFrame:
    """Per-$ index-fund trade vector on S&P 500 change dates: + cap weight on addition, - on deletion."""
    tr = pd.DataFrame(0.0, index=me.index, columns=me.columns)
    dates = me.index
    for _, r in sp.iterrows():
        p = r["permno"]
        if p not in me.columns:
            continue
        for when, sgn in [(r["start"], 1.0), (r["ending"], -1.0)]:
            if pd.isna(when) or when < dates[0] or when > dates[-1]:
                continue
            t = dates.searchsorted(when)
            if t >= len(dates):
                continue
            tot = me.iloc[t - 1].sum() if t > 0 else np.nan
            if np.isfinite(tot) and tot > 0 and np.isfinite(me.iloc[max(t - 1, 0)][p]):
                tr.iat[t, tr.columns.get_loc(p)] += sgn * me.iloc[max(t - 1, 0)][p] / tot
    return tr
