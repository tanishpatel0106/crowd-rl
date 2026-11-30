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
    """CRSP daily file (long) -> wide panels with share-code / exchange filters, built for full-sample scale.

    Each stock-day is matched to the single CRSP name record in force (as-of join: no row multiplication),
    common stocks on NYSE/AMEX/NASDAQ are kept, delisting returns are compounded into the last return, and
    the panels are filled by direct indexing (no pivot tables).  Returns ret (float64) and prc, me (\$M),
    dollar_vol (\$M) and, when present, openprc (float32), indexed by date x permno.
    """
    n = len(dsf)
    key = pd.DataFrame({"date": dsf["date"].to_numpy(), "permno": dsf["permno"].to_numpy(), "_i": np.arange(n)})
    nm = names[["permno", "namedt", "nameendt", "shrcd", "exchcd"]].dropna(subset=["namedt", "permno"]).copy()
    nm["permno"] = nm["permno"].astype(key["permno"].dtype)
    m = pd.merge_asof(key.sort_values("date"), nm.sort_values("namedt"), left_on="date", right_on="namedt",
                      by="permno", direction="backward")
    ok = ((m["date"] <= m["nameendt"].fillna(pd.Timestamp("2099-12-31"))) & m["shrcd"].isin([10, 11])
          & m["exchcd"].isin([1, 2, 3])).to_numpy()
    keep = np.zeros(n, bool)
    keep[m["_i"].to_numpy()[ok]] = True
    del m, nm
    ret = dsf["ret"].to_numpy(np.float64, na_value=np.nan).copy()
    if delist is not None and len(delist):
        dl = delist.rename(columns={"dlstdt": "date"})[["permno", "date", "dlret"]].dropna(subset=["dlret"])
        dl["permno"] = dl["permno"].astype(key["permno"].dtype)
        j = key.merge(dl, on=["permno", "date"], how="inner")
        i = j["_i"].to_numpy()
        ret[i] = (1 + np.nan_to_num(ret[i])) * (1 + j["dlret"].to_numpy(np.float64)) - 1
    del key
    di, dates = pd.factorize(dsf["date"].to_numpy()[keep], sort=True)
    pi, perms = pd.factorize(dsf["permno"].to_numpy()[keep], sort=True)
    T, N = len(dates), len(perms)
    idx, cols = pd.DatetimeIndex(dates, name="date"), pd.Index(perms, name="permno")

    def panel(vals, dtype):
        a = np.full((T, N), np.nan, dtype)
        a[di, pi] = vals[keep]
        return pd.DataFrame(a, index=idx, columns=cols)

    prc = np.abs(dsf["prc"].to_numpy(np.float64, na_value=np.nan))
    out = {"ret": panel(ret, np.float64), "prc": panel(prc, np.float32),
           "me": panel(prc * dsf["shrout"].to_numpy(np.float64, na_value=np.nan) / 1e3, np.float32),
           "dollar_vol": panel(prc * dsf["vol"].to_numpy(np.float64, na_value=np.nan) / 1e6, np.float32)}
    if "openprc" in dsf.columns:
        out["openprc"] = panel(np.abs(dsf["openprc"].to_numpy(np.float64, na_value=np.nan)), np.float32)
    return out


def universe_mask(me: pd.DataFrame, prc: pd.DataFrame, top_n: int = 3000, min_price: float = 5.0,
                  min_age_days: int = 252) -> pd.DataFrame:
    """Investable universe on each date, using only information up to t-1."""
    me_l, prc_l = me.shift(1), prc.shift(1)
    age = me.notna().cumsum().shift(1)
    rank = me_l.rank(axis=1, ascending=False)
    return (rank <= top_n) & (prc_l > min_price) & (age >= min_age_days)


# ---------------------------------------------------------------- signals
def momentum_signal(ret: pd.DataFrame) -> pd.DataFrame:
    """12-1 month momentum: compounded return over t-252..t-21 (known after close t).
    Returns of -100% (delisting) are floored at -99% so log(1 + r) stays finite."""
    lr = np.log1p(ret.clip(lower=-0.99))
    s = lr.rolling(231, min_periods=200).sum().shift(21)
    return s


def reversal_signal(ret: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    return -np.log1p(ret.clip(lower=-0.99)).rolling(window, min_periods=window).sum()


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
    """Held weights and trade vectors (date x permno, float32) and formation flags.

    Targets are only formed on formation dates; they are not kept as a full panel (memory at full scale)."""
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
    del targets
    mk = lambda a: pd.DataFrame(a.astype(np.float32), index=sig.index, columns=sig.columns)
    return {"held": mk(held), "trade": mk(d), "formation": pd.Series(form, index=sig.index)}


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
