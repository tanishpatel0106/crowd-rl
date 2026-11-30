"""Index-event crowd strategies: S&P 500 additions/deletions and approximated Russell reconstitution.

The research design lists "Index events" among the canonical crowd strategies.  Their trade per dollar of
tracking capital is known ex ante from public data, and index funds execute at the close of the effective day,
so their execution profile is a single day (omega = [1, 0, ..., 0]).

Russell membership is not on WRDS.  It is approximated as the design prescribes: rank total market cap
(CRSP common stocks, price >= $1) on the May rank day (last trading day of May), reconstitute on the fourth
Friday of June (which matches every actual reconstitution day 2003-2025), top `n_large` -> Russell 1000, next
up to `n_total` -> Russell 2000, with the +-2.5% cumulative-market-cap band around the 1000 breakpoint from
2007 on (existing members inside the band stay put).  Weights are total-market-cap weights (Russell uses float);
both are stated approximations.

Trade vector on an effective day t, per dollar tracking the index:  d = w_new - w_old, both computed from
market caps at the close of t-1 (known when day t starts), so continuing members only absorb the change in the
index's total cap and adds/deletes carry the full weight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INDEX_STRATEGIES = ("sp500", "russell1000", "russell2000")


def _last_trading_on_or_before(day: pd.Timestamp, trading: pd.DatetimeIndex):
    i = trading.searchsorted(day, side="right") - 1
    return trading[i] if i >= 0 else None


def rank_day(year: int, trading: pd.DatetimeIndex):
    """Last trading day of May."""
    return _last_trading_on_or_before(pd.Timestamp(year=year, month=5, day=31), trading)


def recon_day(year: int, trading: pd.DatetimeIndex):
    """Fourth Friday of June (the last trading day on or before it)."""
    first = pd.Timestamp(year=year, month=6, day=1)
    fridays = pd.date_range(first, pd.Timestamp(year=year, month=6, day=30), freq="W-FRI")
    return _last_trading_on_or_before(fridays[3], trading)


def russell_split(me: np.ndarray, prc: np.ndarray, prev_large: np.ndarray | None, prev_small: np.ndarray | None,
                  n_large: int, n_total: int, band: float | None, min_price: float = 1.0):
    """Membership on a rank day -> (large, small) boolean arrays.

    Banding (when `band` and a previous membership are given): with cum = cumulative share of total cap in
    descending order and brk = cum at rank n_large, stocks with cum < brk - band are large, cum > brk + band are
    not; inside the band previous Russell 1000 members stay large, previous Russell 2000 members stay small and
    stocks new to the index go by rank."""
    N = len(me)
    elig = np.isfinite(me) & (me > 0) & np.isfinite(prc) & (np.abs(prc) >= min_price)
    idx = np.flatnonzero(elig)
    order = idx[np.argsort(-me[idx], kind="stable")]
    large = np.zeros(N, bool)
    if not len(order):
        return large, large.copy()
    rank = np.full(N, np.inf)
    rank[order] = np.arange(1, len(order) + 1)
    if band is not None and prev_large is not None:
        cum = np.full(N, np.inf)
        cum[order] = np.cumsum(me[order]) / me[order].sum()
        brk = cum[order[min(n_large, len(order)) - 1]]
        inband = elig & (cum >= brk - band) & (cum <= brk + band)
        new = ~prev_large & ~(prev_small if prev_small is not None else np.zeros(N, bool))
        large = elig & ((cum < brk - band) | (inband & prev_large) | (inband & new & (rank <= n_large)))
    else:
        large = elig & (rank <= n_large)
    small = elig & (rank <= n_total) & ~large
    return large, small


def _weights(me_row: np.ndarray, members: np.ndarray) -> np.ndarray:
    v = np.where(members & np.isfinite(me_row) & (me_row > 0), me_row, 0.0)
    s = v.sum()
    return v / s if s > 0 else v


def russell_trades(me: pd.DataFrame, prc: pd.DataFrame, n_large: int = 1000, n_total: int = 3000,
                   band: float = 0.025, band_from: int = 2007, min_price: float = 1.0) -> dict:
    """{'russell1000': {...}, 'russell2000': {...}} with 'trade' (recon days x permnos, float32), 'formation'
    (bool over me.index) and 'members' ({recon day: (large, small)}).  The first reconstitution in the data has
    no previous membership and produces no trade."""
    days = me.index
    years = sorted(set(days.year))
    prev_large = prev_small = None
    rows = {"russell1000": {}, "russell2000": {}}
    members = {}
    for y in years:
        rd, rc = rank_day(y, days), recon_day(y, days)
        if rd is None or rc is None or rd >= rc or rd.year != y or rc.year != y:
            continue
        ri = days.get_loc(rd)
        large, small = russell_split(me.iloc[ri].to_numpy(np.float64), prc.iloc[ri].to_numpy(np.float64), prev_large,
                                     prev_small, n_large, n_total, band if y >= band_from else None, min_price)
        members[rc] = (large, small)
        ti = days.get_loc(rc)
        if prev_large is not None and ti >= 1:
            m = me.iloc[ti - 1].to_numpy(np.float64)
            rows["russell1000"][rc] = (_weights(m, large) - _weights(m, prev_large)).astype(np.float32)
            rows["russell2000"][rc] = (_weights(m, small) - _weights(m, prev_small)).astype(np.float32)
        prev_large, prev_small = large, small
    out = {}
    for k, r in rows.items():
        idx = pd.DatetimeIndex(sorted(r))
        tr = pd.DataFrame(np.vstack([r[d] for d in idx]) if len(idx) else np.zeros((0, me.shape[1]), np.float32),
                          index=idx, columns=me.columns)
        out[k] = {"trade": tr, "formation": pd.Series(days.isin(idx), index=days), "held": None, "calendar": True}
    out["_members"] = members
    return out


def sp500_trades(dsp: pd.DataFrame, me: pd.DataFrame) -> dict:
    """S&P 500 adds/drops from CRSP dsp500list (permno, start, ending).  Index funds hold the new composition at
    the close of the day before `start` and drop a stock at the close of `ending`.  Spells still open when the CRSP
    list ends (ending == its last date) are censored, not deletions; no events after that date are produced."""
    days, cols = me.index, me.columns
    d = dsp.dropna(subset=["permno", "start"]).copy()
    d["start"] = pd.to_datetime(d["start"])
    d["ending"] = pd.to_datetime(d["ending"])
    list_end = d["ending"].max()
    d["ending"] = d["ending"].where(d["ending"] < list_end, pd.Timestamp("2262-01-01"))
    ci = cols.get_indexer(d["permno"].astype("int64"))
    nxt = np.append(days[1:].values, days[-1:].values)               # next trading day of each day

    # membership at the close of day t: start <= next(t) <= ending
    s_pos = np.searchsorted(nxt, d["start"].values, side="left")        # first t with next(t) >= start
    e_pos = np.searchsorted(nxt, d["ending"].values, side="right")      # first t with next(t) > ending
    ev = np.unique(np.concatenate([s_pos, e_pos]))
    ev = ev[(ev >= 1) & (ev < len(days))]
    ev = ev[days[ev] <= list_end]
    rows, idx = [], []
    ok = ci >= 0
    for t in ev:
        mem_t = np.zeros(len(cols), bool)
        mem_p = np.zeros(len(cols), bool)
        mem_t[ci[ok & (s_pos <= t) & (e_pos > t)]] = True
        mem_p[ci[ok & (s_pos <= t - 1) & (e_pos > t - 1)]] = True
        if (mem_t != mem_p).any():
            m = me.iloc[t - 1].to_numpy(np.float64)
            rows.append((_weights(m, mem_t) - _weights(m, mem_p)).astype(np.float32))
            idx.append(days[t])
    idx = pd.DatetimeIndex(idx)
    tr = pd.DataFrame(np.vstack(rows) if rows else np.zeros((0, len(cols)), np.float32), index=idx, columns=cols)
    return {"trade": tr, "formation": pd.Series(days.isin(idx), index=days), "held": None, "calendar": True}
