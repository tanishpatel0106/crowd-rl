"""Forced mutual-fund flow pressure (Coval-Stafford 2007, Lou 2012).

flow_{j,m} = TNA_{j,m} - TNA_{j,m-1} (1 + R_{j,m})
FIP_{i,m}  = psi * sum_j (h_ij / TNA_j) * flow_{j,m}     (active funds only)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fund_flows(tna: pd.DataFrame) -> pd.DataFrame:
    """tna: columns [fund, date, tna, ret] monthly.  Adds `flow` ($M).

    The first month of each fund and any month with missing TNA/return gives NaN
    (never zero).
    """
    df = tna.sort_values(["fund", "date"]).copy()
    prev = df.groupby("fund")["tna"].shift(1)
    df["flow"] = df["tna"] - prev * (1.0 + df["ret"])
    return df


def fip_matrix(holdings: pd.DataFrame, flows: pd.DataFrame, cols, psi: float = 1.0,
               extreme_only: float | None = None, chunk_rows: int = 5_000_000, progress=None):
    """Flow-induced pressure per (flow month, stock) as a dense matrix - scales to the full CRSP MF sample.

    holdings: [fund, date_available, permno, dollars];  flows: [fund, date, tna, flow];  cols: stock order.
    For every fund-month flow, the fund's most recent holdings snapshot *available* by that date is used
    (as-of, no look-ahead), and FIP_{i,m} = psi * sum_j dollars_ij * flow_jm / TNA_jm.
    Each snapshot's rows are located once by index arithmetic (no repeated joins against the holdings table).
    Returns (months: PeriodIndex, F: array (n_months, N)).
    """
    cols = pd.Index(cols)
    fl = flows.dropna(subset=["flow", "tna"])
    fl = fl[fl["tna"] > 0].copy()
    fl["rel"] = fl["flow"] / fl["tna"]
    if extreme_only is not None:
        fl = fl[fl["rel"].abs() >= extreme_only]
    fl["date"] = pd.to_datetime(fl["date"]).astype("datetime64[ns]")
    months = pd.PeriodIndex(sorted(fl["date"].dt.to_period("M").unique()), freq="M")
    F = np.zeros((len(months), len(cols)))
    if fl.empty or holdings.empty:
        return months, F
    ci_all = cols.get_indexer(holdings["permno"]).astype(np.int32)
    keep = ci_all >= 0
    h = pd.DataFrame({"fund": holdings["fund"].to_numpy()[keep],
                      "date_available": pd.to_datetime(holdings["date_available"].to_numpy()[keep]).astype("datetime64[ns]"),
                      "dollars": holdings["dollars"].to_numpy(np.float32)[keep], "ci": ci_all[keep]})
    del ci_all, keep
    h = h.sort_values(["fund", "date_available"], kind="mergesort").reset_index(drop=True)
    if h.empty:
        return months, F
    fv, dv = h["fund"].to_numpy(), h["date_available"].to_numpy()
    brk = (fv[1:] != fv[:-1]) | (dv[1:] != dv[:-1])
    starts = np.r_[0, np.flatnonzero(brk) + 1]
    ends = np.r_[starts[1:], len(h)]
    snaps = pd.DataFrame({"fund": fv[starts].astype(np.int64), "date_available": dv[starts], "sid": np.arange(len(starts))})
    fl["fund"] = fl["fund"].astype(np.int64)
    m = pd.merge_asof(fl.sort_values("date"), snaps.sort_values("date_available"), left_on="date",
                      right_on="date_available", by="fund", direction="backward").dropna(subset=["sid"])
    if m.empty:
        return months, F
    sid = m["sid"].to_numpy().astype(np.int64)
    rel = m["rel"].to_numpy()
    mcode = months.get_indexer(m["date"].dt.to_period("M"))
    cnt = ends[sid] - starts[sid]
    ci, dollars = h["ci"].to_numpy(), h["dollars"].to_numpy(np.float64)
    N = len(cols)
    flat = np.zeros(len(months) * N)
    # process flow rows in chunks so the gathered holdings never exceed chunk_rows at once
    csum = np.cumsum(cnt)
    lo = 0
    while lo < len(sid):
        hi = int(np.searchsorted(csum, (csum[lo - 1] if lo else 0) + chunk_rows, side="right"))
        hi = max(hi, lo + 1)
        c = cnt[lo:hi]
        tot = int(c.sum())
        if tot:
            base = np.repeat(starts[sid[lo:hi]], c)
            offs = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
            idx = base + offs
            w = psi * dollars[idx] * np.repeat(rel[lo:hi], c)
            key = np.repeat(mcode[lo:hi], c) * N + ci[idx]
            flat += np.bincount(key, weights=w, minlength=len(flat))
        if progress is not None:
            progress(hi, len(sid))
        lo = hi
    return months, flat.reshape(len(months), N)


def flow_induced_pressure(holdings: pd.DataFrame, flows: pd.DataFrame, psi: float = 1.0,
                          exclude_funds: set | None = None, extreme_only: float | None = None) -> pd.DataFrame:
    """Long-format FIP [permno, date (month end of the flow), fip] - convenience wrapper over fip_matrix."""
    fl = flows if not exclude_funds else flows[~flows["fund"].isin(exclude_funds)]
    cols = pd.Index(sorted(pd.unique(holdings["permno"].dropna())))
    months, F = fip_matrix(holdings, fl, cols, psi, extreme_only)
    if not len(months):
        return pd.DataFrame(columns=["permno", "date", "fip"])
    nz = np.nonzero(F)
    return pd.DataFrame({"permno": cols[nz[1]], "date": months[nz[0]].to_timestamp(how="end").normalize(),
                         "fip": F[nz]})


def estimate_psi(fip_unit: np.ndarray, oi: np.ndarray) -> float:
    """Partial-scaling factor psi from OI = psi * FIP(psi=1) + e (pooled, NaN dropped)."""
    ok = np.isfinite(fip_unit) & np.isfinite(oi)
    x, y = fip_unit[ok], oi[ok]
    return float(x @ y / (x @ x)) if (x @ x) > 0 else 0.0
