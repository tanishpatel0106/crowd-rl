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


def flow_induced_pressure(holdings: pd.DataFrame, flows: pd.DataFrame, psi: float = 1.0,
                          exclude_funds: set | None = None, extreme_only: float | None = None) -> pd.DataFrame:
    """holdings: [fund, permno, date_available, dollars];  flows: [fund, date, tna, flow].

    Each fund's most recent holdings that were *available* by the flow month are
    used (as-of merge on availability date - no look-ahead).
    extreme_only: if set (e.g. 0.05), only flows with |flow/TNA| above that
    threshold count, as in the fire-sale literature.
    Returns [permno, date, fip] in $M.
    """
    fl = flows.dropna(subset=["flow", "tna"]).copy()
    if exclude_funds:
        fl = fl[~fl["fund"].isin(exclude_funds)]
    fl = fl[fl["tna"] > 0]
    fl["rel"] = fl["flow"] / fl["tna"]
    if extreme_only is not None:
        fl = fl[fl["rel"].abs() >= extreme_only]
    empty = pd.DataFrame(columns=["permno", "date", "fip"])
    if fl.empty or holdings.empty:
        return empty
    # latest holdings snapshot available at each flow date (as-of merge per fund, vectorised)
    snaps = holdings[["fund", "date_available"]].drop_duplicates()
    fl["date"] = pd.to_datetime(fl["date"])
    snaps = snaps.assign(date_available=pd.to_datetime(snaps["date_available"]))
    m = pd.merge_asof(fl.sort_values("date"), snaps.sort_values("date_available"), left_on="date",
                      right_on="date_available", by="fund", direction="backward").dropna(subset=["date_available"])
    h = holdings[["fund", "date_available", "permno", "dollars"]].assign(
        date_available=pd.to_datetime(holdings["date_available"]))
    out = []
    for _, g in m.groupby(m["date"].dt.to_period("M")):       # month chunks bound memory
        j = g[["fund", "date_available", "date", "rel"]].merge(h, on=["fund", "date_available"])
        j["fip"] = psi * j["dollars"] * j["rel"]
        out.append(j.groupby(["permno", "date"], as_index=False)["fip"].sum())
    if not out:
        return empty
    return pd.concat(out).groupby(["permno", "date"], as_index=False)["fip"].sum()


def estimate_psi(fip_unit: np.ndarray, oi: np.ndarray) -> float:
    """Partial-scaling factor psi from OI = psi * FIP(psi=1) + e (pooled, NaN dropped)."""
    ok = np.isfinite(fip_unit) & np.isfinite(oi)
    x, y = fip_unit[ok], oi[ok]
    return float(x @ y / (x @ x)) if (x @ x) > 0 else 0.0
