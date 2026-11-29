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
    fl["rel"] = fl["flow"] / fl["tna"]
    if extreme_only is not None:
        fl = fl[fl["rel"].abs() >= extreme_only]
    h = holdings.sort_values("date_available")
    out = []
    for fund, g in fl.groupby("fund"):
        hf = h[h["fund"] == fund]
        if hf.empty:
            continue
        for _, row in g.iterrows():
            avail = hf[hf["date_available"] <= row["date"]]
            if avail.empty:
                continue
            last = avail[avail["date_available"] == avail["date_available"].max()]
            out.append(pd.DataFrame({"permno": last["permno"].values, "date": row["date"],
                                     "fip": psi * last["dollars"].values * row["rel"]}))
    if not out:
        return pd.DataFrame(columns=["permno", "date", "fip"])
    return pd.concat(out).groupby(["permno", "date"], as_index=False)["fip"].sum()


def estimate_psi(fip_unit: np.ndarray, oi: np.ndarray) -> float:
    """Partial-scaling factor psi from OI = psi * FIP(psi=1) + e (pooled, NaN dropped)."""
    ok = np.isfinite(fip_unit) & np.isfinite(oi)
    x, y = fip_unit[ok], oi[ok]
    return float(x @ y / (x @ x)) if (x @ x) > 0 else 0.0
