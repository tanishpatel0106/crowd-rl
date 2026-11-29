"""Identifier links with explicit validity windows (no look-ahead).

* CUSIP (8-digit historical, `ncusip`) -> PERMNO via the CRSP names history.
* GVKEY -> PERMNO via CCM link history.
"""
from __future__ import annotations

import pandas as pd


def cusip_to_permno(df: pd.DataFrame, names: pd.DataFrame, date_col: str = "rdate") -> pd.DataFrame:
    """Attach an int64 permno to rows whose 8-digit `cusip` is a CRSP name valid on `date_col`.

    Rows with no CRSP match (ETFs, ADRs, preferreds, bonds in 13F) are dropped; their count is in
    out.attrs['unmatched'].  If one CUSIP maps to two permnos on the same date, the first is kept.
    """
    n = names.dropna(subset=["ncusip", "permno"])[["permno", "ncusip", "namedt", "nameendt"]].copy()
    n["ncusip"] = n["ncusip"].astype(str).str[:8]
    n["nameendt"] = n["nameendt"].fillna(pd.Timestamp("2099-12-31"))
    d = df.copy()
    d["cusip8"] = d["cusip"].astype(str).str[:8]
    d["_row"] = range(len(d))
    m = d.merge(n, left_on="cusip8", right_on="ncusip", how="inner")
    m = m[(m[date_col] >= m["namedt"]) & (m[date_col] <= m["nameendt"])]
    m = m.drop_duplicates("_row")
    out = m.drop(columns=["ncusip", "namedt", "nameendt", "cusip8", "_row"])
    out["permno"] = out["permno"].astype("int64")
    out.attrs["unmatched"] = int(len(d) - len(out))
    return out


def gvkey_to_permno(df: pd.DataFrame, ccm: pd.DataFrame, date_col: str = "datadate") -> pd.DataFrame:
    m = df.merge(ccm[["gvkey", "permno", "linkdt", "linkenddt", "linkprim"]], on="gvkey", how="inner")
    m = m[(m[date_col] >= m["linkdt"]) & (m[date_col] <= m["linkenddt"])]
    # prefer primary links when several are valid
    m["_p"] = (m["linkprim"] == "P").astype(int)
    m = m.sort_values("_p", ascending=False).drop_duplicates(["gvkey", date_col])
    return m.drop(columns=["linkdt", "linkenddt", "linkprim", "_p"])
