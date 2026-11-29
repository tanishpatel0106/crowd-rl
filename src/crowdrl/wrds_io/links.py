"""Identifier links with explicit validity windows (no look-ahead).

* CUSIP (8-digit historical, `ncusip`) -> PERMNO via the CRSP names history.
* GVKEY -> PERMNO via CCM link history.
"""
from __future__ import annotations

import pandas as pd


def cusip_to_permno(df: pd.DataFrame, names: pd.DataFrame, date_col: str = "rdate") -> pd.DataFrame:
    """Attach permno to rows with an 8-digit `cusip` valid on `date_col`. Unmatched rows are dropped
    and counted in df.attrs['unmatched']."""
    n = names.dropna(subset=["ncusip"])[["permno", "ncusip", "namedt", "nameendt"]].copy()
    n["ncusip"] = n["ncusip"].str[:8]
    d = df.copy()
    d["cusip8"] = d["cusip"].astype(str).str[:8]
    m = d.merge(n, left_on="cusip8", right_on="ncusip", how="left")
    ok = (m[date_col] >= m["namedt"]) & (m[date_col] <= m["nameendt"])
    out = m[ok].drop(columns=["ncusip", "namedt", "nameendt", "cusip8"])
    out.attrs["unmatched"] = int(len(d) - out.drop_duplicates(subset=list(df.columns)).shape[0])
    return out


def gvkey_to_permno(df: pd.DataFrame, ccm: pd.DataFrame, date_col: str = "datadate") -> pd.DataFrame:
    m = df.merge(ccm[["gvkey", "permno", "linkdt", "linkenddt", "linkprim"]], on="gvkey", how="inner")
    m = m[(m[date_col] >= m["linkdt"]) & (m[date_col] <= m["linkenddt"])]
    # prefer primary links when several are valid
    m["_p"] = (m["linkprim"] == "P").astype(int)
    m = m.sort_values("_p", ascending=False).drop_duplicates(["gvkey", date_col])
    return m.drop(columns=["linkdt", "linkenddt", "linkprim", "_p"])
