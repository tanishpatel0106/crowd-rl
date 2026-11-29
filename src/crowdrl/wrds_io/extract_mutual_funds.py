"""CRSP Mutual Fund database: monthly TNA/returns, fund flags, holdings and portfolio map (extract tasks).

Fund holdings enter the information set on their filing/effective date
(`eff_dt` where present, else report_dt + 60 days as a conservative fallback).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .extract_crsp import _dates
from .plan import Task


def _holdings_post(h):
    h["report_dt"] = pd.to_datetime(h["report_dt"])
    h["eff_dt"] = pd.to_datetime(h["eff_dt"])
    fallback = h["report_dt"] + pd.Timedelta(days=60)
    h["date_available"] = h["eff_dt"].where(h["eff_dt"] >= h["report_dt"], fallback).fillna(fallback)
    return h


def tasks(root: Path, start: int, end: int, tables: dict) -> list[Task]:
    mf = root / "mf"
    out = [
        Task("crsp.mf_tna", f"{start}-{end}", mf / "tna.parquet",
             f"select crsp_fundno, caldt, mtna, mret from {tables['mf_tna']} where caldt between :a and :b",
             {"a": f"{start}-01-01", "b": f"{end}-12-31"}, post=_dates("caldt")),
        Task("crsp.fund_hdr", "", mf / "fund_hdr.parquet",
             f"select crsp_fundno, index_fund_flag, et_flag from {tables['mf_hdr']}"),
        Task("crsp.portnomap", "", mf / "portnomap.parquet",
             f"select crsp_fundno, crsp_portno, begdt, enddt from {tables['mf_portnomap']}"),
    ]
    for y in range(start, end + 1):
        out.append(Task("crsp.holdings", str(y), mf / "holdings" / f"year={y}" / "part.parquet",
                        f"""select crsp_portno, report_dt, eff_dt, permno, nbr_shares, market_val
                            from {tables['mf_holdings']} where report_dt between :a and :b""",
                        {"a": f"{y}-01-01", "b": f"{y}-12-31"}, post=_holdings_post))
    return out
