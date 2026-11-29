"""CRSP Mutual Fund database: monthly TNA/returns, fund flags, holdings and portfolio map.

Fund holdings enter the information set on their filing/effective date
(`eff_dt` where present, else report_dt + 60 days as a conservative fallback).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .connect import query


def extract_mf(root: Path, start: int, end: int, tables: dict):
    out = root / "mf"
    out.mkdir(parents=True, exist_ok=True)
    tna = query(f"""select crsp_fundno, caldt, mtna, mret from {tables['mf_tna']}
                    where caldt between :a and :b""", {"a": f"{start}-01-01", "b": f"{end}-12-31"})
    tna["caldt"] = pd.to_datetime(tna["caldt"])
    tna.to_parquet(out / "tna.parquet", index=False)
    hdr = query(f"""select crsp_fundno, index_fund_flag, et_flag from {tables['mf_hdr']}""")
    hdr.to_parquet(out / "fund_hdr.parquet", index=False)
    pm = query(f"select crsp_fundno, crsp_portno, begdt, enddt from {tables['mf_portnomap']}")
    pm.to_parquet(out / "portnomap.parquet", index=False)
    for y in range(start, end + 1):
        h = query(f"""select crsp_portno, report_dt, eff_dt, permno, nbr_shares, market_val
                      from {tables['mf_holdings']} where report_dt between :a and :b""",
                  {"a": f"{y}-01-01", "b": f"{y}-12-31"})
        h["report_dt"] = pd.to_datetime(h["report_dt"])
        h["eff_dt"] = pd.to_datetime(h["eff_dt"])
        h["date_available"] = h["eff_dt"].where(h["eff_dt"] >= h["report_dt"], h["report_dt"] + pd.Timedelta(days=60))
        h["date_available"] = h["date_available"].fillna(h["report_dt"] + pd.Timedelta(days=60))
        p = out / "holdings" / f"year={y}"
        p.mkdir(parents=True, exist_ok=True)
        h.to_parquet(p / "part.parquet", index=False)
        print(f"crsp.holdings {y}: {len(h):,} rows", flush=True)
