"""Compustat annual fundamentals + CCM link table."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .connect import query


def extract_funda(root: Path, start: int, end: int, tables: dict):
    df = query(f"""select gvkey, datadate, fyear, at, lt, ceq, seq, txditc, pstkrv, pstkl, pstk,
                          revt, sale, cogs, xsga, xint, ib
                   from {tables['funda']}
                   where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
                     and datadate between :a and :b""",
               {"a": f"{start}-01-01", "b": f"{end}-12-31"})
    df["datadate"] = pd.to_datetime(df["datadate"])
    p = root / "funda"
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "part.parquet", index=False)


def extract_ccm(root: Path, tables: dict):
    df = query(f"""select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt
                   from {tables['ccm']}
                   where linktype in ('LU', 'LC') and linkprim in ('P', 'C')""")
    df["linkdt"] = pd.to_datetime(df["linkdt"])
    df["linkenddt"] = pd.to_datetime(df["linkenddt"]).fillna(pd.Timestamp("2099-12-31"))
    p = root / "ccm"
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "part.parquet", index=False)
