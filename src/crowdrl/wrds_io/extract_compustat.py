"""Compustat annual fundamentals + CCM link table (extract tasks)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .extract_crsp import _dates
from .plan import Task


def _ccm_post(df):
    df["linkdt"] = pd.to_datetime(df["linkdt"])
    df["linkenddt"] = pd.to_datetime(df["linkenddt"]).fillna(pd.Timestamp("2099-12-31"))
    return df


def tasks(root: Path, start: int, end: int, tables: dict) -> list[Task]:
    return [
        Task("comp.funda", f"{start}-{end}", root / "funda" / "part.parquet",
             f"""select gvkey, datadate, fyear, at, lt, ceq, seq, txditc, pstkrv, pstkl, pstk,
                        revt, sale, cogs, xsga, xint, ib
                 from {tables['funda']}
                 where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
                   and datadate between :a and :b""",
             {"a": f"{start}-01-01", "b": f"{end}-12-31"}, post=_dates("datadate")),
        Task("crsp.ccm", "", root / "ccm" / "part.parquet",
             f"""select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt from {tables['ccm']}
                 where linktype in ('LU', 'LC') and linkprim in ('P', 'C')""", post=_ccm_post),
    ]
