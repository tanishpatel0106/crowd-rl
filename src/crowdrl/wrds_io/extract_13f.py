"""Thomson/Refinitiv 13F (s34) institutional holdings.

Information-set rule (spec): a 13F report for quarter-end `rdate` enters the
information set 45 days after quarter end - recorded in `date_available`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .connect import query

LAG_13F_DAYS = 45


def extract_s34(root: Path, start: int, end: int, tables: dict):
    for y in range(start, end + 1):
        df = query(f"""select mgrno, rdate, fdate, cusip, shares
                       from {tables['s34']} where rdate between :a and :b""",
                   {"a": f"{y}-01-01", "b": f"{y}-12-31"})
        df["rdate"] = pd.to_datetime(df["rdate"])
        df["fdate"] = pd.to_datetime(df["fdate"])
        df["date_available"] = df["rdate"] + pd.Timedelta(days=LAG_13F_DAYS)
        p = root / "s34" / f"year={y}"
        p.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p / "part.parquet", index=False)
        print(f"tfn.s34 {y}: {len(df):,} rows", flush=True)
