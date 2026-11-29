"""Thomson/Refinitiv 13F (s34) institutional holdings (extract tasks).

Information-set rule (spec): a 13F report for quarter-end `rdate` enters the
information set 45 days after quarter end - recorded in `date_available`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .plan import Task

LAG_13F_DAYS = 45


def _post(df):
    df["rdate"] = pd.to_datetime(df["rdate"])
    df["fdate"] = pd.to_datetime(df["fdate"])
    df["date_available"] = df["rdate"] + pd.Timedelta(days=LAG_13F_DAYS)
    return df


def tasks(root: Path, start: int, end: int, tables: dict) -> list[Task]:
    return [Task("tfn.s34", str(y), root / "s34" / f"year={y}" / "part.parquet",
                 f"select mgrno, rdate, fdate, cusip, shares from {tables['s34']} where rdate between :a and :b",
                 {"a": f"{y}-01-01", "b": f"{y}-12-31"}, post=_post)
            for y in range(start, end + 1)]
