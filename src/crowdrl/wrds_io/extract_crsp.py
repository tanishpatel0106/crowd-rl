"""CRSP extract tasks (legacy SIZ tables; for the CIZ format set the names in configs/wrds.yaml).

Writes data/raw/crsp/<table>/[year=YYYY/]part.parquet.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .plan import Task


def _dates(*cols):
    def post(df):
        for c in cols:
            df[c] = pd.to_datetime(df[c])
        return df
    post.__qualname__ = "dates:" + ",".join(cols)
    return post


def tasks(root: Path, start: int, end: int, tables: dict) -> list[Task]:
    out = [
        Task("crsp.dsenames", "", root / "dsenames" / "part.parquet",
             f"select permno, namedt, nameendt, shrcd, exchcd, siccd, ncusip, ticker, comnam from {tables['dsenames']}",
             post=_dates("namedt", "nameendt")),
        Task("crsp.dsedelist", "", root / "dsedelist" / "part.parquet",
             f"select permno, dlstdt, dlret, dlstcd from {tables['dsedelist']}", post=_dates("dlstdt")),
        Task("crsp.dsp500list", "", root / "dsp500list" / "part.parquet",
             f"select permno, start, ending from {tables['dsp500list']}", post=_dates("start", "ending")),
        Task("crsp.dsi", f"{start}-{end}", root / "dsi" / "part.parquet",
             f"select date, vwretd, ewretd from {tables['dsi']} where date between :a and :b",
             {"a": f"{start}-01-01", "b": f"{end}-12-31"}, post=_dates("date")),
    ]
    for y in range(start, end + 1):
        out.append(Task("crsp.dsf", str(y), root / "dsf" / f"year={y}" / "part.parquet",
                        f"""select permno, date, ret, retx, prc, openprc, vol, shrout, cfacpr, cfacshr, bidlo, askhi
                            from {tables['dsf']} where date between :a and :b""",
                        {"a": f"{y}-01-01", "b": f"{y}-12-31"}, post=_dates("date")))
    return out
