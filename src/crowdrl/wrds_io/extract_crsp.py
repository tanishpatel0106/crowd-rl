"""CRSP extracts (legacy SIZ tables; for the CIZ format set the names in configs/wrds.yaml).

Writes data/raw/crsp/<table>/year=YYYY/part.parquet.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .connect import query


def _write(df: pd.DataFrame, root: Path, name: str, year: int | None = None):
    p = root / name / (f"year={year}" if year is not None else "")
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "part.parquet", index=False)
    return p


def extract_daily(root: Path, start: int, end: int, tables: dict):
    """Daily stock file, one year at a time (dsf is large)."""
    for y in range(start, end + 1):
        df = query(f"""select permno, date, ret, retx, prc, openprc, vol, shrout, cfacpr, cfacshr, bidlo, askhi
                       from {tables['dsf']} where date between :a and :b""",
                   {"a": f"{y}-01-01", "b": f"{y}-12-31"})
        df["date"] = pd.to_datetime(df["date"])
        _write(df, root, "dsf", y)
        print(f"crsp.dsf {y}: {len(df):,} rows", flush=True)


def extract_names_and_delist(root: Path, tables: dict):
    names = query(f"""select permno, namedt, nameendt, shrcd, exchcd, siccd, ncusip, ticker, comnam
                      from {tables['dsenames']}""")
    for c in ["namedt", "nameendt"]:
        names[c] = pd.to_datetime(names[c])
    _write(names, root, "dsenames")
    dl = query(f"select permno, dlstdt, dlret, dlstcd from {tables['dsedelist']}")
    dl["dlstdt"] = pd.to_datetime(dl["dlstdt"])
    _write(dl, root, "dsedelist")
    sp = query(f"select permno, start, ending from {tables['dsp500list']}")
    for c in ["start", "ending"]:
        sp[c] = pd.to_datetime(sp[c])
    _write(sp, root, "dsp500list")


def extract_index_returns(root: Path, start: int, end: int, tables: dict):
    df = query(f"select date, vwretd, ewretd from {tables['dsi']} where date between :a and :b",
               {"a": f"{start}-01-01", "b": f"{end}-12-31"})
    df["date"] = pd.to_datetime(df["date"])
    _write(df, root, "dsi")


def extract_ff_factors(root: Path, tables: dict):
    for k in ["ff_daily", "ff_monthly"]:
        df = query(f"select * from {tables[k]}")
        df["date"] = pd.to_datetime(df["date"])
        _write(df, root, k)
