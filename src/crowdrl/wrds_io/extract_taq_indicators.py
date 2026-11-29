"""WRDS Intraday Indicators (daily stock-level, built from TAQ).

The exact library/table names and column names of the Intraday Indicators
differ across WRDS releases, so they are NOT hard-coded: configure them in
configs/wrds.yaml under `taq_iid` after running

    crowdrl wrds-describe <library> <table>

The extractor renames the configured columns to the canonical names used by
the pipeline:  date, permno (or symbol), buy_vol_lr, sell_vol_lr, oi_dollar,
kyle_lambda, eff_spread, dollar_vol.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .connect import query

CANONICAL = ["date", "permno", "symbol", "buy_vol_lr", "sell_vol_lr", "oi_dollar", "kyle_lambda", "eff_spread",
             "dollar_vol"]


def extract_iid(root: Path, start: int, end: int, cfg: dict):
    """cfg: {"table_pattern": "taqmsec.wrds_iid_{year}", "columns": {canonical: source_column}}."""
    cols = cfg["columns"]
    missing = [c for c in ["date", "oi_dollar"] if c not in cols]
    if missing:
        raise KeyError(f"taq_iid.columns must map at least {missing}")
    sel = ", ".join(f"{src} as {canon}" for canon, src in cols.items())
    for y in range(start, end + 1):
        table = cfg["table_pattern"].format(year=y)
        df = query(f"select {sel} from {table}")
        df["date"] = pd.to_datetime(df["date"])
        p = root / "taq_iid" / f"year={y}"
        p.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p / "part.parquet", index=False)
        print(f"{table}: {len(df):,} rows", flush=True)
