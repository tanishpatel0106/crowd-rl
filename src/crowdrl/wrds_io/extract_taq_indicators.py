"""WRDS Intraday Indicators (daily stock-level, built from TAQ).

Table and column names are configured in configs/wrds.yaml under `taq_iid`
(check them with `crowdrl wrds-describe taqmsec wrds_iid_<year>`).

* `columns` maps each canonical name to a source column OR a SQL expression over
  the IID table (alias `a`), e.g. `oi_dollar: "a.buy_dv_lr - a.sell_dv_lr"`.
* The IID tables carry symbols (sym_root, sym_suffix), not PERMNO.  `link`
  configures a join to a TAQ-CRSP link table that maps (date, symbol) -> permno.
  Rows with no link are dropped and counted.

Canonical names used downstream: date, permno, oi_dollar ($), dollar_vol ($),
eff_spread, price_impact, and optional variants such as oi_dollar_inst.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .plan import Task


def build_iid_sql(cfg: dict, year: int) -> str:
    cols = dict(cfg["columns"])
    if "oi_dollar" not in cols or "date" not in cols:
        raise KeyError("taq_iid.columns must map at least date and oi_dollar")
    link = cfg.get("link")
    if "permno" in cols:
        link = None  # table already carries permno
    elif not link:
        raise KeyError("taq_iid has no permno column: configure taq_iid.link (TAQ-CRSP link table)")
    q = lambda e: e if any(ch in e for ch in " .()+-*/") else f"a.{e}"
    sel = [f"{q(src)} as {canon}" for canon, src in cols.items()]
    table = cfg["table_pattern"].format(year=year)
    if link is None:
        return f"select {', '.join(sel)} from {table} a"
    sel.append(f"b.{link.get('permno', 'permno')} as permno")
    on = [f"a.{link.get('iid_date', 'date')} = b.{link.get('date', 'date')}",
          f"a.sym_root = b.{link.get('sym_root', 'sym_root')}",
          f"coalesce(a.sym_suffix, '') = coalesce(b.{link.get('sym_suffix', 'sym_suffix')}, '')"]
    if link.get("where"):
        on.append(f"({link['where']})")
    return f"select {', '.join(sel)} from {table} a join {link['table']} b on " + " and ".join(on)


def _iid_post(df):
    """Drop unlinked rows; merge share classes mapped to one permno (sum flows, keep first of the rest)."""
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["permno"])
    df["permno"] = df["permno"].astype("int64")
    if df.duplicated(["date", "permno"]).any():
        add = [c for c in df.columns if c == "dollar_vol" or c.startswith("oi_")]
        first = [c for c in df.columns if c not in add + ["date", "permno"]]
        df = df.groupby(["date", "permno"], as_index=False).agg({**{c: "sum" for c in add}, **{c: "first" for c in first}})
    return df


def tasks(root: Path, start: int, end: int, cfg: dict) -> list[Task]:
    return [Task("taq.iid", str(y), root / "taq_iid" / f"year={y}" / "part.parquet", build_iid_sql(cfg, y),
                 post=_iid_post) for y in range(start, end + 1)]
