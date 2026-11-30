"""WRDS connection.

Credentials come from the environment (never from code or config files):
    WRDS_USERNAME, WRDS_PASSWORD
WRDS serves PostgreSQL at wrds-pgdata.wharton.upenn.edu:9737 (SSL required).
This needs a direct TCP connection on port 9737: it does not work through an
HTTPS-only proxy (e.g. a sandboxed cloud container); run extraction from a
machine with normal outbound network access.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import pandas as pd

HOST = os.environ.get("WRDS_HOST", "wrds-pgdata.wharton.upenn.edu")
PORT = int(os.environ.get("WRDS_PORT", "9737"))
DB = "wrds"


def engine(pool_size: int = 5):
    import sqlalchemy as sa

    user = os.environ.get("WRDS_USERNAME")
    pw = os.environ.get("WRDS_PASSWORD")
    if not user or not pw:
        raise RuntimeError("Set WRDS_USERNAME and WRDS_PASSWORD in the environment.")
    url = sa.engine.URL.create("postgresql+psycopg2", username=user, password=pw, host=HOST, port=PORT, database=DB)
    return sa.create_engine(url, connect_args={"sslmode": "require", "connect_timeout": 20,
                                           # TCP keepalives so idle routers/NAT do not drop long-running pulls
                                           "keepalives": 1, "keepalives_idle": 30, "keepalives_interval": 10,
                                           "keepalives_count": 5}, pool_pre_ping=True,
                            pool_size=pool_size, max_overflow=0)


@contextmanager
def connection():
    eng = engine()
    try:
        with eng.connect() as conn:
            yield conn
    finally:
        eng.dispose()


def query(sql: str, params: dict | None = None, chunksize: int | None = None) -> pd.DataFrame:
    import sqlalchemy as sa

    with connection() as conn:
        if chunksize:
            return pd.concat(pd.read_sql(sa.text(sql), conn, params=params, chunksize=chunksize))
        return pd.read_sql(sa.text(sql), conn, params=params)


def describe_table(library: str, table: str) -> pd.DataFrame:
    """Column names and types - use this to confirm table names/fields before extraction."""
    return query("""select column_name, data_type from information_schema.columns
                    where table_schema = :lib and table_name = :tab order by ordinal_position""",
                 {"lib": library, "tab": table})


def list_tables(library: str) -> list[str]:
    df = query("select table_name from information_schema.tables where table_schema = :lib order by 1", {"lib": library})
    return df["table_name"].tolist()


def check_access(tables: list[str]) -> pd.DataFrame:
    """Log in ONCE, then try `select 1 from lib.table limit 1` for each table on that same connection.

    A single login means a single Duo push.  If the login itself is rejected, no table is tried (repeated
    failed logins can trigger Duo rate limits or lock the account) and the exception is raised with the reason.
    """
    import sqlalchemy as sa

    rows = []
    eng = engine(pool_size=1)
    try:
        with eng.connect() as conn:
            who = conn.execute(sa.text("select current_user")).scalar()
            print(f"Logged in to WRDS as {who}.", flush=True)
            for t in tables:
                try:
                    with conn.begin_nested():
                        conn.execute(sa.text(f"select 1 from {t} limit 1"))
                    rows.append({"table": t, "ok": True, "error": ""})
                except Exception as e:  # noqa: BLE001 - report every failure verbatim
                    rows.append({"table": t, "ok": False, "error": " ".join(str(e).split())[:300]})
    finally:
        eng.dispose()
    return pd.DataFrame(rows)
