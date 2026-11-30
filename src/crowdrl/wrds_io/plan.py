"""Resumable, cached WRDS extraction with status and progress.

Every output file is one `Task`: a SQL query, its parameters, an optional
post-processing step, and the parquet path it writes.  Next to each file a
`<file>.query.json` records a fingerprint of the query that produced it.

    done     file exists and its fingerprint matches -> skipped
    stale    file exists but the query changed (e.g. you edited a column mapping) -> re-pulled
    missing  not extracted yet -> pulled

Files are written to `<file>.tmp` and renamed when complete, so an interrupted
run never leaves a half-written file that looks done: just run it again.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

POST_VERSION = "1"   # bump when a post-processing function changes what it writes


@dataclass
class Task:
    group: str                       # e.g. "crsp.dsf"
    label: str                       # e.g. "2010"
    out: Path                        # parquet file
    sql: str
    params: dict = field(default_factory=dict)
    post: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    count: bool = True               # run count(*) first for a row-level progress bar

    @property
    def name(self) -> str:
        return f"{self.group} {self.label}".strip()

    @property
    def meta_path(self) -> Path:
        return self.out.with_name(self.out.name + ".query.json")

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(" ".join(self.sql.split()).encode())
        h.update(json.dumps(self.params, sort_keys=True, default=str).encode())
        h.update(((self.post.__qualname__ if self.post else "") + POST_VERSION).encode())
        return h.hexdigest()[:16]

    def status(self) -> str:
        if not self.out.exists():
            return "missing"
        if not self.meta_path.exists():
            return "done"            # downloaded before fingerprints existed: keep it, never re-pull
        try:
            meta = json.loads(self.meta_path.read_text())
        except (OSError, ValueError):
            return "done"
        return "done" if meta.get("fingerprint") == self.fingerprint() else "stale"

    def adopt(self) -> None:
        """Record a fingerprint for a file that was downloaded before fingerprints existed."""
        if not self.out.exists() or self.meta_path.exists():
            return
        import pyarrow.parquet as pq

        rows = pq.ParquetFile(self.out).metadata.num_rows
        self.meta_path.write_text(json.dumps({"fingerprint": self.fingerprint(), "rows": int(rows), "adopted": True,
                                              "sql": " ".join(self.sql.split()), "params": self.params}, indent=1,
                                             default=str))

    def meta(self) -> dict:
        try:
            return json.loads(self.meta_path.read_text())
        except (OSError, ValueError):
            return {}


def _fmt_dur(s: float) -> str:
    s = int(max(s, 0))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _fmt_bytes(n: float) -> str:
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.0f}{u}" if u == "B" else f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


def status_summary(tasks: list[Task]) -> dict:
    """Structured status of planned files (no WRDS access, no writes) - used by the UI."""
    import pyarrow.parquet as pq

    groups: dict[str, dict] = {}
    for t in tasks:
        st = t.status()
        g = groups.setdefault(t.group, {"group": t.group, "done": 0, "stale": 0, "missing": 0, "rows": 0, "bytes": 0,
                                        "files": []})
        g[st] += 1
        rows = None
        if st == "done":
            rows = t.meta().get("rows")
            if rows is None:
                try:
                    rows = pq.ParquetFile(t.out).metadata.num_rows
                except Exception:  # noqa: BLE001
                    rows = 0
            g["rows"] += int(rows)
            g["bytes"] += t.out.stat().st_size
        g["files"].append({"label": t.label or "all", "status": st, "rows": rows, "seconds": t.meta().get("seconds")})
    tot = {k: sum(g[k] for g in groups.values()) for k in ("done", "stale", "missing", "rows", "bytes")}
    secs = [f["seconds"] for g in groups.values() for f in g["files"] if f["seconds"]]
    left = tot["stale"] + tot["missing"]
    tot["eta_sec"] = (sum(secs) / len(secs) * left) if secs and left else None
    return {"groups": list(groups.values()), "total": tot, "files": len(tasks)}


def print_status(tasks: list[Task]) -> dict:
    """Table of every planned file, grouped, without contacting WRDS."""
    for t in tasks:
        t.adopt()
    groups: dict[str, list[Task]] = {}
    for t in tasks:
        groups.setdefault(t.group, []).append(t)
    tot = {"done": 0, "stale": 0, "missing": 0}
    print(f"{'table':<26}{'done':>6}{'stale':>7}{'missing':>9}{'rows':>14}{'size':>10}   missing / stale")
    for g, ts in groups.items():
        st = [t.status() for t in ts]
        c = {k: st.count(k) for k in tot}
        for k in tot:
            tot[k] += c[k]
        rows = sum(t.meta().get("rows", 0) for t, s in zip(ts, st) if s == "done")
        size = sum(t.out.stat().st_size for t, s in zip(ts, st) if s == "done")
        todo = [t.label or "all" for t, s in zip(ts, st) if s != "done"]
        todo_s = ", ".join(todo[:8]) + (f" (+{len(todo) - 8} more)" if len(todo) > 8 else "")
        print(f"{g:<26}{c['done']:>6}{c['stale']:>7}{c['missing']:>9}{rows:>14,}{_fmt_bytes(size):>10}   {todo_s}")
    n = len(tasks)
    print(f"\n{tot['done']}/{n} files done, {tot['stale']} stale, {tot['missing']} missing.")
    hist = [t.meta().get("seconds") for t in tasks if t.status() == "done" and t.meta().get("seconds")]
    left = tot["stale"] + tot["missing"]
    if hist and left:
        print(f"Rough time left at past speed: {_fmt_dur(sum(hist) / len(hist) * left)} "
              f"(average {_fmt_dur(sum(hist) / len(hist))} per file).")
    return tot


class _Stop(Exception):
    pass


ID_COLS = ("permno", "lpermno", "permco", "crsp_fundno", "crsp_portno", "mgrno", "shrcd", "exchcd", "siccd",
           "dlstcd", "fyear")


def decimals_to_float(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise WRDS column types.

    * Postgres `numeric` arrives as Python Decimal (object dtype): convert to float64.
    * Identifier columns (permno, fund/portfolio/manager numbers, codes) become int64 so that every
      table joins on the same key type.  Rows with a missing permno cannot be linked and are dropped;
      other identifiers with missing values become nullable Int64.
    """
    from decimal import Decimal

    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].dropna()
            if len(s) and isinstance(s.iloc[0], Decimal):
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in ID_COLS:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            if c in ("permno", "lpermno"):
                df = df[df[c].notna()]
                df[c] = df[c].astype("int64")
            elif df[c].isna().any():
                df[c] = df[c].astype("Int64")
            else:
                df[c] = df[c].astype("int64")
    return df


def _read_chunks(conn, sql, params, on_rows, stop, chunksize=100_000):
    import sqlalchemy as sa

    parts = []
    res = conn.execution_options(stream_results=True).execute(sa.text(sql), params)
    cols = list(res.keys())
    while True:
        if stop.is_set():
            raise _Stop()
        rows = res.fetchmany(chunksize)
        if not rows:
            break
        parts.append(decimals_to_float(pd.DataFrame(rows, columns=cols)))
        on_rows(len(rows))
    parts = [x for x in parts if len(x)]
    return decimals_to_float(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame(columns=cols)


_CONN_MARKERS = ("could not connect", "connection to server", "server closed the connection", "timeout", "timed out",
                 "too many connections", "remaining connection slots", "connection reset", "ssl syscall", "eof detected",
                 "terminating connection", "network is unreachable", "could not receive data", "could not send data",
                 "could not translate host", "connection refused", "broken pipe", "connection not open")


def err_text(e: BaseException, n: int = 500) -> str:
    """The whole error message on one line (psycopg2 puts the actual reason on the second line)."""
    return " ".join(str(e).split())[:n]


_AUTH_MARKERS = ("authentication failed", "pam authentication", "password authentication", "no password supplied",
                 "role does not exist", "permission denied for")


def is_auth_error(e: BaseException) -> bool:
    """Login rejected (wrong credentials, or on WRDS an unapproved/expired Duo push). Never retried: each
    attempt can send another Duo push, and repeated failed logins can lock the account."""
    msg = str(e).lower()
    return any(m in msg for m in _AUTH_MARKERS)


def is_connection_error(e: BaseException) -> bool:
    if is_auth_error(e):
        return False
    msg = str(e).lower()
    return any(m in msg for m in _CONN_MARKERS) or type(e).__name__ in ("InterfaceError",)


def connection_hint(e: BaseException) -> str:
    msg = str(e).lower()
    if "too many connections" in msg or "remaining connection slots" in msg:
        return ("WRDS refused more simultaneous connections for your account. Close other WRDS sessions "
                "(notebooks, WRDS Cloud jobs) and rerun with fewer workers, e.g. --workers 2.")
    if "pam authentication" in msg:
        return ("WRDS rejected the login. With Duo two-factor this usually means the push was not approved in time: "
                "run the command again and approve the Duo push on your phone when it arrives (the connection waits "
                "for it). If no push arrives, check WRDS_USERNAME / WRDS_PASSWORD in .env (source it) and your account.")
    if "authentication" in msg:
        return "WRDS rejected the login. Check WRDS_USERNAME / WRDS_PASSWORD (source .env) and that your account is active."
    if "duo" in msg or "mfa" in msg or "two-factor" in msg:
        return "WRDS is asking for multi-factor approval. Approve the prompt on your phone, then rerun."
    if "could not translate host" in msg or "network is unreachable" in msg:
        return "No network route to WRDS. Check your internet / VPN connection."
    if "timeout" in msg or "timed out" in msg or "connection refused" in msg:
        return ("The connection to wrds-pgdata.wharton.upenn.edu:9737 timed out or was refused: your network may "
                "block port 9737, a VPN may have changed, or WRDS may be down (check the WRDS status page).")
    if "server closed the connection" in msg or "ssl syscall" in msg or "eof detected" in msg or "reset" in msg:
        return ("The connection dropped mid-transfer (laptop sleep, Wi-Fi change, or WRDS ended the session). "
                "Keep the machine awake and rerun; finished files are kept.")
    return "Run `crowdrl wrds-check` to see whether WRDS is reachable."


class ConnectionProblem(RuntimeError):
    pass


def check_connection(engine, retries: int = 2, retry_base: float = 5.0) -> None:
    """Fail fast with a clear reason if WRDS cannot be reached at all (before sizing and pulling)."""
    import sqlalchemy as sa

    last = None
    for attempt in range(retries + 1):
        try:
            with engine.connect() as conn:
                conn.execute(sa.text("select 1"))
            return
        except Exception as e:  # noqa: BLE001
            last = e
            if is_auth_error(e):          # never retry a rejected login (Duo pushes, account lockout)
                break
            if attempt < retries:
                time.sleep(retry_base * (3 ** attempt))
    raise ConnectionProblem(f"Cannot connect to WRDS: {err_text(last)}\n{connection_hint(last)}")


def _count(engine, t: Task, stop=None, auth_err: list | None = None) -> int:
    """Row count for the progress bar.  Never logs in again after a rejected login (stop is set)."""
    import sqlalchemy as sa

    if not t.count or (stop is not None and stop.is_set()):
        return 0
    try:
        with engine.connect() as conn:
            return int(conn.execute(sa.text(f"select count(*) from ({t.sql}) q"), t.params).scalar())
    except Exception as e:  # noqa: BLE001 - the real pull reports other errors
        if is_auth_error(e) and stop is not None:
            if auth_err is not None and not auth_err:
                auth_err.append(e)
            stop.set()
        return 0


def run(tasks: list[Task], force: bool = False, engine=None, show_progress: bool = True, workers: int = 4,
        retries: int = 3, retry_base: float = 10.0, breaker: int = 3) -> dict:
    """Pull pending files in parallel (one connection per worker) with an overall row bar
    (rows and files left, ETA, rate) and one row bar per active worker.

    A file that fails with a connection error is retried `retries` times (waits retry_base * 3^k, jittered).
    If `breaker` files in a row still fail on the connection, the run stops early with the reason instead of
    failing every remaining file.  Finished files are always kept; rerunning resumes."""
    import random
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from queue import Queue

    from tqdm import tqdm

    if engine is None:
        from .connect import engine as make_engine

        engine = make_engine(pool_size=max(workers, 1))
    for t in tasks:
        t.adopt()
    pending = [t for t in tasks if force or t.status() != "done"]
    skipped = len(tasks) - len(pending)
    workers = max(1, min(workers, len(pending) or 1))
    print(f"{len(tasks)} files planned: {skipped} already done (skipped), {len(pending)} to pull"
          + (" (--force)" if force else "") + f", {workers} at a time.", flush=True)
    if not pending:
        return {"pulled": 0, "skipped": skipped, "failed": []}

    try:
        check_connection(engine, retry_base=min(retry_base, 5.0))
    except ConnectionProblem as e:
        print(str(e), flush=True)
        return {"pulled": 0, "skipped": skipped, "failed": [("connection", str(e).splitlines()[0])], "aborted": str(e)}

    stop = threading.Event()
    lock = threading.Lock()
    failed, done_n = [], [0]
    streak, abort = [0], [None]
    not_attempted = [0]
    overall = None
    t_start = time.time()
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        # 1) size every pending file (in parallel) so progress and ETA are in rows, not files
        sizes = {}
        sizing = tqdm(total=len(pending), desc="Sizing files", unit="file", leave=False, dynamic_ncols=True,
                      disable=not show_progress)
        auth_err: list = []
        futs = {pool.submit(_count, engine, t, stop, auth_err): t for t in pending}
        for f in as_completed(futs):
            sizes[futs[f].name] = f.result()
            sizing.update(1)
        sizing.close()
        if auth_err:
            e = auth_err[0]
            print(f"\nStopped: WRDS rejected a login.\n  Reason: {err_text(e)}\n  {connection_hint(e)}\n"
                  "No further login attempts were made. Finished files are kept; run the same command again to resume.")
            pool.shutdown(wait=True)
            return {"pulled": 0, "skipped": skipped, "failed": [("login", err_text(e))], "aborted": err_text(e)}
        pending.sort(key=lambda t: -sizes.get(t.name, 0))     # biggest first: better load balance
        total_rows = sum(sizes.values())
        print(f"{total_rows:,} rows to pull across {len(pending)} files.", flush=True)
        overall = tqdm(total=total_rows, unit="row", unit_scale=True, position=0, dynamic_ncols=True,
                       disable=not show_progress,
                       bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} rows "
                                  "[{elapsed} elapsed, {remaining} left, {rate_fmt}]")

        def describe():
            overall.set_description_str(f"[{done_n[0]}/{len(pending)} files, {len(pending) - done_n[0]} left]")

        describe()
        slots: Queue = Queue()
        for i in range(workers):
            slots.put(i + 1)

        def pull(t: Task):
            if stop.is_set():
                with lock:
                    not_attempted[0] += 1
                return
            slot = slots.get()
            expected = sizes.get(t.name, 0)
            pulled = [0]
            bar = tqdm(total=expected or None, unit="row", unit_scale=True, position=slot, leave=False,
                       dynamic_ncols=True, disable=not show_progress, desc=f"  {t.name:<20}")
            t0 = time.time()

            def on_rows(n):
                bar.update(n)
                step = min(n, max(expected - pulled[0], 0))
                pulled[0] += n
                with lock:
                    overall.update(step)

            def undo_progress():
                with lock:
                    overall.update(-min(pulled[0], expected))
                pulled[0] = 0
                bar.reset(total=expected or None)

            try:
                for attempt in range(retries + 1):
                    try:
                        with engine.connect() as conn:
                            df = _read_chunks(conn, t.sql, t.params, on_rows, stop)
                        if t.post is not None:
                            df = t.post(df)
                        t.out.parent.mkdir(parents=True, exist_ok=True)
                        tmp = t.out.with_name(t.out.name + ".tmp")
                        df.to_parquet(tmp, index=False)
                        os.replace(tmp, t.out)
                        dt = time.time() - t0
                        t.meta_path.write_text(json.dumps({"fingerprint": t.fingerprint(), "rows": int(len(df)),
                                                           "seconds": round(dt, 1), "sql": " ".join(t.sql.split()),
                                                           "params": t.params,
                                                           "extracted_at": pd.Timestamp.now().isoformat(timespec="seconds")},
                                                          indent=1, default=str))
                        with lock:
                            streak[0] = 0
                            overall.write(f"  done    {t.name:<26}{len(df):>12,} rows  {_fmt_dur(dt):>7}")
                        return
                    except _Stop:
                        return
                    except Exception as e:  # noqa: BLE001
                        conn_err = is_connection_error(e)
                        if conn_err and attempt < retries and not stop.is_set():
                            wait = retry_base * (3 ** attempt) * (1 + 0.3 * random.random())
                            with lock:
                                overall.write(f"  retry   {t.name:<26}in {wait:.0f}s ({attempt + 1}/{retries}): {err_text(e, 160)}")
                            undo_progress()
                            if stop.wait(wait):
                                return
                            continue
                        with lock:
                            failed.append((t.name, err_text(e)))
                            overall.write(f"  FAILED  {t.name:<26}{err_text(e, 300)}")
                            if is_auth_error(e) and abort[0] is None:
                                # a rejected login stops EVERYTHING at once: no other worker may try to log in
                                # (repeated failed logins trigger Duo lockouts)
                                abort[0] = e
                                stop.set()
                            if conn_err:
                                streak[0] += 1
                                if streak[0] >= breaker and abort[0] is None:
                                    abort[0] = e
                                    stop.set()
                        return
            finally:
                bar.close()
                with lock:
                    overall.update(max(expected - pulled[0], 0))   # keep totals right if short or failed
                    done_n[0] += 1
                    describe()
                slots.put(slot)

        futs = [pool.submit(pull, t) for t in pending]
        for f in as_completed(futs):
            f.result()
    except KeyboardInterrupt:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        if overall is not None:
            overall.close()
        print("\nInterrupted. Finished files are kept; run the same command again to resume.")
        raise SystemExit(130)
    pool.shutdown(wait=True)
    if overall is not None:
        overall.close()
    pulled_n = len(pending) - len(failed) - not_attempted[0]
    print(f"\nPulled {pulled_n} files in {_fmt_dur(time.time() - t_start)}; {skipped} skipped; {len(failed)} failed"
          + (f"; {not_attempted[0]} not attempted" if not_attempted[0] else "") + ".")
    if abort[0] is not None and is_auth_error(abort[0]):
        print(f"\nStopped: WRDS rejected a login.\n  Reason: {err_text(abort[0])}\n  {connection_hint(abort[0])}\n"
              "No further login attempts were made. Finished files are kept; run the same command again to resume.")
    elif abort[0] is not None:
        print(f"\nStopped early: {breaker} files in a row failed to connect to WRDS.\n  Reason: {err_text(abort[0])}\n"
              f"  {connection_hint(abort[0])}\nFinished files are kept; run the same command again to resume.")
    else:
        for name, err in failed:
            print(f"  {name}: {err}")
        if failed:
            print("Fix the cause and run the same command again: only the failed files are pulled.")
    return {"pulled": pulled_n, "skipped": skipped, "failed": failed,
            "aborted": err_text(abort[0]) if abort[0] is not None else None}
