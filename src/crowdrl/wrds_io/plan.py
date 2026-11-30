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


def _count(engine, t: Task) -> int:
    import sqlalchemy as sa

    if not t.count:
        return 0
    try:
        with engine.connect() as conn:
            return int(conn.execute(sa.text(f"select count(*) from ({t.sql}) q"), t.params).scalar())
    except Exception:  # noqa: BLE001 - the real pull reports the error
        return 0


def run(tasks: list[Task], force: bool = False, engine=None, show_progress: bool = True, workers: int = 4) -> dict:
    """Pull pending files in parallel (one connection per worker) with an overall row bar
    (rows and files left, ETA, rate) and one row bar per active worker."""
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

    stop = threading.Event()
    lock = threading.Lock()
    failed, done_n = [], [0]
    overall = None
    t_start = time.time()
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        # 1) size every pending file (in parallel) so progress and ETA are in rows, not files
        sizes = {}
        sizing = tqdm(total=len(pending), desc="Sizing files", unit="file", leave=False, dynamic_ncols=True,
                      disable=not show_progress)
        futs = {pool.submit(_count, engine, t): t for t in pending}
        for f in as_completed(futs):
            sizes[futs[f].name] = f.result()
            sizing.update(1)
        sizing.close()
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
                    overall.write(f"  done    {t.name:<26}{len(df):>12,} rows  {_fmt_dur(dt):>7}")
            except _Stop:
                return
            except Exception as e:  # noqa: BLE001 - report and continue with the remaining files
                with lock:
                    failed.append((t.name, str(e).splitlines()[0][:200]))
                    overall.write(f"  FAILED  {t.name:<26}{str(e).splitlines()[0][:120]}")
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
    print(f"\nPulled {len(pending) - len(failed)} files in {_fmt_dur(time.time() - t_start)}; "
          f"{skipped} skipped; {len(failed)} failed.")
    for name, err in failed:
        print(f"  {name}: {err}")
    if failed:
        print("Fix the cause and run the same command again: only the failed files are pulled.")
    return {"pulled": len(pending) - len(failed), "skipped": skipped, "failed": failed}
