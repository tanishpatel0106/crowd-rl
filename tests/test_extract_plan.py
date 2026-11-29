"""Cached, resumable extraction: skip done files, re-pull stale ones, keep going past failures."""
import sqlalchemy as sa

from crowdrl.wrds_io import plan
from crowdrl.wrds_io.plan import Task


def _engine(tmp_path):
    eng = sa.create_engine(f"sqlite:///{tmp_path / 'wrds.db'}")
    with eng.begin() as c:
        c.execute(sa.text("create table dsf (permno int, date text, ret real)"))
        for y in (2010, 2011):
            for i in range(50):
                c.execute(sa.text("insert into dsf values (:p, :d, :r)"), {"p": i, "d": f"{y}-06-01", "r": 0.01})
    return eng


def _tasks(root, cols="permno, date, ret"):
    return [Task("crsp.dsf", str(y), root / f"year={y}" / "part.parquet",
                 f"select {cols} from dsf where date between :a and :b", {"a": f"{y}-01-01", "b": f"{y}-12-31"})
            for y in (2010, 2011)]


def test_skip_stale_force_and_resume(tmp_path, capsys):
    eng = _engine(tmp_path)
    root = tmp_path / "raw"
    ts = _tasks(root)
    assert [t.status() for t in ts] == ["missing", "missing"]
    r = plan.run(ts, engine=eng, show_progress=False)
    assert r == {"pulled": 2, "skipped": 0, "failed": []}
    assert [t.status() for t in ts] == ["done", "done"]
    assert ts[0].meta()["rows"] == 50

    # second run downloads nothing
    assert plan.run(ts, engine=eng, show_progress=False)["pulled"] == 0

    # a changed query makes files stale -> re-pulled
    ts2 = _tasks(root, cols="permno, date")
    assert [t.status() for t in ts2] == ["stale", "stale"]
    assert plan.run(ts2, engine=eng, show_progress=False)["pulled"] == 2

    # --force re-pulls done files
    assert plan.run(ts2, force=True, engine=eng, show_progress=False)["pulled"] == 2

    # a failing file does not stop the others, and a re-run pulls only what failed
    bad = Task("crsp.bad", "2010", root / "bad.parquet", "select * from no_such_table")
    (root / "year=2011" / "part.parquet").unlink()
    r = plan.run(ts2 + [bad], engine=eng, show_progress=False)
    assert r["pulled"] == 1 and len(r["failed"]) == 1
    assert [t.status() for t in ts2] == ["done", "done"]

    tot = plan.print_status(ts2 + [bad])
    assert tot == {"done": 2, "stale": 0, "missing": 1}
    out = capsys.readouterr().out
    assert "2/3 files done" in out


def test_interrupted_write_is_not_done(tmp_path):
    root = tmp_path / "raw"
    t = _tasks(root)[0]
    t.out.parent.mkdir(parents=True)
    (t.out.parent / "part.parquet.tmp").write_bytes(b"partial")
    assert t.status() == "missing"


def test_existing_files_without_fingerprint_are_kept(tmp_path):
    import pandas as pd

    eng = _engine(tmp_path)
    ts = _tasks(tmp_path / "raw")
    for x in ts:
        x.out.parent.mkdir(parents=True)
        pd.DataFrame({"permno": [1, 2]}).to_parquet(x.out)
    assert [x.status() for x in ts] == ["done", "done"]
    r = plan.run(ts, engine=eng, show_progress=False)
    assert r["pulled"] == 0 and r["skipped"] == 2
    assert ts[0].meta()["adopted"] and ts[0].meta()["rows"] == 2


def test_parallel_workers_pull_everything(tmp_path):
    eng = _engine(tmp_path)
    root = tmp_path / "raw"
    ts = [Task("crsp.dsf", f"{y}-{k}", root / f"y{y}_{k}.parquet",
               "select permno, date, ret from dsf where date between :a and :b",
               {"a": f"{y}-01-01", "b": f"{y}-12-31"}) for y in (2010, 2011) for k in range(4)]
    bad = Task("crsp.bad", "x", root / "bad.parquet", "select * from no_such_table")
    r = plan.run(ts + [bad], engine=eng, show_progress=False, workers=3)
    assert r["pulled"] == 8 and [n for n, _ in r["failed"]] == ["crsp.bad x"]
    assert all(t.status() == "done" and t.meta()["rows"] == 50 for t in ts)
    assert plan.run(ts, engine=eng, show_progress=False, workers=3)["pulled"] == 0


def test_decimal_columns_become_float(tmp_path):
    from decimal import Decimal

    import numpy as np
    import pandas as pd

    from crowdrl.pipeline_real import _read

    df = pd.DataFrame({"permno": [1, 2], "ret": [Decimal("0.01"), None], "dlret": [Decimal("-0.3"), Decimal("0.0")]})
    (tmp_path / "x").mkdir()
    df.to_parquet(tmp_path / "x" / "part.parquet")          # what the earlier extractor wrote
    out = _read(tmp_path, "x")
    assert out["ret"].dtype == np.float64 and out["dlret"].dtype == np.float64
    assert (1 + out["ret"].fillna(0)) * (1 + out["dlret"]) is not None   # arithmetic works
    assert plan.decimals_to_float(df.copy())["dlret"].tolist() == [-0.3, 0.0]
