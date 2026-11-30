"""Local results UI: a small read-only API over the project's output folders + the built web app.

    crowdrl ui                 # http://127.0.0.1:8050
    crowdrl ui --port 9000 --no-browser

Everything is read from disk on each request, so results, training runs and extraction progress update
live while other commands run.  Nothing here contacts WRDS or writes to the data folders.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DIST = ROOT / "ui" / "dist"


def _json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _jsonl(path: Path, since: int = 0):
    out = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    if r.get("iter", 0) > since:
                        out.append(r)
    except (OSError, ValueError):
        pass
    return out


def _finite(o):
    """Make data JSON-safe (NaN/inf -> None, numpy -> python)."""
    if isinstance(o, dict):
        return {str(k): _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    return o


def _series(df: pd.DataFrame, max_points: int = 1200) -> list[dict]:
    if df is None or df.empty:
        return []
    step = max(1, int(math.ceil(len(df) / max_points)))
    d = df.iloc[::step]
    rows = []
    for idx, r in d.iterrows():
        row = {"date": pd.Timestamp(idx).strftime("%Y-%m-%d")}
        row.update({str(k): (float(v) if pd.notna(v) else None) for k, v in r.items()})
        rows.append(row)
    return rows


def create_app(root: Path = ROOT):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    root = Path(root)
    paths = {"results": root / "results", "runs": root / "runs", "ckpt": root / "checkpoints",
             "features": root / "data" / "features", "raw": root / "data" / "raw", "configs": root / "configs"}
    app = FastAPI(title="crowd-rl results", docs_url="/api/docs")

    def ok(data):
        return JSONResponse(_finite(data))

    # ------------------------------------------------------------------ runs
    def list_runs():
        runs = []
        if paths["runs"].exists():
            for d in sorted(paths["runs"].iterdir(), reverse=True):
                st = _json(d / "status.json")
                if st:
                    cfg = _json(d / "config.json") or {}
                    st["tag"] = cfg.get("tag", "")
                    st["started"] = cfg.get("started")
                    runs.append(st)
        # legacy logs written before run tracking existed
        if paths["ckpt"].exists():
            for f in sorted(paths["ckpt"].glob("*_log.json")):
                rid = "legacy_" + f.stem.replace("_log", "")
                log = _json(f) or []
                if log:
                    runs.append({"id": rid, "kind": f.stem.split("_")[0], "seed": 0, "state": "finished",
                                 "iter": log[-1].get("iter"), "total_iters": log[-1].get("iter"), "legacy": True,
                                 "elapsed_sec": log[-1].get("sec"), "last": log[-1], "tag": "legacy log"})
        return runs

    @app.get("/api/runs")
    def runs():
        return ok(list_runs())

    @app.get("/api/runs/{rid}")
    def run_detail(rid: str, since: int = 0):
        if "/" in rid or "\\" in rid or ".." in rid:
            raise HTTPException(404, "run not found")
        if rid.startswith("legacy_"):
            log = _json(paths["ckpt"] / f"{rid[len('legacy_'):]}_log.json") or []
            ev = [{"iter": r["iter"], "heldout_gain_vs_oracle_per_aum": r.get("gain_vs_oracle_per_aum")} for r in log
                  if "gain_vs_oracle_per_aum" in r]
            return ok({"status": None, "config": None, "metrics": [r for r in log if r.get("iter", 0) > since], "evals": ev})
        d = paths["runs"] / rid
        if not d.exists() or "/" in rid or ".." in rid:
            raise HTTPException(404, "run not found")
        return ok({"status": _json(d / "status.json"), "config": _json(d / "config.json"),
                   "metrics": _jsonl(d / "metrics.jsonl", since), "evals": _jsonl(d / "evals.jsonl")})

    # ------------------------------------------------------------------ synthetic evaluation
    @app.get("/api/evaluation")
    def evaluation():
        return ok(_json(paths["results"] / "evaluation.json"))

    @app.get("/api/explain")
    def explain():
        return ok(_json(paths["results"] / "explain.json"))

    @app.get("/api/validation")
    def validation():
        rows = []
        f = paths["results"] / "dashboard" / "validation.csv"
        if f.exists():
            rows = pd.read_csv(f).to_dict("records")
        return ok({"checks": rows, "oracle_recovery": _json(paths["results"] / "oracle_recovery.json")})

    @app.get("/api/replay")
    def replay():
        return ok(_json(paths["results"] / "replay_evaluation.json"))

    @app.get("/api/calibration")
    def calibration():
        return ok(_json(paths["results"] / "calibration.json"))

    # ------------------------------------------------------------------ real-data features
    @app.get("/api/features")
    def features():
        f = paths["features"]
        meta, gate = _json(f / "meta.json"), _json(f / "gate_a.json")
        if meta is None:
            return ok(None)
        out = {"meta": meta, "gate_a": gate, "event_time": _json(f / "event_time.json"),
               "robustness": _json(f / "robustness.json"), "gate_components": _json(f / "gate_a_components.json"),
               "gate_known_index": _json(f / "gate_a_known_index.json"),
               "episodes": _json(f / "crowding_episodes.json")}

        def read(name):
            p = f / name
            return pd.read_parquet(p) if p.exists() else None

        km, kv = read("kappa_mean.parquet"), read("kappa_var.parquet")
        if km is not None:
            sd = np.sqrt(kv.clip(lower=0)) if kv is not None else km * np.nan
            both = km.copy()
            for c in km.columns:
                both[f"{c}__lo"] = km[c] - 2 * sd[c]
                both[f"{c}__hi"] = km[c] + 2 * sd[c]
            out["kappa"] = _series(both)
        pu = read("p_unwind.parquet")
        ns = read("noise_scale.parquet")
        if pu is not None:
            j = pu if ns is None else pu.join(ns, how="left")
            out["regime"] = _series(j)
        rd = read("kappa_readings.parquet")
        if rd is not None:
            rd.columns = [c.replace("beta_", "") for c in rd.columns]
            out["readings"] = _series(rd.dropna(how="all"), 1500)
        return ok(out)

    # ------------------------------------------------------------------ extraction status
    @app.get("/api/extract")
    def extract_status():
        cfg_path = paths["configs"] / "wrds.yaml"
        if not cfg_path.exists():
            return ok(None)
        import yaml

        from ..wrds_io.plan import status_summary
        from ..wrds_io.tasks import build_tasks

        cfg = yaml.safe_load(cfg_path.read_text())
        s = status_summary(build_tasks(cfg, paths["raw"]))
        s["sample"] = cfg.get("sample")
        return ok(s)

    # ------------------------------------------------------------------ overview
    @app.get("/api/overview")
    def overview():
        ev = _json(paths["results"] / "evaluation.json")
        meta = _json(paths["features"] / "meta.json")
        runs_ = list_runs()
        out = {"has_evaluation": ev is not None, "has_features": meta is not None,
               "runs": {"total": len(runs_), "running": sum(r.get("state") == "running" for r in runs_),
                        "latest": runs_[:4]}}
        if ev:
            out["decision"] = ev.get("decision")
            out["capacity"] = {Y: r.get("capacity") for Y, r in ev.get("by_Y", {}).items()}
            out["aum_grid"] = ev.get("aum_grid")
        if meta:
            out["features"] = {k: meta.get(k) for k in ("valid", "validity_issues", "n_days", "factors",
                                                        "measurement_noise_scale", "filter_innovation_var")}
            gate = _json(paths["features"] / "gate_a.json") or {}
            out["gate_a"] = {k: {"decision": v.get("decision"), "t": v.get("out_of_sample", {}).get("q_v", {}).get("t"),
                                 "valid": v.get("valid", True)} for k, v in gate.items()}
        try:
            ex = extract_status().body
            out["extract"] = json.loads(ex)["total"] if json.loads(ex) else None
        except Exception:  # noqa: BLE001 - overview must not fail because of one panel
            out["extract"] = None
        return ok(out)

    # ------------------------------------------------------------------ web app
    if DIST.exists():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            f = DIST / path
            if path and f.is_file() and DIST in f.resolve().parents:
                return FileResponse(f)
            return FileResponse(DIST / "index.html")
    return app


def serve(host: str = "127.0.0.1", port: int = 8050, open_browser: bool = True):
    import threading
    import webbrowser

    import uvicorn

    if not DIST.exists():
        print(f"Note: the web app is not built ({DIST} missing); only the API at /api is available.")
    url = f"http://{host}:{port}"
    print(f"crowd-rl results UI at {url}   (Ctrl-C to stop)")
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")
