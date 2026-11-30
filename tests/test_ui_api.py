"""The results API serves every page from local files and never fails when outputs are missing."""
import json
import shutil
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from crowdrl.train.tracking import RunLogger
from crowdrl.ui.server import create_app

REPO = Path(__file__).resolve().parents[1]


def test_api_with_nothing_built(tmp_path):
    c = TestClient(create_app(tmp_path))
    for ep in ["/api/overview", "/api/runs", "/api/evaluation", "/api/features", "/api/explain", "/api/validation",
               "/api/extract", "/api/replay", "/api/calibration"]:
        assert c.get(ep).status_code == 200, ep


def test_api_serves_runs_results_and_features(tmp_path):
    (tmp_path / "results").mkdir()
    shutil.copy(REPO / "results" / "evaluation.json", tmp_path / "results" / "evaluation.json")
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    run = RunLogger(tmp_path / "runs", "P3", 0, total_iters=3, config={"lr": 1e-3})
    for i in range(1, 3):
        run.log(i, {"loss": -0.05 + i * 1e-3, "net_pnl_bp": 1500.0, "nan_metric": float("nan")})
    run.eval(2, {"heldout_gain_vs_oracle_per_aum": 1e-4, "heldout_gain_se": 5e-5})
    f = tmp_path / "data" / "features"
    f.mkdir(parents=True)
    idx = pd.bdate_range("2021-01-01", periods=30)
    pd.DataFrame({"momentum": 100.0}, index=idx).to_parquet(f / "kappa_mean.parquet")
    pd.DataFrame({"momentum": 25.0}, index=idx).to_parquet(f / "kappa_var.parquet")
    pd.DataFrame({"p_unwind": 0.01}, index=idx).to_parquet(f / "p_unwind.parquet")
    (f / "meta.json").write_text(json.dumps({"factors": ["momentum"], "valid": False, "validity_issues": ["x"]}))
    (f / "gate_a.json").write_text(json.dumps({"sqrt": {"decision": "NOT VALID", "out_of_sample": {"q_v": {"t": 1.0}}}}))

    c = TestClient(create_app(tmp_path))
    runs = c.get("/api/runs").json()
    assert runs[0]["state"] == "running" and runs[0]["iter"] == 2
    d = c.get(f"/api/runs/{runs[0]['id']}").json()
    assert len(d["metrics"]) == 2 and d["metrics"][0]["nan_metric"] is None and len(d["evals"]) == 1
    assert len(c.get(f"/api/runs/{runs[0]['id']}?since=1").json()["metrics"]) == 1
    for bad in ["/api/runs/..%2Fetc", "/api/runs/..", "/api/runs/legacy_..%2F..%2Fetc"]:
        r = c.get(bad)          # never serves files outside runs/ (404, or the web app's index page)
        assert r.status_code == 404 or "metrics" not in r.text, bad
    assert c.get("/api/runs/no_such_run").status_code == 404
    feat = c.get("/api/features").json()
    assert feat["kappa"][0]["momentum__lo"] == 90.0 and feat["meta"]["valid"] is False
    ov = c.get("/api/overview").json()
    assert ov["has_evaluation"] and ov["runs"]["running"] == 1 and ov["features"]["valid"] is False
    assert c.get("/api/extract").json()["files"] > 0
