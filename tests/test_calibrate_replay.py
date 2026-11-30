"""Calibration and historical replay run end to end on fake WRDS data, out of sample."""
import json

import numpy as np
import yaml

from crowdrl.calibrate import calibrate
from crowdrl.env.factory import build_world
from crowdrl.evaluate.capacity import capacity_from_curve
from crowdrl.pipeline_real import build_features
from crowdrl.replay import run_replay
from crowdrl.testing.fake_wrds import make_fake_wrds

WRDS = {"sample": {"start": "2010-06-01", "end": "2013-12-31"},
        "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
        "factors": ["momentum", "reversal", "value"], "kappa0": {"momentum": 1500, "reversal": 500, "value": 500}}


def test_calibrate_then_replay(tmp_path):
    raw, feat, res = tmp_path / "raw", tmp_path / "features", tmp_path / "results"
    make_fake_wrds(raw, n_stocks=60)
    build_features(WRDS, raw, feat, verbose=False)
    train_cfg = {"env": {"aum_grid": [100.0, 1000.0], "Y_band": [1.0], "beta_band": [0.5]}, "train": {"iters": 2}}
    cal = calibrate(WRDS, train_cfg, raw, feat, res, tmp_path / "calibrated.yaml", n_stocks=20,
                    train_end="2012-06-30", verbose=False)
    assert cal["universe"]["N"] == 20 and len(cal["signals"]) == 3
    sig = {s["name"]: s for s in cal["signals"]}
    assert sig["value"]["half_life"] > sig["momentum"]["half_life"] > sig["reversal"]["half_life"]
    assert all(abs(s["t"]) < 4 for s in cal["signals"])        # the fake data has no alpha
    cfg = yaml.safe_load((tmp_path / "calibrated.yaml").read_text())
    env = build_world(cfg)                                     # the calibrated simulator builds
    assert len(env.uni.V) == 20
    out = run_replay(WRDS, raw, feat, res, tmp_path / "no_checkpoints", aum_grid=[100.0, 1000.0], Y_band=[1.0],
                     verbose=False)
    assert out["windows"] >= 4 and out["note"].startswith("Out-of-sample")
    m = out["by_Y"]["1.0"]["metrics"]
    assert set(m) == {"P0", "P1", "P2"}
    assert all(np.isfinite(m[p]["100.0"]["net_ir"]) for p in m)
    assert json.loads((res / "replay_evaluation.json").read_text())["stocks"] == 20


def test_capacity_undefined_without_positive_ir():
    assert np.isnan(capacity_from_curve([100, 1000], [-0.2, -0.5]))
    assert capacity_from_curve([100, 1000, 10000], [2.0, 1.5, 0.5]) > 1000


def test_assumed_crowd_scenario_is_scaled_and_labelled(tmp_path):
    """--crowd assumed: crowd capital = prior x the strategy's gross-weight share in the simulated stocks, labelled
    as a scenario in calibration.json and in the simulator config (which still builds)."""
    raw, feat, res = tmp_path / "raw", tmp_path / "features", tmp_path / "results"
    make_fake_wrds(raw, n_stocks=60)
    build_features(WRDS, raw, feat, verbose=False, robustness=False)
    train_cfg = {"env": {"aum_grid": [100.0, 1000.0], "Y_band": [1.0], "beta_band": [0.5]}, "train": {"iters": 2}}
    cal = calibrate(WRDS, train_cfg, raw, feat, res, tmp_path / "calibrated.yaml", n_stocks=20,
                    train_end="2012-06-30", verbose=False, crowd_source="assumed")
    c = cal["crowd"]
    assert c["assumed"] and c["source"].startswith("ASSUMED")
    for k in ["momentum", "reversal", "value"]:
        assert 0 < c["universe_share"][k] <= 1
        assert abs(c["kappa0"][k] - max(WRDS["kappa0"][k] * c["universe_share"][k], 1.0)) < 1e-6
    text = (tmp_path / "calibrated.yaml").read_text()
    assert "ASSUMED" in text
    cfg = yaml.safe_load(text)
    assert cfg["market"]["crowd_assumed"] is True
    env = build_world(cfg)
    assert env.mcfg.crowd_assumed


def test_crowd_measured_from_13f_holdings(tmp_path):
    """--crowd holdings: the fake 13F carries a $3bn momentum crowd's long leg; the calibrated crowd is measured
    from those holdings (not assumed, not from order flow)."""
    raw, feat, res = tmp_path / "raw", tmp_path / "features", tmp_path / "results"
    make_fake_wrds(raw, n_stocks=60, kappa_mom=3000.0)
    build_features(WRDS, raw, feat, verbose=False, robustness=False)
    train_cfg = {"env": {"aum_grid": [100.0, 1000.0], "Y_band": [1.0], "beta_band": [0.5]}, "train": {"iters": 2}}
    cal = calibrate(WRDS, train_cfg, raw, feat, res, tmp_path / "calibrated.yaml", n_stocks=20,
                    train_end="2012-06-30", verbose=False, crowd_source="holdings")
    c = cal["crowd"]
    assert c["holdings"] and not c["assumed"] and c["source"].startswith("MEASURED from 13F")
    assert abs(c["measured_13f"]["momentum"]["median_musd"] / 3000 - 1) < 0.4
    assert c["kappa0"]["momentum"] > 10 * c["kappa0"]["value"]          # no value crowd planted
    build_world(yaml.safe_load((tmp_path / "calibrated.yaml").read_text()))
