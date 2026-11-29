"""Integration: fake WRDS extracts -> build-features recovers the planted crowd and passes Gate A (sqrt)."""
import json

import pandas as pd

from crowdrl.pipeline_real import build_features
from crowdrl.testing.fake_wrds import make_fake_wrds


def test_pipeline_recovers_planted_crowd(tmp_path):
    info = make_fake_wrds(tmp_path / "raw", n_stocks=100, kappa_mom=3000.0)
    cfg = {"sample": {"start": "2010-06-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "reversal"], "kappa0": {"momentum": 1500, "reversal": 300}}
    build_features(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False)
    k = pd.read_parquet(tmp_path / "feat" / "kappa_mean.parquet")
    assert abs(k["momentum"].iloc[-1] / info["kappa_mom"] - 1) < 0.15
    assert abs(k["reversal"].iloc[-1]) < 300
    gate = json.loads((tmp_path / "feat" / "gate_a.json").read_text())
    assert gate["sqrt"]["gate_A_passed"]
