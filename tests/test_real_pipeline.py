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


def _wrdsify(root):
    """Rewrite fake extracts the way WRDS/Postgres delivers them: every numeric column (ids included)
    as Decimal, which parquet stores as decimal128 - what the streaming extractor used to write."""
    from decimal import Decimal

    import numpy as np

    for f in root.rglob("*.parquet"):
        df = pd.read_parquet(f)
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
                vals = df[c].to_numpy()
                df[c] = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else Decimal(str(v))
                         for v in vals]
        df.to_parquet(f, index=False)


def test_pipeline_runs_on_wrds_typed_data(tmp_path):
    make_fake_wrds(tmp_path / "raw", n_stocks=60, kappa_mom=3000.0)
    _wrdsify(tmp_path / "raw")
    cfg = {"sample": {"start": "2010-06-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "value", "reversal", "low_risk", "profitability", "investment"],
           "kappa0": {"momentum": 1500}}
    res = build_features(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False)
    assert set(res["gate_a"]) == {"linear", "sqrt"}
    k = pd.read_parquet(tmp_path / "feat" / "kappa_mean.parquet")
    assert abs(k["momentum"].iloc[-1] / 3000.0 - 1) < 0.2


def test_pipeline_runs_on_mixed_old_and_new_extracts(tmp_path):
    """Some files from the old extractor (int ids, floats), others from the streaming one (Decimal)."""
    make_fake_wrds(tmp_path / "raw", n_stocks=60, kappa_mom=3000.0)
    for sub in ["crsp/dsenames", "tfn", "mf/holdings", "compustat/ccm"]:
        _wrdsify(tmp_path / "raw" / sub)
    cfg = {"sample": {"start": "2010-06-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "value", "reversal", "low_risk"], "kappa0": {"momentum": 1500}}
    res = build_features(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False)
    assert res["meta"]["n_permnos"] == 60


def test_crowd_capital_is_credible_with_size_tilted_13f(tmp_path):
    """Institutions hold ~70% of each stock pro rata to size and momentum tilts to large caps (as in
    2021-22). Without a size control the 13F anchor reads passive money as trillions of factor capital."""
    make_fake_wrds(tmp_path / "raw", n_stocks=150, kappa_mom=3000.0)
    cfg = {"sample": {"start": "2010-06-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "reversal", "low_risk"],
           "kappa0": {"momentum": 1500, "reversal": 500, "low_risk": 500}}
    res = build_features(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False)
    k = pd.read_parquet(tmp_path / "feat" / "kappa_mean.parquet")
    assert k["momentum"].iloc[0] == 1500                       # starts at the prior, not at an anchor reading
    assert abs(k["momentum"].iloc[-1] / 3000 - 1) < 0.15       # planted capital recovered
    assert k[["reversal", "low_risk"]].iloc[63:].abs().max().max() < 150  # zero-capital strategies settle near 0
    assert res["meta"]["valid"], res["meta"]["validity_issues"]
    assert res["gate_a"]["sqrt"]["gate_A_passed"]


def test_short_sample_is_flagged_not_valid(tmp_path):
    make_fake_wrds(tmp_path / "raw", n_stocks=60, kappa_mom=3000.0)
    cfg = {"sample": {"start": "2012-01-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "value"], "kappa0": {"momentum": 1500, "value": 500}}
    res = build_features(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False)
    assert not res["meta"]["valid"]
    assert any("value: only" in m for m in res["meta"]["validity_issues"])
    assert res["gate_a"]["sqrt"]["decision"].startswith("NOT VALID")
