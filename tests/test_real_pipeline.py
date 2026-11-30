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
    # event study: the planted momentum crowd shows up at real formation dates and not at placebo dates
    et = json.loads((tmp_path / "feat" / "event_time.json").read_text())["factors"]
    real, plac = et["momentum"]["real"]["window"], et["momentum"]["placebo"]["window"]
    assert abs(real["mean"] / 3000 - 1) < 0.15 and real["t"] > 10
    assert abs(plac["t"]) < 3 and abs(plac["mean"]) < 150
    assert abs(et["low_risk"]["real"]["window"]["t"]) < 3
    # robustness: same filter + Gate A on institution-size and WRDS-signed imbalance
    rob = json.loads((tmp_path / "feat" / "robustness.json").read_text())
    assert set(rob) == {"oi_dollar", "oi_dollar_inst", "oi_dollar_wrds"}
    assert rob["oi_dollar_wrds"]["gate_a"]["sqrt"]["passed"]


def test_short_sample_is_flagged_not_valid(tmp_path):
    make_fake_wrds(tmp_path / "raw", n_stocks=60, kappa_mom=3000.0)
    cfg = {"sample": {"start": "2012-01-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "value"], "kappa0": {"momentum": 1500, "value": 500}}
    res = build_features(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False)
    assert not res["meta"]["valid"]
    assert any("value: only" in m for m in res["meta"]["validity_issues"])
    assert res["gate_a"]["sqrt"]["decision"].startswith("NOT VALID")


def test_fund_flow_pressure_by_year_matches_all_at_once(tmp_path):
    """Streaming holdings one year at a time gives exactly the all-at-once result."""
    import numpy as np

    from crowdrl.crowd.fund_flow_pressure import fip_matrix, fund_flows
    from crowdrl.pipeline_real import _fip_by_year, _rp

    make_fake_wrds(tmp_path / "raw", n_stocks=80, n_funds=40, holdings_per_fund=25)
    mf = tmp_path / "raw" / "mf"
    fl = fund_flows(_rp(mf / "tna.parquet").rename(columns={"crsp_fundno": "fund", "caldt": "date", "mtna": "tna",
                                                            "mret": "ret"}))
    fl = fl.assign(fund=fl["fund"] + 1000).dropna(subset=["flow"])          # one share class per portfolio here
    cols = pd.Index(range(10001, 10081))

    def red(x):
        x = x[x["permno"].isin(set(cols))]
        return pd.DataFrame({"fund": x["crsp_portno"].to_numpy(), "date_available": x["date_available"].to_numpy(),
                             "permno": x["permno"].to_numpy(), "dollars": (x["market_val"] / 1e6).astype("float32")})

    months, F, n = _fip_by_year(mf / "holdings", fl, cols, red, psi=0.5)
    allh = pd.concat([red(_rp(f)) for f in sorted((mf / "holdings").rglob("*.parquet"))], ignore_index=True)
    m2, F2 = fip_matrix(allh, fl, cols, psi=0.5)
    assert n == len(allh) and np.abs(F).sum() > 0
    np.testing.assert_allclose(F, F2[m2.get_indexer(months)], rtol=1e-5)


def test_streaming_gate_a_matches_table_version():
    import numpy as np

    from crowdrl.impact.coimpact_test import build_panel, gate_a, gate_a_panels

    rng = np.random.default_rng(0)
    idx, cols = pd.bdate_range("2020-01-01", periods=300), pd.Index(range(200))
    mk = lambda a: pd.DataFrame(a, index=idx, columns=cols)
    V = mk(rng.lognormal(3, 1, (300, 200)))
    q = mk(rng.normal(0, 1, (300, 200)) * V.values * 0.02)
    oi = mk(q.values + rng.normal(0, 1, (300, 200)) * V.values * 0.05)
    r = mk(0.01 * np.sign(oi.values / V.values) * np.sqrt(np.abs(oi.values / V.values)) + 0.02 * rng.normal(size=(300, 200)))
    r.iloc[5, 3] = np.nan
    vol = mk(rng.uniform(0.01, 0.03, (300, 200)))
    rows = mk(rng.random((300, 200)) < 0.9)
    for tr in ["linear", "sqrt"]:
        a = gate_a(build_panel(r, oi, q, V, controls={"vol": vol}, transform=tr, rows=rows), idx[180], ["vol"])
        b = gate_a_panels(r, oi, q, V, idx[180], controls={"vol": vol}, rows=rows, transform=tr, block=37)
        assert a["n_in"] == b["n_in"] and a["n_oos"] == b["n_oos"]
        for part in ["in_sample", "out_of_sample"]:
            for nm in a[part]:
                np.testing.assert_allclose([a[part][nm]["coef"], a[part][nm]["se"]],
                                           [b[part][nm]["coef"], b[part][nm]["se"]], rtol=1e-6, atol=1e-12)


def test_index_event_crowd_is_recovered_and_drives_gate_a(tmp_path):
    """A Russell-2000-tracking crowd ($5bn), no factor crowd: the pipeline rebuilds the planted reconstitution
    trades exactly, recovers the capital, estimates psi ~ 0 for FIP (pure noise here), and Gate A passes on the
    index part of the forecast and not on the factor + FIP part."""
    import numpy as np

    from crowdrl.pipeline_real import market_panels

    info = make_fake_wrds(tmp_path / "raw", n_stocks=150, start="2003-01-01", end="2013-12-31", kappa_mom=0.0,
                          kappa_index=5000.0)
    cfg = {"sample": {"start": "2004-01-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "reversal", "sp500", "russell1000", "russell2000"],
           "index_events": {"n_large": 50, "n_total": 120},
           "kappa0": {"momentum": 100, "reversal": 30, "russell1000": 2000, "russell2000": 3000}}
    tr = market_panels(cfg, tmp_path / "raw")["factors"]["russell2000"]["trade"]
    assert len(tr) == 10
    planted = info["truth"]["index_trades"].reindex(index=tr.index, columns=tr.columns).values
    assert np.nanmax(np.abs(tr.values - planted)) < 1e-6
    res = build_features(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False, robustness=False)
    assert "sp500" not in res["meta"]["factors"]                   # no dsp500list in the fake: skipped, not fatal
    assert res["meta"]["valid"], res["meta"]["validity_issues"]
    k = pd.read_parquet(tmp_path / "feat" / "kappa_mean.parquet")
    assert abs(k["russell2000"].iloc[-1] / 5000 - 1) < 0.25
    assert res["meta"]["fip_psi"]["psi_estimated"] < 0.1
    comp = json.loads((tmp_path / "feat" / "gate_a_components.json").read_text())
    assert comp["index_events"]["sqrt"]["gate_A_passed"]
    assert not comp["factors_and_fip"]["sqrt"]["gate_A_passed"]
    assert res["gate_a"]["sqrt"]["gate_A_passed"]
    from crowdrl.gate_a_index import gate_a_known_index

    known = gate_a_known_index(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False)["tests"]
    assert known["russell2000"]["sqrt"]["gate_A_passed"]
    # scale-free: the same t with 10x the capital
    cfg10 = {**cfg, "kappa0": {**cfg["kappa0"], "russell2000": 30000}}
    k10 = gate_a_known_index(cfg10, tmp_path / "raw", tmp_path / "feat", verbose=False)["tests"]
    for tr in ["linear", "sqrt"]:
        assert abs(k10["russell2000"][tr]["out_of_sample"]["q_v"]["t"]
                   - known["russell2000"][tr]["out_of_sample"]["q_v"]["t"]) < 1e-6
    et = json.loads((tmp_path / "feat" / "event_time.json").read_text())["factors"]["russell2000"]
    assert abs(et["real"]["window"]["mean"] / 5000 - 1) < 0.15 and et["real"]["window"]["t"] > 10
    assert abs(et["placebo"]["window"]["t"]) < 3
