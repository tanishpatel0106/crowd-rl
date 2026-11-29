"""Missing values are dropped or flagged, never silently filled with zero."""
import numpy as np
import pandas as pd

from crowdrl.crowd.cross_section import daily_kappa_readings, wls
from crowdrl.crowd.fund_flow_pressure import fund_flows
from crowdrl.factors.signals import long_short_weights
from crowdrl.impact.coimpact_test import build_panel


def test_wls_drops_missing_rows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = X @ np.array([2.0, -1.0]) + 0.01 * rng.normal(size=200)
    y[:20] = np.nan
    X[20:30, 0] = np.nan
    b, se, n = wls(y, X)
    assert n == 170
    np.testing.assert_allclose(b, [2.0, -1.0], atol=0.01)


def test_inactive_regressor_is_not_estimated_as_zero():
    rng = np.random.default_rng(1)
    regs = np.column_stack([rng.normal(size=100), np.zeros(100)])
    beta, se, active = daily_kappa_readings(regs[:, 0] * 3 + rng.normal(size=100) * 0.1, regs)
    assert active.tolist() == [True, False]
    assert np.isnan(beta[1]) and abs(beta[0] - 3) < 0.1


def test_weights_exclude_missing_names():
    s = np.array([1.0, np.nan, 3.0, -2.0, 0.5, np.nan])
    w = long_short_weights(s)
    assert w[1] == 0 and w[5] == 0
    assert abs(w.sum()) < 1e-12 and abs(np.abs(w).sum() - 1) < 1e-12


def test_fund_flow_first_month_is_nan():
    df = pd.DataFrame({"fund": [1, 1, 1], "date": pd.date_range("2010-01-31", periods=3, freq="ME"),
                       "tna": [100.0, 110.0, np.nan], "ret": [0.0, 0.05, 0.0]})
    f = fund_flows(df)["flow"].values
    assert np.isnan(f[0]) and abs(f[1] - 5.0) < 1e-9 and np.isnan(f[2])


def test_coimpact_panel_drops_missing_stock_days():
    idx = pd.bdate_range("2010-01-01", periods=3)
    one = pd.DataFrame(1.0, index=idx, columns=[1, 2])
    oi = one.copy()
    oi.iloc[0, 0] = np.nan
    p = build_panel(one * 0.01, oi, one, one * 10)
    assert len(p) == 5
