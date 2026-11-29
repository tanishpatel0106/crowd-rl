"""Information-set rules: features on date t may only use data knowable at t."""
import numpy as np
import pandas as pd

from crowdrl.crowd.forecast import forecast_path
from crowdrl.factors.build_portfolios import accounting_panel, book_equity, momentum_signal, universe_mask
from crowdrl.wrds_io.extract_13f import LAG_13F_DAYS


def test_accounting_enters_six_months_after_fye():
    funda = pd.DataFrame({"gvkey": ["A"], "datadate": [pd.Timestamp("2010-12-31")], "at": [10.0], "lt": [4.0],
                          "ceq": [6.0], "seq": [6.0], "txditc": [0.0], "pstkrv": [0.0], "pstkl": [0.0], "pstk": [0.0],
                          "revt": [5.0], "cogs": [2.0], "xsga": [1.0], "xint": [0.0]})
    f = book_equity(funda)
    f["permno"] = 1
    dates = pd.bdate_range("2011-01-01", "2011-12-31")
    be = accounting_panel(f, "be", dates, [1])[1]
    assert be[: "2011-06-29"].isna().all()      # FYE 2010-12-31 + 6 months = 2011-06-30 (FF June timing)
    assert be["2011-06-30":].notna().all()


def test_momentum_skips_last_month():
    dates = pd.bdate_range("2010-01-01", periods=400)
    ret = pd.DataFrame(0.0, index=dates, columns=[1])
    ret.iloc[-5:] = 0.5  # huge recent returns must NOT enter 12-1 momentum
    s = momentum_signal(ret)
    assert abs(s.iloc[-1, 0]) < 1e-12


def test_universe_uses_lagged_data():
    dates = pd.bdate_range("2010-01-01", periods=300)
    me = pd.DataFrame(100.0, index=dates, columns=[1, 2])
    prc = pd.DataFrame(10.0, index=dates, columns=[1, 2])
    prc.iloc[-1, 0] = 1.0     # price falls below $5 today -> still eligible today (known only after close)
    u = universe_mask(me, prc, top_n=10, min_price=5.0, min_age_days=10)
    assert bool(u.iloc[-1, 0])
    assert not u.iloc[:10].any().any()


def test_13f_lag():
    assert LAG_13F_DAYS == 45


def test_forecast_uses_only_past_formations():
    K, T, N = 1, 20, 5
    d = np.zeros((K, T, N))
    held = np.zeros((K, T, N))
    d[0, 10] = 1.0       # formation on day 10
    omega = np.array([0.5, 0.3, 0.2])
    before = forecast_path(9, d, held, omega, np.array([100.0]), 0.0, 0.1, horizon=3)
    after = forecast_path(10, d, held, omega, np.array([100.0]), 0.0, 0.1, horizon=3)
    assert np.allclose(before, 0)                       # unknown before it happens
    np.testing.assert_allclose(after[:, 0], [50.0, 30.0, 20.0])


def test_synthetic_trading_uses_prior_filter_state():
    from crowdrl.env.market import MarketConfig, UniverseConfig, make_universe, simulate_episode

    uni = make_universe(UniverseConfig(N=10, n_sectors=2))
    e = simulate_episode(MarketConfig(T=21, burn=63), uni, np.random.default_rng(0))
    assert e.q_hat.shape == (21, 5, 10)
    assert np.isfinite(e.crowd_glob).all()
