"""Index-event crowd strategies: dates, S&P 500 add/drop trades, Russell banding."""
import numpy as np
import pandas as pd

from crowdrl.factors.index_events import recon_day, russell_split, sp500_trades

ACTUAL_RECON = {2003: "06-27", 2007: "06-22", 2012: "06-22", 2013: "06-28", 2017: "06-23", 2018: "06-22",
                2020: "06-26", 2023: "06-23", 2024: "06-28", 2025: "06-27"}


def test_recon_day_is_fourth_friday_of_june():
    days = pd.bdate_range("2003-01-01", "2025-12-31")
    for y, md in ACTUAL_RECON.items():
        assert str(recon_day(y, days).date()) == f"{y}-{md}"


def test_sp500_adds_and_drops_trade_at_the_right_close():
    days = pd.bdate_range("2020-01-01", periods=30)
    cols = pd.Index([1, 2, 3, 4, 5])
    me = pd.DataFrame(np.tile([500.0, 300.0, 200.0, 100.0, 400.0], (30, 1)), index=days, columns=cols)
    dsp = pd.DataFrame({"permno": [1, 2, 3, 4, 5],
                        "start": [pd.Timestamp("1990-01-01")] * 3 + [days[10], pd.Timestamp("1995-01-01")],
                        "ending": [days[-1] + pd.Timedelta(days=5)] * 2 + [days[15], days[-1] + pd.Timedelta(days=5),
                                                                          days[-1] + pd.Timedelta(days=5)]})
    out = sp500_trades(dsp, me)
    tr = out["trade"]
    assert list(tr.index) == [days[9], days[15]]                 # close before start; close of the last day
    add, drop = tr.loc[days[9]], tr.loc[days[15]]
    assert add[4] > 0 and (add[[1, 2, 3, 5]] < 0).all()           # new member bought, others diluted
    assert abs(add.sum()) < 1e-6
    assert drop[3] < 0 and (drop[[1, 2, 4, 5]] > 0).all()
    # spells still open when the list ends are censored, not dropped
    assert not out["formation"].loc[days[-5]:].any()


def test_russell_banding_keeps_members_inside_the_band():
    me = np.array([100.0] * 5 + [10.0, 9.9, 9.8] + [5.0] * 4)
    prc = np.full(len(me), 20.0)
    large0, small0 = russell_split(me, prc, None, None, n_large=6, n_total=10, band=None)
    assert large0[:6].all() and not large0[6:].any() and small0[6:10].all()
    # next year stock 6 (rank 7, previously small) edges just above stock 5: without banding they swap
    me2 = me.copy()
    me2[6], me2[5] = 10.0, 9.9
    l_nb, _ = russell_split(me2, prc, large0, small0, 6, 10, band=None)
    assert l_nb[6] and not l_nb[5]
    l_b, s_b = russell_split(me2, prc, large0, small0, 6, 10, band=0.025)
    assert l_b[5] and not l_b[6] and s_b[6]                        # both inside the band: membership unchanged
