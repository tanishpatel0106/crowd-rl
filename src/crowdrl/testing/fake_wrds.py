"""Synthetic stand-in for the WRDS extracts, written in the same schemas as `wrds_io`.

Used by the integration test and the `crowdrl demo-real` command so the real-data
pipeline can be exercised end to end without a WRDS connection.  A momentum
crowd with known capital trades the canonical 12-1 portfolio; its flow enters
order imbalance and (through square-root impact) returns, so Gate A should pass.
NOTHING here is real data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..factors.execution_profile import default_profile
from ..factors.signals import drifted_weights, long_short_weights
from ..factors.trade_vectors import monthly_formation
from ..impact.cost_model import EPS_Z


def make_fake_wrds(root: Path, n_stocks: int = 150, start: str = "2009-01-01", end: str = "2013-12-31",
                   kappa_mom: float = 3000.0, seed: int = 0, n_funds: int = 12, holdings_per_fund: int = 40,
                   trend_flow: float = 0.0, kappa_index: float = 0.0, index_cutoffs: tuple = (50, 120),
                   unwind: tuple | None = None, unwind_frac: float = 0.5) -> dict:
    """trend_flow ($M per unit of momentum weight): persistent buying of the momentum long leg (and selling of
    the short leg) every day, unrelated to rebalancing - e.g. trend-chasing investors.  Real data has flows like
    this; a filter that reads daily holdings-aligned imbalance as capital changes drifts on it.
    kappa_index ($M): capital tracking the (scaled-down) Russell 2000, i.e. ranks index_cutoffs[0]+1 ..
    index_cutoffs[1] on the May rank day; it trades w_new - w_old at the close of each reconstitution day,
    computed exactly as crowdrl.factors.index_events reconstructs it from CRSP prices and shares."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    dates = pd.bdate_range(start, end)
    T, N = len(dates), n_stocks
    permnos = np.arange(10001, 10001 + N)
    sigma = rng.uniform(0.012, 0.03, N)
    V = 60.0 * np.exp(0.8 * rng.standard_normal(N))           # $M ADV
    mkt = 0.009 * rng.standard_normal(T)
    base = mkt[:, None] * rng.uniform(0.7, 1.3, N) + sigma * 0.8 * rng.standard_normal((T, N))
    # size tilt (large caps drift up) so momentum's long leg leans to large caps, as in 2021-22 data;
    # this is what makes passive, cap-weighted 13F money look like factor capital if size is not controlled
    zlogV = (np.log(V) - np.log(V).mean()) / np.log(V).std()
    base = base + 0.0006 * zlogV[None, :]
    # Sequential simulation: the crowd forms its 12-1 momentum portfolio on OBSERVED (post-impact)
    # returns, exactly as the pipeline will recompute it.
    omega = default_profile()
    form = monthly_formation(dates)
    other = 0.04 * V * rng.standard_normal((T, N))
    trend = np.zeros((T, N))
    mis = 0.06 * V * rng.standard_normal((T, N))
    ret = np.zeros((T, N))
    d = np.zeros((T, N))
    q = np.zeros((T, N))
    held_w = np.zeros((T, N))
    w = np.zeros(N)
    lr = np.zeros((T, N))
    from ..factors.index_events import _weights, rank_day, recon_day, russell_split

    years = sorted(set(dates.year))
    rank_t = {dates.get_loc(rank_day(y, dates)): y for y in years if rank_day(y, dates) is not None
              and rank_day(y, dates).year == y}
    recon_t = {dates.get_loc(recon_day(y, dates)): y for y in years}
    P = np.zeros((T, N))                                        # price path, as written to dsf below
    mem, pending = None, None                                   # (large, small) in force / decided on the rank day
    d_idx = np.zeros((T, N))
    for t in range(T):
        # formation date t: target from 12-1 momentum known at t-1 (log returns t-252 .. t-22),
        # matching build_factor(momentum_signal(ret).shift(1)); drift approximated with base returns
        w_drift = drifted_weights(w, base[t]) if t > 0 else w
        if form[t] and t >= 253:
            sig = lr[t - 252:t - 21].sum(0)
            tgt = long_short_weights(sig, quantile=0.3)
            d[t] = tgt - w_drift
            w = tgt
        else:
            w = w_drift
        held_w[t] = w
        q[t] = kappa_mom * sum(omega[s] * d[t - s] for s in range(len(omega)) if t - s >= 0)
        if unwind is not None and pd.Timestamp(unwind[0]) <= dates[t] <= pd.Timestamp(unwind[1]) and t > 0:
            n_uw = int(((dates >= pd.Timestamp(unwind[0])) & (dates <= pd.Timestamp(unwind[1]))).sum())
            q[t] -= kappa_mom * unwind_frac / n_uw * held_w[t - 1]     # crowd de-levers its existing book
        if t in recon_t and pending is not None:               # index funds rebalance at today's close
            if mem is not None:
                me_prev = V * P[t - 1] / P[0]
                d_idx[t] = _weights(me_prev, pending[1]) - _weights(me_prev, mem[1])
                q[t] += kappa_index * d_idx[t]
            mem, pending = pending, None
        if t > 0 and trend_flow:
            trend[t] = trend_flow * held_w[t - 1]
        flow = q[t] + other[t] + trend[t]                                   # true net order flow ($M)
        z = flow / V
        ret[t] = base[t] + 0.8 * sigma * z * (z * z + EPS_Z ** 2) ** (-0.25)
        lr[t] = np.log1p(ret[t])
        P[t] = 30.0 * np.exp(lr[:t + 1].sum(0)) if t < 2 else P[t - 1] * (1 + ret[t])
        if t in rank_t:
            y = rank_t[t]
            prev = mem if mem is not None else (None, None)
            pending = russell_split(V * P[t] / P[0], P[t], prev[0], prev[1], index_cutoffs[0], index_cutoffs[1],
                                    0.025 if (y >= 2007 and mem is not None) else None)
    oi = q + other + trend + mis                                 # Lee-Ready measured imbalance
    mom = {"held": pd.DataFrame(held_w, index=dates, columns=permnos)}
    prc = 30.0 * np.exp(np.cumsum(np.log1p(ret), 0))
    openprc = prc / (1 + 0.7 * ret)                            # intraday share of the day's move
    shrout = (V * 250 / 1.0) / prc[0] * 1e3                    # thousands of shares, ~1x annual turnover
    dsf = pd.DataFrame({
        "permno": np.repeat(permnos[None], T, 0).ravel(), "date": np.repeat(dates.values, N),
        "ret": ret.ravel(), "retx": ret.ravel(), "prc": prc.ravel(), "openprc": openprc.ravel(),
        "vol": (V[None] * 1e6 / prc).ravel(), "shrout": np.repeat(shrout[None], T, 0).ravel(),
        "cfacpr": 1.0, "cfacshr": 1.0, "bidlo": (prc * 0.99).ravel(), "askhi": (prc * 1.01).ravel()})
    out = {}

    def w(df, *parts):
        p = root.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p / "part.parquet", index=False)
        out["/".join(parts)] = len(df)

    for y in sorted(set(dates.year)):
        w(dsf[pd.DatetimeIndex(dsf["date"]).year == y], "crsp", "dsf", f"year={y}")
    names = pd.DataFrame({"permno": permnos, "namedt": pd.Timestamp("1990-01-01"), "nameendt": pd.Timestamp("2099-12-31"),
                          "shrcd": 11, "exchcd": 1, "siccd": 3000, "ncusip": [f"{p:08d}" for p in permnos],
                          "ticker": [f"T{p}" for p in permnos], "comnam": [f"FAKE CO {p}" for p in permnos]})
    # like CRSP: a third of firms have a name-history break (same CUSIP, two validity spans)
    brk = names.iloc[: N // 3].copy()
    names.loc[: N // 3 - 1, "nameendt"] = pd.Timestamp("2011-03-31")
    brk["namedt"] = pd.Timestamp("2011-04-01")
    brk["comnam"] = brk["comnam"] + " INC"
    names = pd.concat([names, brk], ignore_index=True)
    w(names, "crsp", "dsenames")
    w(pd.DataFrame({"permno": [permnos[-1], permnos[-2]], "dlstdt": [dates[-30], dates[-1] + pd.Timedelta(days=400)],
                    "dlret": [-0.3, np.nan], "dlstcd": [500, 551]}), "crsp", "dsedelist")   # NaN dlret, as in CRSP
    w(pd.DataFrame({"date": dates, "vwretd": mkt, "ewretd": mkt}), "crsp", "dsi")
    # Compustat: annual, Dec fiscal year
    fy = []
    for p in permnos:
        be0 = rng.uniform(100, 2000)
        for y in range(2006, 2014):
            fy.append({"gvkey": f"G{p}", "datadate": pd.Timestamp(f"{y}-12-31"), "fyear": y, "at": be0 * 2.5,
                       "lt": be0 * 1.5, "ceq": be0, "seq": be0, "txditc": 0.0, "pstkrv": 0.0, "pstkl": 0.0, "pstk": 0.0,
                       "revt": be0 * 0.8, "sale": be0 * 0.8, "cogs": be0 * 0.5, "xsga": be0 * 0.1, "xint": be0 * 0.02,
                       "ib": be0 * 0.1})
            be0 *= np.exp(0.1 * rng.standard_normal())
    w(pd.DataFrame(fy), "compustat", "funda")
    ccm = pd.DataFrame({"gvkey": [f"G{p}" for p in permnos], "permno": permnos.astype(float), "linktype": "LC",
                        "linkprim": "P", "linkdt": pd.Timestamp("1990-01-01"), "linkenddt": pd.Timestamp("2099-12-31")})
    ccm.loc[len(ccm)] = {"gvkey": "GX", "permno": np.nan, "linktype": "LU", "linkprim": "P",
                         "linkdt": pd.Timestamp("1990-01-01"), "linkenddt": pd.NaT}   # unlinked row, open-ended link
    w(ccm, "compustat", "ccm")
    # 13F: institutional dollars = passive base + momentum crowd holdings
    held = mom["held"]
    qe = pd.date_range(start, end, freq="QE")
    rows = []
    for d in qe:
        t = dates.searchsorted(d) - 1
        hv = held.iloc[t].values
        me_t = prc[t] * shrout / 1e3                                # $M market cap
        # institutions hold ~70% of each stock pro rata to size (passive / benchmark money) plus the
        # momentum crowd's long leg (13F is long-only)
        dollars = 0.7 * me_t * (1 + 0.05 * rng.standard_normal(N)) + kappa_mom * np.maximum(hv, 0)
        for i, p in enumerate(permnos):
            sh = max(dollars[i], 0.1) * 1e6 / prc[t, i]
            for mg, frac in [(101, 0.5), (102, 0.3), (103, 0.2)]:      # several managers per stock
                rows.append({"mgrno": mg, "rdate": d, "fdate": d, "cusip": f"{p:08d}", "shares": frac * sh})
        for j in range(40):                                            # securities not in CRSP (ETFs, ADRs, ...)
            rows.append({"mgrno": 101, "rdate": d, "fdate": d, "cusip": f"9{j:07d}", "shares": 1e5})
    s34 = pd.DataFrame(rows)
    s34["date_available"] = s34["rdate"] + pd.Timedelta(days=45)
    w(s34, "tfn", "s34", "year=all")
    # Mutual funds (vectorised so full-scale samples can be generated): ~1/6 are index funds
    rf = np.random.default_rng(seed + 1)
    funds = np.arange(1, n_funds + 1)
    months = pd.date_range(start, end, freq="ME")
    F, Mn = len(funds), len(months)
    level = rf.uniform(200, 2000, F)
    tna_v, ret_v = np.zeros((F, Mn)), 0.01 * rf.standard_normal((F, Mn))
    for j in range(Mn):
        level = np.maximum(level * (1 + ret_v[:, j]) + level * 0.03 * rf.standard_normal(F), 10.0)
        tna_v[:, j] = level
    (root / "mf").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"crsp_fundno": np.repeat(funds, Mn), "caldt": np.tile(months.values, F), "mtna": tna_v.ravel(),
                  "mret": ret_v.ravel()}).to_parquet(root / "mf" / "tna.parquet", index=False)
    n_index = max(1, F // 6)
    pd.DataFrame({"crsp_fundno": funds, "index_fund_flag": ["" if f <= F - n_index else "D" for f in funds],
                  "et_flag": ""}).to_parquet(root / "mf" / "fund_hdr.parquet", index=False)
    pd.DataFrame({"crsp_fundno": funds, "crsp_portno": funds + 1000, "begdt": pd.Timestamp("1990-01-01"),
                  "enddt": pd.Timestamp("2099-12-31")}).to_parquet(root / "mf" / "portnomap.parquet", index=False)
    Hn = min(holdings_per_fund, N)
    picks = np.argsort(rf.random((F, N)), axis=1)[:, :Hn]                     # each fund's stock list
    Q = len(qe)
    per_q = Hn + 5                                                            # + 5 rows with no permno (bonds, cash)
    port = np.repeat(funds + 1000, Q * per_q)
    rep = np.tile(np.repeat(qe.values, per_q), F)
    perm = np.concatenate([np.concatenate([permnos[picks[f]].astype(float), np.full(5, np.nan)]) for f in range(F)])
    perm = np.tile(perm.reshape(F, 1, per_q), (1, Q, 1)).ravel()
    mval = np.where(np.isnan(perm), 5e6, rf.uniform(1, 20, len(perm)) * 1e6)
    h = pd.DataFrame({"crsp_portno": port, "report_dt": rep, "permno": perm, "nbr_shares": 1e5, "market_val": mval})
    h["eff_dt"] = h["report_dt"] + pd.Timedelta(days=30)
    h["date_available"] = h["eff_dt"]
    for y in sorted(set(pd.DatetimeIndex(h["report_dt"]).year)):
        w(h[pd.DatetimeIndex(h["report_dt"]).year == y], "mf", "holdings", f"year={y}")
    del h, port, rep, perm, mval
    # Intraday Indicators (only the canonical fields the pipeline needs); OI in dollars
    # institutional-size trades: most of the crowd's flow, a third of the rest; WRDS signing: re-signed noise
    oi_inst = 0.8 * q + 0.33 * (other + trend) + 0.5 * mis
    oi_wrds = oi + 0.01 * V * rng.standard_normal((T, N))
    iid = pd.DataFrame({"date": np.repeat(dates.values, N), "permno": np.repeat(permnos[None], T, 0).ravel(),
                        "oi_dollar": (oi * 1e6).ravel(), "oi_dollar_inst": (oi_inst * 1e6).ravel(),
                        "oi_dollar_wrds": (oi_wrds * 1e6).ravel(),
                        "dollar_vol": (np.repeat(V[None], T, 0) * 1e6).ravel()})
    del oi_inst, oi_wrds
    miss = rng.random(len(iid)) < 0.01      # 1% missing stock-days: must be dropped, not zero-filled
    iid = iid[~miss]
    extra = pd.DataFrame({"date": np.repeat(dates.values, 5), "permno": np.tile(np.arange(99901, 99906), T),
                          "oi_dollar": 1e5, "oi_dollar_inst": 5e4, "oi_dollar_wrds": 1e5, "dollar_vol": 1e7})            # linked symbols outside the CRSP sample
    iid = pd.concat([iid, extra], ignore_index=True)
    for y in sorted(set(dates.year)):
        w(iid[pd.DatetimeIndex(iid["date"]).year == y], "taq_iid", f"year={y}")
    return {"files": out, "kappa_mom": kappa_mom,
            "truth": {"q": pd.DataFrame(q, index=dates, columns=permnos), "flow": pd.DataFrame(q + other + trend, index=dates, columns=permnos), "trend": pd.DataFrame(trend, index=dates, columns=permnos), "V": V, "sigma": sigma,
                      "index_trades": pd.DataFrame(d_idx, index=dates, columns=permnos)}, "omega": omega.tolist(), "dates": (str(dates[0].date()), str(dates[-1].date()))}
