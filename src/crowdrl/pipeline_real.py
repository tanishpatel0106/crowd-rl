"""Real-data pipeline: WRDS parquet (data/raw) -> panels -> factors -> crowd filter -> features -> Gate A.

Run `crowdrl build-features --config configs/wrds.yaml` after `crowdrl extract`.
Every output panel is indexed by the date on which it is KNOWN (start of day t).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .crowd.fund_flow_pressure import fund_flows
from .crowd.pipeline import quarterly_13f_anchor, run_crowd_filter
from .factors.build_portfolios import (FACTOR_SPECS, accounting_panel, book_equity, build_factor, daily_panels,
                                       low_risk_signal, momentum_signal, reversal_signal, universe_mask)
from .factors.execution_profile import default_profile, estimate_profile
from .impact.calibrate import ewma_vol, median_dollar_volume
from .impact.coimpact_test import build_panel, gate_a, gate_a_panels
from .wrds_io.links import cusip_to_permno, gvkey_to_permno


def _peak_gb() -> float:
    """Peak resident memory of this process so far (GB)."""
    import resource
    import sys

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 ** 3 if sys.platform == "darwin" else r / 1024 ** 2     # bytes on macOS, KB on Linux


def _rp(path, columns=None) -> pd.DataFrame:
    """read_parquet (optionally only some columns) + convert Decimal/id columns to float/int."""
    from .wrds_io.plan import decimals_to_float

    if columns is not None:
        import pyarrow.parquet as pq

        have = set(pq.ParquetFile(path).schema_arrow.names)
        columns = [c for c in columns if c in have]
    return decimals_to_float(pd.read_parquet(path, columns=columns))


def _read(root: Path, name: str, columns=None, reduce=None) -> pd.DataFrame | None:
    """Read every parquet file under root/name, one file at a time: only `columns`, and `reduce(df)`
    (filter / aggregate) applied per file so the full table never has to fit in memory."""
    p = root / name
    if not p.exists():
        return None
    files = sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    frames = []
    for f in files:
        x = _rp(f, columns)
        if reduce is not None and len(x):
            x = reduce(x)
        if len(x):
            frames.append(x)
    return pd.concat(frames, ignore_index=True) if frames else None


def market_panels(cfg: dict, raw: Path, log=lambda *a: None, lap=lambda: "") -> dict:
    """CRSP/Compustat panels, investable universe, signals and canonical factor portfolios (shared by
    build-features, calibrate and replay so all three use identical data and signals)."""
    log("loading CRSP ...")
    _l0 = lap
    start, end = pd.Timestamp(cfg["sample"]["start"]), pd.Timestamp(cfg["sample"]["end"])
    ucfg = cfg.get("universe", {})
    crsp = raw / "crsp"
    lo = start - pd.Timedelta(days=500)
    def _dsf_reduce(x):
        x = x[(x["date"] >= lo) & (x["date"] <= end)]
        out = {"permno": x["permno"].to_numpy().astype(np.int32), "date": x["date"].to_numpy(),
               "ret": x["ret"].to_numpy(np.float64, na_value=np.nan)}
        for c in ("prc", "openprc", "vol", "shrout"):       # float32 halves the raw table; returns stay float64
            if c in x.columns:
                out[c] = x[c].to_numpy(np.float32, na_value=np.nan)
        return pd.DataFrame(out)

    dsf = _read(crsp, "dsf", columns=["permno", "date", "ret", "prc", "openprc", "vol", "shrout"], reduce=_dsf_reduce)
    names = _read(crsp, "dsenames")
    delist = _read(crsp, "dsedelist")
    dsi = _read(crsp, "dsi")
    if dsf is None or names is None:
        raise FileNotFoundError("CRSP daily file / names missing under data/raw/crsp - run `crowdrl extract` first")
    P = daily_panels(dsf, names, delist)
    ret, prc, me, dvol = P["ret"], P["prc"], P["me"], P["dollar_vol"]
    if "openprc" in P:
        with np.errstate(divide="ignore", invalid="ignore"):
            ret_oc = (prc / P["openprc"] - 1.0).replace([np.inf, -np.inf], np.nan)
    else:
        ret_oc = ret
    del dsf, P
    import gc

    gc.collect()
    univ = universe_mask(me, prc, ucfg.get("top_n", 3000), ucfg.get("min_price", 5.0), ucfg.get("min_age_days", 252))
    n_all = ret.shape[1]
    # index-event strategies need the whole cross-section (ranks), so they are built before the restriction below
    from .factors.index_events import INDEX_STRATEGIES, russell_trades, sp500_trades

    want = cfg.get("factors", list(FACTOR_SPECS))
    idx_strats = {}
    if any(k.startswith("russell") for k in want):
        ic = cfg.get("index_events", {})
        rt = russell_trades(me, prc, int(ic.get("n_large", 1000)), int(ic.get("n_total", 3000)),
                            float(ic.get("band", 0.025)), int(ic.get("band_from", 2007)))
        idx_strats.update({k: v for k, v in rt.items() if not k.startswith("_")})
    if "sp500" in want:
        dsp = _read(crsp, "dsp500list")
        if dsp is not None and len(dsp):
            idx_strats["sp500"] = sp500_trades(dsp, me)
    # keep only stocks that are in the investable universe at some point in the sample (the universe itself was
    # ranked on the full cross-section above); this is what bounds memory at full scale
    in_sample = (ret.index >= start) & (ret.index <= end)
    keep = univ.columns[univ.loc[in_sample].any(axis=0).values]
    ret = ret[keep]
    prc, me, dvol = (x[keep].astype(np.float32) for x in (prc, me, dvol))
    ret_oc = ret_oc[keep].astype(np.float32) if ret_oc is not ret else ret
    univ = univ[keep]
    for v in idx_strats.values():
        v["trade"] = v["trade"].reindex(columns=keep)
    gc.collect()
    log(f"panels: {ret.shape[0]} days x {len(keep)} permnos ever in the universe (of {n_all}); mean universe size "
        f"{univ.loc[in_sample].sum(1).mean():.0f}  [{lap()}]")

    # ---------------- signals (known after close t -> used from t+1)
    sig = {"momentum": momentum_signal(ret), "reversal": reversal_signal(ret)}
    if dsi is not None:
        mkt = dsi.set_index("date")["vwretd"].reindex(ret.index)
        sig["low_risk"] = low_risk_signal(ret, mkt)
    comp = raw / "compustat"
    funda, ccm = _read(comp, "funda"), _read(comp, "ccm")
    if funda is not None and ccm is not None:
        fa = gvkey_to_permno(book_equity(funda), ccm)
        be = accounting_panel(fa, "be", ret.index, ret.columns)
        sig["value"] = be / me.shift(1)
        sig["profitability"] = accounting_panel(fa, "op", ret.index, ret.columns)
        sig["investment"] = accounting_panel(fa, "inv", ret.index, ret.columns)
    factors = {}
    for k in cfg.get("factors", list(FACTOR_SPECS)):
        if k in INDEX_STRATEGIES:
            if k not in idx_strats:
                log(f"factor {k}: inputs missing - skipped")
                continue
            factors[k] = idx_strats[k]
            log(f"factor {k} (index event, trades at the close of the effective day): "
                f"{int(factors[k]['formation'].sum())} event dates  [{lap()}]")
            continue
        if k not in sig:
            log(f"factor {k}: inputs missing - skipped")
            continue
        spec = FACTOR_SPECS[k]
        factors[k] = build_factor(sig[k].shift(1), ret, univ, spec["formation"], spec["sign"])
        log(f"factor {k}: {int(factors[k]['formation'].sum())} formation dates  [{lap()}]")

    return {"ret": ret, "prc": prc, "me": me, "dvol": dvol, "ret_oc": ret_oc, "univ": univ, "sig": sig,
            "factors": factors, "names": names, "start": start, "end": end}


def anchors_13f(cfg, raw: Path, factors: dict, names, cols, prc, me, univ, start, end, log=lambda *a: None,
                lap=lambda: ""):
    """Quarterly capital readings per strategy from 13F institutional holdings (size-controlled long-leg
    regression, crowd.pipeline.quarterly_13f_anchor).  Returns (anchors DataFrame or None, n quarters)."""
    s_lo = start - pd.Timedelta(days=200)

    def _s34_reduce(x):
        x = x[(x["rdate"] >= s_lo) & (x["rdate"] <= end)]
        return x.groupby(["rdate", "cusip"], as_index=False)["shares"].sum()

    if not len(factors):
        return None, 0
    log("13F: totalling manager holdings per security and quarter (one file at a time) ...")
    agg = _read(raw / "tfn", "s34", columns=["rdate", "cusip", "shares"], reduce=_s34_reduce)
    if agg is None:
        return None, 0
    agg = agg.groupby(["rdate", "cusip"], as_index=False)["shares"].sum()
    s = cusip_to_permno(agg, names, "rdate")
    log(f"13F: {len(agg):,} security-quarters, {len(s):,} linked to CRSP "
        f"({s.attrs.get('unmatched', 0):,} not in CRSP: ETFs, ADRs, etc.)")
    s = s[s["permno"].isin(cols)].copy()
    s["permno"] = s["permno"].astype("int64")
    # price on (or just before) each report date: only the quarter-end rows of the price panel are needed
    rd = pd.DatetimeIndex(sorted(s["rdate"].unique()))
    px = prc.reindex(index=prc.index.union(rd)).ffill().reindex(rd)
    s["prc"] = px.to_numpy()[rd.get_indexer(s["rdate"]), px.columns.get_indexer(s["permno"])]
    s["dollars"] = s["shares"] * s["prc"] / 1e6
    inst = s.groupby(["rdate", "permno"])["dollars"].sum().unstack()
    held_q = {k: f["held"].reindex(index=inst.index, method="ffill") for k, f in factors.items()
              if f.get("held") is not None}             # passive index money is not in the 13F channel
    avail = pd.Series(inst.index + pd.Timedelta(days=45), index=inst.index)
    size_q = me.reindex(index=inst.index, method="ffill").reindex(columns=inst.columns)
    univ_q = univ.reindex(index=inst.index, method="ffill").reindex(columns=inst.columns)
    a_info = {}
    anchors = quarterly_13f_anchor(inst, held_q, avail, ridge=float(cfg.get("ridge", 0.0)), size=size_q,
                                   universe=univ_q, info=a_info)
    log(f"13F anchors: {len(anchors)} of {len(inst)} quarters"
        + (f"; skipped: {a_info['skip_reasons']}" if a_info.get("skip_reasons") else "") + f"  [{lap()}]")
    return anchors, len(inst)


def build_features(cfg: dict, raw: Path, out: Path, verbose: bool = True, robustness: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(*a, flush=True) if verbose else None
    import time

    _t = [time.time()]

    def _lap():
        dt = time.time() - _t[0]
        _t[0] = time.time()
        return f"{dt:.0f}s, peak memory {_peak_gb():.1f} GB"

    M = market_panels(cfg, raw, log, _lap)
    ret, prc, me, dvol, ret_oc, univ = M["ret"], M["prc"], M["me"], M["dvol"], M["ret_oc"], M["univ"]
    sig, factors, names, start, end = M["sig"], M["factors"], M["names"], M["start"], M["end"]

    # restrict to sample
    keep = (ret.index >= start) & (ret.index <= end)
    dates = ret.index[keep]
    cols = ret.columns
    V = median_dollar_volume(dvol).loc[dates]
    sigma = ewma_vol(ret).loc[dates]

    # ---------------- order imbalance (Intraday Indicators)
    if not (raw / "taq_iid").exists():
        raise FileNotFoundError("data/raw/taq_iid missing - configure taq_iid in configs/wrds.yaml and extract")
    scale = float(cfg.get("taq_iid", {}).get("dollar_scale", 1e-6))
    primary = cfg.get("oi_measure", "oi_dollar")
    oi = _load_oi(raw, dates, cols, primary, scale)
    if oi is None:
        raise KeyError(f"column {primary} not found in data/raw/taq_iid - re-extract with `crowdrl extract --only taq --force`")
    log(f"order imbalance: {int(oi.notna().values.sum()):,} stock-days with data  [{_lap()}]")
    log("fund flow pressure (CRSP mutual funds) ...")

    # ---------------- forced mutual-fund flow pressure
    fip = None
    mf = raw / "mf"
    if (mf / "tna.parquet").exists():
        tna = _rp(mf / "tna.parquet").rename(columns={"crsp_fundno": "fund", "caldt": "date",
                                                                   "mtna": "tna", "mret": "ret"})
        hdr = _rp(mf / "fund_hdr.parquet")
        passive = set(hdr.loc[(hdr["index_fund_flag"].fillna("").astype(str).str.len() > 0) |
                              (hdr["et_flag"].fillna("").astype(str).str.len() > 0), "crsp_fundno"])
        fl = fund_flows(tna)
        fl = fl[~fl["fund"].isin(passive)]
        pm = _rp(mf / "portnomap.parquet")
        h_lo = start - pd.Timedelta(days=400)
        colset = set(cols)

        def _hold_reduce(x):
            x = x[x["permno"].isin(colset) & (x["report_dt"] >= h_lo) & (x["report_dt"] <= end)]
            return pd.DataFrame({"fund": x["crsp_portno"].to_numpy(), "date_available": x["date_available"].to_numpy(),
                                 "permno": x["permno"].to_numpy(),
                                 "dollars": (x["market_val"].to_numpy(np.float64) / 1e6).astype(np.float32)})

        # Holdings are per portfolio (crsp_portno); flows/TNA are per share class (crsp_fundno).
        # Aggregate share-class flows and TNA to the portfolio, so FIP = sum_p dollars_ip / TNA_p * flow_p.
        pm = pm.assign(begdt=pd.to_datetime(pm["begdt"]),
                       enddt=pd.to_datetime(pm["enddt"]).fillna(pd.Timestamp("2099-12-31")))
        fp = fl.merge(pm, left_on="fund", right_on="crsp_fundno")
        fp = fp[(fp["date"] >= fp["begdt"]) & (fp["date"] <= fp["enddt"])].dropna(subset=["flow", "tna"])
        fp = fp.groupby(["crsp_portno", "date"], as_index=False)[["flow", "tna"]].sum()
        fp = fp.rename(columns={"crsp_portno": "fund"})
        fp = fp[(fp["date"] >= h_lo) & (fp["date"] <= end)]
        if (mf / "holdings").exists() and len(fp):
            log(f"  {len(fp):,} portfolio-month flows; matching holdings one year at a time ...")
            months, F, n_rows = _fip_by_year(mf / "holdings", fp, cols, _hold_reduce, float(cfg.get("psi", 0.5)), log)
            fip = _fip_daily(months, F, dates, cols)
            log(f"FIP: {fp['fund'].nunique():,} active portfolios, {n_rows:,} holdings rows; non-zero stock-days "
                f"{int((fip != 0).sum()):,}  [{_lap()}]")

    # ---------------- 13F anchors
    anchors, anchor_quarters = anchors_13f(cfg, raw, factors, names, cols, prc, me, univ, start, end, log, _lap)
    if anchors is not None and len(anchors):
        anchors.to_parquet(out / "anchors_13f.parquet")

    # ---------------- execution profile (estimated on the first third, then frozen)
    names_f = list(factors)
    trade = {k: f["trade"] for k, f in factors.items()}        # full-index panels, read in place by the filter
    held = {k: f["held"] for k, f in factors.items()}
    n0 = len(dates) // 3
    if "momentum" in factors:
        omega = estimate_profile(oi.values[:n0], trade["momentum"].reindex(index=dates[:n0]).to_numpy(),
                                 factors["momentum"]["formation"].reindex(dates).fillna(False).values[:n0])
    else:
        omega = default_profile()
    log(f"execution profile omega = {np.round(omega, 3).tolist()}")
    # FIP partial-scaling psi, estimated (not assumed) on the same first third as omega: how much of the
    # flow-induced pressure shows up in signed order flow.  Scales FIP's share of the crowd forecast only.
    fip_est = {"psi_config": float(cfg.get("psi", 0.5))}
    fip_scale = 1.0
    if fip is not None:
        b, t_b = _estimate_fip_scale(oi.values[:n0], fip[:n0], V.values[:n0],
                                     univ.reindex(index=dates[:n0], columns=cols).fillna(False).to_numpy(bool))
        fip_scale = float(np.clip(b, 0.0, 1.0 / fip_est["psi_config"])) if np.isfinite(b) else 0.0
        fip_est.update({"slope_on_fip": b, "t": t_b, "psi_estimated": fip_scale * fip_est["psi_config"]})
        log(f"FIP partial scaling psi estimated on the first third: {fip_est['psi_estimated']:.3f} "
            f"(slope {_f(b, '.3f')}, t {_f(t_b)}; configured prior {fip_est['psi_config']})")
    calendar = [k for k in names_f if factors[k].get("calendar")]
    Om = np.vstack([np.eye(len(omega))[0] if k in calendar else omega for k in names_f])
    if calendar:
        log(f"index-event strategies {calendar}: executed at the close of the effective day")
    # prior capital ($M) from the config sets the filter's starting point AND the scale of its uncertainty;
    # 13F anchors enter only as measurements (never as the starting value)
    kappa0 = np.array([cfg.get("kappa0", {}).get(k, 1000.0) for k in names_f], float)
    log(f"crowd filter over {len(dates)} days ...")
    size = me.shift(1).reindex(index=dates, columns=cols)
    qhat_mm = np.lib.format.open_memmap(out / "q_hat.npy", mode="w+", dtype=np.float32, shape=(len(dates), 5, len(cols)))
    res = run_crowd_filter(trade, held, oi, V, Om, kappa0, fip=fip, anchors=anchors, progress=verbose, size=size,
                           universe=univ.reindex(index=dates, columns=cols), qhat_out=qhat_mm, fip_scale=fip_scale)
    qhat_mm.flush()
    log(f"crowd filter done; measurement-noise scale {res['r_scale'].iloc[-1]:.2f}  [{_lap()}]")
    if res["skip_reasons"]:
        sk = dict(res["skip_reasons"])
        no_oi = sk.pop("no usable rows", 0)
        if no_oi:
            log(f"{no_oi} days without order-imbalance data were skipped (e.g. before millisecond Daily TAQ, "
                f"which starts in September 2003)")
        if sk:
            log(f"daily regressions skipped: {sk}")
        for ex in [e for e in res["skip_examples"] if e["reason"] != "no usable rows"]:
            log(f"  e.g. {ex['date']}: {ex['reason']} (rows {ex['rows']}, condition {ex['cond']}) "
                f"column scales {ex['col_norms']}")
    diag, issues = _diagnostics(res, factors, dates, names_f, kappa0, anchors, anchor_quarters)
    for msg in issues:
        log("WARNING:", msg)

    # ---------------- write features
    res["kappa_mean"].to_parquet(out / "kappa_mean.parquet")
    res["kappa_var"].to_parquet(out / "kappa_var.parquet")
    res["p_unwind"].to_frame("p_unwind").to_parquet(out / "p_unwind.parquet")
    res["readings"].set_index("date").to_parquet(out / "kappa_readings.parquet")
    res["r_scale"].to_frame("r_scale").to_parquet(out / "noise_scale.parquet")
    qh0 = pd.DataFrame(np.asarray(res["q_hat"][:, 0]), index=dates, columns=cols)
    qh0.to_parquet(out / "q_hat_h0.parquet")                 # q_hat.npy (all horizons) was written as it ran
    for k in names_f:
        trade[k].reindex(index=dates, fill_value=0.0).to_parquet(out / f"trade_{k}.parquet")
    V.to_parquet(out / "adv.parquet")
    sigma.to_parquet(out / "sigma.parquet")
    oi.to_parquet(out / "oi.parquet")

    log(f"features written to {out}  [{_lap()}]")
    # ---------------- Gate A: co-impact test
    split = dates[int(len(dates) * float(cfg.get("gate_a_split", 0.6)))]
    gate = {}
    univ_s = univ.reindex(index=dates, columns=cols)
    ret_s = ret_oc.reindex(index=dates, columns=cols)
    for tr in ["linear", "sqrt"]:
        gate[tr] = gate_a_panels(ret_s, oi, qh0, V, split, controls={"vol": sigma}, rows=univ_s, transform=tr)
        gate[tr]["valid"] = not issues
        gate[tr]["validity_issues"] = issues
        if issues:
            gate[tr]["decision"] = "NOT VALID: crowd estimates failed the checks above - not a finding either way"
        log(f"Gate A ({tr}):", gate[tr]["decision"], "| OOS b2 =", round(gate[tr]["out_of_sample"]["q_v"]["coef"], 6),
            "t =", round(gate[tr]["out_of_sample"]["q_v"]["t"], 2))
    (out / "gate_a.json").write_text(json.dumps(gate, indent=1, default=str))
    log(f"Gate A done  [{_lap()}]")

    # ---------------- Gate A by crowd component: where does the forecastable crowd come from?
    if calendar:
        q_idx = np.zeros((len(dates), len(cols)), np.float32)
        for k in calendar:                          # same forecast the filter made: max(kappa_t, 0) * d_t, day 0 only
            kap = np.maximum(res["kappa_mean"][k].to_numpy(), 0.0)
            tr = trade[k]
            for j, t in enumerate(dates.get_indexer(tr.index)):
                if t >= 0:
                    q_idx[t] += np.float32(kap[t]) * np.nan_to_num(tr.iloc[j].to_numpy(np.float32))
        q_idx = pd.DataFrame(q_idx, index=dates, columns=cols)
        parts = {"index_events": q_idx, "factors_and_fip": qh0 - q_idx}
        comps = {}
        for part, qp in parts.items():
            comps[part] = {}
            for tr in ["linear", "sqrt"]:
                g = gate_a_panels(ret_s, oi, qp, V, split, controls={"vol": sigma}, rows=univ_s, transform=tr)
                comps[part][tr] = g
                log(f"Gate A ({tr}) on the {part.replace('_', ' ')} part of the crowd forecast: "
                    f"OOS t = {_f(g['out_of_sample']['q_v']['t'])} ({'passes' if g['gate_A_passed'] else 'fails'})")
        comps["strategies"] = {"index_events": calendar, "factors_and_fip": [k for k in names_f if k not in calendar] + ["FIP"]}
        (out / "gate_a_components.json").write_text(json.dumps(_finite(comps), indent=1, default=str))
        del q_idx, parts
        log(f"Gate A components done  [{_lap()}]")

    # ---------------- event-time diagnostic (real vs placebo formation dates)
    from .crowd.event_time import event_time

    formation = {k: f["formation"] for k, f in factors.items()}
    univ_np = univ_s.fillna(False).to_numpy(bool)
    V_np = V.to_numpy(np.float64)
    et = event_time(oi.to_numpy(np.float64), V_np, univ_np, trade, formation, dates)
    (out / "event_time.json").write_text(json.dumps(_finite({"measure": primary, "factors": et}), indent=1))
    _log_event_time(log, primary, et)

    # ---------------- robustness: the same crowd filter, Gate A and event study on other imbalance measures
    robust = {primary: _robust_row(gate, issues, res, et)}
    for meas in cfg.get("robustness_measures", ["oi_dollar_inst", "oi_dollar_wrds"]) if robustness else []:
        if meas == primary:
            continue
        oi_m = _load_oi(raw, dates, cols, meas, scale)
        if oi_m is None:
            log(f"robustness: {meas} not in the extracted Intraday Indicators - skipped")
            continue
        log(f"robustness: {meas} ({int(oi_m.notna().values.sum()):,} stock-days) - crowd filter, Gate A, event study ...")
        qtmp = np.lib.format.open_memmap(out / f"_q_hat_{meas}.npy", mode="w+", dtype=np.float32,
                                         shape=(len(dates), 5, len(cols)))
        res_m = run_crowd_filter(trade, held, oi_m, V, Om, kappa0, fip=fip, anchors=anchors, progress=False,
                                 size=size, universe=univ.reindex(index=dates, columns=cols), qhat_out=qtmp,
                                 fip_scale=fip_scale)
        _, issues_m = _diagnostics(res_m, factors, dates, names_f, kappa0, anchors, anchor_quarters)
        qh0_m = pd.DataFrame(np.asarray(res_m["q_hat"][:, 0]), index=dates, columns=cols)
        gate_m = {tr: gate_a_panels(ret_s, oi_m, qh0_m, V, split, controls={"vol": sigma}, rows=univ_s, transform=tr)
                  for tr in ["linear", "sqrt"]}
        et_m = event_time(oi_m.to_numpy(np.float64), V_np, univ_np, trade, formation, dates)
        robust[meas] = _robust_row(gate_m, issues_m, res_m, et_m)
        del qtmp, res_m, qh0_m
        (out / f"_q_hat_{meas}.npy").unlink(missing_ok=True)
        for tr in ["linear", "sqrt"]:
            g = robust[meas]["gate_a"][tr]
            log(f"  Gate A ({tr}) on {meas}: t = {_f(g['t'])} ({'passes' if g['passed'] else 'fails'}"
                f"{'' if robust[meas]['valid'] else ', crowd estimates NOT VALID'})")
        _log_event_time(log, meas, et_m)
        del oi_m
    (out / "robustness.json").write_text(json.dumps(_finite(robust), indent=1))
    log(f"robustness done  [{_lap()}]")
    meta = {"factors": names_f, "omega": omega.tolist(), "calendar_strategies": calendar, "fip_psi": fip_est,
            "n_days": len(dates),
            "n_permnos": len(cols),
            "kappa_prior": dict(zip(names_f, kappa0.tolist())), **diag, "valid": not issues, "validity_issues": issues}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return {"gate_a": gate, "meta": meta}


def _load_oi(raw: Path, dates, cols, column: str, scale: float):
    """(dates x cols) order-imbalance panel from the Intraday Indicators files, filled file by file.
    Returns None when the column was not extracted."""
    import pyarrow.parquet as pq

    files = sorted((raw / "taq_iid").rglob("*.parquet"))
    if not any(column in pq.ParquetFile(f).schema_arrow.names for f in files):
        return None
    arr = np.full((len(dates), len(cols)), np.nan)

    def red(x):
        if "permno" not in x.columns:
            raise KeyError("taq_iid must carry permno (map it in configs/wrds.yaml or link symbols first)")
        if column not in x.columns:
            return x.iloc[:0]
        ti = dates.get_indexer(pd.to_datetime(x["date"]))
        ci = cols.get_indexer(x["permno"])
        ok = (ti >= 0) & (ci >= 0)
        arr[ti[ok], ci[ok]] = x[column].to_numpy(np.float64, na_value=np.nan)[ok]
        return x.iloc[:0]

    _read(raw, "taq_iid", columns=["date", "permno", column], reduce=red)
    return pd.DataFrame(arr * scale, index=dates, columns=cols)


def _estimate_fip_scale(oi: np.ndarray, fip: np.ndarray, V: np.ndarray, rows: np.ndarray):
    """Slope of order imbalance on the FIP forecast: WLS (1/V^2, V capped at the 1st percentile), both demeaned
    within each day (removes market-wide flow), pooled over days; date-clustered t-statistic."""
    sxx_t, sxy_t, sxx, sxy = [], [], 0.0, 0.0
    for t in range(oi.shape[0]):
        m = rows[t] & np.isfinite(oi[t]) & np.isfinite(fip[t]) & np.isfinite(V[t]) & (V[t] > 0)
        if m.sum() < 20:
            continue
        v = np.maximum(V[t][m], np.percentile(V[t][m], 1))
        w = 1.0 / v ** 2
        x, y = fip[t][m].astype(np.float64), oi[t][m]
        x = x - (w * x).sum() / w.sum()
        y = y - (w * y).sum() / w.sum()
        a, c = (w * x * x).sum(), (w * x * y).sum()
        sxx_t.append(a); sxy_t.append(c)
        sxx += a; sxy += c
    if sxx <= 0:
        return np.nan, np.nan
    b = sxy / sxx
    g = np.array(sxy_t) - b * np.array(sxx_t)            # per-day score
    se = np.sqrt((g ** 2).sum()) / sxx
    return float(b), float(b / se) if se > 0 else np.nan


def _finite(o):
    """JSON-safe copy: NaN/inf -> null, numpy scalars -> python."""
    if isinstance(o, dict):
        return {str(k): _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def _robust_row(gate: dict, issues: list, res: dict, et: dict) -> dict:
    g = {tr: {"coef": v["out_of_sample"]["q_v"]["coef"], "se": v["out_of_sample"]["q_v"]["se"],
              "t": v["out_of_sample"]["q_v"]["t"], "passed": bool(v["gate_A_passed"]) and not issues}
         for tr, v in gate.items()}
    return {"valid": not issues, "issues": issues, "gate_a": g,
            "kappa_last": {k: float(res["kappa_mean"][k].iloc[-1]) for k in res["kappa_mean"].columns},
            "event_window": {k: {"real": v["real"].get("window"), "placebo": v["placebo"].get("window")} for k, v in et.items()}}


def _f(x, spec=".2f"):
    return "n/a" if x is None or not np.isfinite(x) else format(x, spec)


def _log_event_time(log, measure: str, et: dict):
    for k, v in et.items():
        r, p = v["real"].get("window"), v["placebo"].get("window")
        if r and p:
            log(f"  event study [{measure}] {k}: implied capital days 0-4 after formation = {_f(r['mean'], ',.0f')} "
                f"(t {_f(r['t'])}, {v['real']['n_events']} events) vs placebo {_f(p['mean'], ',.0f')} (t {_f(p['t'])})")


def _diagnostics(res, factors, dates, names_f, kappa0, anchors, anchor_quarters: int = 0, min_formations: int = 8):
    """Checks that decide whether the crowd estimates (and therefore Gate A) can be interpreted."""
    k = res["kappa_mean"]
    by_day = [z for z in res["innovations_by_day"] if len(z)]
    late = np.concatenate(by_day[len(by_day) // 2:]) if by_day else np.zeros(0)
    diag = {
        "formations_in_sample": {n: int(factors[n]["formation"].reindex(dates).fillna(False).sum()) for n in names_f},
        "kappa_last": {n: round(float(k[n].iloc[-1]), 1) for n in names_f},
        # negative beyond two posterior s.d. (a strategy with ~zero capital legitimately hovers around 0)
        "kappa_share_days_significantly_negative": {
            n: round(float((k[n] < -2 * np.sqrt(res["kappa_var"][n].clip(lower=0))).mean()), 3) for n in names_f},
        "kappa_max_abs_over_prior": {n: round(float(k[n].abs().max() / max(kappa0[i], 1e-9)), 2) for i, n in enumerate(names_f)},
        "daily_readings": {n: int(res["readings"][f"beta_{n}"].notna().sum()) for n in names_f},
        "days_with_trade_vector_active": res["active_days"],
        "daily_regressions_skipped": res["skip_reasons"],
        "posterior_sd_over_prior_sd": {n: round(float(np.sqrt(max(res["kappa_var"][n].iloc[-1], 0)) / (0.5 * kappa0[i])), 3)
                                       for i, n in enumerate(names_f)},
        "quarters_13f": int(anchor_quarters),
        "anchors_13f": int(len(anchors)) if anchors is not None else 0,
        "measurement_noise_scale": round(float(res["r_scale"].iloc[-1]), 3),
        "filter_innovation_var": round(float(np.var(late)), 3) if len(late) else None,
    }
    issues = []
    for n, c in diag["formations_in_sample"].items():
        if c < min_formations:
            issues.append(f"{n}: only {c} formation dates in the sample (need >= {min_formations}); its capital is not "
                          f"identified - use a longer sample or drop it from `factors`")
    for n, v in diag["kappa_share_days_significantly_negative"].items():
        if v > 0.05:
            issues.append(f"{n}: filtered capital significantly negative (beyond 2 s.d.) on {v:.0%} of days - "
                          f"the crowd regressions are misspecified for this factor")
    for n, v in diag["kappa_max_abs_over_prior"].items():
        if v > 50:
            issues.append(f"{n}: filtered capital reached {v:.0f}x its prior - estimates are not credible")
    for n in names_f:
        act, got = diag["days_with_trade_vector_active"][n], diag["daily_readings"][n]
        if act >= 10 and got < 0.5 * act:
            issues.append(f"{n}: crowd readings on only {got} of {act} days when its trades were active "
                          f"(see 'daily regressions skipped' above)")
        if diag["formations_in_sample"][n] >= min_formations and diag["posterior_sd_over_prior_sd"][n] > 0.9:
            issues.append(f"{n}: the data barely moved its capital estimate (posterior uncertainty "
                          f"{diag['posterior_sd_over_prior_sd'][n]:.0%} of the prior's) - not identified")
    if anchor_quarters and diag["anchors_13f"] == 0:
        issues.append(f"13F: none of {anchor_quarters} quarters produced a capital reading (see the 13F line above)")
    iv = diag["filter_innovation_var"]
    if iv is not None and not (0.5 <= iv <= 2.0):
        issues.append(f"filter innovation variance {iv:.2f} outside 0.5-2.0 (filter miscalibrated)")
    return diag, issues


def _fip_by_year(hold_dir: Path, flows: pd.DataFrame, cols, reduce, psi: float, log=lambda *a: None):
    """FIP month x stock matrix, streaming holdings so only ~two years are ever in memory.

    The flows of month m use each fund's latest holdings snapshot available by m (as-of), which lies in the
    same or the previous year's holdings file (report date + filing lag), so year y needs files y-1 and y.
    Falls back to reading everything when the files are not partitioned by year.
    """
    import re

    from .crowd.fund_flow_pressure import fip_matrix

    by_year: dict = {}
    for f in sorted(hold_dir.rglob("*.parquet")):
        m = re.search(r"year=(\d{4})", str(f))
        by_year.setdefault(int(m.group(1)) if m else None, []).append(f)
    cols_ = ["crsp_portno", "report_dt", "date_available", "permno", "market_val"]

    def load(files):
        parts = [reduce(x) for x in (_rp(f, cols_) for f in files) if len(x)]
        parts = [x for x in parts if len(x)]
        if parts:
            return pd.concat(parts, ignore_index=True)
        return pd.DataFrame({"fund": np.array([], np.int64), "date_available": np.array([], "datetime64[ns]"),
                             "permno": np.array([], np.int64), "dollars": np.array([], np.float32)})

    if None in by_year:                                   # unknown layout: everything at once
        h = load([f for fs in by_year.values() for f in fs])
        months, F = fip_matrix(h, flows, cols, psi=psi)
        return months, F, len(h)
    cache: dict = {}
    months_l, F_l, n_rows = [], [], 0
    years = sorted(set(pd.DatetimeIndex(flows["date"]).year))
    for y in years:
        for old in [k for k in cache if k < y - 1]:
            del cache[old]
        for yy in (y - 1, y):
            if yy not in cache:
                cache[yy] = load(by_year.get(yy, []))
                n_rows += len(cache[yy])
        h = pd.concat([cache[y - 1], cache[y]], ignore_index=True)
        fl_y = flows[pd.DatetimeIndex(flows["date"]).year == y]
        mths, F = fip_matrix(h, fl_y, cols, psi=psi)
        del h
        months_l.append(mths)
        F_l.append(F)
        log(f"    {y}: {len(fl_y):,} flows")
    if not months_l:
        return pd.PeriodIndex([], freq="M"), np.zeros((0, len(cols))), 0
    months = pd.PeriodIndex.from_ordinals(np.concatenate([m.asi8 for m in months_l]), freq="M")
    return months, np.vstack(F_l), n_rows


def _fip_daily(months, F, dates, cols) -> np.ndarray:
    """Daily FIP forecast (T, N) float32: flows of month m are known at its end, so FIP_m is spread evenly over
    the trading days of month m+1."""
    out = np.zeros((len(dates), len(cols)), np.float32)
    if not len(months):
        return out
    per = pd.DatetimeIndex(dates).to_period("M")
    src = months.get_indexer(per - 1)                       # flows of the previous month
    ndays = pd.Series(1, index=per).groupby(level=0).transform("sum").to_numpy()
    ok = src >= 0
    out[ok] = (F[src[ok]] / ndays[ok, None]).astype(np.float32)
    return out
