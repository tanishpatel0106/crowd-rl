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
from .impact.coimpact_test import build_panel, gate_a
from .wrds_io.links import cusip_to_permno, gvkey_to_permno


def _rp(path) -> pd.DataFrame:
    """read_parquet + convert Decimal columns (files written by earlier extractor versions) to float."""
    from .wrds_io.plan import decimals_to_float

    return decimals_to_float(pd.read_parquet(path))


def _read(root: Path, name: str) -> pd.DataFrame | None:
    p = root / name
    if not p.exists():
        return None
    files = sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    frames = [x for x in (_rp(f) for f in files) if len(x)]
    return pd.concat(frames, ignore_index=True) if frames else None


def market_panels(cfg: dict, raw: Path, log=lambda *a: None, lap=lambda: "") -> dict:
    """CRSP/Compustat panels, investable universe, signals and canonical factor portfolios (shared by
    build-features, calibrate and replay so all three use identical data and signals)."""
    log("loading CRSP ...")
    start, end = pd.Timestamp(cfg["sample"]["start"]), pd.Timestamp(cfg["sample"]["end"])
    ucfg = cfg.get("universe", {})
    crsp = raw / "crsp"
    dsf = _read(crsp, "dsf")
    names = _read(crsp, "dsenames")
    delist = _read(crsp, "dsedelist")
    dsi = _read(crsp, "dsi")
    if dsf is None or names is None:
        raise FileNotFoundError("CRSP daily file / names missing under data/raw/crsp - run `crowdrl extract` first")
    dsf = dsf[(dsf["date"] >= start - pd.Timedelta(days=500)) & (dsf["date"] <= end)]
    P = daily_panels(dsf, names, delist)
    ret, prc, me, dvol = P["ret"], P["prc"], P["me"], P["dollar_vol"]
    if "openprc" in dsf.columns:
        op = dsf.assign(openprc=dsf["openprc"].abs()).pivot_table(index="date", columns="permno", values="openprc")
        ret_oc = (prc / op.reindex_like(prc) - 1.0)
    else:
        ret_oc = ret
    univ = universe_mask(me, prc, ucfg.get("top_n", 3000), ucfg.get("min_price", 5.0), ucfg.get("min_age_days", 252))
    log(f"panels: {ret.shape[0]} days x {ret.shape[1]} permnos; mean universe size {univ.sum(1).mean():.0f}  [{lap()}]")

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
        if k not in sig:
            log(f"factor {k}: inputs missing - skipped")
            continue
        spec = FACTOR_SPECS[k]
        factors[k] = build_factor(sig[k].shift(1), ret, univ, spec["formation"], spec["sign"])
        log(f"factor {k}: {int(factors[k]['formation'].sum())} formation dates  [{lap()}]")

    return {"ret": ret, "prc": prc, "me": me, "dvol": dvol, "ret_oc": ret_oc, "univ": univ, "sig": sig,
            "factors": factors, "names": names, "start": start, "end": end}


def build_features(cfg: dict, raw: Path, out: Path, verbose: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(*a, flush=True) if verbose else None
    import time

    _t = [time.time()]

    def _lap():
        dt = time.time() - _t[0]
        _t[0] = time.time()
        return f"{dt:.0f}s"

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
    iid = _read(raw, "taq_iid")
    if iid is None:
        raise FileNotFoundError("data/raw/taq_iid missing - configure taq_iid in configs/wrds.yaml and extract")
    if "permno" not in iid.columns:
        raise KeyError("taq_iid must carry permno (map it in configs/wrds.yaml or link symbols first)")
    oi = iid.pivot_table(index="date", columns="permno", values="oi_dollar").reindex(index=dates, columns=cols)
    oi = oi * float(cfg.get("taq_iid", {}).get("dollar_scale", 1e-6))     # -> $M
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
        hold = _read(mf, "holdings")
        pm = _rp(mf / "portnomap.parquet")
        if hold is not None:
            # Holdings are per portfolio (crsp_portno); flows/TNA are per share class (crsp_fundno).
            # Aggregate share-class flows and TNA to the portfolio, so FIP = sum_p dollars_ip / TNA_p * flow_p.
            pm = pm.assign(begdt=pd.to_datetime(pm["begdt"]),
                           enddt=pd.to_datetime(pm["enddt"]).fillna(pd.Timestamp("2099-12-31")))
            fp = fl.merge(pm, left_on="fund", right_on="crsp_fundno")
            fp = fp[(fp["date"] >= fp["begdt"]) & (fp["date"] <= fp["enddt"])].dropna(subset=["flow", "tna"])
            fp = fp.groupby(["crsp_portno", "date"], as_index=False)[["flow", "tna"]].sum()
            fp = fp.rename(columns={"crsp_portno": "fund"})
            h = hold[hold["permno"].isin(cols)].rename(columns={"crsp_portno": "fund"})
            h = h[(h["report_dt"] >= start - pd.Timedelta(days=400)) & (h["report_dt"] <= end)]
            h = h.assign(dollars=h["market_val"] / 1e6)
            fip = _fip_daily(h, fp, dates, cols, psi=float(cfg.get("psi", 0.5)))
            log(f"FIP: {fp['fund'].nunique():,} active portfolios; non-zero stock-days "
                f"{(fip.fillna(0) != 0).values.sum():,}  [{_lap()}]")

    # ---------------- 13F anchors
    anchors = None
    anchor_quarters = 0
    s34 = _read(raw / "tfn", "s34")
    if s34 is not None and len(factors):
        s34 = s34[(s34["rdate"] >= start - pd.Timedelta(days=200)) & (s34["rdate"] <= end)]
        log(f"13F: {len(s34):,} manager holdings in window; totalling per security and quarter ...")
        agg = s34.groupby(["rdate", "cusip"], as_index=False)["shares"].sum()
        s = cusip_to_permno(agg, names, "rdate")
        log(f"13F: {len(agg):,} security-quarters, {len(s):,} linked to CRSP "
            f"({s.attrs.get('unmatched', 0):,} not in CRSP: ETFs, ADRs, etc.)")
        s = s[s["permno"].isin(cols)].copy()
        s["permno"] = s["permno"].astype("int64")
        pr = prc.stack().rename("prc").reset_index()
        pr["permno"] = pr["permno"].astype("int64")
        s = pd.merge_asof(s.sort_values("rdate"), pr.sort_values("date"), left_on="rdate", right_on="date",
                          by="permno", direction="backward")
        s["dollars"] = s["shares"] * s["prc"] / 1e6
        inst = s.groupby(["rdate", "permno"])["dollars"].sum().unstack()
        held_q = {k: f["held"].reindex(index=inst.index, method="ffill") for k, f in factors.items()}
        avail = pd.Series(inst.index + pd.Timedelta(days=45), index=inst.index)
        size_q = me.reindex(index=inst.index, method="ffill").reindex(columns=inst.columns)
        univ_q = univ.reindex(index=inst.index, method="ffill").reindex(columns=inst.columns)
        a_info = {}
        anchors = quarterly_13f_anchor(inst, held_q, avail, ridge=float(cfg.get("ridge", 0.0)), size=size_q,
                                       universe=univ_q, info=a_info)
        log(f"13F anchors: {len(anchors)} of {len(inst)} quarters"
            + (f"; skipped: {a_info['skip_reasons']}" if a_info.get("skip_reasons") else "") + f"  [{_lap()}]")
        anchor_quarters = len(inst)

    # ---------------- execution profile (estimated on the first third, then frozen)
    names_f = list(factors)
    trade = {k: f["trade"].reindex(index=dates) for k, f in factors.items()}
    held = {k: f["held"].reindex(index=dates) for k, f in factors.items()}
    n0 = len(dates) // 3
    if "momentum" in factors:
        omega = estimate_profile(oi.values[:n0], trade["momentum"].values[:n0],
                                 factors["momentum"]["formation"].reindex(dates).fillna(False).values[:n0])
    else:
        omega = default_profile()
    log(f"execution profile omega = {np.round(omega, 3).tolist()}")
    # prior capital ($M) from the config sets the filter's starting point AND the scale of its uncertainty;
    # 13F anchors enter only as measurements (never as the starting value)
    kappa0 = np.array([cfg.get("kappa0", {}).get(k, 1000.0) for k in names_f], float)
    log(f"crowd filter over {len(dates)} days ...")
    size = me.shift(1).reindex(index=dates, columns=cols)
    res = run_crowd_filter(trade, held, oi, V, omega, kappa0, fip=fip, anchors=anchors, progress=verbose, size=size,
                           universe=univ.reindex(index=dates, columns=cols))
    log(f"crowd filter done; measurement-noise scale {res['r_scale'].iloc[-1]:.2f}  [{_lap()}]")
    if res["skip_reasons"]:
        log(f"daily regressions skipped: {res['skip_reasons']}")
        for ex in res["skip_examples"]:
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
    qh0 = pd.DataFrame(res["q_hat"][:, 0], index=dates, columns=cols)
    qh0.to_parquet(out / "q_hat_h0.parquet")
    np.save(out / "q_hat.npy", res["q_hat"])
    for k in names_f:
        trade[k].to_parquet(out / f"trade_{k}.parquet")
    V.to_parquet(out / "adv.parquet")
    sigma.to_parquet(out / "sigma.parquet")
    oi.to_parquet(out / "oi.parquet")

    log(f"features written to {out}  [{_lap()}]")
    # ---------------- Gate A: co-impact test
    split = dates[int(len(dates) * float(cfg.get("gate_a_split", 0.6)))]
    gate = {}
    for tr in ["linear", "sqrt"]:
        panel = build_panel(ret_oc.reindex(index=dates, columns=cols), oi, qh0, V, controls={"vol": sigma}, transform=tr)
        gate[tr] = gate_a(panel, split, control_cols=["vol"])
        gate[tr]["valid"] = not issues
        gate[tr]["validity_issues"] = issues
        if issues:
            gate[tr]["decision"] = "NOT VALID: crowd estimates failed the checks above - not a finding either way"
        log(f"Gate A ({tr}):", gate[tr]["decision"], "| OOS b2 =", round(gate[tr]["out_of_sample"]["q_v"]["coef"], 6),
            "t =", round(gate[tr]["out_of_sample"]["q_v"]["t"], 2))
    (out / "gate_a.json").write_text(json.dumps(gate, indent=1, default=str))
    meta = {"factors": names_f, "omega": omega.tolist(), "n_days": len(dates), "n_permnos": len(cols),
            "kappa_prior": dict(zip(names_f, kappa0.tolist())), **diag, "valid": not issues, "validity_issues": issues}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return {"gate_a": gate, "meta": meta}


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


def _fip_daily(holdings: pd.DataFrame, flows: pd.DataFrame, dates, cols, psi: float) -> pd.DataFrame:
    """Monthly FIP from the latest available holdings, applied as a daily forecast during the NEXT month
    (flows for month m are known at its end): fip_daily = FIP_m / trading days in month m+1."""
    from .crowd.fund_flow_pressure import flow_induced_pressure

    f = flow_induced_pressure(holdings[["fund", "permno", "date_available", "dollars"]],
                              flows[["fund", "date", "tna", "flow"]], psi=psi)
    out = pd.DataFrame(0.0, index=dates, columns=cols)
    if f.empty:
        return out
    f["month"] = pd.to_datetime(f["date"]).dt.to_period("M") + 1
    per = pd.DatetimeIndex(dates).to_period("M")
    for m, g in f.groupby("month"):
        mask = per == m
        if not mask.any():
            continue
        v = g.set_index("permno")["fip"].reindex(cols).fillna(0.0).values / mask.sum()
        out.loc[mask] = v
    return out
