"""Calibrate the synthetic market to WRDS panels.

    crowdrl calibrate [--train-end 2015-12-31] [--stocks 60]

Uses only data up to `train_end` (walk-forward safe) and writes
    results/calibration.json            summary (read by the UI)
    results/calibration_universe.npz    per-stock arrays + risk model for the simulator
    configs/calibrated.yaml             training config (universe + market sections calibrated; env/train copied)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SIC_GROUPS = [(0, 1999, "resources"), (2000, 3999, "manufacturing"), (4000, 4999, "transport & utilities"),
              (5000, 5999, "trade"), (6000, 6999, "finance"), (7000, 9999, "services")]


def zscore_panel(sig: pd.DataFrame, cols) -> pd.DataFrame:
    """Cross-sectional z-score among `cols`, clipped at 3 (NaN stays NaN)."""
    x = sig.reindex(columns=cols)
    z = x.sub(x.mean(1), axis=0).div(x.std(1).replace(0, np.nan), axis=0)
    return z.clip(-3, 3)


def signal_dynamics(z: pd.DataFrame, ret: pd.DataFrame, sigma: pd.Series) -> dict:
    """Half-life from day-to-day cross-sectional correlation; loading (daily IC in sigma units) by Fama-MacBeth."""
    zv, rv = z.values, (ret / sigma).reindex_like(z).values
    rho, slopes = [], []
    for t in range(1, len(zv)):
        a, b = zv[t], zv[t - 1]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 10 and a[ok].std() > 0 and b[ok].std() > 0:
            rho.append(np.corrcoef(a[ok], b[ok])[0, 1])
        x, y = zv[t], rv[t]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 10 and (x[ok] @ x[ok]) > 0:
            xx = x[ok] - x[ok].mean()
            slopes.append(float(xx @ (y[ok] - y[ok].mean()) / (xx @ xx)))
    r = float(np.clip(np.nanmean(rho), 0.01, 0.9995)) if rho else 0.9
    s = np.array(slopes)
    return {"half_life": float(np.log(0.5) / np.log(r)), "autocorr": r,
            "loading": float(s.mean()) if len(s) else 0.0,
            "t": float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 2 and s.std() > 0 else 0.0,
            "days": int(len(s))}


def risk_model(R: np.ndarray, k: int = 5):
    """Statistical factor model: Sigma = B B' + diag(idio). Returns (Sigma, explained share)."""
    R = R - np.nanmean(R, 0)
    R = np.where(np.isfinite(R), R, 0.0)
    S = R.T @ R / max(len(R) - 1, 1)
    w, U = np.linalg.eigh(S)
    w, U = w[::-1], U[:, ::-1]
    k = int(min(k, len(w) - 1))
    B = U[:, :k] * np.sqrt(np.maximum(w[:k], 0))
    idio = np.maximum(np.diag(S) - (B * B).sum(1), 0.1 * np.diag(S))
    return B @ B.T + np.diag(idio), float(w[:k].sum() / w.sum())


def sector_labels(names: pd.DataFrame, permnos, when) -> np.ndarray:
    nm = names[(names["namedt"] <= when) & (names["nameendt"].fillna(pd.Timestamp("2099-12-31")) >= when)]
    sic = nm.drop_duplicates("permno").set_index("permno")["siccd"].reindex(permnos)
    lab = np.full(len(permnos), "other", dtype=object)
    for lo, hi, name in SIC_GROUPS:
        lab[(sic.values >= lo) & (sic.values <= hi)] = name
    # tiny groups cannot be neutralised sensibly: merge into "other"
    vals, counts = np.unique(lab, return_counts=True)
    for v, c in zip(vals, counts):
        if c < 3:
            lab[lab == v] = "other"
    return lab


def calibrate(wrds_cfg: dict, train_cfg: dict, raw: Path, features: Path, out_dir: Path, config_out: Path,
              n_stocks: int = 60, signals=("value", "momentum", "reversal"), train_end=None,
              n_risk_factors: int = 5, verbose: bool = True, crowd_source: str = "filtered",
              crowd_scale: float = 1.0) -> dict:
    from .pipeline_real import _read, market_panels

    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    M = market_panels(wrds_cfg, raw, log)
    ret, me, dvol, univ = M["ret"], M["me"], M["dvol"], M["univ"]
    start = M["start"]
    end = min(M["end"], pd.Timestamp(train_end)) if train_end else M["end"]
    dates = ret.index[(ret.index >= start) & (ret.index <= end)]
    if len(dates) < 120:
        raise ValueError(f"only {len(dates)} trading days up to {end.date()} - need at least 120 to calibrate")
    log(f"calibrating on {dates[0].date()} .. {dates[-1].date()} ({len(dates)} days)")

    # ---- stocks: always in the universe, with returns, ranked by size
    cover = univ.loc[dates].mean() >= 0.95
    have = ret.loc[dates].notna().mean() >= 0.95
    cand = cover[cover & have.reindex(cover.index).fillna(False)].index
    size = me.loc[dates, cand].median().sort_values(ascending=False)
    permnos = size.index[:n_stocks].to_numpy()
    if len(permnos) < 10:
        raise ValueError("fewer than 10 stocks stay in the universe for the whole calibration window")
    R = ret.loc[dates, permnos]
    sigma = R.std().clip(lower=1e-4)
    V = dvol.loc[dates, permnos].median().clip(lower=0.01)

    # ---- spreads (Intraday Indicators effective spread when available)
    spread = None
    iid = _read(raw, "taq_iid")
    if iid is not None and "eff_spread" in iid.columns:
        sp = iid[iid["permno"].isin(permnos) & iid["date"].between(dates[0], dates[-1])].groupby("permno")["eff_spread"].median()
        sp = sp.reindex(permnos)
        if sp.notna().any():
            if sp.median() > 0.02:      # reported in percent
                sp = sp / 100.0
            spread = sp.fillna(sp.median()).clip(1e-5, 0.05)
    if spread is None:
        spread = pd.Series(np.clip(8e-4 * (V.median() / V) ** 0.3, 2e-4, 3e-3), index=permnos)

    Sigma, explained = risk_model(R.values, n_risk_factors)
    sec = sector_labels(M["names"], permnos, dates[-1])

    # ---- signals: persistence and strength, on the selected stocks
    sig_out, used = [], []
    for k in signals:
        if k not in M["sig"]:
            log(f"signal {k}: not available - skipped")
            continue
        z = zscore_panel(M["sig"][k].shift(1), permnos).loc[dates]
        d = signal_dynamics(z, R, sigma)
        d["name"] = k
        sig_out.append(d)
        used.append(k)
        log(f"signal {k}: half-life {d['half_life']:.0f}d, IC {d['loading']:.4f} (t {d['t']:.1f})")

    # ---- crowd dynamics from the filtered capital paths (build-features output)
    crowd = {"kappa0": {}, "kappa_rw": 0.004, "p_unwind": 0.002, "rebalance_every": {}, "noise_flow": 0.03,
             "source": "defaults (run build-features first)", "assumed": False, "holdings": False}
    km = pd.read_parquet(features / "kappa_mean.parquet") if (features / "kappa_mean.parquet").exists() else None
    def _share(k):
        """gross-weight share of strategy k held in the simulated stocks (crowd capital is per full universe)"""
        held = M["factors"].get(k, {}).get("held")
        if held is None:
            return 1.0
        H = held.reindex(index=dates).abs()
        g_all, g_sub = H.sum(1), H.reindex(columns=permnos).sum(1)
        ok = g_all > 0
        return float((g_sub[ok] / g_all[ok]).mean()) if ok.any() else 1.0

    if crowd_source == "holdings":
        # crowd capital MEASURED from 13F institutional holdings (the design's holdings-level measurement), not
        # from daily order flow (which fails the index-fund positive control)
        from .pipeline_real import anchors_13f

        facs = {k: f for k, f in M["factors"].items() if f.get("held") is not None}
        anchors, nq = anchors_13f(wrds_cfg, raw, facs, M["names"], ret.columns, M["prc"], me, univ, start, end, log)
        crowd["holdings"] = True
        crowd["source"] = ("MEASURED from 13F institutional holdings: median quarterly size-controlled long-leg "
                           "capital reading over the calibration window, scaled to the simulated stocks")
        crowd["measured_13f"], crowd["universe_share"] = {}, {}
        if anchors is None or not len(anchors):
            raise ValueError("no 13F capital readings - check data/raw/tfn (crowdrl extract --only 13f --status)")
        a = anchors[(anchors["quarter"] >= dates[0]) & (anchors["quarter"] <= dates[-1])]
        rws = []
        for k in used:
            col = f"kappa_{k}"
            x = a[col].dropna().to_numpy() if col in a else np.array([])
            share = _share(k)
            crowd["universe_share"][k] = share
            if len(x) == 0:
                crowd["kappa0"][k] = 1.0
                log(f"crowd {k}: no 13F readings - no crowd")
                continue
            med = float(np.median(x))
            st = {"quarters": int(len(x)), "median_musd": med, "mean_musd": float(x.mean()),
                  "se_mean_musd": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None,
                  "share_quarters_positive": float((x > 0).mean())}
            crowd["measured_13f"][k] = st
            crowd["kappa0"][k] = max(med * share, 1.0)
            if med > 0 and len(x) >= 8:
                rws.append(float(np.std(np.diff(x), ddof=1) / med / np.sqrt(63)))
            log(f"crowd {k}: MEASURED from 13F: median ${med:,.0f}M over {len(x)} quarters "
                f"(mean ${st['mean_musd']:,.0f}M, {st['share_quarters_positive']:.0%} of quarters > 0) "
                f"x {share:.1%} in these stocks = ${crowd['kappa0'][k]:,.0f}M"
                + ("" if med > 0 else "  -> holdings show no long-leg crowd: none in the simulator"))
        if rws:
            crowd["kappa_rw"] = float(np.clip(np.median(rws), 1e-4, 0.05))
    elif crowd_source == "assumed":
        # Gate A failed: crowd capital is not measurable from public daily order flow (the index-fund positive
        # control shows the filter is biased toward zero).  The crowd is then a stated scenario: the prior sizes
        # in configs/wrds.yaml, scaled by each strategy's gross-weight share in the simulated stocks.
        crowd["assumed"] = True
        crowd["source"] = ("ASSUMED crowd capital: prior sizes from configs/wrds.yaml scaled to the simulated stocks "
                           "(Gate A failed - crowd capital is not measurable from public daily order flow)")
        crowd["universe_share"], crowd["prior_full_universe"] = {}, {}
        for k in used:
            prior = float(wrds_cfg.get("kappa0", {}).get(k, 1000.0)) * float(crowd_scale)
            share = _share(k)
            crowd["prior_full_universe"][k] = prior
            crowd["universe_share"][k] = share
            crowd["kappa0"][k] = max(prior * share, 1.0)
            log(f"crowd {k}: ASSUMED ${prior:,.0f}M on the full universe x {share:.1%} gross weight in these stocks "
                f"= ${crowd['kappa0'][k]:,.0f}M")
    elif km is not None:
        km = km.loc[(km.index >= dates[0]) & (km.index <= dates[-1])]
        crowd["source"] = "filtered capital from build-features"
        rws = []
        for k in used:
            if k in km.columns:
                kap = km[k].clip(lower=0)
                k0 = float(max(kap.median(), 1.0))
                crowd["kappa0"][k] = k0
                rws.append(float(kap.diff().std() / k0))
            else:
                crowd["kappa0"][k] = 1.0
        if rws:
            crowd["kappa_rw"] = float(np.clip(np.nanmedian(rws), 1e-4, 0.05))
        pu = features / "p_unwind.parquet"
        if pu.exists():
            crowd["p_unwind"] = float(np.clip(pd.read_parquet(pu)["p_unwind"].mean(), 1e-4, 0.05))
    else:
        for k in used:
            crowd["kappa0"][k] = 1000.0
    oi_f, adv_f = features / "oi.parquet", features / "adv.parquet"
    if oi_f.exists() and adv_f.exists():                      # order-flow noise level (not crowd capital)
        ratio = (pd.read_parquet(oi_f).reindex(columns=permnos) / pd.read_parquet(adv_f).reindex(columns=permnos)).loc[dates[0]:dates[-1]]
        x = ratio.values[np.isfinite(ratio.values)]
        if len(x):
            crowd["noise_flow"] = float(np.clip(1.4826 * np.median(np.abs(x - np.median(x))), 1e-3, 0.5))
    for k in used:
        f = M["factors"].get(k, {}).get("formation")
        idx = np.flatnonzero(f.loc[dates].values) if f is not None else []
        crowd["rebalance_every"][k] = int(np.clip(np.median(np.diff(idx)), 1, 252)) if len(idx) > 1 else 21

    # ---- impact cross-check (cost level stays the prior band; see the spec)
    y_check = None
    if (features / "oi.parquet").exists():
        from .impact.calibrate import sqrt_law_slope

        oi = pd.read_parquet(features / "oi.parquet").reindex(columns=permnos).loc[dates[0]:dates[-1]]
        y_check = sqrt_law_slope(M["ret_oc"].reindex_like(oi), oi, dvol.rolling(20, min_periods=10).median().shift(1).reindex_like(oi),
                                 pd.DataFrame(np.repeat(sigma.values[None], len(oi), 0), index=oi.index, columns=oi.columns))

    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / "calibration_universe.npz"
    np.savez(npz, permnos=permnos, sigma=sigma.values, V=V.values, spread=spread.values, Sigma=Sigma,
             sectors=sec.astype(str))
    summary = {
        "sample": {"start": str(dates[0].date()), "end": str(dates[-1].date()), "days": int(len(dates))},
        "universe": {"N": int(len(permnos)), "adv_median": float(V.median()), "vol_median": float(sigma.median()),
                     "spread_median": float(spread.median()), "sectors": {s: int((sec == s).sum()) for s in np.unique(sec)}},
        "risk_model": {"n_factors": int(n_risk_factors), "explained": explained},
        "signals": sig_out, "crowd": crowd, "impact_check": y_check,
        "files": {"universe": str(npz), "config": str(config_out)},
    }
    (out_dir / "calibration.json").write_text(json.dumps(summary, indent=1, default=float))

    # ---- training config for the calibrated simulator
    import yaml

    cfg = json.loads(json.dumps(train_cfg))   # deep copy
    cfg["universe"] = {"N": int(len(permnos)), "calibration_file": str(npz)}
    mk = cfg.setdefault("market", {})
    mk.update({
        "signal_names": used,
        "half_lives": [float(np.clip(s["half_life"], 1.0, 2000.0)) for s in sig_out],
        "loadings": [float(s["loading"]) for s in sig_out],
        "kappa0": [float(crowd["kappa0"].get(k, 1.0)) for k in used],
        "rebalance_every": [int(crowd["rebalance_every"].get(k, 21)) for k in used],
        "kappa_rw": float(crowd["kappa_rw"]), "p_unwind": float(crowd["p_unwind"]),
        "noise_flow": float(crowd["noise_flow"]),
    })
    cfg.setdefault("env", {})["neutrality"] = "sector"
    config_out.parent.mkdir(parents=True, exist_ok=True)
    head = ("# Written by `crowdrl calibrate` - simulator calibrated to WRDS data "
            f"{summary['sample']['start']} .. {summary['sample']['end']}\n")
    if crowd["assumed"]:
        head += "# CROWD CAPITAL IS ASSUMED (scenario), not measured: Gate A failed on public data.\n"
        cfg["market"]["crowd_assumed"] = True
    config_out.write_text(head + yaml.safe_dump(cfg, sort_keys=False))
    log(f"wrote {out_dir / 'calibration.json'}, {npz} and {config_out}")
    return summary
