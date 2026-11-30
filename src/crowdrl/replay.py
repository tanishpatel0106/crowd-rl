"""Historical replay of P0-P6 on WRDS data with the counterfactual impact overlay.

    crowdrl replay [--test-start 2016-01-01]

Needs `crowdrl build-features` (crowd forecasts) and `crowdrl calibrate` (universe, signals, risk model).
Windows are consecutive 63-day blocks from `test_start` (default: the day after the calibration window,
so the replay is out of sample).  Writes results/replay_evaluation.json (read by the UI).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import zscore_panel
from .env.replay_env import ReplayData, replay


def build_replay_data(wrds_cfg: dict, raw: Path, features: Path, cal: dict, test_start=None, window: int = 63,
                      horizon: int = 5, log=lambda *a: None) -> ReplayData:
    from .pipeline_real import market_panels

    z = np.load(cal["files"]["universe"], allow_pickle=False)
    permnos = z["permnos"]
    used = [s["name"] for s in cal["signals"]]
    load = np.array([s["loading"] for s in cal["signals"]])
    M = market_panels(wrds_cfg, raw, log)
    ret, ret_oc = M["ret"], M["ret_oc"]
    feat_dates = pd.read_parquet(features / "kappa_mean.parquet").index
    t0 = pd.Timestamp(test_start) if test_start else pd.Timestamp(cal["sample"]["end"]) + pd.Timedelta(days=1)
    dates = feat_dates[(feat_dates >= t0) & feat_dates.isin(ret.index)]
    dates = dates[:-1]                                     # need r_{t+1}
    E = len(dates) // window
    if E == 0:
        last = feat_dates[-1].date()
        raise ValueError(
            f"no complete {window}-day replay window after {t0.date()} (data ends {last}). The calibration used the "
            f"whole sample, so nothing is left out of sample. Either\n"
            f"  out of sample: crowdrl calibrate --train-end 2018-12-31 [--crowd holdings], retrain, then crowdrl replay\n"
            f"  in sample (labelled as such): crowdrl replay --test-start 2019-01-01")
    dates = dates[: E * window]
    nxt = ret.index[ret.index.get_indexer(dates) + 1]
    N, K = len(permnos), len(used)

    def panel(df):
        return df.reindex(columns=permnos)

    r_next = panel(ret).reindex(nxt).fillna(0.0).values
    r_oc = panel(ret_oc).reindex(dates).fillna(0.0).values
    f = np.stack([zscore_panel(M["sig"][k].shift(1), permnos).reindex(dates).fillna(0.0).values for k in used], -1)
    sigma = pd.read_parquet(features / "sigma.parquet").reindex(index=dates, columns=permnos).ffill().bfill()
    sigma = sigma.fillna(pd.Series(np.sqrt(np.diag(z["Sigma"])), index=permnos)).values
    V = pd.read_parquet(features / "adv.parquet").reindex(index=dates, columns=permnos).ffill().bfill()
    V = V.fillna(pd.Series(z["V"], index=permnos)).clip(lower=0.01).values
    mu = sigma * (f * load).sum(-1)
    # crowd forecasts from build-features
    qh_all = np.load(features / "q_hat.npy", mmap_mode="r")
    cols_all = pd.read_parquet(features / "adv.parquet").columns
    ci = cols_all.get_indexer(permnos)
    ti = feat_dates.get_indexer(dates)
    qh = np.zeros((len(dates), horizon, N))
    okc = ci >= 0
    qh[:, :, okc] = np.asarray(qh_all[ti][:, :horizon][:, :, ci[okc]])
    qh = np.nan_to_num(qh)
    km = pd.read_parquet(features / "kappa_mean.parquet").reindex(dates)
    kv = pd.read_parquet(features / "kappa_var.parquet").reindex(dates)
    pu = pd.read_parquet(features / "p_unwind.parquet").reindex(dates)["p_unwind"].fillna(0.0).values
    k0 = np.array([max(cal["crowd"]["kappa0"].get(k, 1.0), 1e-6) for k in used])
    kmv = np.stack([km[k].values if k in km else np.zeros(len(dates)) for k in used], 1) / k0
    ksd = np.stack([np.sqrt(kv[k].clip(lower=0).values) if k in kv else np.zeros(len(dates)) for k in used], 1) / k0
    glob = np.nan_to_num(np.concatenate([kmv, ksd, pu[:, None]], 1))
    # calendar
    dte = np.full(len(dates), 63.0)
    for k in used:
        fm = M["factors"].get(k, {}).get("formation")
        if fm is None:
            continue
        flag = fm.reindex(ret.index).fillna(False).values
        pos = ret.index.get_indexer(dates)
        nxt_f = np.full(len(ret.index) + 1, 10_000)
        for i in range(len(ret.index) - 1, -1, -1):
            nxt_f[i] = i if flag[i] else nxt_f[i + 1]
        dte = np.minimum(dte, np.clip(nxt_f[pos] - pos, 0, 63))
    per = pd.DatetimeIndex(dates).to_period("M")
    dme = np.array([(per[i:] == per[i]).sum() - 1 for i in range(len(dates))], float) / 21.0

    sh = lambda a: a.reshape(E, window, *a.shape[1:])
    return ReplayData(ret_next=sh(r_next), ret_oc=sh(r_oc), f=sh(f), mu=sh(mu), q_hat=sh(qh), q_est=sh(qh[:, 0]),
                      crowd_glob=sh(glob), V=sh(V), sigma=sh(sigma), spread=np.asarray(z["spread"], float),
                      Sigma=np.asarray(z["Sigma"], float),
                      days_to_event=sh(np.repeat((dte / 21.0)[:, None], N, 1)), days_to_month_end=sh(dme),
                      start_dates=[str(d.date()) for d in dates[::window]])


def run_replay(wrds_cfg: dict, raw: Path, features: Path, results: Path, checkpoints: Path, test_start=None,
               aum_grid=None, Y_band=None, beta: float = 0.5, verbose: bool = True) -> dict:
    import yaml

    from .env.factory import build_world
    from .evaluate.backtest import _json_default, decision_rules
    from .evaluate.capacity import bootstrap_capacity, capacity_from_curve, net_ir
    from .policy.policies import POLICY_ORACLE, NaivePolicy, OraclePolicy

    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    cal = json.loads((results / "calibration.json").read_text())
    cfg = yaml.safe_load(Path(cal["files"]["config"]).read_text())
    env = build_world(cfg, projection="fast")
    rd = build_replay_data(wrds_cfg, raw, features, cal, test_start, env.mcfg.T, env.mcfg.horizon, log)
    E, T, N = rd.ret_next.shape
    log(f"replay: {E} windows x {T} days x {N} stocks, from {rd.start_dates[0]}")
    pols = {"P0": NaivePolicy(), "P1": OraclePolicy(), "P2": OraclePolicy()}
    from .cli import _load_checkpoints

    pols.update(_load_checkpoints(Path(checkpoints), env, 0))
    aum_grid = list(aum_grid or env.ecfg.aum_grid)
    Y_band = list(Y_band or env.ecfg.Y_band)
    ec = env.ecfg
    loads = np.asarray(env.mcfg.loadings, float)
    out = {"aum_grid": aum_grid, "Y_band": Y_band, "policies": list(pols), "windows": E, "start_dates": rd.start_dates,
           "stocks": N, "by_Y": {},
           "note": (f"Out-of-sample from {rd.start_dates[0]} (calibrated to {cal['sample']['start']}..{cal['sample']['end']})"
                    if not test_start or pd.Timestamp(test_start) > pd.Timestamp(cal["sample"]["end"])
                    else "In-sample: the replay window overlaps the calibration window")}
    for Y in Y_band:
        metrics, pnl = {p: {} for p in pols}, {p: {} for p in pols}
        for a in aum_grid:
            for p, pol in pols.items():
                sol = env.bank.get(POLICY_ORACLE[p], a, Y, beta)
                rec = replay(rd, pol, sol, a, Y, beta, env.proj, ec.gamma_rel, ec.risk_cap, ec.pos_cap_adv, ec.turnover_cap,
                             loadings=loads, init_frac=ec.init_frac)
                net = rec["pnl"] - rec["cost"]
                traded = max(rec["turnover"].sum(), 1e-12)
                metrics[p][str(float(a))] = {
                    "net_ir": net_ir(net, a), "gross_ir": net_ir(rec["pnl"], a),
                    "net_ret_ann_bp": float(net.mean() / a * 252 * 1e4), "cost_ann_bp": float(rec["cost"].mean() / a * 252 * 1e4),
                    "turnover_daily": float(rec["turnover"].mean() / a), "gross_leverage": float(rec["gross"].mean() / a),
                    "shortfall_bp": {k: float(rec[k].sum() / traded * 1e4) for k in ["hist_exec", "own_impact", "carried", "spread"]},
                }
                pnl[p][a] = net
            log(f"Y={Y} AUM={a:>7.0f}  " + "  ".join(f"{p}:{metrics[p][str(float(a))]['net_ir']:5.2f}" for p in pols))
        caps = {p: capacity_from_curve(aum_grid, [metrics[p][str(float(a))]["net_ir"] for a in aum_grid]) for p in pols}
        out["by_Y"][str(Y)] = {"metrics": metrics, "capacity": caps,
                               "capacity_band": {p: bootstrap_capacity(pnl[p], n_boot=200) for p in pols}}
    out["decision"] = decision_rules(out)
    results.mkdir(parents=True, exist_ok=True)
    (results / "replay_evaluation.json").write_text(json.dumps(out, indent=1, default=_json_default))
    log(f"wrote {results / 'replay_evaluation.json'}")
    return out
