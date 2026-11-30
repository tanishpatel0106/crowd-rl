"""Gate A on the crowd whose capital is known: index funds.

The daily order-imbalance filter cannot measure index-fund capital (index funds trade in the closing auction,
which Lee-Ready-signed imbalance does not capture: on WRDS data it puts S&P 500 tracking capital in the
billions, against trillions in public surveys).  That makes index funds a positive control for the
measurement channel, and the cleanest test of the co-impact premise itself: their trades are known ex ante
from public index rules, so the forecast needs no estimated capital.

Forecast: q_i,t = kappa_k * d^(k)_i,t on effective days, with kappa_k constant.  For a single strategy Gate A's
t-statistic does not depend on kappa_k at all (every regressor involving q rescales: linearly in the linear
version, by sqrt(kappa) in the sqrt version), so no assumed AUM enters the per-index tests.  The combined test
needs relative capital across indexes and uses the configured priors (reported as such).

Same regression, controls, sample rows and out-of-sample split as build-features' Gate A.
Run after `crowdrl build-features` (reads oi/adv/sigma from data/features).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .factors.index_events import INDEX_STRATEGIES
from .impact.coimpact_test import gate_a_panels
from .pipeline_real import _f, _finite, _peak_gb, market_panels


def gate_a_known_index(cfg: dict, raw: Path, feat: Path, verbose: bool = True) -> dict:
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    t0 = [time.time()]

    def lap():
        dt, t0[0] = time.time() - t0[0], time.time()
        return f"{dt:.0f}s, peak memory {_peak_gb():.1f} GB"

    wanted = [k for k in cfg.get("factors", []) if k in INDEX_STRATEGIES] or list(INDEX_STRATEGIES)
    M = market_panels({**cfg, "factors": wanted}, raw, log, lap)
    present = [k for k in wanted if k in M["factors"]]
    if not present:
        raise FileNotFoundError("no index-event strategy could be built (need crsp/dsp500list or CRSP market caps)")
    oi = pd.read_parquet(feat / "oi.parquet")
    V = pd.read_parquet(feat / "adv.parquet")
    sigma = pd.read_parquet(feat / "sigma.parquet")
    dates, cols = oi.index, oi.columns
    ret_s = M["ret_oc"].reindex(index=dates, columns=cols)
    univ_s = M["univ"].reindex(index=dates, columns=cols)
    split = dates[int(len(dates) * float(cfg.get("gate_a_split", 0.6)))]
    kappa0 = {k: float(cfg.get("kappa0", {}).get(k, 1.0)) for k in present}
    log(f"loaded features: {len(dates)} days x {len(cols)} stocks; out-of-sample from {split.date()}  [{lap()}]")

    def q_panel(ks):
        q = np.zeros((len(dates), len(cols)), np.float32)
        n_ev = 0
        for k in ks:
            tr = M["factors"][k]["trade"].reindex(columns=cols)
            pos = dates.get_indexer(tr.index)
            ok = pos >= 0
            q[pos[ok]] += np.float32(kappa0[k]) * np.nan_to_num(tr.to_numpy(np.float32)[ok])
            n_ev += int(ok.sum())
        return pd.DataFrame(q, index=dates, columns=cols), n_ev

    out = {"split": str(split.date()), "kappa_used": kappa0, "tests": {},
           "note": "per-index tests do not depend on kappa; the combined test uses the configured priors"}
    for name, ks in [(k, [k]) for k in present] + ([("all_index_events", present)] if len(present) > 1 else []):
        q, n_ev = q_panel(ks)
        res = {"strategies": ks, "event_days": n_ev, "oos_event_days": int((q.index[q.abs().sum(1) > 0] >= split).sum())}
        for tr in ["linear", "sqrt"]:
            g = gate_a_panels(ret_s, oi, q, V, split, controls={"vol": sigma}, rows=univ_s, transform=tr)
            res[tr] = g
            o, i = g["out_of_sample"]["q_v"], g["in_sample"]["q_v"]
            log(f"Gate A ({tr}) with known {name} capital: OOS t = {_f(o['t'])} "
                f"({'passes' if g['gate_A_passed'] else 'fails'}); in-sample t = {_f(i['t'])}  "
                f"[{res['oos_event_days']} out-of-sample event days]")
        for tr in ["linear", "sqrt"]:
            if res[tr]["gate_A_passed"]:
                log(f"  {name} ({tr}) passes - checking whether single days / stock-days drive it ...")
                res[tr]["influence"] = _influence(ret_s, oi, q, V, split, sigma, univ_s, tr, log)
        out["tests"][name] = res
        del q
    (feat / "gate_a_known_index.json").write_text(json.dumps(_finite(out), indent=1, default=str))
    log(f"written {feat / 'gate_a_known_index.json'}  [{lap()}]")
    return out


def _influence(ret_s, oi, q, V, split, sigma, univ_s, transform, log, top: int = 10) -> dict:
    """Leave-one-event-day-out and drop-the-most-extreme-stock-day re-fits of an out-of-sample pass, and the
    stock-days with the largest forecast participation |q/V| (what a linear fit leans on)."""
    t_of = lambda g: g["out_of_sample"]["q_v"]["t"]
    rows = univ_s.fillna(False).astype(bool)
    ev = q.index[(q.index >= split) & (q.abs().sum(1) > 0).to_numpy()]
    by_day = []
    for d in ev:
        r = rows.copy()
        r.loc[d] = False
        g = gate_a_panels(ret_s, oi, q, V, split, controls={"vol": sigma}, rows=r, transform=transform)
        by_day.append({"dropped_day": str(d.date()), "t": t_of(g), "passes": bool(g["gate_A_passed"])})
    z = (q.loc[ev] / V.loc[ev]).where(rows.loc[ev])
    zs = z.stack()
    zs = zs[np.isfinite(zs)]
    big = zs.abs().sort_values(ascending=False).head(top)
    obs = [{"date": str(d.date()), "permno": int(c), "q_over_V": float(zs[(d, c)]),
            "ret_oc": float(ret_s.at[d, c]), "oi_over_V": float(oi.at[d, c] / V.at[d, c])} for d, c in big.index]
    r = rows.copy()
    d0, c0 = big.index[0]
    r.at[d0, c0] = False
    g1 = gate_a_panels(ret_s, oi, q, V, split, controls={"vol": sigma}, rows=r, transform=transform)
    ts = [x["t"] for x in by_day if x["t"] is not None and np.isfinite(x["t"])]
    out = {"leave_one_day_out": by_day, "min_t_leaving_one_day_out": float(min(ts)) if ts else None,
           "passes_every_leave_one_day_out": all(x["passes"] for x in by_day),
           "t_without_most_extreme_stock_day": t_of(g1), "most_extreme_stock_days": obs}
    worst = min(by_day, key=lambda x: x["t"] if x["t"] is not None and np.isfinite(x["t"]) else np.inf) if by_day else None
    log(f"    leave-one-event-day-out: min OOS t = {_f(out['min_t_leaving_one_day_out'])}"
        + (f" (dropping {worst['dropped_day']})" if worst else "")
        + f"; passes on every subsample: {out['passes_every_leave_one_day_out']}")
    log(f"    without the single most extreme stock-day ({obs[0]['date']}, permno {obs[0]['permno']}, "
        f"q/V = {obs[0]['q_over_V']:.3g}, return {obs[0]['ret_oc']:.2%}): OOS t = {_f(t_of(g1))}")
    for o in obs[:5]:
        log(f"      {o['date']} permno {o['permno']}: q/V {o['q_over_V']:.3g}, open-to-close {o['ret_oc']:.2%}, "
            f"OI/V {o['oi_over_V']:.3g}")
    return out
