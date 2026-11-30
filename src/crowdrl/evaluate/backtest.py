"""Synthetic evaluation of P0-P6 on common random paths across the AUM grid and impact band."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..env.synthetic_env import sample_params
from ..policy.policies import POLICY_ORACLE, NaivePolicy, OraclePolicy
from .capacity import bootstrap_capacity, capacity_from_curve, net_ir
from .stats import holm, paired_bootstrap_mean_diff, sharpe_diff_test


def policy_metrics(rec: dict, aum: float) -> dict:
    net = rec["pnl"] - rec["cost"]                       # (E, T) $M
    traded = np.abs(rec["u"]).sum()
    bps = lambda x: float(x.sum() / max(traded, 1e-12) * 1e4)
    cum = np.cumsum(net.mean(0))
    dd = float((np.maximum.accumulate(cum) - cum).max() / aum)
    return {
        "net_ir": net_ir(net, aum),
        "gross_ir": net_ir(rec["pnl"], aum),
        "net_ret_ann_bp": float(net.mean() / aum * 252 * 1e4),
        "cost_ann_bp": float(rec["cost"].mean() / aum * 252 * 1e4),
        "turnover_daily": float(np.abs(rec["u"]).sum(-1).mean() / aum),
        "gross_leverage": float(np.abs(rec["x"]).sum(-1).mean() / aum),
        "max_drawdown_meanpath": dd,
        "shortfall_bp": {k: bps(rec[k]) for k in ["spread", "own_impact", "crowd_alignment", "carried"]},
        "projection_pressure": float((rec["alpha"] < 0.999).mean()),
        "mean_abs_m_minus_1": float(np.abs(rec["m"] - 1).mean()),
        "mean_abs_tilt_adv": float(np.abs(rec["b"]).mean()),
    }


def run_policy(env, data, params, name, policy):
    with torch.no_grad():
        out = env.rollout(data, params, policy, POLICY_ORACLE[name], record=True, terminal=False)
    return out["rec"]


def evaluate(env, policies: dict, n_episodes: int = 64, seed: int = 123, aum_grid=None, Y_band=None,
             beta: float = 0.5, chunk: int = 16, out_dir: str | Path | None = None, verbose: bool = True):
    """policies: {"P0": callable, ...}; missing P0/P1/P2 are added automatically."""
    pols = {"P0": NaivePolicy(), "P1": OraclePolicy(), "P2": OraclePolicy()}
    pols.update(policies)
    aum_grid = list(aum_grid or env.ecfg.aum_grid)
    Y_band = list(Y_band or env.ecfg.Y_band)
    rng = np.random.default_rng(seed)
    data_chunks = [env.sample(chunk, rng)[0] for _ in range(max(1, n_episodes // chunk))]
    results = {"aum_grid": aum_grid, "Y_band": Y_band, "policies": list(pols), "by_Y": {}}
    for Y in Y_band:
        per = {n: {} for n in pols}
        pnl = {n: {} for n in pols}
        for aum in aum_grid:
            for n, pol in pols.items():
                recs = []
                for data in data_chunks:
                    params = sample_params(env.ecfg, chunk, rng, aum=aum, Y=Y, beta=beta)
                    recs.append(run_policy(env, data, params, n, pol))
                rec = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
                per[n][aum] = policy_metrics(rec, aum)
                pnl[n][aum] = rec["pnl"] - rec["cost"]
                if n == "P3" and "P2" in pnl:
                    per[n][aum]["tracking_to_oracle_adv"] = float(
                        np.abs(rec["u"] - rec["u_or"]).mean() / np.mean(env.uni.V))
            if verbose:
                print(f"Y={Y} AUM={aum:>7.0f}  " + "  ".join(f"{n}:{per[n][aum]['net_ir']:5.2f}" for n in pols),
                      flush=True)
        caps = {n: capacity_from_curve(aum_grid, [per[n][a]["net_ir"] for a in aum_grid]) for n in pols}
        bands = {n: bootstrap_capacity(pnl[n], n_boot=300) for n in pols}
        # paired tests at the median AUM point vs P2
        a_mid = aum_grid[len(aum_grid) // 2]
        tests = {}
        for n in pols:
            if n == "P2":
                continue
            tests[n] = {"mean_diff_vs_P2": paired_bootstrap_mean_diff(pnl[n][a_mid].ravel() / a_mid,
                                                                       pnl["P2"][a_mid].ravel() / a_mid, n_boot=500),
                        "sharpe_vs_P2": sharpe_diff_test(pnl[n][a_mid].ravel(), pnl["P2"][a_mid].ravel())}
        adj = holm({n: t["sharpe_vs_P2"]["p_value"] for n, t in tests.items()})
        for n in tests:
            tests[n]["sharpe_vs_P2"]["p_holm"] = adj[n]
        results["by_Y"][str(Y)] = {"metrics": {n: {str(a): m for a, m in d.items()} for n, d in per.items()},
                                   "capacity": caps, "capacity_band": bands, "tests_at_aum": a_mid, "tests": tests}
    results["decision"] = decision_rules(results)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "evaluation.json").write_text(json.dumps(results, indent=1, default=_json_default))
    return results


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def _log_gain(cap_a, cap_b, grid_max):
    """Capacity gain in log-AUM; capacities beyond the grid are censored at 2x the grid max."""
    c = lambda x: np.log(min(x, 2 * grid_max))
    return c(cap_a) - c(cap_b)


def decision_rules(results: dict) -> dict:
    """Pre-registered rules (spec, Evaluation protocol), applied at every Y in the band."""
    out = {}
    gmax = max(results["aum_grid"])
    for Y, r in results["by_Y"].items():
        cap = r["capacity"]
        d = {"capacity": {k: (None if np.isnan(v) else v if np.isfinite(v) else f">{gmax:.0f}") for k, v in cap.items()}}
        undefined = [k for k in ("P1", "P2", "P3") if k in cap and np.isnan(cap[k])]
        if undefined:
            d["P2_share_of_P3_gain"] = None
            d["rl_needed"] = None
            d["note"] = (f"capacity undefined for {', '.join(undefined)} (net IR not positive at the smallest AUM), "
                         "so the capacity-gain rule measured against P1 cannot be applied")
        elif "P3" in cap:
            g3 = _log_gain(cap["P3"], cap["P1"], gmax)
            g2 = _log_gain(cap["P2"], cap["P1"], gmax)
            share = g2 / g3 if g3 > 1e-9 else float("inf")
            d["P2_share_of_P3_gain"] = share
            d["rl_needed"] = bool(share <= 0.9)
            if "P4" in cap:
                d["rl_gain_from_nonlinearity_only"] = bool(_log_gain(cap["P4"], cap["P3"], gmax) >= -1e-9 and g3 > g2)
        out[Y] = d
    return out
