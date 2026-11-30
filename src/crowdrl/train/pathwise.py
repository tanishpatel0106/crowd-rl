"""Pathwise policy gradient through the differentiable simulator (primary learner).

The episode objective (discounted reward + oracle continuation value) is
backpropagated through time, as in deep hedging.  Rewards are normalised by
AUM so that every point of the AUM randomisation band carries similar weight.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ..env.factory import n_features
from ..policy.policies import POLICY_ORACLE, LearnedGPPolicy, make_rl_policy


class EpisodePool:
    """Pre-simulated exogenous paths, refreshed a fraction at a time (cheap sampling)."""

    def __init__(self, env, size: int, rng, refresh: float = 0.1):
        self.env, self.rng, self.refresh = env, rng, refresh
        self.data, _ = env.sample(size, rng)
        self.size = size

    def batch(self, E: int):
        idx = self.rng.choice(self.size, E, replace=False)
        return {k: v[idx] for k, v in self.data.items()}

    def refresh_some(self):
        n = max(1, int(self.refresh * self.size))
        new, _ = self.env.sample(n, self.rng)
        idx = self.rng.choice(self.size, n, replace=False)
        for k in self.data:
            self.data[k][idx] = new[k]


def make_policy(kind: str, env, hidden: int = 64, attention: bool = True, init_scale: float = 1e-2):
    if kind == "P6":
        return LearnedGPPolicy(len(env.mcfg.half_lives))
    ns, ng = n_features(env)
    return make_rl_policy(kind, ns, ng, eps_tilt=env.ecfg.eps_tilt, attention=attention, hidden=hidden,
                          init_scale=init_scale)


def rollout_metrics(rec: dict, aum: np.ndarray, T: int, V: np.ndarray | None = None) -> dict:
    """Annualised per-AUM components of a recorded rollout (bp of AUM per year) and policy diagnostics."""
    a = aum[:, None]
    ann = 252.0 / T * 1e4
    per = lambda x: float((x / a).sum(1).mean() * ann)
    traded = np.abs(rec["u"]).sum()
    return {
        "net_pnl_bp": per(rec["pnl"] - rec["cost"]),
        "gross_pnl_bp": per(rec["pnl"]),
        "cost_bp": per(rec["cost"]),
        "risk_penalty_bp": per(rec["risk"]),
        "residual_penalty": float(rec["pen"].mean()),
        "crowd_alignment_bp_traded": float(rec["crowd_alignment"].sum() / max(traded, 1e-12) * 1e4),
        "turnover_daily": float((np.abs(rec["u"]).sum(-1) / a).mean()),
        "gross_leverage": float((np.abs(rec["x"]).sum(-1) / a).mean()),
        "mean_abs_m_minus_1": float(np.abs(rec["m"] - 1).mean()),
        "mean_abs_tilt_adv": float(np.abs(rec["b"] / V).mean()) if V is not None else None,
        "projection_pressure": float((rec["alpha"] < 0.999).mean()),
    }


def train_pathwise(env, kind: str = "P3", iters: int = 200, batch: int = 16, lr: float = 1e-3, pool: int = 256,
                   seed: int = 0, log_every: int = 10, out_dir: str | Path | None = None, hidden: int = 64,
                   attention: bool = True, grad_clip: float = 1.0, verbose: bool = True, init_scale: float = 1e-2,
                   runs_dir: str | Path | None = None, tag: str = "", config: dict | None = None):
    """Pathwise policy gradient. With `runs_dir`, every iteration is logged to runs/<id>/metrics.jsonl
    (loss, P&L / cost / risk components, deviation and projection diagnostics, gradient norm) and a
    held-out gain vs the oracle every `log_every` iterations to evals.jsonl."""
    from ..env.synthetic_env import sample_params
    from .tracking import RunLogger

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = make_policy(kind, env, hidden, attention, init_scale)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    oracle_kind = POLICY_ORACLE[kind]
    ep_pool = EpisodePool(env, pool, rng)
    hold_rng = np.random.default_rng(10_000 + seed)
    held_out, _ = env.sample(batch, hold_rng)                        # fixed held-out paths for evaluation
    held_params = sample_params(env.ecfg, batch, hold_rng)
    run = RunLogger(runs_dir, kind, seed, iters, {"lr": lr, "batch": batch, "hidden": hidden, "attention": attention,
                                                 "projection": env.ecfg.projection, "mode": env.mcfg.mode,
                                                 **(config or {})}, tag) if runs_dir else None
    log = []
    t0 = time.time()
    try:
        for it in range(1, iters + 1):
            data = ep_pool.batch(batch)
            params = sample_params(env.ecfg, batch, rng)
            out = env.rollout(data, params, policy, oracle_kind, expected_pnl=True, record=True)
            loss = -(out["objective"] / out["aum"]).mean()
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
            opt.step()
            if it % 5 == 0:
                ep_pool.refresh_some()
            m = {"loss": loss.item(), "objective_per_aum": -loss.item(), "grad_norm": float(gn), "lr": lr,
                 **rollout_metrics(out["rec"], params.aum, env.mcfg.T, env.uni.V)}
            if run:
                run.log(it, m)
            if it % log_every == 0 or it == 1 or it == iters:
                with torch.no_grad():
                    a = env.rollout(held_out, held_params, policy, oracle_kind, record=True)
                    o = env.rollout(held_out, held_params, _oracle_like(kind), oracle_kind, record=True)
                g = ((a["objective"] - o["objective"]) / a["aum"]).numpy()
                ev = {"heldout_gain_vs_oracle_per_aum": float(g.mean()),
                      "heldout_gain_se": float(g.std() / np.sqrt(len(g))),
                      **{f"heldout_{k}": v for k, v in rollout_metrics(a["rec"], held_params.aum, env.mcfg.T, env.uni.V).items()},
                      **{f"oracle_{k}": v for k, v in rollout_metrics(o["rec"], held_params.aum, env.mcfg.T).items()
                         if k in ("net_pnl_bp", "cost_bp")}}
                if run:
                    run.eval(it, ev)
                rec = {"iter": it, "loss": loss.item(), "gain_vs_oracle_per_aum": ev["heldout_gain_vs_oracle_per_aum"],
                       "grad_norm": float(gn), "sec": round(time.time() - t0, 1)}
                log.append(rec)
                if verbose:
                    print(json.dumps(rec), flush=True)
    except BaseException as e:
        if run:
            run.fail(repr(e))
        raise
    ck = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ck = out_dir / f"{kind}_seed{seed}.pt"
        torch.save({"kind": kind, "state_dict": policy.state_dict(), "hidden": hidden, "attention": attention}, ck)
        (out_dir / f"{kind}_seed{seed}_log.json").write_text(json.dumps(log, indent=1))
    if run:
        if ck is not None:
            torch.save({"kind": kind, "state_dict": policy.state_dict(), "hidden": hidden, "attention": attention},
                       run.dir / "policy.pt")
        run.finish(str(ck) if ck else None)
    return policy, log


def _oracle_like(kind):
    from ..policy.policies import OraclePolicy
    return OraclePolicy()


def load_policy(path, env):
    ck = torch.load(path, weights_only=False)
    pol = make_policy(ck["kind"], env, ck.get("hidden", 64), ck.get("attention", True))
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    return ck["kind"], pol
