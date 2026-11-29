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


def train_pathwise(env, kind: str = "P3", iters: int = 200, batch: int = 16, lr: float = 1e-3, pool: int = 256,
                   seed: int = 0, log_every: int = 10, out_dir: str | Path | None = None, hidden: int = 64,
                   attention: bool = True, grad_clip: float = 1.0, verbose: bool = True, init_scale: float = 1e-2):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = make_policy(kind, env, hidden, attention, init_scale)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    oracle_kind = POLICY_ORACLE[kind]
    ep_pool = EpisodePool(env, pool, rng)
    log = []
    t0 = time.time()
    for it in range(1, iters + 1):
        data = ep_pool.batch(batch)
        from ..env.synthetic_env import sample_params
        params = sample_params(env.ecfg, batch, rng)
        out = env.rollout(data, params, policy, oracle_kind, expected_pnl=True)
        # baseline: same paths under the pure oracle (variance reduction for logging only)
        loss = -(out["objective"] / out["aum"]).mean()
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        opt.step()
        if it % 5 == 0:
            ep_pool.refresh_some()
        if it % log_every == 0 or it == 1:
            with torch.no_grad():
                base = env.rollout(data, params, _oracle_like(kind), oracle_kind, expected_pnl=True)
                gain = ((out["objective"] - base["objective"]) / out["aum"]).mean().item()
            rec = {"iter": it, "loss": loss.item(), "gain_vs_oracle_per_aum": gain, "grad_norm": float(gn),
                   "sec": round(time.time() - t0, 1)}
            log.append(rec)
            if verbose:
                print(json.dumps(rec), flush=True)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": kind, "state_dict": policy.state_dict(), "hidden": hidden, "attention": attention},
                   out_dir / f"{kind}_seed{seed}.pt")
        (out_dir / f"{kind}_seed{seed}_log.json").write_text(json.dumps(log, indent=1))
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
