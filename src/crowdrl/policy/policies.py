"""Policies P0-P6 behind one interface: policy(obs) -> (u_tilde, info).

P0 naive        full rebalance to the Markowitz target on formation dates
P1 GP           own-impact Garleanu-Pedersen oracle       (env oracle_kind="P1")
P2 crowd oracle crowd-aware LQ oracle (+ transient)       (env oracle_kind="P2")
P3 residual RL on P2 with crowd features
P4 residual RL on P1 without crowd features
P5 end-to-end PPO choosing trades directly (see train/ppo.py)
P6 learned convex policy: GP structure with learned rate / aim scaling
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .heads import ResidualPolicyNet

POLICY_ORACLE = {"P0": "P1", "P1": "P1", "P2": "P2", "P3": "P2", "P4": "P1", "P5": "P2", "P6": "P1"}


class NaivePolicy:
    def __init__(self, every: int = 5):
        self.every = every

    def __call__(self, obs):
        if obs["t"] % self.every == 0:
            return obs["aim"] - obs["y"], {}
        return torch.zeros_like(obs["y"]), {}


class OraclePolicy:
    def __call__(self, obs):
        return obs["u_or"], {}


class LearnedGPPolicy(nn.Module):
    """P6: u = rate(aum) * (scale_k-weighted Markowitz aim - y).  A few interpretable parameters."""

    def __init__(self, K: int):
        super().__init__()
        self.log_rate = nn.Parameter(torch.tensor([-2.0, 0.0], dtype=torch.float64))    # intercept, slope on log AUM
        self.log_scale = nn.Parameter(torch.zeros(K, dtype=torch.float64))

    def forward(self, obs):
        la = torch.log(obs["aum"] / 1000.0)
        rate = torch.sigmoid(self.log_rate[0] + self.log_rate[1] * la)[:, None]
        # signal-specific aim: Markowitz on rescaled signals
        f = obs["f"] * torch.exp(self.log_scale)
        mu = obs["sigma"] * (f * obs["loadings"]).sum(-1)
        gamma = obs["gamma"][:, None]
        aim = torch.linalg.solve(obs["Sigma"], mu.T).T / gamma
        return rate * (aim - obs["y"]), {}


def make_rl_policy(kind: str, n_stock: int, n_glob: int, eps_tilt: float = 0.02, attention: bool = True,
                   hidden: int = 64, init_scale: float = 1e-2) -> ResidualPolicyNet:
    return ResidualPolicyNet(n_stock, n_glob, hidden=hidden, attention=attention,
                             use_crowd=(kind == "P3"), eps_tilt=eps_tilt, init_scale=init_scale)
