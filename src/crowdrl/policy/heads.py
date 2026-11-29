"""Residual head: speed multiplier m in (0, 2) and bounded tilt b, plus the full network."""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import StockEncoder, build_features
from .set_attention import SetAttention


class ResidualHead(nn.Module):
    def __init__(self, hidden: int = 64, n_out: int = 2, init_scale: float = 1e-2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, n_out))
        with torch.no_grad():  # start near the oracle (but not exactly at it)
            self.net[-1].weight.mul_(init_scale)
            self.net[-1].bias.zero_()

    def forward(self, h):
        return self.net(h)


class ResidualPolicyNet(nn.Module):
    """u_tilde = m * u_oracle + b,  m = 1 + tanh(h_m),  b = eps V tanh(h_b)."""

    def __init__(self, n_stock: int, n_glob: int, hidden: int = 64, attention: bool = True,
                 use_crowd: bool = True, eps_tilt: float = 0.02, init_scale: float = 1e-2):
        super().__init__()
        self.enc = StockEncoder(n_stock, n_glob, hidden)
        self.att = SetAttention(hidden, enabled=attention)
        self.head = ResidualHead(hidden, 2, init_scale)
        self.use_crowd, self.eps_tilt = use_crowd, eps_tilt

    def raw(self, X, G):
        return self.head(self.att(self.enc(X, G)))

    def forward(self, obs):
        X, G, _ = build_features(obs, self.use_crowd)
        out = self.raw(X.to(torch.float32), G.to(torch.float32)).to(torch.float64)
        m = 1.0 + torch.tanh(out[..., 0])
        b = self.eps_tilt * obs["V"] * torch.tanh(out[..., 1])
        u = m * obs["u_or"] + b
        pen = ((m - 1.0) ** 2 + (b / obs["V"]) ** 2).sum(-1)
        return u, {"m": m, "b": b, "penalty": pen}
