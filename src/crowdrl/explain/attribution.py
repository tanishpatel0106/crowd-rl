"""Deviation attribution: integrated gradients through the per-stock network,
aggregated to feature groups, plus exact Shapley values over the groups.

Target quantities per stock: h_m (pre-tanh speed) and h_b (pre-tanh tilt).
Baseline: all features zero except position features (i.e. "no information").
"""
from __future__ import annotations

import itertools
import math

import torch

from ..policy.encoder import build_features


def integrated_gradients(net, X, G, steps: int = 32, output: int = 0):
    """IG for output channel `output` of net.raw(X, G).  Returns (attr_X (E,N,F), attr_G (E,N,Gd))."""
    X0, G0 = torch.zeros_like(X), torch.zeros_like(G)
    aX = torch.zeros_like(X)
    aG = torch.zeros((X.shape[0], X.shape[1], G.shape[1]))
    for a in torch.linspace(1.0 / steps, 1.0, steps):
        Xa = (X0 + a * (X - X0)).requires_grad_(True)
        Ga = (G0 + a * (G - G0)).requires_grad_(True)
        out = net.raw(Xa, Ga)[..., output]                    # (E, N)
        # per-stock attribution of stock-i output to its own features: sum over stocks is fine for
        # X because the encoder is per-stock; attention mixes stocks, we attribute the total
        gX, = torch.autograd.grad(out.sum(), Xa, retain_graph=True)
        aX += gX / steps
        # global features: attribute per stock output
        for i in range(X.shape[1]):
            gG, = torch.autograd.grad(out[:, i].sum(), Ga, retain_graph=True)
            aG[:, i] += gG / steps
    return aX * (X - X0), aG * (G - G0)[:, None, :]


def group_attribution(net, obs, steps: int = 32):
    """Group-level IG attributions for speed (m) and tilt (b): {group: tensor (E, N)}."""
    X, G, meta = build_features(obs, net.use_crowd)
    X, G = X.float(), G.float()
    res = {}
    for o, name in [(0, "speed"), (1, "tilt")]:
        aX, aG = integrated_gradients(net, X, G, steps, o)
        groups = {}
        for g, idx in meta["stock_groups"].items():
            groups[g] = aX[..., idx].sum(-1)
        for g, idx in meta["glob_groups"].items():
            groups[g] = groups.get(g, 0) + aG[..., idx].sum(-1)
        res[name] = groups
    return res


def shapley_groups(net, obs, output: int = 0):
    """Exact Shapley values of feature groups (masking to baseline zero); 2^|groups| evaluations."""
    X, G, meta = build_features(obs, net.use_crowd)
    X, G = X.float(), G.float()
    names = sorted(set(meta["stock_groups"]) | set(meta["glob_groups"]))
    n = len(names)

    def value(subset):
        Xm, Gm = torch.zeros_like(X), torch.zeros_like(G)
        for g in subset:
            if g in meta["stock_groups"]:
                Xm[..., meta["stock_groups"][g]] = X[..., meta["stock_groups"][g]]
            if g in meta["glob_groups"]:
                Gm[..., meta["glob_groups"][g]] = G[..., meta["glob_groups"][g]]
        with torch.no_grad():
            return net.raw(Xm, Gm)[..., output]

    cache = {}
    for r in range(n + 1):
        for s in itertools.combinations(names, r):
            cache[frozenset(s)] = value(s)
    phi = {}
    for g in names:
        tot = 0
        others = [h for h in names if h != g]
        for r in range(n):
            for s in itertools.combinations(others, r):
                w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                tot = tot + w * (cache[frozenset(s) | {g}] - cache[frozenset(s)])
        phi[g] = tot
    return phi
