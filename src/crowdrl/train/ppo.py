"""PPO for P5: end-to-end policy choosing trades directly, through the same constraint layer.

Action per stock a_i ~ N(mu_i, s^2) on the pre-squash scale; proposed trade
u_tilde_i = c V_i tanh(a_i).  The projection is part of the environment here.
Same features and encoder/attention architecture as the residual policy, but no
oracle anchoring of the action.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn as nn

from ..env.factory import n_features
from ..env.synthetic_env import sample_params
from ..policy.encoder import StockEncoder, build_features
from ..policy.set_attention import SetAttention
from .pathwise import EpisodePool


class PPOActorCritic(nn.Module):
    def __init__(self, n_stock, n_glob, hidden=64, trade_cap=0.1):
        super().__init__()
        self.enc = StockEncoder(n_stock, n_glob, hidden)
        self.att = SetAttention(hidden)
        self.mu = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))
        self.v = nn.Sequential(nn.Linear(hidden + n_glob, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.tensor(-1.0))
        self.trade_cap = trade_cap

    def dist(self, X, G):
        h = self.att(self.enc(X, G))
        mu = self.mu(h).squeeze(-1)
        v = self.v(torch.cat([h.mean(1), G], -1)).squeeze(-1)
        return torch.distributions.Normal(mu, self.log_std.exp()), v


class _Sampler:
    """Callable policy used inside env.rollout; samples actions and records the buffer."""

    def __init__(self, net, deterministic=False):
        self.net, self.det, self.buf = net, deterministic, []

    def __call__(self, obs):
        X, G, _ = build_features(obs, True)
        X, G = X.float(), G.float()
        with torch.no_grad():
            d, v = self.net.dist(X, G)
            a = d.mean if self.det else d.sample()
            lp = d.log_prob(a).sum(-1)
        self.buf.append((X, G, a, lp, v))
        u = self.net.trade_cap * obs["V"] * torch.tanh(a.double())
        return u, {}


def train_ppo(env, iters=100, batch=16, pool=128, lr=3e-4, epochs=4, clip=0.2, gae=0.95, seed=0,
              reward_scale=100.0, log_every=5, verbose=True, runs_dir=None, tag="", config=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ns, ng = n_features(env)
    net = PPOActorCritic(ns, ng)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ep_pool = EpisodePool(env, pool, rng)
    delta = env.ecfg.delta
    from .pathwise import rollout_metrics
    from .tracking import RunLogger

    run = RunLogger(runs_dir, "P5", seed, iters, {"lr": lr, "batch": batch, "epochs": epochs, "clip": clip,
                                                 "projection": env.ecfg.projection, **(config or {})}, tag) if runs_dir else None
    log, t0 = [], time.time()
    for it in range(1, iters + 1):
        data = ep_pool.batch(batch)
        params = sample_params(env.ecfg, batch, rng)
        sampler = _Sampler(net)
        with torch.no_grad():
            out = env.rollout(data, params, sampler, "P2", record=True)
        rec = out["rec"]
        aum = params.aum[:, None]
        r = (rec["pnl"] - rec["risk"] - rec["cost"]) / aum * reward_scale           # (E, T)
        disc_sum = (r * delta ** np.arange(r.shape[1])).sum(1)
        term = out["objective"].numpy() / params.aum * reward_scale - disc_sum
        r[:, -1] += term * delta ** 0  # terminal continuation value folded into last reward
        r = torch.tensor(r, dtype=torch.float32)
        X = torch.stack([b[0] for b in sampler.buf], 1)
        G = torch.stack([b[1] for b in sampler.buf], 1)
        A = torch.stack([b[2] for b in sampler.buf], 1)
        LP = torch.stack([b[3] for b in sampler.buf], 1)
        Vv = torch.stack([b[4] for b in sampler.buf], 1)
        E, T = r.shape
        adv = torch.zeros(E, T)
        last = torch.zeros(E)
        for t in reversed(range(T)):
            nv = Vv[:, t + 1] if t + 1 < T else torch.zeros(E)
            dlt = r[:, t] + delta * nv - Vv[:, t]
            last = dlt + delta * gae * last
            adv[:, t] = last
        ret = adv + Vv
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = lambda z: z.reshape(E * T, *z.shape[2:])
        Xf, Gf, Af, LPf, advf, retf = map(flat, (X, G, A, LP, adv, ret))
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
        for _ in range(epochs):
            perm = torch.randperm(E * T)
            for chunk in perm.split(256):
                d, v = net.dist(Xf[chunk], Gf[chunk])
                lp = d.log_prob(Af[chunk]).sum(-1)
                ratio = (lp - LPf[chunk]).exp()
                pl = -torch.min(ratio * advf[chunk], ratio.clamp(1 - clip, 1 + clip) * advf[chunk]).mean()
                vl = ((v - retf[chunk]) ** 2).mean()
                loss = pl + 0.5 * vl - 1e-3 * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    stats["policy_loss"].append(pl.item())
                    stats["value_loss"].append(vl.item())
                    stats["entropy"].append(d.entropy().mean().item())
                    stats["approx_kl"].append((LPf[chunk] - lp).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > clip).float().mean().item())
        if it % 5 == 0:
            ep_pool.refresh_some()
        if run:
            run.log(it, {"mean_episode_reward_per_aum": float(r.sum(1).mean() / reward_scale),
                         "policy_std": float(net.log_std.exp()), **{k: float(np.mean(v)) for k, v in stats.items()},
                         **rollout_metrics(rec, params.aum, env.mcfg.T, env.uni.V)})
        if it % log_every == 0 or it == 1:
            row = {"iter": it, "mean_episode_reward_per_aum": float(r.sum(1).mean() / reward_scale),
                   "std": float(net.log_std.exp()), "sec": round(time.time() - t0, 1)}
            log.append(row)
            if verbose:
                print(json.dumps(row), flush=True)
    if run:
        torch.save({"kind": "P5", "state_dict": net.state_dict()}, run.dir / "policy.pt")
        run.finish()
    return net, log


class PPOPolicy:
    """Deterministic evaluation wrapper (mean action)."""

    def __init__(self, net):
        self.net = net

    def __call__(self, obs):
        X, G, _ = build_features(obs, True)
        with torch.no_grad():
            d, _ = self.net.dist(X.float(), G.float())
        return self.net.trade_cap * obs["V"] * torch.tanh(d.mean.double()), {}
