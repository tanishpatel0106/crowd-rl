"""End-to-end explainability for a trained P3 checkpoint on fresh synthetic paths."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..env.synthetic_env import sample_params
from ..policy.encoder import build_features
from ..policy.policies import OraclePolicy
from ..train.pathwise import load_policy
from .attribution import group_attribution
from .distill import distill_tree
from .reason_codes import label_decisions, saving_attribution


class _Tap:
    """Wraps a policy and stores obs/feature snapshots and attributions at every step."""

    def __init__(self, net, attr_every: int = 7):
        self.net, self.every, self.rows, self.attr = net, attr_every, [], []

    def __call__(self, obs):
        obs = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in obs.items()}
        with torch.no_grad():
            u, info = self.net(obs)
            X, G, meta = build_features(obs, True)
        self.rows.append({"X": X.numpy(), "G": G.numpy(), "m": info["m"].numpy(),
                          "u_or": obs["u_or"].numpy(), "b": info["b"].numpy()})
        self.meta = meta
        if obs["t"] % self.every == 0:
            ga = group_attribution(self.net, obs, steps=16)
            self.attr.append((obs["t"], {g: v.detach().numpy() for g, v in ga["speed"].items()}))
        return u, info


def explain_checkpoint(env, ckpt: Path, out: Path, aum: float = 2500.0, episodes: int = 16, seed: int = 7) -> dict:
    kind, net = load_policy(ckpt, env)
    rng = np.random.default_rng(seed)
    data, _ = env.sample(episodes, rng)
    params = sample_params(env.ecfg, episodes, rng, aum=aum, Y=1.0, beta=0.5)
    tap = _Tap(net)
    rec = env.rollout(data, params, tap, "P2", record=True, terminal=False)["rec"]
    orc = env.rollout(data, params, OraclePolicy(), "P2", record=True, terminal=False)["rec"]
    meta = tap.meta
    V = env.uni.V
    q_idx = meta["stock_groups"]["crowd"][0]
    p_idx = meta["glob_groups"]["crowd"][-1]
    codes_all, sav_or, sav_act = [], [], []
    for t, attr in tap.attr:
        r = {"m": rec["m"][:, t], "b": rec["b"][:, t], "u_or": rec["u_or"][:, t]}
        crowd_ahead = tap.rows[t]["X"][..., q_idx:q_idx + 3].sum(-1)
        codes = label_decisions(r, attr, crowd_ahead, tap.rows[t]["G"][:, p_idx], V)
        codes_all.append(codes)
        # cost per name: oracle trade path vs actual (same exogenous state; path-dependence ignored per name-day)
        comp = lambda R: R["spread"][:, t] + R["own_impact"][:, t] + R["crowd_alignment"][:, t] + R["carried"][:, t]
        sav_or.append(comp(orc))
        sav_act.append(comp(rec))
    codes = np.concatenate(codes_all)
    savings = saving_attribution(np.concatenate(sav_or), np.concatenate(sav_act), codes)
    counts = {str(k): int(v) for k, v in zip(*np.unique(codes, return_counts=True))}
    # distillation: speed multiplier on a few features
    X = np.concatenate([r["X"] for r in tap.rows], 0).reshape(-1, len(meta["stock_names"]))
    m = np.concatenate([r["m"] for r in tap.rows], 0).ravel()
    use = [meta["stock_names"].index(n) for n in ["u_or/V", "qhat0/V", "qhat1/V", "qhat2/V", "D/sigma", "f2", "y/V"]]
    tree, r2, rules = distill_tree(X[:, use], [meta["stock_names"][i] for i in use], m)
    res = {"policy": kind, "aum": aum, "reason_code_counts": counts, "saving_by_reason_code_$M": savings,
           "distilled_tree_r2": r2, "distilled_rules": rules,
           "mean_abs_m_minus_1": float(np.abs(rec["m"] - 1).mean())}
    out.mkdir(parents=True, exist_ok=True)
    (out / "explain.json").write_text(json.dumps(res, indent=1))
    return res
