"""Build a complete synthetic world (universe, market, oracle bank, env) from config dicts."""
from __future__ import annotations

from dataclasses import fields

import numpy as np

from ..impact.cost_model import linearised_lambda
from ..oracle.bank import OracleBank
from .market import MarketConfig, UniverseConfig, estimate_a_q, make_universe
from .synthetic_env import EnvConfig, SyntheticEnv


def _mk(cls, d):
    d = d or {}
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})


def build_world(cfg: dict, projection: str | None = None):
    ucfg = _mk(UniverseConfig, cfg.get("universe"))
    mcfg = _mk(MarketConfig, cfg.get("market"))
    ecfg = _mk(EnvConfig, cfg.get("env"))
    if projection is not None:
        ecfg.projection = projection
    uni = make_universe(ucfg)
    lq_lambda = linearised_lambda(1.0, uni.sigma, uni.V) if mcfg.mode == "lq" else None
    a_q = estimate_a_q(mcfg, uni)
    bank = OracleBank(uni, mcfg, ecfg.gamma_rel, ecfg.delta, a_q, theta=ecfg.theta, lq_lambda=lq_lambda,
                      neutrality=uni.neutrality_matrix(ecfg.neutrality))
    env = SyntheticEnv(uni, mcfg, ecfg, bank, lq_lambda=lq_lambda)
    return env


def n_features(env) -> tuple[int, int]:
    K, H = len(env.mcfg.half_lives), env.mcfg.horizon
    n_stock = 4 + K + H + 1 + 4
    n_glob = (2 * K + 1) + 3 + 1
    return n_stock, n_glob
