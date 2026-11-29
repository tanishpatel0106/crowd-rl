"""Experiment 1 in miniature: in the LQ world the trained residual must collapse to the oracle."""
import numpy as np
import torch

from crowdrl.env.factory import build_world
from crowdrl.env.synthetic_env import sample_params
from crowdrl.policy.policies import OraclePolicy
from crowdrl.train.pathwise import train_pathwise

CFG = {"universe": {"N": 12, "n_sectors": 2}, "market": {"mode": "lq", "T": 21},
       "env": {"risk_cap": 1.0, "pos_cap_adv": 100.0, "turnover_cap": 100.0, "neutrality": "none",
               "projection": "fast", "lambda_res": 1e-4, "aum_grid": [500.0, 2500.0]}}


def _deviation(env, pol, seed=3):
    rng = np.random.default_rng(seed)
    data, _ = env.sample(16, rng)
    p = sample_params(env.ecfg, 16, rng)
    with torch.no_grad():
        a = env.rollout(data, p, pol, "P2", record=True)
        o = env.rollout(data, p, OraclePolicy(), "P2")
    gain = ((a["objective"] - o["objective"]) / a["aum"]).numpy()
    return np.abs(a["rec"]["m"] - 1).mean(), gain.mean(), gain.std() / 4


def test_residual_collapses_to_oracle():
    env = build_world(CFG)
    torch.manual_seed(0)
    pol0, _ = train_pathwise(env, "P3", iters=0, pool=32, init_scale=1.0, verbose=False)
    dev0, gain0, _ = _deviation(env, pol0)
    pol, _ = train_pathwise(env, "P3", iters=60, batch=16, pool=32, lr=2e-3, init_scale=1.0, verbose=False)
    dev1, gain1, se = _deviation(env, pol)
    assert dev1 < 0.5 * dev0              # deviations shrink toward m = 1
    assert gain1 > gain0                   # and the gap to the oracle closes
    assert gain1 < 3 * se + 1e-6           # cannot beat the optimal oracle (beyond noise)
