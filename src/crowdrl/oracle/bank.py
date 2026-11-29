"""Cache of LQ oracles across (policy kind, AUM, Y, beta) for domain randomisation."""
from __future__ import annotations

import numpy as np

from ..env.market import MarketConfig, Universe, signal_params
from ..impact.cost_model import linearised_lambda
from ..impact.propagator import exp_fit
from .riccati import LQProblem, LQSolution, solve_lq


class OracleBank:
    """kind: "P1" own-impact GP (no crowd, no transient); "P2" crowd-aware (+ transient in realistic mode)."""

    def __init__(self, uni: Universe, mcfg: MarketConfig, gamma_rel: float, delta: float, a_q: float,
                 theta: float = 0.5, z0: float = 0.01, lq_lambda: np.ndarray | None = None,
                 neutrality: np.ndarray | None = None):
        self.uni, self.mcfg = uni, mcfg
        self.gamma_rel, self.delta, self.a_q, self.theta, self.z0 = gamma_rel, delta, a_q, theta, z0
        self.B, self.Phi, _ = signal_params(mcfg, uni)
        self.lq_lambda = lq_lambda
        self.neutrality = neutrality
        self._cache: dict = {}

    def lam(self, Y: float) -> np.ndarray:
        if self.mcfg.mode == "lq":
            return self.lq_lambda * Y
        return linearised_lambda(Y, self.uni.sigma, self.uni.V, self.z0)

    def get(self, kind: str, aum: float, Y: float, beta: float) -> LQSolution:
        key = (kind, round(float(np.log(aum)), 4), round(float(Y), 4), round(float(beta), 4))
        if key in self._cache:
            return self._cache[key]
        lam = self.lam(Y)
        crowd = kind == "P2"
        transient = crowd and self.mcfg.mode == "realistic"
        a_D, g_D = exp_fit(beta) if transient else (0.5, 0.5)
        p = LQProblem(Sigma=self.uni.Sigma, B=self.B, Phi=self.Phi, lam=lam, gamma=self.gamma_rel / aum,
                      delta=self.delta, crowd=crowd, theta=self.theta, a_q=self.a_q, transient=transient,
                      a_D=a_D, g_D=g_D, neutrality=self.neutrality)
        sol = solve_lq(p)
        self._cache[key] = sol
        return sol
