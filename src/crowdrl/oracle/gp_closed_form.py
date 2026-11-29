"""Garleanu-Pedersen (2013) closed form and its crowd-aware extension.

Discount convention.  GP write the objective as
    sum (1-rho)^{t+1} (x'Bf - gamma/2 x'Sigma x) - (1-rho)^t/2 dx' Lam_GP dx.
The spec writes every term at date t with discount delta^t.  Dividing GP's
objective by (1-rho) shows the two are identical with
    delta = 1 - rho,   Lam_GP = delta * Lam_spec.
So with Lam_spec = lam * Sigma we use lam_GP = delta * lam inside GP's formulas.
`tests/test_gp_closed_form.py` checks this mapping against the Riccati solver.

Crowd-aware extension (spec "Result: crowd flow is an extra signal"):
    alpha^c_t = theta Lam (delta E_t q_{t+1} - q_t) = theta Lam (delta a_q - 1) q_t
so q is N extra signals with loading theta Lam (delta a_q - 1) and decay 1 - a_q.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def gp_a(gamma: float, lam_gp: float, rho: float) -> float:
    """Positive root of GP's quadratic (their Proposition 1)."""
    g, l, d = gamma, lam_gp, 1.0 - rho
    b = g * d + l * rho
    return (-b + np.sqrt(b * b + 4.0 * g * l * d * d)) / (2.0 * d)


@dataclass
class GPPolicy:
    rate: float          # a / lam_GP: fraction of the gap closed each period
    aim_matrix: np.ndarray  # aim = aim_matrix @ f_tilde

    def target(self, x_prev: np.ndarray, f_tilde: np.ndarray) -> np.ndarray:
        aim = f_tilde @ self.aim_matrix.T
        return (1.0 - self.rate) * x_prev + self.rate * aim


def gp_policy(Sigma: np.ndarray, B: np.ndarray, Phi: np.ndarray, gamma: float, lam: float,
              delta: float) -> GPPolicy:
    """GP policy for Lam_spec = lam * Sigma (spec convention)."""
    rho = 1.0 - delta
    lam_gp = delta * lam
    a = gp_a(gamma, lam_gp, rho)
    Phi = np.diag(np.asarray(Phi, float))
    inner = np.linalg.inv(np.eye(Phi.shape[0]) + (a / gamma) * Phi)
    aim = np.linalg.solve(gamma * Sigma, B @ inner)
    return GPPolicy(rate=a / lam_gp, aim_matrix=aim)


def crowd_gp_policy(Sigma, B, Phi, gamma, lam, delta, theta, a_q) -> GPPolicy:
    """Crowd-aware GP: augment signals with q (N extra signals). Requires Lam = lam * Sigma."""
    N = Sigma.shape[0]
    Lam = lam * Sigma
    B_t = np.concatenate([B, theta * Lam * (delta * a_q - 1.0)], axis=1)
    Phi_t = np.concatenate([np.asarray(Phi, float), np.full(N, 1.0 - a_q)])
    return gp_policy(Sigma, B_t, Phi_t, gamma, lam, delta)
