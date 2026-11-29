"""Co-impact cost model (torch, differentiable) and its linearisation.

Instantaneous impact of net flow (manager + crowd), square-root law:
    z = (dx + q) / V,   I = Y sigma sign(z) sqrt|z|
smoothed as  I = Y sigma z (z^2 + eps^2)^(-1/4)  so gradients are finite at z = 0.
Cost on day t (uniform intraday co-trading => average of the path = 2/3 I):
    C = dx (D + 2/3 I) + 1/2 s |dx|
"""
from __future__ import annotations

import numpy as np
import torch

EPS_Z = 1e-4  # participation smoothing (0.01% of ADV)


def ssqrt(z: torch.Tensor, eps: float = EPS_Z) -> torch.Tensor:
    """Smooth sign(z) sqrt|z| = z (z^2 + eps^2)^(-1/4)."""
    return z * (z * z + eps * eps) ** (-0.25)


def sabs(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt(x * x + eps * eps) - eps


def sqrt_impact(dx, q, V, sigma, Y):
    """Same-day impact I (fraction of price) of net flow."""
    return Y * sigma * ssqrt((dx + q) / V)


def sqrt_cost(dx, q, V, sigma, Y, D, spread):
    """Returns (total cost, components dict) in $M; all tensors broadcast (.., N)."""
    I = sqrt_impact(dx, q, V, sigma, Y)
    I_own = Y * sigma * ssqrt(dx / V)
    impact_total = dx * (2.0 / 3.0) * I
    own = dx * (2.0 / 3.0) * I_own
    comps = {
        "spread": 0.5 * spread * sabs(dx),
        "own_impact": own,
        "crowd_alignment": impact_total - own,  # >0 when aligned with crowd, <0 when opposed
        "carried": dx * D,
    }
    total = comps["spread"] + impact_total + comps["carried"]
    return total, comps, I


def linear_cost(dx, q, lam, theta, spread=None):
    """LQ cost 1/2 lam dx^2 + theta lam dx q (+ optional half spread)."""
    own = 0.5 * lam * dx * dx
    crowd = theta * lam * dx * q
    comps = {"own_impact": own, "crowd_alignment": crowd, "carried": torch.zeros_like(dx),
             "spread": 0.5 * spread * sabs(dx) if spread is not None else torch.zeros_like(dx)}
    return own + crowd + comps["spread"], comps


def linearised_lambda(Y, sigma, V, z0: float = 0.01) -> np.ndarray:
    """Local slope so that 1/2 lam dx^2 = (2/3) Y sigma |dx|^1.5 / sqrt(V) at dx = z0 V.

    => lam = (4/3) Y sigma / (sqrt(z0) V)   [1/$M]
    """
    return (4.0 / 3.0) * Y * np.asarray(sigma) / (np.sqrt(z0) * np.asarray(V))
