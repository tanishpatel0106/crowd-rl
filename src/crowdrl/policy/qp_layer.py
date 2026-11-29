"""Constraint projection layers.

Feasible set (spec, "Constraint projection layer"), with x = x_{t-1} + u:
    risk:       ||L' x||_2 <= sigma_max                 (Sigma = L L')
    position:   |x_i| <= pos_lim_i  (= c * V_i)
    turnover:   ||u||_1 <= tau_max
    neutrality: S' x = 0                                (sector / dollar neutral)

`CvxProjection`  : exact argmin ||W^{1/2}(u - u_tilde)||^2 via cvxpylayers (differentiable).
`FastProjection` : closed-form, differentiable and *exactly feasible* surrogate:
                   alternating neutrality/box projections, then a single step-size
                   alpha in [0,1] along the proposed trade so that every
                   constraint holds (all constraints are convex and x_{t-1} is
                   feasible, so x_{t-1} + alpha * u is feasible for small alpha).
Both guarantee feasibility; the cvx layer is the reference, the fast layer is
~100x cheaper and is used for long training runs.
"""
from __future__ import annotations

import numpy as np
import torch


def _neutral_projector(S: np.ndarray) -> np.ndarray:
    """P = I - S (S'S)^-1 S' (projection onto {S'x = 0})."""
    return np.eye(S.shape[0]) - S @ np.linalg.pinv(S.T @ S) @ S.T


class FastProjection:
    def __init__(self, S: np.ndarray, L: np.ndarray, n_alt: int = 3):
        self.P = torch.tensor(_neutral_projector(S), dtype=torch.float64)
        self.S = torch.tensor(S, dtype=torch.float64)
        self.Lt = torch.tensor(L.T, dtype=torch.float64)
        self.n_alt = n_alt

    def _neutral_on_free(self, x, pos_lim):
        """Remove the neutrality residual S'x using only names strictly inside their box."""
        S = self.S.to(x)
        if S.shape[1] == 0:
            return x
        free = (x.abs() < pos_lim * (1 - 1e-9)).to(x.dtype)               # (E, N)
        r = x @ S                                                          # (E, G)
        SMS = torch.einsum("ng,en,nh->egh", S, free, S) + 1e-12 * torch.eye(S.shape[1], dtype=x.dtype)
        lam = torch.linalg.solve(SMS, r.unsqueeze(-1)).squeeze(-1)         # (E, G)
        return x - free * (lam @ S.T)

    def __call__(self, u_tilde, x_prev, pos_lim, sigma_max, tau_max, weights=None):
        P = self.P.to(u_tilde)
        Lt = self.Lt.to(u_tilde)
        clamp = lambda z: torch.maximum(torch.minimum(z, pos_lim), -pos_lim)
        x = x_prev + u_tilde
        for _ in range(self.n_alt):
            x = clamp(x @ P.T)
        for _ in range(3):
            x = clamp(self._neutral_on_free(x, pos_lim))
        x = self._neutral_on_free(x, pos_lim)
        u = x - x_prev
        one = torch.ones_like(u[..., 0])
        # box: |x_prev + a u| <= lim  (x_prev feasible)
        pos_room = torch.where(u > 0, (pos_lim - x_prev) / u.clamp(min=1e-12),
                               torch.where(u < 0, (-pos_lim - x_prev) / u.clamp(max=-1e-12), torch.full_like(u, 1e9)))
        a_box = pos_room.clamp(min=0).min(-1).values
        # turnover
        l1 = u.abs().sum(-1)
        a_turn = torch.where(l1 > 0, tau_max / l1.clamp(min=1e-12), one * 1e9)
        # risk: ||L'(x_prev + a u)||^2 <= s^2  -> quadratic in a
        Lx, Lu = x_prev @ Lt.T, u @ Lt.T
        aa, bb, cc = (Lu * Lu).sum(-1), 2 * (Lx * Lu).sum(-1), (Lx * Lx).sum(-1) - sigma_max ** 2
        disc = (bb * bb - 4 * aa * cc).clamp(min=0)
        a_risk = torch.where(aa > 1e-18, (-bb + torch.sqrt(disc)) / (2 * aa).clamp(min=1e-18), one * 1e9)
        a_risk = torch.where(cc > 0, torch.zeros_like(a_risk), a_risk)  # infeasible start: freeze
        alpha = torch.stack([one, a_box, a_turn, a_risk], -1).min(-1).values.clamp(0, 1)
        stats = {"alpha": alpha.detach()}
        return alpha.unsqueeze(-1) * u, stats


class CvxProjection:
    """Exact weighted projection using cvxpylayers (Clarabel / diffcp)."""

    def __init__(self, S: np.ndarray, L: np.ndarray):
        import cvxpy as cp
        from cvxpylayers.torch import CvxpyLayer

        N = S.shape[0]
        u = cp.Variable(N)
        w_sqrt = cp.Parameter(N, nonneg=True)
        wu_tilde = cp.Parameter(N)          # w_sqrt * u_tilde (keeps the problem DPP)
        x_prev = cp.Parameter(N)
        Lx = cp.Parameter(L.shape[1])       # L' x_prev
        pos_lim = cp.Parameter(N, nonneg=True)
        sig = cp.Parameter(nonneg=True)
        tau = cp.Parameter(nonneg=True)
        Snx = cp.Parameter(S.shape[1])      # -S' x_prev
        cons = [cp.norm(L.T @ u + Lx, 2) <= sig,
                cp.abs(x_prev + u) <= pos_lim,
                cp.norm(u, 1) <= tau]
        if S.shape[1] > 0:
            cons.append(S.T @ u == Snx)
        else:
            Snx = cp.Parameter(1)  # unused placeholder keeps the parameter list fixed
            cons.append(0 * Snx == 0)
        obj = cp.Minimize(cp.sum_squares(cp.multiply(w_sqrt, u) - wu_tilde))
        prob = cp.Problem(obj, cons)
        assert prob.is_dpp()
        self.layer = CvxpyLayer(prob, parameters=[w_sqrt, wu_tilde, x_prev, Lx, pos_lim, sig, tau, Snx],
                                variables=[u])
        self.Lt = torch.tensor(L.T, dtype=torch.float64)
        self.St = torch.tensor(S.T, dtype=torch.float64)
        self.fallback = FastProjection(S, L)

    def __call__(self, u_tilde, x_prev, pos_lim, sigma_max, tau_max, weights=None):
        if weights is None:
            weights = torch.ones_like(u_tilde)
        ws = torch.sqrt(weights)
        Lx = x_prev @ self.Lt.to(x_prev).T
        Snx = -(x_prev @ self.St.to(x_prev).T) if self.St.shape[0] > 0 else torch.zeros(x_prev.shape[0], 1, dtype=x_prev.dtype)
        sig = torch.as_tensor(sigma_max, dtype=u_tilde.dtype).expand(u_tilde.shape[:-1]).contiguous()
        tau = torch.as_tensor(tau_max, dtype=u_tilde.dtype).expand(u_tilde.shape[:-1]).contiguous()
        try:
            (u,) = self.layer(ws, ws * u_tilde, x_prev, Lx, pos_lim, sig, tau, Snx,
                              solver_args={"eps": 1e-8, "max_iters": 10_000})
            # tiny solver tolerance violations: pull back to exact feasibility with the fast step
            u, st = self.fallback(u, x_prev, pos_lim, sigma_max * (1 + 1e-9), tau_max * (1 + 1e-9))
            return u, st
        except Exception:  # solver failure -> safe fallback (still exactly feasible)
            return self.fallback(u_tilde, x_prev, pos_lim, sigma_max, tau_max)


def make_projection(kind: str, S: np.ndarray, L: np.ndarray):
    return CvxProjection(S, L) if kind == "cvx" else FastProjection(S, L)
