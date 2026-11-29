"""Historical replay with a counterfactual impact overlay.

Historical prices already contain the crowd's impact.  The manager's
counterfactual adds only its *incremental* impact:
    I_inc,t = I(z_own+crowd) - I(z_crowd),   D_inc,t = sum_{s<t} G(t-s) I_inc,s
Accounting (implementation shortfall vs prior close, uniform intraday execution):
    cost_t = dx_t ( 1/2 r^oc_t + 2/3 I_inc,t + D_inc,t ) + 1/2 s |dx_t|
    pnl_t  = x_t ( r_{t+1} + D_inc,{t+1} - D_inc,t )       (marks include the overlay)
where r^oc is the historical open-to-close return (use the close-to-close
return when open prices are unavailable) - it already contains the crowd's push,
so trading with the crowd buys at pushed prices and trading against it buys cheap.

The replay reuses the policy interface of the synthetic env (obs dict), so a
policy trained in simulation can be evaluated historically unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..impact.cost_model import sabs, ssqrt
from ..impact.propagator import kernel

T64 = torch.float64


@dataclass
class ReplayData:
    """Arrays for one window of T days over a fixed set of N names (NaN-free after filtering)."""
    ret_next: np.ndarray       # (T, N) r_{t+1}
    ret_oc: np.ndarray         # (T, N) intraday return of day t
    f: np.ndarray              # (T, N, K) signals known at t
    mu: np.ndarray             # (T, N) alpha-model expected return
    q_hat: np.ndarray          # (T, H, N) crowd forecast known at t
    q_est: np.ndarray          # (T, N) ex-post crowd flow estimate (for the overlay)
    crowd_glob: np.ndarray     # (T, 2K+1)
    V: np.ndarray              # (T, N) ADV ($M)
    sigma: np.ndarray          # (T, N)
    spread: np.ndarray         # (T, N)
    Sigma: np.ndarray          # (N, N) risk model for the window
    days_to_event: np.ndarray  # (T, N)
    days_to_month_end: np.ndarray  # (T,)


def replay(rd: ReplayData, policy, oracle_sol, aum: float, Y: float, beta: float, proj, gamma_rel: float,
           risk_cap: float = 0.015, pos_cap_adv: float = 1.0, turnover_cap: float = 0.3, loadings=None):
    t_ = lambda a: torch.as_tensor(a, dtype=T64)
    T, N = rd.ret_next.shape
    G = t_(kernel(T + 1, beta))
    Sigma = t_(rd.Sigma)
    gamma = gamma_rel / aum
    y = torch.zeros(1, N, dtype=T64)
    Iinc, D_prev = [], torch.zeros(1, N, dtype=T64)
    rows = []
    K = rd.f.shape[-1]
    for t in range(T):
        V, sig, spr = t_(rd.V[t])[None], t_(rd.sigma[t])[None], t_(rd.spread[t])[None]
        D = torch.einsum("s,esn->en", G[:t].flip(-1), torch.stack(Iinc, 1)) if t > 0 else torch.zeros(1, N, dtype=T64)
        q_obs = t_(rd.q_hat[t, 0])[None]
        s = np.concatenate([y.numpy(), rd.f[t].reshape(1, -1)] + ([q_obs.numpy()] if "q" in oracle_sol.blocks else [])
                           + ([D.numpy()] if "D" in oracle_sol.blocks else []), -1)
        x_or = t_(-s @ oracle_sol.K.T)
        aim = torch.linalg.solve(Sigma, t_(rd.mu[t])) / gamma
        obs = {"t": t, "y": y, "u_or": x_or - y, "x_or": x_or, "aim": aim[None], "f": t_(rd.f[t])[None],
               "q_hat": t_(rd.q_hat[t])[None], "D": D, "crowd_glob": t_(rd.crowd_glob[t])[None],
               "dte": t_(rd.days_to_event[t])[None], "dme": t_([rd.days_to_month_end[t]]),
               "aum": t_([aum]), "Y": t_([Y]), "V": V[0], "sigma": sig[0], "spread": spr[0],
               "risk_cap": t_([risk_cap * aum]), "Sigma": Sigma, "gamma": t_([gamma]),
               "loadings": t_(loadings if loadings is not None else np.zeros(K))}
        with torch.no_grad():
            u_t, info = policy(obs)
            u, _ = proj(u_t, y, pos_cap_adv * V, t_([risk_cap * aum]), t_([turnover_cap * aum]))
        x = y + u
        qe = t_(rd.q_est[t])[None]
        I_inc = Y * sig * (ssqrt((u + qe) / V) - ssqrt(qe / V))
        Iinc.append(I_inc)
        cost = (u * (0.5 * t_(rd.ret_oc[t])[None] + (2 / 3) * I_inc + D) + 0.5 * spr * sabs(u)).sum()
        D_next = torch.einsum("s,esn->en", G[:t + 1].flip(-1), torch.stack(Iinc, 1))
        pnl = (x * (t_(rd.ret_next[t])[None] + D_next - D)).sum()
        rows.append({"pnl": float(pnl), "cost": float(cost), "turnover": float(u.abs().sum()),
                     "risk": float(0.5 * gamma * (x @ Sigma @ x.T)), "gross": float(x.abs().sum())})
        y = x
    return rows
