"""Historical replay with a counterfactual impact overlay (batched over windows).

Historical prices already contain the crowd's impact.  The manager adds only its *incremental* impact
on top of the estimated crowd flow q:

    I_inc,t = Y sigma [ ssqrt((u + q)/V) - ssqrt(q/V) ]          (concave: a trade can hide in crowd volume)
    D_inc,t = sum_{s<t} G(t-s) I_inc,s                          (power-law decay of the manager's own push)

Accounting (positions marked at the historical close; same convention as the simulator):

    cost_t = u_t ( e_t - r_t + D_inc,t + 2/3 I_inc,t ) + 1/2 s |u_t|
    pnl_t  = x_t r_{t+1} - cost_t

with e_t - r_t ~= -1/2 r^oc_t: uniform intraday execution relative to the close (buying on a day the
price rises intraday is cheaper than the close; the crowd's push shows up in r_{t+1} if it reverts).
The manager's own dislocation is charged in cost and never marked into prices, as in the simulator.
The replay uses the same observation dict as the synthetic env, so trained policies run unchanged.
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
    """E windows x T days x N stocks (NaN-free; missing returns already set to 0)."""
    ret_next: np.ndarray       # (E, T, N) r_{t+1}
    ret_oc: np.ndarray         # (E, T, N) intraday (open-to-close) return of day t
    f: np.ndarray              # (E, T, N, K) signals known at t
    mu: np.ndarray             # (E, T, N) alpha-model expected r_{t+1}
    q_hat: np.ndarray          # (E, T, H, N) crowd forecast known at t ($M)
    q_est: np.ndarray          # (E, T, N) crowd flow estimate on day t ($M), for the overlay
    crowd_glob: np.ndarray     # (E, T, 2K+1)
    V: np.ndarray              # (E, T, N) ADV ($M)
    sigma: np.ndarray          # (E, T, N)
    spread: np.ndarray         # (N,)
    Sigma: np.ndarray          # (N, N)
    days_to_event: np.ndarray  # (E, T, N)
    days_to_month_end: np.ndarray  # (E, T)
    start_dates: list


def replay(rd: ReplayData, policy, oracle_sol, aum: float, Y: float, beta: float, proj, gamma_rel: float,
           risk_cap: float = 0.015, pos_cap_adv: float = 1.0, turnover_cap: float = 0.3, loadings=None,
           init_frac: float = 0.5) -> dict:
    t_ = lambda a: torch.as_tensor(np.asarray(a), dtype=T64)
    E, T, N = rd.ret_next.shape
    K = rd.f.shape[-1]
    G = t_(kernel(T + 1, beta))
    Sigma = t_(rd.Sigma)
    gamma = gamma_rel / aum
    spr = t_(rd.spread)
    aum_t = torch.full((E,), aum, dtype=T64)
    risk = torch.full((E,), risk_cap * aum, dtype=T64)
    tau = torch.full((E,), turnover_cap * aum, dtype=T64)
    load = t_(loadings if loadings is not None else np.zeros(K))
    zero = torch.zeros(E, N, dtype=T64)
    # start from a feasible fraction of the Markowitz portfolio (as in the simulator)
    aim0 = torch.linalg.solve(Sigma, t_(rd.mu[:, 0]).T).T / gamma
    y, _ = proj(init_frac * aim0, zero, pos_cap_adv * t_(rd.V[:, 0]), risk, tau * 10)
    I_hist = []
    rec = {k: np.zeros((E, T)) for k in ["pnl", "cost", "turnover", "gross", "hist_exec", "own_impact", "carried", "spread"]}
    with torch.no_grad():
        for t in range(T):
            V, sig = t_(rd.V[:, t]), t_(rd.sigma[:, t])
            D = torch.einsum("s,esn->en", G[:t].flip(-1), torch.stack(I_hist, 1)) if t > 0 else zero
            q_obs = t_(rd.q_hat[:, t, 0])
            ft = t_(rd.f[:, t])
            parts = [y.numpy(), rd.f[:, t].reshape(E, -1)]
            if "q" in oracle_sol.blocks:
                parts.append(q_obs.numpy())
            if "D" in oracle_sol.blocks:
                parts.append(D.numpy())
            x_or = t_(-np.concatenate(parts, -1) @ oracle_sol.K.T)
            aim = torch.linalg.solve(Sigma, t_(rd.mu[:, t]).T).T / gamma
            obs = {"t": t, "y": y, "u_or": x_or - y, "x_or": x_or, "aim": aim, "f": ft, "q_hat": t_(rd.q_hat[:, t]),
                   "D": D, "crowd_glob": t_(rd.crowd_glob[:, t]), "dte": t_(rd.days_to_event[:, t]),
                   "dme": t_(rd.days_to_month_end[:, t]), "aum": aum_t, "Y": torch.full((E,), Y, dtype=T64),
                   "V": V, "sigma": sig, "spread": spr, "risk_cap": risk, "Sigma": Sigma,
                   "gamma": torch.full((E,), gamma, dtype=T64), "loadings": load}
            u_t, _ = policy(obs)
            u, _ = proj(u_t, y, pos_cap_adv * V, risk, tau)
            x = y + u
            qe = t_(rd.q_est[:, t])
            I_inc = Y * sig * (ssqrt((u + qe) / V) - ssqrt(qe / V))
            I_hist.append(I_inc)
            hist = u * (-0.5 * t_(rd.ret_oc[:, t]))
            own = u * (2.0 / 3.0) * I_inc
            car = u * D
            sp = 0.5 * spr * sabs(u)
            cost = (hist + own + car + sp).sum(-1)
            pnl = (x * t_(rd.ret_next[:, t])).sum(-1)
            for k, v in [("pnl", pnl), ("cost", cost), ("turnover", u.abs().sum(-1)), ("gross", x.abs().sum(-1)),
                         ("hist_exec", hist.sum(-1)), ("own_impact", own.sum(-1)), ("carried", car.sum(-1)),
                         ("spread", sp.sum(-1))]:
                rec[k][:, t] = v.numpy()
            y = x
    return rec
