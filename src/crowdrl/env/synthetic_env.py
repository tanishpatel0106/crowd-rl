"""Differentiable batched rollout of the synthetic market (torch).

Each step t, for a batch of E episodes:
    oracle target x_or = -K s_t,  s_t = (x_{t-1}, f_t, q_t^{obs}, D_t)
    policy proposes u_tilde, projection gives u (feasible), x_t = x_{t-1} + u
    cost (realistic): square-root co-impact on net flow + carried power-law dislocation + half spread
    cost (lq):        1/2 lam u^2 + theta lam u q
    pnl = x_t' r_{t+1}  (fundamental return; impact enters via cost, spec convention)
    reward = pnl - gamma/2 x'Sigma x - cost - residual penalty
Gradients flow through signals->features->network->projection->costs, i.e. a
pathwise (deep-hedging style) policy gradient.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..impact.cost_model import linear_cost, sqrt_cost
from ..impact.propagator import kernel
from .market import EpisodeData, MarketConfig, Universe, simulate_episode, stack_episodes

T64 = torch.float64


@dataclass
class EnvConfig:
    gamma_rel: float = 20.0         # risk aversion per $ of AUM (gamma = gamma_rel / AUM)
    delta: float = 0.9998
    risk_cap: float = 0.015         # daily ex-ante vol cap as fraction of AUM
    pos_cap_adv: float = 1.0        # |x_i| <= c * V_i
    turnover_cap: float = 0.30      # sum |u| <= tau * AUM per day
    neutrality: str = "sector"      # "sector" | "dollar" | "none"
    projection: str = "cvx"         # "cvx" | "fast"
    aum_grid: tuple = (100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 20000.0)
    Y_band: tuple = (0.7, 1.0, 1.3)
    beta_band: tuple = (0.3, 0.5, 0.7)
    theta: float = 0.5
    init_frac: float = 0.5          # x_0 = init_frac * Markowitz (projected)
    lambda_res: float = 1e-3        # residual penalty (in units of AUM-normalised reward)
    eps_tilt: float = 0.02          # |b| <= eps * V


@dataclass
class EpisodeParams:
    aum: np.ndarray
    Y: np.ndarray
    beta: np.ndarray


def sample_params(cfg: EnvConfig, E: int, rng, aum=None, Y=None, beta=None) -> EpisodeParams:
    pick = lambda band, v: np.full(E, v, float) if v is not None else rng.choice(np.asarray(band, float), E)
    return EpisodeParams(aum=pick(cfg.aum_grid, aum), Y=pick(cfg.Y_band, Y), beta=pick(cfg.beta_band, beta))


class SyntheticEnv:
    def __init__(self, uni: Universe, mcfg: MarketConfig, ecfg: EnvConfig, bank, lq_lambda=None):
        from ..policy.qp_layer import make_projection
        from .market import signal_params

        self.uni, self.mcfg, self.ecfg, self.bank = uni, mcfg, ecfg, bank
        self.N = len(uni.V)
        self.K = len(mcfg.half_lives)
        B, _, _ = signal_params(mcfg, uni)
        t = lambda a: torch.tensor(a, dtype=T64)
        self.B, self.Sigma, self.L = t(B), t(uni.Sigma), t(uni.L)
        self.V, self.sigma, self.spread = t(uni.V), t(uni.sigma), t(uni.spread)
        self.S = uni.neutrality_matrix(ecfg.neutrality)
        self.proj = make_projection(ecfg.projection, self.S, uni.L)
        self.lq_lambda = t(lq_lambda) if lq_lambda is not None else None
        self.loadings = t(np.asarray(mcfg.loadings))

    # ------------------------------------------------------------------
    def sample(self, E: int, rng, **kw):
        eps = [simulate_episode(self.mcfg, self.uni, rng) for _ in range(E)]
        return stack_episodes(eps), sample_params(self.ecfg, E, rng, **kw)

    def _oracle_mats(self, kind, params: EpisodeParams):
        """Stack per-episode K matrices and value matrices: (E, N, ns), (E, ns, ns)."""
        sols = [self.bank.get(kind, a, y, b) for a, y, b in zip(params.aum, params.Y, params.beta)]
        Ks = torch.tensor(np.stack([s.K for s in sols]), dtype=T64)
        Xs = torch.tensor(np.stack([s.X for s in sols]), dtype=T64)
        return Ks, Xs, sols[0].blocks

    @staticmethod
    def _state(blocks, y, f, q, D):
        parts = [y, f]
        if "q" in blocks:
            parts.append(q)
        if "D" in blocks:
            parts.append(D)
        return torch.cat(parts, -1)

    # ------------------------------------------------------------------
    def rollout(self, data: dict, params: EpisodeParams, policy, oracle_kind: str = "P2",
                record: bool = False, terminal: bool = True, expected_pnl: bool = False):
        """expected_pnl=True replaces x' r_{t+1} by x' E_t[r_{t+1}] in the objective (Rao-Blackwellised,
        unbiased since x_t is F_t-measurable; much lower gradient variance).  Recorded pnl stays realised."""
        cfg, mcfg = self.ecfg, self.mcfg
        E, T, N, K = data["f"].shape[0], mcfg.T, self.N, self.K
        tt = lambda a: torch.as_tensor(a, dtype=T64)
        f = tt(data["f"])                      # (E, T+1, N, K)
        rn = tt(data["ret_noise"])             # (E, T, N)
        q = tt(data["q"])                      # (E, T, N)
        qh = tt(data["q_hat"])                 # (E, T, H, N)
        cg = tt(data["crowd_glob"])
        dte = tt(data["days_to_event"])
        dme = tt(data["days_to_month_end"])
        aum = tt(params.aum)[:, None]
        Y = tt(params.Y)[:, None]
        gamma = cfg.gamma_rel / aum
        Ko, Xo, blocks = self._oracle_mats(oracle_kind, params)
        V, sig, spr = self.V, self.sigma, self.spread
        mu = sig * torch.einsum("etnk,k->etn", f, self.loadings)    # expected r_{t+1} given f_t
        markowitz = torch.linalg.solve(self.Sigma, mu.transpose(-1, -2)).transpose(-1, -2) / gamma[:, None, :]
        pos_lim = (cfg.pos_cap_adv * V).expand(E, N)
        sig_max = (cfg.risk_cap * aum[:, 0])
        tau_max = (cfg.turnover_cap * aum[:, 0])
        lam_lq = None
        if mcfg.mode == "lq":
            lam_lq = self.lq_lambda * Y
        Gs = torch.stack([torch.tensor(kernel(T + 1, b), dtype=T64) for b in params.beta])  # (E, T+1)
        # initial position: projected fraction of Markowitz
        x0_tilde = cfg.init_frac * markowitz[:, 0]
        zero = torch.zeros(E, N, dtype=T64)
        u0, _ = self.proj(x0_tilde, zero, pos_lim, sig_max, tau_max * 10)
        y = u0
        I_hist = []
        disc = 1.0
        total = torch.zeros(E, dtype=T64)
        rec = {k: [] for k in ["x", "u", "u_or", "x_or", "pnl", "cost", "risk", "pen", "m", "b", "alpha",
                               "spread", "own_impact", "crowd_alignment", "carried", "q", "q_obs"]} if record else None
        for t in range(T):
            # carried dislocation from past same-day impacts (power-law propagator)
            if mcfg.mode == "realistic" and t > 0:
                Ih = torch.stack(I_hist, 1)                         # (E, t, N)
                w = Gs[:, :t].flip(-1)                             # G(t-s) for s = 0..t-1
                D = torch.einsum("es,esn->en", w, Ih)
            else:
                D = zero
            q_obs = qh[:, t, 0] if mcfg.mode == "realistic" else q[:, t]
            ft = f[:, t].reshape(E, N * K)
            s = self._state(blocks, y, ft, q_obs, D)
            x_or = -torch.einsum("ens,es->en", Ko, s)
            u_or = x_or - y
            obs = {"t": t, "y": y, "u_or": u_or, "x_or": x_or, "aim": markowitz[:, t], "f": f[:, t],
                   "q_hat": qh[:, t] if mcfg.mode == "realistic" else qh[:, t], "D": D, "crowd_glob": cg[:, t],
                   "dte": dte[:, t], "dme": dme[:, t], "aum": aum[:, 0], "Y": Y[:, 0], "V": V, "sigma": sig,
                   "spread": spr, "risk_cap": sig_max, "Sigma": self.Sigma, "loadings": self.loadings,
                   "gamma": gamma[:, 0]}
            u_tilde, info = policy(obs)
            u, pst = self.proj(u_tilde, y, pos_lim, sig_max, tau_max, weights=(V.mean() / V).expand(E, N))
            x = y + u
            if mcfg.mode == "realistic":
                cost_n, comps, I = sqrt_cost(u, q[:, t], V, sig, Y, D, spr)
                I_hist.append(I)
            else:
                cost_n, comps = linear_cost(u, q[:, t], lam_lq, cfg.theta)
            cost = cost_n.sum(-1)
            r_next = mu[:, t] + rn[:, t]
            pnl = (x * r_next).sum(-1)
            pnl_obj = (x * mu[:, t]).sum(-1) if expected_pnl else pnl
            risk = 0.5 * gamma[:, 0] * torch.einsum("en,nm,em->e", x, self.Sigma, x)
            pen = info.get("penalty", torch.zeros(E, dtype=T64))
            reward = pnl_obj - risk - cost - cfg.lambda_res * aum[:, 0] * pen
            total = total + disc * reward
            disc *= cfg.delta
            if record:
                for k, v in [("x", x), ("u", u), ("u_or", u_or), ("x_or", x_or), ("pnl", pnl), ("cost", cost),
                             ("risk", risk), ("pen", pen), ("alpha", pst["alpha"]), ("q", q[:, t]), ("q_obs", q_obs)]:
                    rec[k].append(v.detach())
                for k in ["spread", "own_impact", "crowd_alignment", "carried"]:
                    rec[k].append(comps[k].detach())
                rec["m"].append(info.get("m", torch.ones_like(u)).detach())
                rec["b"].append(info.get("b", torch.zeros_like(u)).detach())
            y = x
        if terminal:
            # oracle value function as continuation value (exact in LQ mode)
            if mcfg.mode == "realistic":
                Ih = torch.stack(I_hist, 1)
                D = torch.einsum("es,esn->en", Gs[:, 1:T + 1].flip(-1), Ih)
            q_obs = q[:, T - 1] * self.bank.a_q if mcfg.mode == "lq" else qh[:, T - 1, 1]
            s = self._state(blocks, y, f[:, T].reshape(E, N * K), q_obs, D)
            total = total + disc * (-0.5 * torch.einsum("ei,eij,ej->e", s, Xo, s))
        out = {"objective": total, "aum": aum[:, 0]}
        if record:
            out["rec"] = {k: torch.stack(v, 1).numpy() for k, v in rec.items()}
        return out
