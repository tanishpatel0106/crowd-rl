"""Interacting-multiple-model (IMM) Kalman filter for latent factor capital kappa.

State per strategy k: (kappa_t, kappa_{t-1}) so that both a level reading
(trade-vector coefficient, 13F level anchor) and a change reading (holdings
coefficient, which picks up unwind liquidation) are linear measurements.

Regimes:
    normal: kappa_{t+1} = kappa_t + w,              w ~ N(0, q_n)
    unwind: kappa_{t+1} = (1 - c) kappa_t + w,      w ~ N(0, q_u)
Markov switching with transition matrix Pi.

Mixed frequency: each call to `step` predicts one day and then applies whatever
measurements arrived that day (any subset, possibly none).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class IMMConfig:
    K: int
    q_normal: np.ndarray         # (K,) daily random-walk variance
    q_unwind: np.ndarray         # (K,)
    unwind_speed: float = 0.08   # c
    p_enter: float = 0.002       # normal -> unwind
    p_exit: float = 0.15         # unwind -> normal


@dataclass
class IMMState:
    mean: list = field(default_factory=list)   # per regime (2K,)
    cov: list = field(default_factory=list)    # per regime (2K, 2K)
    prob: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))


class IMMFilter:
    def __init__(self, cfg: IMMConfig, kappa0: np.ndarray, var0: np.ndarray):
        self.cfg = cfg
        K = cfg.K
        self.K = K
        m = np.concatenate([kappa0, kappa0])
        P = np.diag(np.concatenate([var0, var0]))
        self.state = IMMState(mean=[m.copy(), m.copy()], cov=[P.copy(), P.copy()], prob=np.array([0.999, 0.001]))
        self.Pi = np.array([[1 - cfg.p_enter, cfg.p_enter], [cfg.p_exit, 1 - cfg.p_exit]])
        I = np.eye(K)
        Z = np.zeros((K, K))
        self.F = [np.block([[I, Z], [I, Z]]), np.block([[(1 - cfg.unwind_speed) * I, Z], [I, Z]])]
        self.Q = [np.diag(np.concatenate([cfg.q_normal, np.full(K, 1e-12)])),
                  np.diag(np.concatenate([cfg.q_unwind, np.full(K, 1e-12)]))]
        self.innovations: list[np.ndarray] = []   # standardised innovations (filter health)

    # ---- one day ---------------------------------------------------------
    def step(self, measurements: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None, r_scale: float = 1.0):
        """measurements: list of (H (m,2K), z (m,), R (m,) or (m,m)); every R is multiplied by r_scale."""
        st = self.state
        # 1) mixing
        c = self.Pi.T @ st.prob                   # predicted regime probs
        mix = (self.Pi * st.prob[:, None]) / np.maximum(c[None, :], 1e-300)  # mix[i,j] = P(i | j)
        m0, P0 = [], []
        for j in range(2):
            mj = sum(mix[i, j] * st.mean[i] for i in range(2))
            Pj = sum(mix[i, j] * (st.cov[i] + np.outer(st.mean[i] - mj, st.mean[i] - mj)) for i in range(2))
            m0.append(mj)
            P0.append(Pj)
        # 2) per-regime predict + update
        lik = np.ones(2)
        new_m, new_P = [], []
        for j in range(2):
            m = self.F[j] @ m0[j]
            P = self.F[j] @ P0[j] @ self.F[j].T + self.Q[j]
            if measurements:
                H = np.vstack([h for h, _, _ in measurements])
                z = np.concatenate([zz for _, zz, _ in measurements])
                R = r_scale * _block_diag([np.diag(r) if np.ndim(r) == 1 else r for _, _, r in measurements])
                S = H @ P @ H.T + R
                nu = z - H @ m
                Kg = np.linalg.solve(S, H @ P).T
                m = m + Kg @ nu
                P = (np.eye(len(m)) - Kg @ H) @ P
                sign, logdet = np.linalg.slogdet(S)
                lik[j] = np.exp(-0.5 * (nu @ np.linalg.solve(S, nu) + logdet + len(z) * np.log(2 * np.pi)))
                if j == 0:
                    L = np.linalg.cholesky(S + 1e-12 * np.eye(len(z)))
                    self.innovations.append(np.linalg.solve(L, nu))
            new_m.append(m)
            new_P.append(0.5 * (P + P.T))
        prob = lik * c
        prob = prob / prob.sum() if prob.sum() > 0 else c
        self.state = IMMState(mean=new_m, cov=new_P, prob=prob)
        return self.summary()

    def summary(self):
        st = self.state
        m = st.prob[0] * st.mean[0] + st.prob[1] * st.mean[1]
        P = sum(st.prob[j] * (st.cov[j] + np.outer(st.mean[j] - m, st.mean[j] - m)) for j in range(2))
        K = self.K
        return {"kappa_mean": m[:K].copy(), "kappa_var": np.diag(P)[:K].copy(), "p_unwind": float(st.prob[1])}

    # ---- measurement helpers --------------------------------------------
    def H_level(self, idx=None):
        K = self.K
        idx = np.arange(K) if idx is None else np.atleast_1d(idx)
        H = np.zeros((len(idx), 2 * K))
        H[np.arange(len(idx)), idx] = 1.0
        return H

    def H_change(self, idx=None):
        K = self.K
        idx = np.arange(K) if idx is None else np.atleast_1d(idx)
        H = np.zeros((len(idx), 2 * K))
        H[np.arange(len(idx)), idx] = 1.0
        H[np.arange(len(idx)), K + idx] = -1.0
        return H


def _block_diag(mats):
    n = sum(m.shape[0] for m in mats)
    out = np.zeros((n, n))
    o = 0
    for m in mats:
        k = m.shape[0]
        out[o:o + k, o:o + k] = m
        o += k
    return out
