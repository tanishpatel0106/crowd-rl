"""Linear-quadratic oracle solved by a discounted discrete algebraic Riccati equation.

Problem (spec, "Theoretical framework"), in the manager's dollar positions:

    max E sum_t delta^t [ x_t' B f_t - gamma/2 x_t' Sigma x_t - C_t ]
    C_t = 1/2 dx' Lam dx + theta dx' Lam q_t + dx' D_t           (D only if transient)

State  s_t = (y = x_{t-1}, f_t, q_t, D_t), control u = x_t.
    f_{t+1} = (I - Phi) f_t + eps,   q_{t+1} = a_q q_t + eta,
    D_{t+1} = a_D D_t + g Lam_I (x_t - x_{t-1} + q_t)       (linearised transient impact)

The stage cost is 1/2 z' M z with z = [s; u].  Noise only adds constants, so the
certainty-equivalent linear policy u = -K s is optimal.  We solve the DARE on the
sqrt(delta)-scaled system with scipy, check the residual, and fall back to value
iteration if scipy fails (the stage cost is indefinite because of x'Bf).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla


@dataclass
class LQProblem:
    Sigma: np.ndarray            # (N, N) return covariance (daily)
    B: np.ndarray                # (N, M) signal loadings, r = B f + u
    Phi: np.ndarray              # (M,) signal mean-reversion speeds
    lam: np.ndarray              # (N,) or (N, N) linear impact matrix Lambda
    gamma: float                 # risk aversion (1 / $M)
    delta: float = 0.9999        # discount factor
    crowd: bool = False          # include q state and co-impact term
    theta: float = 0.5
    a_q: float = 0.0             # AR(1) coefficient of crowd flow
    transient: bool = False      # include D state
    a_D: float = 0.5             # decay of carried dislocation
    g_D: float = 0.5             # share of same-day impact carried to next day
    lam_I: np.ndarray | None = None  # (N,) impact-per-dollar for D (defaults to 3/4 lam)
    neutrality: np.ndarray | None = None  # S (N, G): restrict x to {S'x = 0} (exactly, via a null-space basis)

    def lam_mat(self) -> np.ndarray:
        lam = np.asarray(self.lam, float)
        return np.diag(lam) if lam.ndim == 1 else lam


@dataclass
class LQSolution:
    K: np.ndarray                 # u = -K s
    X: np.ndarray                 # value: V(s) = -1/2 s' X s (+ const)
    blocks: dict = field(default_factory=dict)   # name -> slice into s
    residual: float = 0.0
    method: str = "dare"

    def target(self, y, f, q=None, D=None):
        """Oracle target position x_t (works for numpy (.., N) batches)."""
        s = assemble_state(self.blocks, y, f, q, D)
        return -s @ self.K.T

    def value(self, y, f, q=None, D=None):
        s = assemble_state(self.blocks, y, f, q, D)
        return -0.5 * np.einsum("...i,ij,...j->...", s, self.X, s)


def assemble_state(blocks, y, f, q=None, D=None):
    parts = [y, f]
    if "q" in blocks:
        parts.append(q)
    if "D" in blocks:
        parts.append(D)
    return np.concatenate(parts, axis=-1)


def build_lq(p: LQProblem):
    """Return (A, Bu, M, blocks) for the stage cost 1/2 [s;u]'M[s;u]."""
    N = p.Sigma.shape[0]
    Mf = p.B.shape[1]
    Lam = p.lam_mat()
    sizes = [("y", N), ("f", Mf)]
    if p.crowd:
        sizes.append(("q", N))
    if p.transient:
        sizes.append(("D", N))
    blocks, o = {}, 0
    for name, n in sizes:
        blocks[name] = slice(o, o + n)
        o += n
    ns = o
    nz = ns + N
    U = slice(ns, nz)
    M = np.zeros((nz, nz))

    def add_cross(a: slice, b: slice, C: np.ndarray):
        # adds a' C b to 1/2 z'Mz
        M[a, b] += C
        M[b, a] += C.T

    Y, F = blocks["y"], blocks["f"]
    # -x'Bf
    add_cross(U, F, -p.B)
    # gamma/2 x'Sigma x
    M[U, U] += p.gamma * p.Sigma
    # 1/2 (u - y)' Lam (u - y)
    Ls = 0.5 * (Lam + Lam.T)
    M[U, U] += Ls
    M[Y, Y] += Ls
    add_cross(U, Y, -Ls)
    if p.crowd:
        Q = blocks["q"]
        add_cross(U, Q, p.theta * Lam)
        add_cross(Y, Q, -p.theta * Lam)
    if p.transient:
        Dd = blocks["D"]
        add_cross(U, Dd, np.eye(N))
        add_cross(Y, Dd, -np.eye(N))

    A = np.zeros((ns, ns))
    Bu = np.zeros((ns, N))
    Bu[Y, :] = np.eye(N)
    A[F, F] = np.diag(1.0 - np.asarray(p.Phi, float))
    if p.crowd:
        A[blocks["q"], blocks["q"]] = p.a_q * np.eye(N)
    if p.transient:
        Dd = blocks["D"]
        lam_I = np.diag(p.lam_I) if p.lam_I is not None else 0.75 * Lam
        G = p.g_D * lam_I
        A[Dd, Dd] = p.a_D * np.eye(N)
        A[Dd, Y] += -G
        Bu[Dd, :] += G
        if p.crowd:
            A[Dd, blocks["q"]] += G
    return A, Bu, M, blocks


def _riccati_residual(X, A, Bu, Q, S, R, d):
    Ad, Bd = np.sqrt(d) * A, np.sqrt(d) * Bu
    G = Bd.T @ X @ Bd + R
    H = Ad.T @ X @ Bd + S
    rhs = Ad.T @ X @ Ad - H @ np.linalg.solve(G, H.T) + Q
    return np.abs(rhs - X).max() / max(1.0, np.abs(X).max())


def null_basis(S: np.ndarray) -> np.ndarray:
    """Orthonormal basis of {x : S'x = 0}."""
    if S is None or S.shape[1] == 0:
        return None
    u, sv, _ = np.linalg.svd(S, full_matrices=True)
    r = int((sv > 1e-10 * sv.max()).sum())
    return u[:, r:]


def solve_lq(p: LQProblem, tol: float = 1e-6, max_iter: int = 200_000) -> LQSolution:
    A, Bu, M, blocks = build_lq(p)
    ns = A.shape[0]
    Nb = null_basis(p.neutrality)
    if Nb is not None:
        # x_t = Nb v_t: optimise over v (the neutral subspace) and map back
        Tz = np.zeros((ns + Bu.shape[1], ns + Nb.shape[1]))
        Tz[:ns, :ns] = np.eye(ns)
        Tz[ns:, ns:] = Nb
        M = Tz.T @ M @ Tz
        Bu = Bu @ Nb
    Q, S, R = M[:ns, :ns], M[:ns, ns:], M[ns:, ns:]
    d = p.delta
    Ad, Bd = np.sqrt(d) * A, np.sqrt(d) * Bu
    X, method = None, "dare"
    try:
        X = sla.solve_discrete_are(Ad, Bd, Q, R, s=S)
        X = 0.5 * (X + X.T)
        res = _riccati_residual(X, A, Bu, Q, S, R, d)
        if not np.isfinite(res) or res > 1e-6:
            X = None
    except (np.linalg.LinAlgError, ValueError):
        X = None
    if X is None:
        # value iteration with doubling-free fixed point (robust, slower)
        method = "value_iteration"
        X = np.zeros((ns, ns))
        for _ in range(max_iter):
            G = Bd.T @ X @ Bd + R
            H = Ad.T @ X @ Bd + S
            Xn = Ad.T @ X @ Ad - H @ np.linalg.solve(G, H.T) + Q
            Xn = 0.5 * (Xn + Xn.T)
            if np.abs(Xn - X).max() < tol * max(1.0, np.abs(Xn).max()):
                X = Xn
                break
            X = Xn
    G = Bd.T @ X @ Bd + R
    H = Ad.T @ X @ Bd + S
    K = np.linalg.solve(G, H.T)
    res = _riccati_residual(X, A, Bu, Q, S, R, d)
    if Nb is not None:
        K = Nb @ K
    return LQSolution(K=K, X=X, blocks=blocks, residual=float(res), method=method)
