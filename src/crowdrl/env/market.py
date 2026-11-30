"""Synthetic market: universe, signals, crowd capital, crowd flow, and filter outputs.

Everything exogenous to the manager is generated here in numpy (it does not
depend on the manager's actions), then handed to the torch rollout.

Two modes:
  mode="lq"        Linear-quadratic world where the analytical oracle is optimal:
                   q_t is AR(1) and observed, impact is linear and temporary.
                   Used for oracle recovery.
  mode="realistic" Crowd strategies trade the canonical signals on public
                   calendars with an execution profile; capital kappa is latent
                   (random walk + rare unwinds); the manager sees the IMM-filtered
                   forecast of the crowd's flow; impact is square-root on net flow
                   with power-law decay.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from ..crowd.cross_section import daily_kappa_readings
from ..crowd.forecast import forecast_path
from ..crowd.imm_filter import IMMConfig, IMMFilter
from ..factors.execution_profile import default_profile
from ..factors.signals import long_short_weights
from ..factors.trade_vectors import apply_execution_profile


@dataclass
class UniverseConfig:
    N: int = 40
    n_sectors: int = 4
    vol_low: float = 0.012          # daily vol range
    vol_high: float = 0.028
    adv_median: float = 300.0       # $M daily dollar volume
    adv_disp: float = 0.7
    seed: int = 7
    calibration_file: str = ""      # results/calibration_universe.npz from `crowdrl calibrate` (overrides the above)


@dataclass
class MarketConfig:
    mode: str = "realistic"
    T: int = 63                     # episode length (one quarter)
    burn: int = 126                 # crowd/filter warm-up before the episode
    signal_names: tuple = ("value", "momentum", "reversal")
    half_lives: tuple = (250.0, 60.0, 5.0)
    loadings: tuple = (0.010, 0.015, 0.020)   # expected daily return per unit signal, in units of sigma
    # crowd
    kappa0: tuple = (800.0, 1500.0, 400.0)    # $M following each canonical strategy
    rebalance_every: tuple = (63, 21, 5)      # days
    profile_S: int = 4
    kappa_rw: float = 0.004                   # daily RW sd as fraction of kappa0
    p_unwind: float = 0.002
    unwind_speed: float = 0.08
    p_exit: float = 0.15
    noise_flow: float = 0.03                  # other investors' OI sd as fraction of ADV
    crowd_assumed: bool = False               # crowd capital is a stated scenario (Gate A failed), not measured
    anchor_every: int = 63                    # 13F quarterly anchor
    anchor_lag: int = 45
    anchor_noise: float = 0.05
    horizon: int = 5                          # forecast horizon for features
    # lq mode
    a_q: float = 0.6
    q_sd: float = 0.02                        # AR(1) innovation sd as fraction of ADV


@dataclass
class Universe:
    sigma: np.ndarray
    V: np.ndarray
    spread: np.ndarray
    Sigma: np.ndarray
    L: np.ndarray
    sectors: np.ndarray       # (N, G) one-hot

    def neutrality_matrix(self, kind: str = "sector") -> np.ndarray:
        """Columns of S for S'x = 0.  "sector" (implies dollar neutral), "dollar", or "none" (zero columns)."""
        if kind == "sector":
            return self.sectors
        if kind == "dollar":
            return np.ones((len(self.V), 1))
        if kind == "none":
            return np.zeros((len(self.V), 0))
        raise ValueError(kind)


def make_universe(cfg: UniverseConfig) -> Universe:
    if cfg.calibration_file:
        z = np.load(cfg.calibration_file, allow_pickle=False)
        Sigma = np.asarray(z["Sigma"], float)
        Sigma = 0.5 * (Sigma + Sigma.T) + 1e-10 * np.eye(len(Sigma))
        labels = z["sectors"].astype(str)
        groups = sorted(set(labels))
        sectors = np.stack([(labels == g).astype(float) for g in groups], 1)
        return Universe(sigma=np.sqrt(np.diag(Sigma)), V=np.asarray(z["V"], float), spread=np.asarray(z["spread"], float),
                        Sigma=Sigma, L=np.linalg.cholesky(Sigma), sectors=sectors)
    rng = np.random.default_rng(cfg.seed)
    N, G = cfg.N, cfg.n_sectors
    sigma = rng.uniform(cfg.vol_low, cfg.vol_high, N)
    sec = np.arange(N) % G
    sectors = np.eye(G)[sec]
    mkt_beta = rng.uniform(0.7, 1.3, N)
    mkt_vol, sec_vol = 0.009, 0.006
    load = np.column_stack([mkt_beta * mkt_vol, sectors * sec_vol])
    sys_var = (load ** 2).sum(1)
    idio = np.maximum(sigma ** 2 - sys_var, (0.4 * sigma) ** 2)
    Sigma = load @ load.T + np.diag(idio)
    sigma = np.sqrt(np.diag(Sigma))
    V = cfg.adv_median * np.exp(cfg.adv_disp * rng.standard_normal(N))
    spread = np.clip(8e-4 * (cfg.adv_median / V) ** 0.3, 2e-4, 3e-3)
    return Universe(sigma=sigma, V=V, spread=spread, Sigma=Sigma, L=np.linalg.cholesky(Sigma), sectors=sectors)


def signal_params(cfg: MarketConfig, uni: Universe):
    """B (N, N*K) and Phi (N*K,) for the flattened signal vector f[i*K + k]."""
    K, N = len(cfg.half_lives), len(uni.V)
    phi = 1.0 - 0.5 ** (1.0 / np.asarray(cfg.half_lives))
    B = np.zeros((N, N * K))
    for i in range(N):
        for k in range(K):
            B[i, i * K + k] = cfg.loadings[k] * uni.sigma[i]
    return B, np.tile(phi, N), phi


@dataclass
class EpisodeData:
    f: np.ndarray            # (T+1, N, K)
    ret_noise: np.ndarray    # (T, N)
    q: np.ndarray            # (T, N) realised crowd flow ($M)
    q_hat: np.ndarray        # (T, H, N) forecast available at t (h = 0 is today)
    crowd_glob: np.ndarray   # (T, 2K + 1)  kappa_hat/kappa0, sd/kappa0, p_unwind
    days_to_event: np.ndarray  # (T, N) days to next scheduled crowd trade in that name (/21)
    days_to_month_end: np.ndarray  # (T,)
    kappa: np.ndarray        # (T, K) true capital
    regime: np.ndarray       # (T,) 1 = unwind
    meta: dict = field(default_factory=dict)


def _simulate_signals(rng, T, N, phi):
    K = len(phi)
    f = np.zeros((T, N, K))
    f[0] = rng.standard_normal((N, K))
    sd = np.sqrt(1 - (1 - phi) ** 2)
    for t in range(1, T):
        f[t] = (1 - phi) * f[t - 1] + sd * rng.standard_normal((N, K))
    return f


def simulate_episode(cfg: MarketConfig, uni: Universe, rng: np.random.Generator) -> EpisodeData:
    N = len(uni.V)
    _, _, phi = signal_params(cfg, uni)
    K = len(phi)
    T, burn, H = cfg.T, cfg.burn, cfg.horizon
    TT = burn + T + H + 1
    f_all = _simulate_signals(rng, TT, N, phi)
    mu = uni.sigma[None, :] * np.einsum("tnk,k->tn", f_all, np.asarray(cfg.loadings))
    ret = mu[:-1] + rng.standard_normal((TT - 1, N)) @ uni.L.T           # r_{t+1}
    ret_t = np.vstack([np.zeros((1, N)), ret])                           # r_t realised at t
    sl = slice(burn, burn + T)
    if cfg.mode == "lq":
        q = np.zeros((TT, N))
        for t in range(1, TT):
            q[t] = cfg.a_q * q[t - 1] + cfg.q_sd * uni.V * rng.standard_normal(N)
        qh = np.stack([q[t:t + H] * 1.0 for t in range(TT - H)])[:, :, :]
        # in LQ mode only q_t is used by the oracle; forecasts are the AR(1) projection
        qh = np.stack([np.stack([cfg.a_q ** h * q[t] for h in range(H)]) for t in range(TT - H)])
        return EpisodeData(
            f=f_all[burn:burn + T + 1], ret_noise=(ret - mu[:-1])[sl], q=q[sl], q_hat=qh[sl],
            crowd_glob=np.zeros((T, 2 * K + 1)), days_to_event=np.zeros((T, N)),
            days_to_month_end=((20 - np.arange(T)) % 21) / 21.0, kappa=np.zeros((T, K)), regime=np.zeros(T),
            meta={"mode": "lq"})

    # ---------------- realistic crowd ----------------
    omega = default_profile(cfg.profile_S)
    kappa0 = np.asarray(cfg.kappa0, float)
    offset = rng.integers(0, 63)  # calendar phase
    form = np.zeros((K, TT), bool)
    for k, every in enumerate(cfg.rebalance_every):
        form[k] = ((np.arange(TT) + offset) % every) == every - 1
    held = np.zeros((K, TT, N))
    d = np.zeros((K, TT, N))
    for k in range(K):
        w = np.zeros(N)
        for t in range(TT):
            if t > 0:
                r = ret_t[t]
                w = w * (1 + r) / max(1 + (w * r).sum(), 1e-6)
            if form[k, t]:
                tgt = long_short_weights(f_all[t, :, k], mode="rank")
                d[k, t] = tgt - w
                w = tgt
            held[k, t] = w
    X = np.stack([apply_execution_profile(d[k], omega) for k in range(K)])  # (K, TT, N)
    # latent capital with regime switching
    kappa = np.zeros((TT, K))
    regime = np.zeros(TT, int)
    kappa[0] = kappa0
    for t in range(1, TT):
        if regime[t - 1] == 0:
            regime[t] = int(rng.random() < cfg.p_unwind)
        else:
            regime[t] = int(rng.random() > cfg.p_exit)
        drift = -cfg.unwind_speed * kappa[t - 1] if regime[t] else 0.0
        kappa[t] = np.maximum(kappa[t - 1] + drift + cfg.kappa_rw * kappa0 * rng.standard_normal(K), 0.05 * kappa0)
    # realised crowd flow: scheduled rebalancing + capital changes liquidated/invested pro rata
    q = np.einsum("tk,ktn->tn", kappa, X)
    q[1:] += np.einsum("tk,ktn->tn", np.diff(kappa, axis=0), held[:, :-1])
    oi = q + cfg.noise_flow * uni.V * rng.standard_normal((TT, N))   # observed signed imbalance

    # ---------------- IMM filter (runs on information available each day) --------
    imm = IMMFilter(IMMConfig(K=K, q_normal=(cfg.kappa_rw * kappa0) ** 2,
                              q_unwind=(cfg.kappa_rw * kappa0) ** 2 * 4, unwind_speed=cfg.unwind_speed,
                              p_enter=cfg.p_unwind, p_exit=cfg.p_exit),
                    kappa0=kappa0 * np.exp(0.2 * rng.standard_normal(K)), var0=(0.3 * kappa0) ** 2)
    summaries = []
    w_reg = 1.0 / uni.V                                   # WLS weights (OI variance ~ V^2)
    w_reg = w_reg / w_reg.mean()
    for t in range(TT):
        # trading at t uses the filter state after day t-1 -> store summary BEFORE today's update
        summaries.append(imm.summary())
        meas = []
        regs = np.concatenate([X[:, t].T, held[:, t - 1].T if t > 0 else np.zeros((N, K))], axis=1)
        beta, se, active = daily_kappa_readings(oi[t], regs, weights=w_reg ** 2)
        lv = active[:K] & np.isfinite(beta[:K])
        if lv.any():
            idx = np.flatnonzero(lv)
            meas.append((imm.H_level(idx), beta[:K][lv], se[:K][lv] ** 2))
        ch = active[K:] & np.isfinite(beta[K:])
        if ch.any():
            idx = np.flatnonzero(ch)
            meas.append((imm.H_change(idx), beta[K:][ch], se[K:][ch] ** 2))
        # quarterly 13F anchor, entering anchor_lag days after quarter end
        if t >= cfg.anchor_lag and (t - cfg.anchor_lag) % cfg.anchor_every == 0:
            tq = t - cfg.anchor_lag
            z = kappa[tq] * (1 + cfg.anchor_noise * rng.standard_normal(K))
            R = (cfg.anchor_noise * kappa[tq]) ** 2 + cfg.anchor_lag * (cfg.kappa_rw * kappa0) ** 2
            meas.append((imm.H_level(), z, R))
        imm.step(meas)
    q_hat = np.zeros((T, H, N))
    glob = np.zeros((T, 2 * K + 1))
    dte = np.zeros((T, N))
    for j, t in enumerate(range(burn, burn + T)):
        s = summaries[t]
        q_hat[j] = forecast_path(t, d, held, omega, s["kappa_mean"], s["p_unwind"], cfg.unwind_speed, H)
        glob[j] = np.concatenate([s["kappa_mean"] / kappa0, np.sqrt(s["kappa_var"]) / kappa0, [s["p_unwind"]]])
        nxt = []
        for k in range(K):
            fut = np.flatnonzero(form[k, t:])
            nxt.append(fut[0] if len(fut) else 63)
        dte[j] = min(nxt) / 21.0  # same calendar for all names (canonical factors span the universe)
    return EpisodeData(
        f=f_all[burn:burn + T + 1], ret_noise=(ret - mu[:-1])[sl], q=q[sl], q_hat=q_hat, crowd_glob=glob,
        days_to_event=dte, days_to_month_end=((20 - (np.arange(burn, burn + T) + offset)) % 21) / 21.0,
        kappa=kappa[sl], regime=regime[sl], meta={"mode": "realistic", "innovations": np.concatenate(imm.innovations[-T:]) if imm.innovations else np.zeros(0)})


def stack_episodes(eps: list[EpisodeData]) -> dict:
    keys = ["f", "ret_noise", "q", "q_hat", "crowd_glob", "days_to_event", "days_to_month_end", "kappa", "regime"]
    return {k: np.stack([getattr(e, k) for e in eps]) for k in keys}


def estimate_a_q(cfg: MarketConfig, uni: Universe, n: int = 8, seed: int = 0) -> float:
    """AR(1) coefficient of the forecast crowd flow (for the linear oracle)."""
    if cfg.mode == "lq":
        return cfg.a_q
    rng = np.random.default_rng(seed)
    num = den = 0.0
    for _ in range(n):
        e = simulate_episode(cfg, uni, rng)
        x = e.q_hat[:, 0]
        num += (x[1:] * x[:-1]).sum()
        den += (x[:-1] ** 2).sum()
    return float(np.clip(num / max(den, 1e-12), 0.0, 0.95))


def config_dict(*cfgs) -> dict:
    out = {}
    for c in cfgs:
        out[type(c).__name__] = asdict(c)
    return out
