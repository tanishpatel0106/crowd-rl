"""Map dominant attributions to short trader-readable reason codes, and saving attribution."""
from __future__ import annotations

import numpy as np


def reason_code(m: float, b_adv: float, dominant: str, qhat_ahead: float, p_unwind: float,
                m_tol: float = 0.1, b_tol: float = 0.002) -> str:
    """m: speed multiplier, b_adv: tilt / ADV, dominant: group with largest |attribution|,
    qhat_ahead: forecast crowd flow over the next days (/ADV, signed relative to the oracle trade)."""
    if abs(m - 1) < m_tol and abs(b_adv) < b_tol:
        return "oracle: no deviation"
    if dominant == "crowd":
        if p_unwind > 0.2 and m < 1:
            return "slowed: unwind probability elevated"
        if m < 1 and qhat_ahead > 0:
            return "deferred: crowd trading the same way over the next days"
        if m > 1 and qhat_ahead < 0:
            return "accelerated: supplying liquidity to crowd flow"
        if abs(b_adv) >= b_tol:
            return "tilted: leaning against forecast crowd flow"
        return "crowd-driven adjustment"
    if dominant == "impact":
        return "slowed: carried dislocation / impact elevated" if m < 1 else "accelerated: liquidity cheap"
    if dominant == "signals":
        return "accelerated: fast-decaying signal" if m > 1 else "deferred: slow signal, no urgency"
    if dominant == "calendar":
        return "timing: scheduled crowd event"
    return f"{'accelerated' if m > 1 else 'deferred'}: position/risk management"


def label_decisions(rec: dict, attributions: dict, crowd_feats: np.ndarray, p_unwind: np.ndarray, V: np.ndarray):
    """rec: per-step arrays for one date (E, N); attributions: {group: (E, N)} for speed.
    Returns array of reason codes (E, N)."""
    groups = list(attributions)
    A = np.stack([np.abs(np.asarray(attributions[g])) for g in groups], -1)
    dom = np.array(groups)[A.argmax(-1)]
    m, b = rec["m"], rec["b"] / V
    sgn = np.sign(rec["u_or"])
    out = np.empty(m.shape, dtype=object)
    for e in range(m.shape[0]):
        for i in range(m.shape[1]):
            out[e, i] = reason_code(m[e, i], b[e, i], dom[e, i], sgn[e, i] * crowd_feats[e, i], p_unwind[e])
    return out


def saving_attribution(cost_oracle: np.ndarray, cost_actual: np.ndarray, codes: np.ndarray) -> dict:
    """Summed simulated cost saving (oracle trade cost - actual cost) by reason code ($M)."""
    sav = np.asarray(cost_oracle) - np.asarray(cost_actual)
    out = {}
    for c in np.unique(codes):
        out[str(c)] = float(sav[codes == c].sum())
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))
