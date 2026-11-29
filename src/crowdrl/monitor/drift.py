"""Deviation drift, projection pressure, and the kill switch (fallback to the oracle)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def deviation_drift(train_m: np.ndarray, live_m: np.ndarray, n_bins: int = 20) -> float:
    """Population stability index of the speed multiplier vs its training distribution."""
    edges = np.quantile(train_m, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(train_m, edges)[0] / len(train_m) + 1e-6
    q = np.histogram(live_m, edges)[0] / max(len(live_m), 1) + 1e-6
    return float(((q - p) * np.log(q / p)).sum())


def projection_pressure(alpha: np.ndarray, tol: float = 0.999) -> float:
    """Share of trades materially changed by the constraint layer."""
    return float((np.asarray(alpha) < tol).mean())


@dataclass
class KillSwitch:
    psi_max: float = 0.25
    pressure_max: float = 0.3
    innov_band: tuple = (0.5, 2.0)

    def check(self, psi: float, pressure: float, innov_var: float) -> dict:
        reasons = []
        if psi > self.psi_max:
            reasons.append(f"deviation drift PSI {psi:.2f} > {self.psi_max}")
        if pressure > self.pressure_max:
            reasons.append(f"projection pressure {pressure:.2f} > {self.pressure_max}")
        if np.isfinite(innov_var) and not (self.innov_band[0] <= innov_var <= self.innov_band[1]):
            reasons.append(f"filter innovation variance {innov_var:.2f} outside {self.innov_band}")
        return {"fallback_to_oracle": bool(reasons), "reasons": reasons}
