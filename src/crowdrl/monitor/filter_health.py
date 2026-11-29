"""Filter health: standardised innovations of the crowd filter should have unit variance."""
from __future__ import annotations

import numpy as np


def innovation_health(innov: np.ndarray, window: int = 63, band: tuple = (0.5, 2.0)) -> dict:
    x = np.asarray(innov, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return {"ok": True, "var": np.nan, "n": len(x)}
    v = float(np.var(x[-window:]))
    return {"ok": bool(band[0] <= v <= band[1]), "var": v, "n": int(len(x))}
