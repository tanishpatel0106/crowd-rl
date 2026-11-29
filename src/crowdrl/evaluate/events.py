"""Event-time analysis: cost and P&L around crowd events (e.g. unwind onsets, rebalance dates)."""
from __future__ import annotations

import numpy as np


def event_time_average(series: np.ndarray, events: np.ndarray, window: tuple = (-5, 10)) -> dict:
    """series, events: (E, T); events boolean.  Returns {lag: mean} over all events (NaN-aware)."""
    lo, hi = window
    E, T = series.shape
    acc = {l: [] for l in range(lo, hi + 1)}
    for e in range(E):
        for t0 in np.flatnonzero(events[e]):
            for l in range(lo, hi + 1):
                t = t0 + l
                if 0 <= t < T:
                    acc[l].append(series[e, t])
    return {l: (float(np.mean(v)) if v else np.nan) for l, v in acc.items()}


def unwind_onsets(regime: np.ndarray) -> np.ndarray:
    on = np.zeros_like(regime, bool)
    on[:, 1:] = (regime[:, 1:] == 1) & (regime[:, :-1] == 0)
    return on
