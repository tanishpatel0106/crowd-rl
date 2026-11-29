"""Walk-forward protocol: train on years <= T, tune on T+1, test on T+2, roll by one year.

Estimation steps (filter, impact calibration, execution profile) must be re-run
inside each training window; this module only produces the windows and runs a
user-supplied `fit_and_test(train_years, tune_years, test_years, seed)` callable
for every window and seed, collecting the results.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Window:
    train: tuple[int, int]
    tune: int
    test: int


def windows(first_year: int, last_year: int, min_train_years: int = 5) -> list[Window]:
    out = []
    for T in range(first_year + min_train_years - 1, last_year - 1):
        out.append(Window(train=(first_year, T), tune=T + 1, test=T + 2))
    return out


def run_walk_forward(fit_and_test, first_year: int, last_year: int, seeds=(0, 1, 2, 3, 4), min_train_years: int = 5):
    results = []
    for w in windows(first_year, last_year, min_train_years):
        for s in seeds:
            r = fit_and_test(w.train, w.tune, w.test, s)
            results.append({"train": w.train, "tune": w.tune, "test": w.test, "seed": s, **r})
    return results
