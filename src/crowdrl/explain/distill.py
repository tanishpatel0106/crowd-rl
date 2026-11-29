"""Policy distillation: shallow decision tree on a few features for the RL speed multiplier."""
from __future__ import annotations

import numpy as np


def distill_tree(features: np.ndarray, names: list[str], target: np.ndarray, max_leaf_nodes: int = 10, seed: int = 0):
    """Fit a <=10-leaf regression tree; returns (model, R^2 fidelity on held-out half, text rules)."""
    from sklearn.tree import DecisionTreeRegressor, export_text

    ok = np.isfinite(features).all(1) & np.isfinite(target)
    X, y = features[ok], target[ok]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    tr, te = idx[: len(y) // 2], idx[len(y) // 2:]
    tree = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, min_samples_leaf=50, random_state=seed)
    tree.fit(X[tr], y[tr])
    pred = tree.predict(X[te])
    ss = ((y[te] - y[te].mean()) ** 2).sum()
    r2 = 1 - ((y[te] - pred) ** 2).sum() / ss if ss > 0 else float("nan")
    return tree, float(r2), export_text(tree, feature_names=list(names))


class DistilledPolicy:
    """Deploy the tree as a policy: u = m_tree(features) * u_oracle (no tilt)."""

    def __init__(self, tree, feature_fn):
        self.tree, self.feature_fn = tree, feature_fn

    def __call__(self, obs):
        import torch

        F = self.feature_fn(obs)                     # (E, N, k) numpy
        E, N, k = F.shape
        m = self.tree.predict(F.reshape(-1, k)).reshape(E, N)
        m = torch.tensor(np.clip(m, 0, 2), dtype=torch.float64)
        return m * obs["u_or"], {"m": m}
