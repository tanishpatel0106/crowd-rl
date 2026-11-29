"""Feature construction (scaled by ADV / volatility) and the shared per-stock encoder."""
from __future__ import annotations

import torch
import torch.nn as nn

# feature groups (used for P4 ablation and for attribution)
STOCK_GROUPS = {
    "position": ["y/V", "u_or/V", "x_or/V", "aim/V"],
    "signals": None,            # K entries, filled at runtime
    "crowd": None,              # H forecast entries + days to crowd event
    "impact": ["D/sigma", "sigma", "spread", "Ysigma"],
}
GLOBAL_GROUPS = {
    "crowd": None,              # 2K+1 filter outputs
    "position": ["log_aum", "gross", "risk_use"],
    "calendar": ["days_to_month_end"],
}


def build_features(obs: dict, use_crowd: bool = True):
    """Returns (stock_feats (E,N,F), glob_feats (E,G), groups dict name -> (kind, idx list))."""
    V, sig = obs["V"], obs["sigma"]
    E, N = obs["y"].shape
    aum = obs["aum"][:, None]
    cols, names, groups = [], [], {}

    def add(group, tensor, name):
        groups.setdefault(group, []).append(len(cols))
        cols.append(tensor)
        names.append(name)

    add("position", obs["y"] / V, "y/V")
    add("position", obs["u_or"] / V, "u_or/V")
    add("position", obs["x_or"] / V, "x_or/V")
    add("position", obs["aim"] / V, "aim/V")
    for k in range(obs["f"].shape[-1]):
        add("signals", obs["f"][..., k], f"f{k}")
    H = obs["q_hat"].shape[1]
    for h in range(H):
        add("crowd", obs["q_hat"][:, h] / V, f"qhat{h}/V")
    add("crowd", obs["dte"], "days_to_crowd_event")
    add("impact", obs["D"] / sig, "D/sigma")
    add("impact", (sig * 16).expand(E, N), "sigma_ann")
    add("impact", (obs["spread"] * 1e3).expand(E, N), "spread")
    add("impact", (obs["Y"][:, None] * sig * 10).expand(E, N), "Ysigma")
    X = torch.stack(cols, -1).clamp(-10, 10)
    if not use_crowd:
        X = X.clone()
        X[..., groups["crowd"]] = 0.0

    gcols, gnames, ggroups = [], [], {}

    def gadd(group, tensor, name):
        ggroups.setdefault(group, []).append(len(gcols))
        gcols.append(tensor)
        gnames.append(name)

    cg = obs["crowd_glob"]
    for j in range(cg.shape[-1]):
        gadd("crowd", cg[:, j], f"crowd_glob{j}")
    gadd("position", torch.log(aum[:, 0] / 1000.0), "log_aum")
    gadd("position", obs["y"].abs().sum(-1) / aum[:, 0], "gross")
    risk = torch.sqrt(torch.einsum("en,nm,em->e", obs["y"], obs["Sigma"], obs["y"]).clamp(min=1e-18))
    gadd("position", risk / obs["risk_cap"], "risk_use")
    gadd("calendar", obs["dme"], "days_to_month_end")
    G = torch.stack(gcols, -1).clamp(-10, 10)
    if not use_crowd:
        G = G.clone()
        G[..., ggroups["crowd"]] = 0.0
    meta = {"stock_groups": groups, "glob_groups": ggroups, "stock_names": names, "glob_names": gnames}
    return X, G, meta


class StockEncoder(nn.Module):
    def __init__(self, n_stock: int, n_glob: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_stock + n_glob, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())

    def forward(self, X, G):
        G = G[:, None, :].expand(-1, X.shape[1], -1)
        return self.net(torch.cat([X, G], -1))
