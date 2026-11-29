"""Set-attention across stocks (permutation-equivariant; any number of names)."""
from __future__ import annotations

import torch.nn as nn


class SetAttention(nn.Module):
    def __init__(self, hidden: int = 64, heads: int = 4, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.norm2 = nn.LayerNorm(hidden)

    def forward(self, h):
        if not self.enabled:
            return h
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm1(h + a)
        return self.norm2(h + self.ff(h))
