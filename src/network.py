"""Hedging policy network: a small MLP with weights shared across time steps.

Time is passed in as a feature (normalized time-to-maturity) rather than
having one network per step -- this is what lets a fixed-size network handle
any number of rebalancing dates and is the natural inductive bias for a
stationary hedging problem. Output is unbounded (no sigmoid): the optimal
position is not restricted to [0, 1].
"""
from __future__ import annotations

import torch
import torch.nn as nn


class HedgingPolicy(nn.Module):
    def __init__(self, n_features: int = 3, hidden: int = 32, n_hidden_layers: int = 2):
        super().__init__()
        layers = [nn.Linear(n_features, hidden), nn.ReLU()]
        for _ in range(n_hidden_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
