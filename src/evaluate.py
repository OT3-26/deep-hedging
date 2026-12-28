"""Evaluation and plotting helpers shared across experiments."""
from __future__ import annotations

import torch
import numpy as np
import matplotlib.pyplot as plt

from risk_measures import expected_shortfall_eval


def summarize(pnl: torch.Tensor, alpha: float = 0.95) -> dict:
    return {
        "mean": pnl.mean().item(),
        "std": pnl.std().item(),
        "ES": expected_shortfall_eval(pnl, alpha).item(),
    }


def set_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 11,
        "figure.dpi": 130,
    })
