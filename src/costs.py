"""Transaction cost models and the Whalley-Wilmott asymptotic hedging band."""
from __future__ import annotations

import torch
from black_scholes import bs_delta, bs_gamma


def proportional_cost(S_k: torch.Tensor, delta_change: torch.Tensor, c: float) -> torch.Tensor:
    """Bid-ask-spread-like cost: c * S_k * |delta_k - delta_{k-1}|."""
    return c * S_k * torch.abs(delta_change)


def whalley_wilmott_half_width(S, K, r, sigma, tau, c: float, lam: float):
    """Half-width h of the no-transaction band around the BS delta.

    h = (1.5 * c * S * Gamma^2 / lam)^(1/3)
    Rationale: trade only when |delta - delta_BS| > h; otherwise do nothing.
    """
    gamma = bs_gamma(S, K, r, sigma, tau)
    return (1.5 * c * S * gamma**2 / lam) ** (1.0 / 3.0)


def whalley_wilmott_hedge_pnl(paths: torch.Tensor, K: float, r: float, sigma: float, T: float,
                                c: float, lam: float, option_type: str = "call"):
    """Replay the Whalley-Wilmott no-transaction-band strategy along simulated paths.

    Rule: keep delta_{k-1} if it still lies within [delta_BS - h, delta_BS + h];
    otherwise jump to the nearest edge of the band.
    """
    n_paths, n_plus_1 = paths.shape
    n = n_plus_1 - 1
    dt = T / n
    device = paths.device
    delta_prev = torch.zeros(n_paths, device=device)
    pnl = torch.zeros(n_paths, device=device)
    for k in range(n):
        S_k = paths[:, k]
        tau_k = torch.full_like(S_k, T - k * dt)
        delta_bs = bs_delta(S_k, K, r, sigma, tau_k, option_type)
        h = whalley_wilmott_half_width(S_k, K, r, sigma, tau_k, c, lam)
        lower, upper = delta_bs - h, delta_bs + h
        delta_k = torch.where(delta_prev < lower, lower, torch.where(delta_prev > upper, upper, delta_prev))
        dS = paths[:, k + 1] - S_k
        pnl = pnl + delta_k * dS - proportional_cost(S_k, delta_k - delta_prev, c)
        delta_prev = delta_k
    S_T = paths[:, -1]
    pnl = pnl - proportional_cost(S_T, delta_prev, c)
    if option_type == "call":
        payoff = torch.clamp(S_T - K, min=0.0)
    else:
        payoff = torch.clamp(K - S_T, min=0.0)
    return pnl - payoff
