"""Black-Scholes pricing and greeks (European call/put), torch-native.

mu=0 pricing note: BS delta/price formulas are risk-neutral objects and only
need (S, K, r, sigma, tau); they don't depend on the physical drift mu used
to simulate the real-world paths.
"""
from __future__ import annotations

import math
import torch

_SQRT2 = math.sqrt(2.0)


def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def _norm_pdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)


def _d1_d2(S, K, r, sigma, tau):
    tau = torch.clamp(tau, min=1e-8)
    sqrt_tau = torch.sqrt(tau)
    d1 = (torch.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    return d1, d2


def bs_price(S, K, r, sigma, tau, option_type: str = "call"):
    """European option price. S, tau may be tensors or floats; tau = time to maturity."""
    S, K, r, sigma, tau = map(torch.as_tensor, (S, K, r, sigma, tau))
    d1, d2 = _d1_d2(S, K, r, sigma, tau)
    disc = torch.exp(-r * tau)
    if option_type == "call":
        return S * _norm_cdf(d1) - K * disc * _norm_cdf(d2)
    elif option_type == "put":
        return K * disc * _norm_cdf(-d2) - S * _norm_cdf(-d1)
    raise ValueError(option_type)


def bs_delta(S, K, r, sigma, tau, option_type: str = "call"):
    S, K, r, sigma, tau = map(torch.as_tensor, (S, K, r, sigma, tau))
    d1, _ = _d1_d2(S, K, r, sigma, tau)
    if option_type == "call":
        return _norm_cdf(d1)
    elif option_type == "put":
        return _norm_cdf(d1) - 1.0
    raise ValueError(option_type)


def bs_gamma(S, K, r, sigma, tau):
    S, K, r, sigma, tau = map(torch.as_tensor, (S, K, r, sigma, tau))
    d1, _ = _d1_d2(S, K, r, sigma, tau)
    tau_c = torch.clamp(tau, min=1e-8)
    return _norm_pdf(d1) / (S * sigma * torch.sqrt(tau_c))


def discrete_bs_delta_hedge_pnl(paths: torch.Tensor, K: float, r: float, sigma: float, T: float,
                                  option_type: str = "call", cost_rate: float = 0.0):
    """Replay the classic discrete delta-hedging strategy along simulated paths.

    Returns terminal P&L = -payoff + hedge P&L - transaction costs, shape (n_paths,).
    """
    n_paths, n_plus_1 = paths.shape
    n = n_plus_1 - 1
    dt = T / n
    device = paths.device
    delta_prev = torch.zeros(n_paths, device=device)
    pnl = torch.zeros(n_paths, device=device)
    for k in range(n):
        S_k = paths[:, k]
        tau_k = T - k * dt
        delta_k = bs_delta(S_k, K, r, sigma, torch.full_like(S_k, tau_k), option_type)
        dS = paths[:, k + 1] - S_k
        pnl = pnl + delta_k * dS
        if cost_rate > 0:
            pnl = pnl - cost_rate * S_k * torch.abs(delta_k - delta_prev)
        delta_prev = delta_k
    S_T = paths[:, -1]
    if cost_rate > 0:
        pnl = pnl - cost_rate * S_T * torch.abs(delta_prev)
    if option_type == "call":
        payoff = torch.clamp(S_T - K, min=0.0)
    else:
        payoff = torch.clamp(K - S_T, min=0.0)
    return pnl - payoff


if __name__ == "__main__":
    from simulator import simulate_gbm
    import math as m

    torch.manual_seed(0)
    S0, K, r, sigma, T = 100.0, 100.0, 0.0, 0.2, 30 / 365
    price = bs_price(S0, K, r, sigma, T).item()
    print(f"BS call price (S0=K=100, sigma=20%, T=30d): {price:.4f}")

    for n in [10, 30, 90, 270]:
        paths = simulate_gbm(50_000, n, S0, r, sigma, T)
        pnl = discrete_bs_delta_hedge_pnl(paths, K, r, sigma, T, cost_rate=0.0)
        print(f"n={n:4d}  std(P&L)={pnl.std().item():.4f}  n^-0.5 scaled: {pnl.std().item()*m.sqrt(n):.4f}")
