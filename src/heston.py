"""Heston stochastic-volatility simulator, for out-of-distribution transfer tests.

dS_t = S_t*sqrt(v_t)*dW_t^S                      (r=0, physical measure)
dv_t = kappa*(theta - v_t)*dt + xi*sqrt(v_t)*dW_t^v,   corr(dW^S, dW^v) = rho

Euler discretization with full truncation (v replaced by max(v,0) inside the
square roots) to keep the variance process numerically well-behaved without
resorting to a full QE scheme -- adequate for generating evaluation/training
paths, not for high-accuracy pricing.
"""
from __future__ import annotations

import torch


def simulate_heston(n_paths: int, n_steps: int, S0: float = 100.0, v0: float = 0.04,
                     kappa: float = 2.0, theta: float = 0.04, xi: float = 0.5, rho: float = -0.7,
                     r: float = 0.0, T: float = 30 / 365, device="cpu") -> torch.Tensor:
    dt = T / n_steps
    sqrt_dt = dt**0.5
    S = torch.full((n_paths,), float(S0), device=device)
    v = torch.full((n_paths,), float(v0), device=device)
    paths = torch.empty(n_paths, n_steps + 1, device=device)
    paths[:, 0] = S

    for k in range(n_steps):
        z1 = torch.randn(n_paths, device=device)
        z2 = torch.randn(n_paths, device=device)
        dW_v = z1 * sqrt_dt
        dW_s = (rho * z1 + (1 - rho**2) ** 0.5 * z2) * sqrt_dt

        v_pos = torch.clamp(v, min=0.0)
        S = S * torch.exp((r - 0.5 * v_pos) * dt + torch.sqrt(v_pos) * dW_s)
        v = v + kappa * (theta - v_pos) * dt + xi * torch.sqrt(v_pos) * dW_v
        paths[:, k + 1] = S

    return paths


if __name__ == "__main__":
    torch.manual_seed(0)
    paths = simulate_heston(50_000, 80, S0=100.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, T=30/365)
    log_ret = torch.log(paths[:, -1] / 100.0)
    print("Heston terminal log-return: mean", log_ret.mean().item(), "std", log_ret.std().item())
    print("(reference GBM sigma=sqrt(theta)=0.2 over 30d would give std ~",
          (0.2**2 * 30/365)**0.5, ")")
