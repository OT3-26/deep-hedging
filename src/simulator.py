"""GBM path simulator, vectorized and differentiable (torch).

S_{k+1} = S_k * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z_k),  Z_k ~ N(0,1)

Fresh batches are meant to be drawn on every call (cheap under GBM), rather
than training on a fixed pre-generated dataset, to avoid overfitting to a
finite sample of paths.
"""
from __future__ import annotations

import torch


def simulate_gbm(
    n_paths: int,
    n_steps: int,
    S0: float = 100.0,
    mu: float = 0.0,
    sigma: float = 0.2,
    T: float = 30 / 365,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Simulate n_paths GBM trajectories with n_steps time steps.

    Returns a tensor of shape (n_paths, n_steps + 1), column 0 is S0.
    """
    dt = T / n_steps
    Z = torch.randn(n_paths, n_steps, device=device, generator=generator)
    log_increments = (mu - 0.5 * sigma**2) * dt + sigma * (dt**0.5) * Z
    log_S0 = torch.log(torch.full((n_paths, 1), float(S0), device=device))
    log_paths = torch.cat([log_S0, log_increments], dim=1).cumsum(dim=1)
    return torch.exp(log_paths)


if __name__ == "__main__":
    # Quick sanity check: terminal log-return mean/variance match theory.
    torch.manual_seed(0)
    S0, mu, sigma, T, n = 100.0, 0.0, 0.2, 30 / 365, 30
    paths = simulate_gbm(200_000, n, S0, mu, sigma, T)
    log_ret = torch.log(paths[:, -1] / S0)
    print("empirical mean log-return:", log_ret.mean().item(), "theory:", (mu - 0.5 * sigma**2) * T)
    print("empirical var  log-return:", log_ret.var().item(), "theory:", sigma**2 * T)
