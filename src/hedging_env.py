"""Differentiable rollout of a hedging policy along simulated price paths.

This is the core of "deep hedging": the whole chain
    theta -> delta_k -> P&L -> rho(P&L) = loss
is built from differentiable torch ops, so autograd gives an exact pathwise
gradient of the risk measure w.r.t. the policy parameters theta. No labels,
no per-step reward -- a single scalar loss at the end of the unrolled graph
(which has the structure of an RNN: same weights reused at every step).

Critical correctness point: delta_k must be computed from information
available at time k (S_k, tau_k, delta_{k-1}) BEFORE dS_k = S_{k+1} - S_k is
used. Reading S_{k+1} before computing delta_k leaks future information and
silently produces P&L that looks too good (near-deterministic, beats BS even
without costs) -- the rollout below is ordered to avoid this by construction.
"""
from __future__ import annotations

import torch
from costs import proportional_cost


def make_features(S_k: torch.Tensor, K: float, tau_k: float, T: float, delta_prev: torch.Tensor) -> torch.Tensor:
    n = S_k.shape[0]
    log_moneyness = torch.log(S_k / K)
    time_left = torch.full((n,), tau_k / T, device=S_k.device)
    return torch.stack([log_moneyness, time_left, delta_prev], dim=1)


def rollout(policy, paths: torch.Tensor, K: float, T: float, cost_rate: float = 0.0,
            option_type: str = "call", return_deltas: bool = False):
    """Run the policy along `paths` (n_paths, n_steps+1) and return terminal P&L.

    P&L = -payoff(S_T) + sum_k delta_k*(S_{k+1}-S_k) - sum_k c*S_k*|delta_k-delta_{k-1}|
          - c*S_T*|delta_{n-1}|   (final liquidation)
    """
    n_paths, n_plus_1 = paths.shape
    n = n_plus_1 - 1
    dt = T / n
    device = paths.device
    delta_prev = torch.zeros(n_paths, device=device)
    pnl = torch.zeros(n_paths, device=device)
    deltas = [] if return_deltas else None

    for k in range(n):
        S_k = paths[:, k]
        tau_k = T - k * dt
        feats = make_features(S_k, K, tau_k, T, delta_prev)
        delta_k = policy(feats)

        dS = paths[:, k + 1] - S_k  # only used AFTER delta_k is fixed
        pnl = pnl + delta_k * dS
        if cost_rate > 0:
            pnl = pnl - proportional_cost(S_k, delta_k - delta_prev, cost_rate)
        if return_deltas:
            deltas.append(delta_k.detach())
        delta_prev = delta_k

    S_T = paths[:, -1]
    if cost_rate > 0:
        pnl = pnl - proportional_cost(S_T, delta_prev, cost_rate)

    if option_type == "call":
        payoff = torch.clamp(S_T - K, min=0.0)
    else:
        payoff = torch.clamp(K - S_T, min=0.0)
    pnl = pnl - payoff

    if return_deltas:
        return pnl, torch.stack(deltas, dim=1)
    return pnl
