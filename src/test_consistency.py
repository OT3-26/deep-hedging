"""Consistency checks run before trusting any training results.

1. hedging_env.rollout, fed the analytic BS delta as a "policy", must
   reproduce black_scholes.discrete_bs_delta_hedge_pnl exactly (both encode
   the same discrete hedge, written independently) -- this validates the
   rollout's bookkeeping (costs, liquidation, payoff sign).
2. A deliberately leaky rollout (delta_k computed using S_{k+1}) produces
   anomalously good / near-deterministic P&L, which is the known symptom of
   the "future information leakage" bug -- demonstrating why the ordering in
   hedging_env.rollout matters.
"""
import torch

from simulator import simulate_gbm
from black_scholes import bs_delta, discrete_bs_delta_hedge_pnl
from hedging_env import rollout


class BSDeltaPolicy:
    """Wraps bs_delta as a 'policy' callable with the same feature contract as HedgingPolicy."""

    def __init__(self, K, r, sigma, T, option_type="call"):
        self.K, self.r, self.sigma, self.T, self.option_type = K, r, sigma, T, option_type

    def __call__(self, feats: torch.Tensor) -> torch.Tensor:
        log_moneyness, time_left, _ = feats[:, 0], feats[:, 1], feats[:, 2]
        S = self.K * torch.exp(log_moneyness)
        tau = time_left * self.T
        return bs_delta(S, self.K, self.r, self.sigma, tau, self.option_type)


def leaky_rollout(policy, paths, K, T, cost_rate=0.0, option_type="call"):
    """Same as hedging_env.rollout but computes delta_k AFTER revealing dS_k -- a bug, on purpose."""
    from hedging_env import make_features
    from costs import proportional_cost

    n_paths, n_plus_1 = paths.shape
    n = n_plus_1 - 1
    dt = T / n
    delta_prev = torch.zeros(n_paths)
    pnl = torch.zeros(n_paths)
    for k in range(n):
        S_k = paths[:, k]
        S_next = paths[:, k + 1]
        tau_k = T - k * dt
        # BUG: features built from S_next (tomorrow's price is not known today)
        feats = make_features(S_next, K, tau_k, T, delta_prev)
        delta_k = policy(feats)
        dS = S_next - S_k
        pnl = pnl + delta_k * dS
        if cost_rate > 0:
            pnl = pnl - proportional_cost(S_k, delta_k - delta_prev, cost_rate)
        delta_prev = delta_k
    S_T = paths[:, -1]
    if cost_rate > 0:
        pnl = pnl - proportional_cost(S_T, delta_prev, cost_rate)
    payoff = torch.clamp(S_T - K, min=0.0) if option_type == "call" else torch.clamp(K - S_T, min=0.0)
    return pnl - payoff


if __name__ == "__main__":
    torch.manual_seed(0)
    S0, K, r, sigma, T, n = 100.0, 100.0, 0.0, 0.2, 30 / 365, 30
    paths = simulate_gbm(20_000, n, S0, r, sigma, T)

    ref_pnl = discrete_bs_delta_hedge_pnl(paths, K, r, sigma, T, cost_rate=0.0)
    policy = BSDeltaPolicy(K, r, sigma, T)
    env_pnl = rollout(policy, paths, K, T, cost_rate=0.0)
    max_abs_diff = (ref_pnl - env_pnl).abs().max().item()
    print(f"[check 1] rollout vs analytic BS replay -- max abs diff: {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-4, "rollout does not match analytic BS delta-hedge replay!"
    print("  PASS: rollout bookkeeping matches the independently-written analytic reference.\n")

    good_pnl = rollout(policy, paths, K, T, cost_rate=0.0)
    bad_pnl = leaky_rollout(policy, paths, K, T, cost_rate=0.0)
    print(f"[check 2] correct rollout:  mean={good_pnl.mean():.4f}  std={good_pnl.std():.4f}")
    print(f"          leaky rollout:    mean={bad_pnl.mean():.4f}  std={bad_pnl.std():.4f}")
    # Correct hedge under mu=0, r=0: mean(pnl) ~= -price (no free lunch).
    # Peeking at tomorrow's price lets the policy always lean the right way,
    # which pushes mean P&L far above -price -- a suspicious, too-good result.
    assert bad_pnl.mean() > good_pnl.mean() + 1.0, "leaky rollout should look suspiciously profitable!"
    print("  PASS: leaky (future-information) rollout is suspiciously more profitable than -price --")
    print("        this is the signature to watch for when debugging a real training run.")
