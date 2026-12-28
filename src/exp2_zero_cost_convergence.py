"""Experiment 2 (phase 2): with c=0, deep hedging must reconverge to the BS delta.

This is the central validation test of the whole pipeline: without frictions
there IS a known optimal hedge (the BS delta), so if the learned policy
matches it, the network, the rollout, and the training loop are all correct.
"""
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from network import HedgingPolicy
from train import train_policy
from black_scholes import bs_delta
from evaluate import set_style

set_style()

S0, K, r, sigma, T, n = 100.0, 100.0, 0.0, 0.2, 30 / 365, 30
torch.manual_seed(42)

policy = HedgingPolicy(n_features=3, hidden=64, n_hidden_layers=3)
policy, es_module, history = train_policy(
    policy, K=K, T=T, sigma=sigma, mu=0.0, cost_rate=0.0,
    n_steps_per_path=n, risk_measure="entropic", lam=10.0,
    batch_size=8192, n_iters=4000, lr=2e-3, S0=S0, seed=42, log_every=500,
)

# Compare learned policy vs BS delta on a grid of S, for tau at roughly the middle of the horizon,
# for a few different delta_prev values.
dt = T / n
k_mid = n // 2
tau_mid = T - k_mid * dt
S_grid = torch.linspace(70, 130, 200)
time_left = torch.full_like(S_grid, tau_mid / T)
log_m = torch.log(S_grid / K)

fig, ax = plt.subplots(figsize=(6, 4.5))
bs_d = bs_delta(S_grid, K, r, sigma, torch.full_like(S_grid, tau_mid))
ax.plot(S_grid.numpy(), bs_d.numpy(), "k--", lw=2, label="BS delta (analytic)")

for delta_prev_val, color in zip([0.0, 0.3, 0.5, 0.7, 1.0], ["#93c5fd", "#60a5fa", "#3b82f6", "#1d4ed8", "#1e3a8a"]):
    delta_prev = torch.full_like(S_grid, delta_prev_val)
    feats = torch.stack([log_m, time_left, delta_prev], dim=1)
    with torch.no_grad():
        learned = policy(feats)
    ax.plot(S_grid.numpy(), learned.numpy(), color=color, lw=1.5,
             label=f"learned, $\\delta_{{k-1}}$={delta_prev_val}")

ax.set_xlabel("underlying price S")
ax.set_ylabel("hedge position $\\delta_k$")
ax.set_title("No costs: learned policy collapses onto the BS delta\n(independent of $\\delta_{k-1}$, as expected)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("../plots/03_zero_cost_convergence.png")
plt.close(fig)

# quantitative check: max abs diff between learned (delta_prev irrelevant here) and BS delta
delta_prev = torch.zeros_like(S_grid)
feats = torch.stack([log_m, time_left, delta_prev], dim=1)
with torch.no_grad():
    learned0 = policy(feats)
max_diff = (learned0 - bs_d).abs().max().item()
mean_diff = (learned0 - bs_d).abs().mean().item()
print(f"max |learned - BS delta| over S in [70,130]: {max_diff:.4f}")
print(f"mean |learned - BS delta| over S in [70,130]: {mean_diff:.4f}")

torch.save(policy.state_dict(), "../models/policy_zero_cost.pt")
with open("../report/exp2_results.json", "w") as f:
    json.dump({"max_abs_diff": max_diff, "mean_abs_diff": mean_diff,
               "history": history}, f, indent=2)
print("Saved plot, model, and results.")
