"""Experiment 1 (phases 0-1): validate the two scaling laws before trusting anything else.

(a) No costs: std(P&L) of the discrete BS delta hedge scales as n^(-1/2).
(b) With costs: total risk ~ a/sqrt(n) + b*c*sqrt(n) has an interior minimum
    (replication error falls, but cost rises, as rebalancing frequency grows).
"""
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

from simulator import simulate_gbm
from black_scholes import discrete_bs_delta_hedge_pnl, bs_price
from risk_measures import expected_shortfall_eval
from evaluate import set_style

set_style()
torch.manual_seed(0)

S0, K, r, sigma, T = 100.0, 100.0, 0.0, 0.2, 30 / 365
N_PATHS = 100_000

# --- (a) no-cost scaling ---
ns = [5, 10, 20, 30, 50, 80, 120, 200, 300, 500]
stds_no_cost = []
for n in ns:
    paths = simulate_gbm(N_PATHS, n, S0, r, sigma, T)
    pnl = discrete_bs_delta_hedge_pnl(paths, K, r, sigma, T, cost_rate=0.0)
    stds_no_cost.append(pnl.std().item())

log_n = np.log(ns)
log_std = np.log(stds_no_cost)
slope, intercept = np.polyfit(log_n, log_std, 1)
print(f"No-cost log-log slope: {slope:.4f}  (theory: -0.5)")

fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.loglog(ns, stds_no_cost, "o-", color="#2563eb", label="empirical std(P&L)")
fit = np.exp(intercept) * np.array(ns, dtype=float) ** slope
ax.loglog(ns, fit, "--", color="#94a3b8", label=f"fit: slope={slope:.3f}")
ax.set_xlabel("number of rebalancing dates n")
ax.set_ylabel("std(P&L), no transaction costs")
ax.set_title("Discrete BS delta hedge: replication error ~ n^(-1/2)")
ax.legend()
fig.tight_layout()
fig.savefig("../plots/01_no_cost_scaling.png")
plt.close(fig)

# --- (b) cost scaling: interior minimum in n ---
c = 0.005
ns_cost = [5, 10, 20, 30, 50, 80, 100, 120, 150, 200, 300]
es95_cost = []
for n in ns_cost:
    paths = simulate_gbm(N_PATHS, n, S0, r, sigma, T)
    pnl = discrete_bs_delta_hedge_pnl(paths, K, r, sigma, T, cost_rate=c)
    es95_cost.append(expected_shortfall_eval(pnl, 0.95).item())

best_idx = int(np.argmin(es95_cost))
print(f"Cost-scaling minimum at n={ns_cost[best_idx]}, ES95={es95_cost[best_idx]:.4f}")

fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.plot(ns_cost, es95_cost, "o-", color="#dc2626")
ax.axvline(ns_cost[best_idx], color="#94a3b8", ls="--", label=f"minimum at n={ns_cost[best_idx]}")
ax.set_xlabel("number of rebalancing dates n")
ax.set_ylabel("ES$_{95}$(P&L)  [BS delta hedge, c=0.5%]")
ax.set_title("Cost-risk trade-off: too frequent hedging hurts too")
ax.legend()
fig.tight_layout()
fig.savefig("../plots/02_cost_scaling_minimum.png")
plt.close(fig)

results = {
    "no_cost_slope": slope,
    "ns": ns,
    "stds_no_cost": stds_no_cost,
    "cost_rate": c,
    "ns_cost": ns_cost,
    "es95_cost": es95_cost,
    "best_n": ns_cost[best_idx],
    "best_es95": es95_cost[best_idx],
    "bs_price": bs_price(S0, K, r, sigma, T).item(),
}
with open("../report/exp1_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved plots and results.")
