"""Experiment 3 (phase 3): the central result.

Train deep hedging under proportional transaction costs and compare it
against two baselines, on a common, freshly-sampled evaluation set:
  1. naive discrete BS delta hedge (rebalance to BS delta every step, ignoring costs)
  2. Whalley-Wilmott no-transaction-band heuristic (asymptotically optimal, but only
     exact in the small-cost limit and only for this particular vanilla payoff)
  3. deep hedging (direct policy optimization against ES_95, no closed-form target)

Also produces the "hero figure": learned position vs S for several delta_{k-1}
values, with the BS delta and the WW band overlaid, at a fixed time-to-maturity.
"""
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from simulator import simulate_gbm
from network import HedgingPolicy
from train import train_policy
from hedging_env import rollout
from black_scholes import bs_delta, discrete_bs_delta_hedge_pnl
from costs import whalley_wilmott_hedge_pnl, whalley_wilmott_half_width
from risk_measures import expected_shortfall_eval
from evaluate import set_style, summarize

set_style()

S0, K, r, sigma, T, n = 100.0, 100.0, 0.0, 0.2, 30 / 365, 80
c = 0.005
lam_ww = 10.0
alpha = 0.95
torch.manual_seed(7)

# ---- train deep hedging policy under costs, in two phases ----
# Phase A: entropic risk. Its loss uses every sample in the batch (smooth,
# low-variance gradient) and gets the policy into a good region fast.
# Phase B: fine-tune directly on ES_95. The ES surrogate loss only gets
# gradient signal from the worst (1-alpha) fraction of each batch (~5% of
# samples at alpha=0.95), so it is a much noisier training target -- used
# here only to sharpen an already-reasonable policy, with a larger batch to
# get enough tail samples per step, rather than from a random initialization.
policy = HedgingPolicy(n_features=3, hidden=64, n_hidden_layers=3)
policy, _, history_a = train_policy(
    policy, K=K, T=T, sigma=sigma, mu=0.0, cost_rate=c,
    n_steps_per_path=n, risk_measure="entropic", lam=10.0,
    batch_size=4096, n_iters=2000, lr=2e-3, S0=S0, seed=7, log_every=500,
)

# Warm-start the ES threshold w at VaR_alpha of the phase-A policy, rather
# than at 0: at the optimum w* ~= VaR_alpha, and starting far from that (with
# an already nontrivial P&L scale) produces a violent first gradient step
# that can destroy a good policy (observed empirically before this fix).
torch.manual_seed(123)
with torch.no_grad():
    probe_paths = simulate_gbm(20_000, n, S0, r, sigma, T)
    probe_pnl = rollout(policy, probe_paths, K, T, cost_rate=c)
    w_init = torch.quantile(-probe_pnl, alpha).item()
print(f"ES warm-start: w_init = VaR_{alpha} of phase-A policy = {w_init:.4f}")

policy, es_module, history_b = train_policy(
    policy, K=K, T=T, sigma=sigma, mu=0.0, cost_rate=c,
    n_steps_per_path=n, risk_measure="es", alpha=alpha,
    batch_size=16384, n_iters=1500, lr=1e-4, S0=S0, seed=8, log_every=250,
    es_w_init=w_init,
)
history = {"phase_a_entropic": history_a, "phase_b_es": history_b}
torch.save(policy.state_dict(), "../models/policy_frictions.pt")

# ---- common, freshly-sampled evaluation set (not used during training) ----
torch.manual_seed(2024)
eval_paths = simulate_gbm(200_000, n, S0, r, sigma, T)

pnl_bs = discrete_bs_delta_hedge_pnl(eval_paths, K, r, sigma, T, cost_rate=c)
pnl_ww = whalley_wilmott_hedge_pnl(eval_paths, K, r, sigma, T, c, lam_ww)
with torch.no_grad():
    pnl_dh = rollout(policy, eval_paths, K, T, cost_rate=c)

results = {
    "params": {"S0": S0, "K": K, "sigma": sigma, "T": T, "n": n, "c": c, "lam_ww": lam_ww, "alpha": alpha},
    "naive_bs_delta": summarize(pnl_bs, alpha),
    "whalley_wilmott": summarize(pnl_ww, alpha),
    "deep_hedging": summarize(pnl_dh, alpha),
}
print(json.dumps(results, indent=2))

# ---- bar chart comparison ----
labels = ["naive BS delta", "Whalley-Wilmott", "deep hedging"]
es_vals = [results["naive_bs_delta"]["ES"], results["whalley_wilmott"]["ES"], results["deep_hedging"]["ES"]]
fig, ax = plt.subplots(figsize=(5.5, 4.2))
bars = ax.bar(labels, es_vals, color=["#94a3b8", "#f59e0b", "#16a34a"])
for b, v in zip(bars, es_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
ax.set_ylabel(f"ES$_{{{int(alpha*100)}}}$(P&L)  (lower is better)")
ax.set_title(f"Hedging under costs (c={c*100:.1f}%, n={n})")
fig.tight_layout()
fig.savefig("../plots/04_es95_comparison.png")
plt.close(fig)

# ---- P&L distribution overlay ----
fig, ax = plt.subplots(figsize=(6, 4.2))
bins = np.linspace(-6, 3, 80)
for pnl, label, color in [(pnl_bs, "naive BS delta", "#94a3b8"),
                            (pnl_ww, "Whalley-Wilmott", "#f59e0b"),
                            (pnl_dh, "deep hedging", "#16a34a")]:
    ax.hist(pnl.numpy(), bins=bins, density=True, histtype="step", lw=1.8, color=color, label=label)
ax.set_xlabel("terminal P&L")
ax.set_ylabel("density")
ax.set_title("P&L distributions under frictions")
ax.legend()
fig.tight_layout()
fig.savefig("../plots/05_pnl_distributions.png")
plt.close(fig)

# ---- hero figure: learned position vs S, several delta_prev, with BS delta + WW band ----
dt = T / n
k_mid = n // 2
tau_mid = T - k_mid * dt
S_grid = torch.linspace(70, 130, 200)
tau_tensor = torch.full_like(S_grid, tau_mid)
bs_d = bs_delta(S_grid, K, r, sigma, tau_tensor)
h = whalley_wilmott_half_width(S_grid, K, r, sigma, tau_tensor, c, lam_ww)

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(S_grid.numpy(), bs_d.numpy(), "k--", lw=2, label="BS delta")
ax.fill_between(S_grid.numpy(), (bs_d - h).numpy(), (bs_d + h).numpy(),
                 color="#f59e0b", alpha=0.25, label="Whalley-Wilmott band")

log_m = torch.log(S_grid / K)
time_left = torch.full_like(S_grid, tau_mid / T)
colors = ["#93c5fd", "#3b82f6", "#1d4ed8", "#1e3a8a", "#172554"]
for delta_prev_val, color in zip([0.0, 0.25, 0.5, 0.75, 1.0], colors):
    delta_prev = torch.full_like(S_grid, delta_prev_val)
    feats = torch.stack([log_m, time_left, delta_prev], dim=1)
    with torch.no_grad():
        learned = policy(feats)
    ax.plot(S_grid.numpy(), learned.numpy(), color=color, lw=1.6,
             label=f"deep hedge, $\\delta_{{k-1}}$={delta_prev_val}")

ax.set_xlabel("underlying price S")
ax.set_ylabel("hedge position $\\delta_k$")
ax.set_title("Learned hedging policy vs. Black-Scholes delta and\nWhalley-Wilmott no-transaction band")
ax.legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig("../plots/06_hero_figure.png")
plt.close(fig)

with open("../report/exp3_results.json", "w") as f:
    json.dump({"results": results, "history": history}, f, indent=2)
print("Saved plots, model, and results.")
