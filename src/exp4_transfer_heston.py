"""Experiment 4 (phase 5, transfer): quantify degradation out of distribution.

The deep hedging policy from exp3 was trained on GBM (constant vol). Here we
evaluate it, unmodified, on paths from a Heston (stochastic vol, leverage
effect) model it has never seen, alongside the classical baselines using a
plausible-but-wrong constant vol (sigma_bs = sqrt(theta), the long-run
variance -- what a practitioner would plug in from ATM implied vol without
a stochastic-vol model). We then retrain a fresh policy directly against the
Heston simulator (no closed-form Heston delta is needed -- just a
simulator) to show how much of the gap a matched model recovers.
"""
import json
import torch

from network import HedgingPolicy
from train import train_policy
from hedging_env import rollout
from heston import simulate_heston
from black_scholes import discrete_bs_delta_hedge_pnl
from costs import whalley_wilmott_hedge_pnl
from evaluate import summarize, set_style
import matplotlib.pyplot as plt

set_style()

S0, K, r, T, n = 100.0, 100.0, 0.0, 30 / 365, 80
c = 0.005
lam_ww = 10.0
alpha = 0.95
kappa, theta, xi, rho, v0 = 2.0, 0.04, 0.5, -0.7, 0.04
sigma_bs = theta ** 0.5  # "best guess" constant vol a practitioner would use

# ---- zero-shot transfer of the GBM-trained frictions policy ----
policy_gbm = HedgingPolicy(n_features=3, hidden=64, n_hidden_layers=3)
policy_gbm.load_state_dict(torch.load("../models/policy_frictions.pt"))
policy_gbm.eval()

torch.manual_seed(999)
heston_eval_paths = simulate_heston(200_000, n, S0, v0, kappa, theta, xi, rho, r, T)

pnl_bs_mismatched = discrete_bs_delta_hedge_pnl(heston_eval_paths, K, r, sigma_bs, T, cost_rate=c)
pnl_ww_mismatched = whalley_wilmott_hedge_pnl(heston_eval_paths, K, r, sigma_bs, T, c, lam_ww)
with torch.no_grad():
    pnl_dh_zeroshot = rollout(policy_gbm, heston_eval_paths, K, T, cost_rate=c)

# ---- retrain a fresh policy directly against the Heston simulator ----
def heston_sampler(batch_size):
    return simulate_heston(batch_size, n, S0, v0, kappa, theta, xi, rho, r, T)

torch.manual_seed(11)
policy_heston = HedgingPolicy(n_features=3, hidden=64, n_hidden_layers=3)
# Same two-phase recipe as exp3: entropic pretrain (smooth, full-batch
# gradient) then ES fine-tune, with w warm-started at VaR_alpha of the
# pretrained policy -- training ES directly from a random init starts w
# far from its optimum and was observed (exp3) to destabilize training.
policy_heston, _, history_a = train_policy(
    policy_heston, K=K, T=T, sigma=sigma_bs, cost_rate=c, n_steps_per_path=n,
    risk_measure="entropic", lam=10.0, batch_size=4096, n_iters=2000, lr=2e-3,
    S0=S0, seed=11, log_every=500, path_sampler=heston_sampler,
)
torch.manual_seed(123)
with torch.no_grad():
    probe_paths = heston_sampler(20_000)
    probe_pnl = rollout(policy_heston, probe_paths, K, T, cost_rate=c)
    w_init = torch.quantile(-probe_pnl, alpha).item()
print(f"ES warm-start (Heston): w_init = VaR_{alpha} = {w_init:.4f}")

policy_heston, _, history_b = train_policy(
    policy_heston, K=K, T=T, sigma=sigma_bs, cost_rate=c, n_steps_per_path=n,
    risk_measure="es", alpha=alpha, batch_size=16384, n_iters=1500, lr=1e-4,
    S0=S0, seed=12, log_every=250, path_sampler=heston_sampler, es_w_init=w_init,
)
history = {"phase_a_entropic": history_a, "phase_b_es": history_b}
torch.save(policy_heston.state_dict(), "../models/policy_heston.pt")

torch.manual_seed(999)  # re-sync eval set generator state is fine: independent draw, same distribution
heston_eval_paths_2 = simulate_heston(200_000, n, S0, v0, kappa, theta, xi, rho, r, T)
with torch.no_grad():
    pnl_dh_retrained = rollout(policy_heston, heston_eval_paths_2, K, T, cost_rate=c)

results = {
    "heston_params": {"kappa": kappa, "theta": theta, "xi": xi, "rho": rho, "v0": v0},
    "sigma_bs_used": sigma_bs,
    "naive_bs_delta_mismatched": summarize(pnl_bs_mismatched, alpha),
    "whalley_wilmott_mismatched": summarize(pnl_ww_mismatched, alpha),
    "deep_hedging_zero_shot_transfer": summarize(pnl_dh_zeroshot, alpha),
    "deep_hedging_retrained_on_heston": summarize(pnl_dh_retrained, alpha),
}
print(json.dumps(results, indent=2))

labels = ["BS delta\n(mismatched $\\sigma$)", "Whalley-Wilmott\n(mismatched $\\sigma$)",
          "deep hedging\n(zero-shot transfer)", "deep hedging\n(retrained on Heston)"]
es_vals = [results["naive_bs_delta_mismatched"]["ES"], results["whalley_wilmott_mismatched"]["ES"],
           results["deep_hedging_zero_shot_transfer"]["ES"], results["deep_hedging_retrained_on_heston"]["ES"]]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
bars = ax.bar(labels, es_vals, color=["#94a3b8", "#f59e0b", "#ef4444", "#16a34a"], width=0.62)
for b, v in zip(bars, es_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=9.5)
ax.set_ylabel(f"ES$_{{{int(alpha*100)}}}$(P&L) on Heston paths")
ax.tick_params(axis="x", labelsize=9)
ax.set_ylim(0, max(es_vals) * 1.15)
ax.set_title("Out-of-distribution transfer: GBM-trained hedgers evaluated\nunder stochastic volatility (Heston)")
fig.tight_layout()
fig.savefig("../plots/07_heston_transfer.png")
plt.close(fig)

with open("../report/exp4_results.json", "w") as f:
    json.dump({"results": results, "history": history}, f, indent=2)
print("Saved plot, model, and results.")
