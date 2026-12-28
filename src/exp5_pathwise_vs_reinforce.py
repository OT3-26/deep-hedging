"""Experiment 5 (phase 4, paradigm comparison): pathwise vs. score-function gradients.

Rather than implementing a full model-free RL agent (DDPG/TD3), which is a
separate large tuning exercise, we isolate the actual mechanism that
distinguishes "deep hedging" from generic model-free RL: the *gradient
estimator*.

- Deep hedging backprops through the differentiable simulator: a pathwise
  (reparameterization) gradient, which reuses the same random path draws for
  every parameter and stays low-variance as the horizon n grows.
- Generic model-free RL treats the environment as a black box and estimates
  the same gradient via REINFORCE (the score-function trick): grad J =
  E[ R * sum_k grad log pi(a_k|s_k) ]. This estimator's variance is known to
  grow with the trajectory length n (more terms in the score sum, each
  adding independent noise).

Both estimators target the exact same quantity (grad of E[-P&L] at a fixed,
randomly initialized policy, with a small amount of Gaussian exploration
noise added so a log-density / REINFORCE is even defined). We measure the
variance of each estimator across independent batches, for growing n.
"""
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from simulator import simulate_gbm
from network import HedgingPolicy
from hedging_env import make_features
from costs import proportional_cost
from evaluate import set_style

set_style()

S0, K, r, sigma, T = 100.0, 100.0, 0.0, 0.2, 30 / 365
c = 0.005
sigma_explore = 0.05
BATCH = 2000
REPEATS = 40
NS = [5, 10, 20, 40, 80]


def flat_grad(params):
    return torch.cat([p.grad.reshape(-1) for p in params]).clone()


def pathwise_grad(policy, paths, K, T, cost_rate):
    n = paths.shape[1] - 1
    dt = T / n
    delta_prev = torch.zeros(paths.shape[0])
    pnl = torch.zeros(paths.shape[0])
    for k in range(n):
        S_k = paths[:, k]
        tau_k = T - k * dt
        feats = make_features(S_k, K, tau_k, T, delta_prev)
        mu_k = policy(feats)
        eps = torch.randn_like(mu_k)
        delta_k = mu_k + sigma_explore * eps  # reparameterization: eps is noise, mu_k carries the gradient
        dS = paths[:, k + 1] - S_k
        pnl = pnl + delta_k * dS - proportional_cost(S_k, delta_k - delta_prev, cost_rate)
        delta_prev = delta_k
    S_T = paths[:, -1]
    pnl = pnl - proportional_cost(S_T, delta_prev, cost_rate)
    payoff = torch.clamp(S_T - K, min=0.0)
    pnl = pnl - payoff
    loss = -pnl.mean()
    policy.zero_grad()
    loss.backward()
    return flat_grad(list(policy.parameters()))


def reinforce_grad(policy, paths, K, T, cost_rate):
    n = paths.shape[1] - 1
    dt = T / n
    delta_prev = torch.zeros(paths.shape[0])
    pnl = torch.zeros(paths.shape[0])
    logprob_sum = torch.zeros(paths.shape[0])
    with torch.no_grad():
        # first pass: simulate the environment as a black box, storing only realized (state, action, reward)
        states, actions = [], []
        for k in range(n):
            S_k = paths[:, k]
            tau_k = T - k * dt
            feats = make_features(S_k, K, tau_k, T, delta_prev)
            mu_k = policy(feats)
            eps = torch.randn_like(mu_k)
            delta_k = mu_k + sigma_explore * eps
            dS = paths[:, k + 1] - S_k
            pnl = pnl + delta_k * dS - proportional_cost(S_k, delta_k - delta_prev, cost_rate)
            states.append(feats)
            actions.append(delta_k)
            delta_prev = delta_k
        S_T = paths[:, -1]
        pnl = pnl - proportional_cost(S_T, delta_prev, cost_rate)
        payoff = torch.clamp(S_T - K, min=0.0)
        pnl = pnl - payoff
        R = (-pnl).detach()  # scalar return per trajectory, treated as a black-box reward signal

    # second pass: differentiate only the log-density of the realized actions w.r.t. theta
    for feats, a_k in zip(states, actions):
        mu_k = policy(feats)
        logprob_sum = logprob_sum + (-0.5 * ((a_k - mu_k) / sigma_explore) ** 2)

    surrogate = (logprob_sum * R).mean()  # score-function / REINFORCE surrogate (no baseline)
    policy.zero_grad()
    surrogate.backward()
    return flat_grad(list(policy.parameters()))


torch.manual_seed(0)
policy = HedgingPolicy(n_features=3, hidden=32, n_hidden_layers=2)

std_pathwise, std_reinforce = [], []
for n in NS:
    pw_grads, rf_grads = [], []
    for _ in range(REPEATS):
        paths = simulate_gbm(BATCH, n, S0, r, sigma, T)
        pw_grads.append(pathwise_grad(policy, paths, K, T, c))
        rf_grads.append(reinforce_grad(policy, paths, K, T, c))
    pw = torch.stack(pw_grads)
    rf = torch.stack(rf_grads)
    # summary: total std across all parameter components (trace of the gradient covariance)
    s_pw = pw.std(dim=0).norm().item()
    s_rf = rf.std(dim=0).norm().item()
    std_pathwise.append(s_pw)
    std_reinforce.append(s_rf)
    print(f"n={n:4d}   std(pathwise grad)={s_pw:.5f}   std(REINFORCE grad)={s_rf:.5f}   ratio={s_rf/s_pw:.2f}x")

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(NS, std_pathwise, "o-", color="#16a34a", label="pathwise (deep hedging)")
ax.plot(NS, std_reinforce, "o-", color="#dc2626", label="REINFORCE (score function)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("number of rebalancing dates n (horizon)")
ax.set_ylabel("std of gradient estimator (norm over parameters)")
ax.set_title("Why deep hedging backprops through the simulator:\ngradient variance vs. horizon length")
ax.legend()
fig.tight_layout()
fig.savefig("../plots/08_pathwise_vs_reinforce.png")
plt.close(fig)

with open("../report/exp5_results.json", "w") as f:
    json.dump({"ns": NS, "std_pathwise": std_pathwise, "std_reinforce": std_reinforce}, f, indent=2)
print("Saved plot and results.")
