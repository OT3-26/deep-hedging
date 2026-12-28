"""Training loop for the deep hedging policy.

Fresh GBM batches are drawn every step (no fixed training set) -- cheap under
GBM and removes any risk of overfitting to a finite sample of paths.
"""
from __future__ import annotations

import time
import torch

from simulator import simulate_gbm
from hedging_env import rollout
from risk_measures import entropic_risk, ExpectedShortfall


def train_policy(policy, K: float, T: float, sigma: float, mu: float = 0.0,
                  cost_rate: float = 0.0, n_steps_per_path: int = 30,
                  risk_measure: str = "entropic", lam: float = 10.0, alpha: float = 0.95,
                  batch_size: int = 4096, n_iters: int = 2000, lr: float = 1e-3,
                  option_type: str = "call", S0: float = 100.0, log_every: int = 200,
                  device: str = "cpu", seed: int | None = None, path_sampler=None,
                  es_w_init: float | None = None):
    """path_sampler(batch_size) -> paths tensor overrides the default GBM sampler,
    e.g. to train directly against a Heston simulator for the transfer experiment.

    es_w_init: starting value for the ES threshold w. Left at 0 (the default),
    w is far from its optimum (~ VaR_alpha of the current policy) whenever the
    policy already has a non-trivial P&L scale (e.g. after an entropic-risk
    pretrain phase) -- the resulting large initial gradient can destabilize an
    otherwise-good policy. Pass a quick VaR_alpha estimate from the current
    policy to avoid that.
    """
    if seed is not None:
        torch.manual_seed(seed)
    policy = policy.to(device)

    params = list(policy.parameters())
    es_module = None
    if risk_measure == "es":
        es_module = ExpectedShortfall(alpha=alpha, w_init=es_w_init or 0.0).to(device)
        params += list(es_module.parameters())

    opt = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, n_iters // 4), gamma=0.5)
    history = []
    t0 = time.time()
    for it in range(1, n_iters + 1):
        if path_sampler is not None:
            paths = path_sampler(batch_size)
        else:
            paths = simulate_gbm(batch_size, n_steps_per_path, S0, mu, sigma, T, device=device)
        pnl = rollout(policy, paths, K, T, cost_rate=cost_rate, option_type=option_type)

        if risk_measure == "entropic":
            loss = entropic_risk(pnl, lam)
        elif risk_measure == "es":
            loss = es_module(pnl)
        else:
            raise ValueError(risk_measure)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        opt.step()
        scheduler.step()

        if it % log_every == 0 or it == 1:
            history.append((it, loss.item(), pnl.mean().item(), pnl.std().item()))
            elapsed = time.time() - t0
            print(f"iter {it:5d}/{n_iters}  loss={loss.item():.4f}  "
                  f"mean(pnl)={pnl.mean().item():.4f}  std(pnl)={pnl.std().item():.4f}  "
                  f"[{elapsed:.1f}s]")

    return policy, es_module, history
