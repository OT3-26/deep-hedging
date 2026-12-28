"""Convex risk measures used as training losses.

Both are applied to terminal P&L X (to be maximized), so the training loss
is rho(X) (to be minimized) directly.
"""
from __future__ import annotations

import torch


def entropic_risk(pnl: torch.Tensor, lam: float) -> torch.Tensor:
    """rho(X) = (1/lam) * log E[exp(-lam*X)], computed via logsumexp to avoid overflow.

    exp(-lam*X) with lam*X ~ O(hundreds) overflows float32/64 directly; logsumexp
    subtracts the running max internally and is numerically stable.
    """
    n = pnl.shape[0]
    return (torch.logsumexp(-lam * pnl, dim=0) - torch.log(torch.tensor(float(n)))) / lam


class ExpectedShortfall(torch.nn.Module):
    """ES_alpha(X) = min_w { w + 1/(1-alpha) * E[(-X-w)_+] }.

    w is a trainable scalar (the Rockafellar-Uryasev threshold), optimized
    jointly with the hedging policy's parameters -- it is a free parameter of
    the loss, not a preset constant.
    """

    def __init__(self, alpha: float = 0.95, w_init: float = 0.0):
        super().__init__()
        self.alpha = alpha
        self.w = torch.nn.Parameter(torch.tensor(float(w_init)))

    def forward(self, pnl: torch.Tensor) -> torch.Tensor:
        loss = torch.relu(-pnl - self.w)
        return self.w + loss.mean() / (1.0 - self.alpha)


@torch.no_grad()
def expected_shortfall_eval(pnl: torch.Tensor, alpha: float = 0.95) -> torch.Tensor:
    """Non-trainable ES estimate for reporting/evaluation: mean of the worst (1-alpha) losses."""
    losses = -pnl
    k = max(1, int((1 - alpha) * losses.shape[0]))
    worst, _ = torch.topk(losses, k)
    return worst.mean()


if __name__ == "__main__":
    torch.manual_seed(0)
    pnl = torch.randn(100_000) * 2.0 - 1.0
    lam = 300.0  # deliberately large: naive exp(-lam*X) would overflow
    r = entropic_risk(pnl, lam)
    print("entropic risk (large lambda, no overflow):", r.item())
    es = ExpectedShortfall(alpha=0.95)
    opt = torch.optim.Adam(es.parameters(), lr=0.1)
    for _ in range(200):
        opt.zero_grad()
        loss = es(pnl)
        loss.backward()
        opt.step()
    print("ES95 via optimized w:", es(pnl).item(), " eval estimate:", expected_shortfall_eval(pnl, 0.95).item())
