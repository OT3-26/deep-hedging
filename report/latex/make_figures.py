"""Build every figure of the LaTeX report (vector PDF, Times New Roman) and the
auxiliary statistics quoted in the text.

Inputs : report/exp{1..5}_results.json and models/*.pt (produced by src/exp*.py).
Outputs: report/latex/figures/*.pdf and report/latex/figure_stats.json.

Run from anywhere:  python report/latex/make_figures.py
Nothing is retrained; policies are reloaded and re-evaluated on fresh,
seeded Monte Carlo samples, so the output is deterministic.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from black_scholes import bs_delta, bs_price, discrete_bs_delta_hedge_pnl  # noqa: E402
from costs import whalley_wilmott_half_width, whalley_wilmott_hedge_pnl  # noqa: E402
from hedging_env import rollout  # noqa: E402
from network import HedgingPolicy  # noqa: E402
from risk_measures import entropic_risk, expected_shortfall_eval  # noqa: E402
from simulator import simulate_gbm  # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# Style: Times New Roman text, STIX (Times-compatible) math, hairline chrome.
# --------------------------------------------------------------------------
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
C_DH = "#257de0"      # deep hedging (series slot 1)
C_WW = "#f47230"      # Whalley-Wilmott (slot 2)
C_RF = "#00b894"      # REINFORCE (slot 3)
C_BS = "#8a8a8a"      # Black-Scholes reference (neutral)
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]  # ordinal blue, delta_{k-1}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

TEXTWIDTH = 6.3  # inches, A4 with 2.5 cm margins
WIDE = (TEXTWIDTH, 2.55)
SINGLE = (4.3, 2.75)


def panel_label(ax, s):
    ax.text(-0.13, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save(fig, name):
    fig.savefig(FIG / name)
    fig.savefig(FIG / name.replace(".pdf", ".png"), dpi=200)  # PNG twin for the README
    plt.close(fig)
    print("wrote", FIG / name)


def load_policy(name):
    pol = HedgingPolicy(n_features=3, hidden=64, n_hidden_layers=3)
    pol.load_state_dict(torch.load(ROOT / "models" / name, map_location="cpu"))
    pol.eval()
    return pol


def policy_on_grid(pol, S, tau_over_T, delta_prev, K=100.0):
    S = torch.as_tensor(S, dtype=torch.float32)
    feats = torch.stack([torch.log(S / K),
                         torch.full_like(S, tau_over_T),
                         torch.as_tensor(delta_prev, dtype=torch.float32).expand_as(S)], dim=1)
    with torch.no_grad():
        return pol(feats).numpy()


def ww_positions(paths, K, r, sigma, T, c, lam):
    """Positions of the Whalley-Wilmott band rule (same rule as costs.whalley_wilmott_hedge_pnl)."""
    n = paths.shape[1] - 1
    dt = T / n
    prev = torch.zeros(paths.shape[0])
    out = []
    for k in range(n):
        S_k = paths[:, k]
        tau = torch.full_like(S_k, T - k * dt)
        d = bs_delta(S_k, K, r, sigma, tau)
        h = whalley_wilmott_half_width(S_k, K, r, sigma, tau, c, lam)
        prev = torch.clamp(prev, d - h, d + h)
        out.append(prev)
    return torch.stack(out, dim=1)


def bs_positions(paths, K, r, sigma, T):
    n = paths.shape[1] - 1
    dt = T / n
    tau = torch.tensor([T - k * dt for k in range(n)]).expand(paths.shape[0], n)
    return bs_delta(paths[:, :-1], K, r, sigma, tau)


def trading_stats(paths, pos, c):
    """Mean transaction cost and mean turnover, including the final liquidation."""
    prev = torch.cat([torch.zeros(pos.shape[0], 1), pos], dim=1)
    trades = torch.cat([pos - prev[:, :-1], -pos[:, -1:]], dim=1)
    return {"mean_cost": (c * paths * trades.abs()).sum(1).mean().item(),
            "turnover": trades.abs().sum(1).mean().item()}


def skew(x):
    z = (x - x.mean()) / x.std()
    return (z ** 3).mean().item()


def load_json(name):
    with open(ROOT / "report" / name) as f:
        return json.load(f)


S0, K, r, sigma, T = 100.0, 100.0, 0.0, 0.2, 30 / 365
stats: dict = {}

# ==========================================================================
# Figure 1 - scaling laws of the discrete Black-Scholes hedge
# ==========================================================================
e1 = load_json("exp1_results.json")
ns = np.array(e1["ns"], dtype=float)
std_nc = np.array(e1["stds_no_cost"])
dk_const = sigma * S0 * math.sqrt(T) / math.sqrt(8.0)  # = sqrt(pi/4) * sigma * vega (ATM, r=0)
stats["exp1"] = {"slope": e1["no_cost_slope"], "dk_constant": dk_const,
                 "sqrt_n_std": {int(n): s * math.sqrt(n) for n, s in zip(ns, std_nc)},
                 "best_n": e1["best_n"], "best_es95": e1["best_es95"], "bs_price": e1["bs_price"]}

fig, (a, b) = plt.subplots(1, 2, figsize=WIDE)
grid_n = np.geomspace(4, 600, 100)
a.plot(grid_n, dk_const / np.sqrt(grid_n), color=C_BS, lw=1.0, ls="--",
       label=r"theory  $\sigma S_0\sqrt{T}/\sqrt{8n}$")
a.plot(ns, std_nc, "o", color=C_DH, ms=4.5, label="Monte Carlo (100k paths)")
a.set_xscale("log"); a.set_yscale("log")
a.set_xticks([5, 10, 20, 50, 100, 200, 500]); a.set_xticklabels(["5", "10", "20", "50", "100", "200", "500"])
a.set_yticks([0.1, 0.2, 0.5, 1.0]); a.set_yticklabels(["0.1", "0.2", "0.5", "1.0"])
a.minorticks_off()
a.set_xlabel("rebalancing dates $n$")
a.set_ylabel(r"std of hedging P&L ($c=0$)")
a.legend(loc="upper right")
a.text(0.04, 0.06, f"fitted slope ${e1['no_cost_slope']:.3f}$  (theory $-0.5$)",
       transform=a.transAxes, color=INK2, fontsize=7.5)
panel_label(a, "(a)")

ns_c = np.array(e1["ns_cost"])
es_c = np.array(e1["es95_cost"])
b.plot(ns_c, es_c, "o-", color=C_DH, ms=4.5, lw=1.2)
b.axhline(e1["bs_price"], color=C_BS, lw=0.9, ls="--")
b.text(300, e1["bs_price"] + 0.08, r"Black-Scholes price $C_{\mathrm{BS}}$", ha="right", va="bottom",
       color=INK2, fontsize=7.5)
ib = int(np.argmin(es_c))
b.annotate(f"minimum at $n={ns_c[ib]}$\n$\\mathrm{{ES}}_{{95}}={es_c[ib]:.2f}$",
           xy=(ns_c[ib], es_c[ib]), xytext=(70, 3.55), fontsize=7.5, color=INK,
           arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
b.set_ylim(2.0, 8.0)
b.set_xlabel("rebalancing dates $n$")
b.set_ylabel(r"$\mathrm{ES}_{95}$ of P&L ($c=0.5\%$)")
panel_label(b, "(b)")
fig.tight_layout(w_pad=2.5)
save(fig, "fig_scaling.pdf")

# ==========================================================================
# Figure 2 - zero-cost sanity check: learned policy vs Black-Scholes delta
# ==========================================================================
n0 = 30
pol0 = load_policy("policy_zero_cost.pt")
torch.manual_seed(31)
p0 = simulate_gbm(200_000, n0, S0, r, sigma, T)
with torch.no_grad():
    pnl0_dh, pos0_dh = rollout(pol0, p0, K, T, cost_rate=0.0, return_deltas=True)
pnl0_bs = discrete_bs_delta_hedge_pnl(p0, K, r, sigma, T, cost_rate=0.0)
err0 = (pos0_dh - bs_positions(p0, K, r, sigma, T)).abs()
k_mid0 = n0 // 2
q_lo0, q_hi0 = torch.quantile(p0[:100_000, k_mid0], torch.tensor([0.01, 0.99])).tolist()
stats["exp2"] = {
    "along_path_abs_err_mean": err0.mean().item(),
    "along_path_abs_err_p99": torch.quantile(err0[:20_000].flatten(), 0.99).item(),
    "abs_err_first_step": err0[:, 0].mean().item(),
    "abs_err_last_step": err0[:, -1].mean().item(),
    "S_mid_q01_q99": [q_lo0, q_hi0],
    "deep": {"mean": pnl0_dh.mean().item(), "std": pnl0_dh.std().item(), "skew": skew(pnl0_dh),
             "entropic10": entropic_risk(pnl0_dh, 10.0).item(), "ES95": expected_shortfall_eval(pnl0_dh).item()},
    "bs": {"mean": pnl0_bs.mean().item(), "std": pnl0_bs.std().item(), "skew": skew(pnl0_bs),
           "entropic10": entropic_risk(pnl0_bs, 10.0).item(), "ES95": expected_shortfall_eval(pnl0_bs).item()},
}

fig, (a, b) = plt.subplots(1, 2, figsize=WIDE)
S_grid = torch.linspace(75, 125, 301)
tau_mid0 = T - k_mid0 * T / n0
a.axvspan(q_lo0, q_hi0, color="#f2f2f2", lw=0, zorder=0)
a.text(q_hi0 - 0.6, 1.27, r"98% of paths at $t_{15}$", ha="right", va="top", fontsize=7, color=INK2)
for dp, col in zip([0.0, 0.25, 0.5, 0.75, 1.0], RAMP):
    a.plot(S_grid, policy_on_grid(pol0, S_grid, tau_mid0 / T, dp), color=col, lw=1.2,
           label=rf"$\delta_{{k-1}}={dp:g}$")
a.plot(S_grid, bs_delta(S_grid, K, r, sigma, torch.full_like(S_grid, tau_mid0)), color=INK, ls="--", lw=1.1,
       label=r"BS delta $\Delta^{\mathrm{BS}}$")
a.set_xlim(75, 125); a.set_ylim(-0.4, 1.3)
a.set_xlabel("spot $S_k$")
a.set_ylabel(r"position $\delta_k$")
a.legend(loc="upper left", handlelength=1.6, labelspacing=0.3, borderaxespad=0.2)
panel_label(a, "(a)")

bins = np.linspace(-4.5, -0.5, 81)
for pnl, lab, col in [(pnl0_bs, "BS delta", C_BS), (pnl0_dh, "deep hedge", C_DH)]:
    b.hist(pnl.numpy(), bins=bins, density=True, histtype="step", lw=1.3, color=col, label=lab)
b.set_yscale("log")
b.set_ylim(1e-3, 3)
b.set_xlabel("terminal P&L (premium excluded)")
b.set_ylabel("density (log scale)")
b.legend(loc="upper right")
panel_label(b, "(b)")
fig.tight_layout(w_pad=2.5)
save(fig, "fig_zero_cost.pdf")

# ==========================================================================
# Figure 3 - main result under proportional costs
# ==========================================================================
e3 = load_json("exp3_results.json")["results"]
n, c, lam_ww = 80, 0.005, 10.0
pol = load_policy("policy_frictions.pt")
torch.manual_seed(2024)  # same evaluation set as src/exp3_frictions_comparison.py
paths = simulate_gbm(200_000, n, S0, r, sigma, T)
pnl_bs = discrete_bs_delta_hedge_pnl(paths, K, r, sigma, T, cost_rate=c)
pnl_ww = whalley_wilmott_hedge_pnl(paths, K, r, sigma, T, c, lam_ww)
with torch.no_grad():
    pnl_dh, pos_dh = rollout(pol, paths, K, T, cost_rate=c, return_deltas=True)
repro = {"bs": expected_shortfall_eval(pnl_bs).item(), "ww": expected_shortfall_eval(pnl_ww).item(),
         "dh": expected_shortfall_eval(pnl_dh).item()}
assert abs(repro["dh"] - e3["deep_hedging"]["ES"]) < 1e-3, "evaluation set does not reproduce exp3"
stats["exp3"] = {
    "reproduced_ES": repro,
    "trading": {"bs": trading_stats(paths, bs_positions(paths, K, r, sigma, T), c),
                "ww": trading_stats(paths, ww_positions(paths, K, r, sigma, T, c, lam_ww), c),
                "dh": trading_stats(paths, pos_dh, c)},
    "skew": {"bs": skew(pnl_bs), "ww": skew(pnl_ww), "dh": skew(pnl_dh)},
    "mean_payoff": torch.clamp(paths[:, -1] - K, min=0).mean().item(),
    "cost_theory_sqrt_n": c * K * math.sqrt(n) / math.pi,
}

fig, (a, b) = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [0.8, 1.2]})
labels = ["BS delta", "Whalley–\nWilmott", "deep\nhedging"]
vals = [e3["naive_bs_delta"]["ES"], e3["whalley_wilmott"]["ES"], e3["deep_hedging"]["ES"]]
xs = np.arange(3)
a.bar(xs, vals, width=0.58, color=[C_BS, C_WW, C_DH], lw=0)
for x, v in zip(xs, vals):
    a.text(x, v + 0.08, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
a.set_xticks(xs); a.set_xticklabels(labels)
a.tick_params(axis="x", length=0)
a.set_ylim(0, 6.4)
a.grid(axis="x", visible=False)
a.set_ylabel(r"$\mathrm{ES}_{95}$ of P&L (lower is better)")
panel_label(a, "(a)")

bins = np.linspace(-8.0, -1.5, 131)
for pnl, lab, col in [(pnl_bs, "BS delta", C_BS), (pnl_ww, "Whalley–Wilmott", C_WW), (pnl_dh, "deep hedging", C_DH)]:
    b.hist(pnl.numpy(), bins=bins, density=True, histtype="step", lw=1.2, color=col, label=lab)
for v, col in [(e3["naive_bs_delta"]["ES"], C_BS), (e3["whalley_wilmott"]["ES"], C_WW),
               (e3["deep_hedging"]["ES"], C_DH)]:
    b.axvline(-v, color=col, lw=0.8, ls=":")
b.text(-7.9, 0.70, "dotted lines:\n" + r"$-\mathrm{ES}_{95}$ of each strategy", ha="left", va="top", fontsize=7, color=INK2)
b.set_xlim(-8.0, -1.5)
b.set_ylim(0, 1.08)
b.set_xlabel("terminal P&L (premium excluded)")
b.set_ylabel("density")
b.legend(loc="upper left", borderaxespad=0.2)
panel_label(b, "(b)")
fig.tight_layout(w_pad=2.5)
save(fig, "fig_frictions.pdf")

# ==========================================================================
# Figure 4 - anatomy of the learned policy under costs
# ==========================================================================
k_mid = n // 2
tau_mid = T - k_mid * T / n
q_lo, q_hi = torch.quantile(paths[:100_000, k_mid], torch.tensor([0.01, 0.99])).tolist()
S_grid = torch.linspace(75, 125, 301)
tau_t = torch.full_like(S_grid, tau_mid)
bsd = bs_delta(S_grid, K, r, sigma, tau_t)
hww = whalley_wilmott_half_width(S_grid, K, r, sigma, tau_t, c, lam_ww)

fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.75))
a.axvspan(q_lo, q_hi, color="#f2f2f2", lw=0, zorder=0)
a.text(q_hi - 0.6, 1.17, r"98% of paths at $t_{40}$", ha="right", va="top", fontsize=7, color=INK2)
band = a.fill_between(S_grid, bsd - hww, bsd + hww, color=C_WW, alpha=0.28, lw=0, label="Whalley–Wilmott band")
ramp_lines = []
for dp, col in zip([0.0, 0.25, 0.5, 0.75, 1.0], RAMP):
    ln, = a.plot(S_grid, policy_on_grid(pol, S_grid, tau_mid / T, dp), color=col, lw=1.2, label=f"{dp:g}")
    ramp_lines.append(ln)
bs_ln, = a.plot(S_grid, bsd, color=INK, ls="--", lw=1.1, label=r"BS delta $\Delta^{\mathrm{BS}}$")
a.set_xlim(75, 125); a.set_ylim(-0.08, 1.2)
a.set_xlabel("spot $S_k$")
a.set_ylabel(r"position $\delta_k$")
leg1 = a.legend(handles=[bs_ln, band], loc="upper left", fontsize=6.8, handlelength=1.5,
                labelspacing=0.25, borderaxespad=0.2)
a.add_artist(leg1)
a.legend(handles=ramp_lines, loc="lower right", fontsize=6.8, handlelength=1.5, labelspacing=0.2,
         title=r"deep hedge, $\delta_{k-1}=$", title_fontsize=6.8, borderaxespad=0.2)
panel_label(a, "(a)")

dprev = torch.linspace(0, 1, 201)
S_atm = torch.full_like(dprev, K)
dh_resp = policy_on_grid(pol, S_atm, tau_mid / T, dprev)
d_atm = bs_delta(torch.tensor(K), K, r, sigma, torch.tensor(tau_mid)).item()
h_atm = whalley_wilmott_half_width(torch.tensor(K), K, r, sigma, torch.tensor(tau_mid), c, lam_ww).item()
ww_resp = np.clip(dprev.numpy(), d_atm - h_atm, d_atm + h_atm)
b.plot([0, 1], [0, 1], color="#bdbdbd", lw=0.8)
b.text(0.97, 0.985, "no trade", rotation=0, ha="right", va="top", fontsize=7, color=INK2)
b.axhline(d_atm, color=INK, ls="--", lw=1.1, label=r"BS delta (always trade to $\Delta^{\mathrm{BS}}$)")
b.plot(dprev, ww_resp, color=C_WW, lw=1.4, label="Whalley–Wilmott (band)")
b.plot(dprev, dh_resp, color=C_DH, lw=1.6, label="deep hedge (learned)")
# fitted partial-adjustment slope on the visited range of delta_{k-1}
pv = (dprev >= 0.2) & (dprev <= 0.9)
slope, icpt = np.polyfit(dprev[pv].numpy(), dh_resp[pv.numpy()], 1)
fixed_pt = icpt / (1 - slope)
stats["exp3"]["atm_response"] = {"bs_delta": d_atm, "ww_half_width": h_atm, "slope": float(slope),
                                 "intercept": float(icpt), "fixed_point": float(fixed_pt),
                                 "S_mid_q01_q99": [q_lo, q_hi]}
b.set_xlim(0, 1); b.set_ylim(0, 1)
b.set_aspect("equal", adjustable="box")
b.set_xlabel(r"previous position $\delta_{k-1}$")
b.set_ylabel(r"new position $\delta_k$")
b.legend(loc="upper left", fontsize=6.8, handlelength=1.5, labelspacing=0.25)
b.text(0.97, 0.03, rf"$S_k=K,\ \tau_k/T=0.5$", transform=b.transAxes, ha="right", va="bottom",
       fontsize=7.5, color=INK2)
panel_label(b, "(b)")
fig.tight_layout(w_pad=1.5)
save(fig, "fig_policy.pdf")

# ==========================================================================
# Figure 5 - gradient estimator variance: pathwise vs REINFORCE
# ==========================================================================
e5 = load_json("exp5_results.json")
ns5 = np.array(e5["ns"], dtype=float)
pw = np.array(e5["std_pathwise"])
rf = np.array(e5["std_reinforce"])
s_rf = np.polyfit(np.log(ns5), np.log(rf), 1)[0]
s_pw = np.polyfit(np.log(ns5), np.log(pw), 1)[0]
stats["exp5"] = {"ratio": (rf / pw).tolist(), "slope_reinforce": s_rf, "slope_pathwise": s_pw}

fig, ax = plt.subplots(figsize=SINGLE)
ax.plot(ns5, rf, "o-", color=C_RF, lw=1.3, ms=4.5)
ax.plot(ns5, pw, "o-", color=C_DH, lw=1.3, ms=4.5)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(ns5); ax.set_xticklabels([f"{int(v)}" for v in ns5])
ax.minorticks_off()
ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
ax.set_ylim(0.07, 120)
ax.text(ns5[-1] * 1.08, rf[-1], f"REINFORCE\n(score function)\nslope {s_rf:.2f}", va="center", fontsize=7.5)
ax.text(ns5[-1] * 1.08, pw[-1] * 1.25, "pathwise\n(deep hedging)", va="center", fontsize=7.5)
for x, y1, y2 in zip(ns5[[0, -1]], rf[[0, -1]], pw[[0, -1]]):
    ax.annotate("", xy=(x, y2 * 1.15), xytext=(x, y1 / 1.15),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.6))
    ax.text(x * 1.07, math.sqrt(y1 * y2), f"×{y1 / y2:.0f}", fontsize=7.5, color=INK2, va="center")
ax.set_xlim(4.2, 210)
ax.spines["bottom"].set_bounds(5, 80)
ax.set_xlabel("rebalancing dates $n$ (horizon length)")
ax.set_ylabel("std of gradient estimator")
save(fig, "fig_gradient_variance.pdf")

# ==========================================================================
# Figure 6 - out-of-distribution transfer to Heston
# ==========================================================================
e4 = load_json("exp4_results.json")["results"]
keys = ["naive_bs_delta_mismatched", "whalley_wilmott_mismatched",
        "deep_hedging_zero_shot_transfer", "deep_hedging_retrained_on_heston"]
labels = ["BS delta\n(constant $\\sigma$)", "Whalley–Wilmott\n(constant $\\sigma$)",
          "deep hedge\n(GBM-trained,\nzero-shot)", "deep hedge\n(retrained\non Heston)"]
vals = [e4[k]["ES"] for k in keys]
fig, ax = plt.subplots(figsize=SINGLE)
xs = np.arange(4)
ax.bar(xs, vals, width=0.58, color=[C_BS, C_WW, RAMP[0], C_DH], lw=0)
for x, v in zip(xs, vals):
    ax.text(x, v + 0.08, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.5)
ax.tick_params(axis="x", length=0)
ax.grid(axis="x", visible=False)
ax.set_ylim(0, 7)
ax.set_ylabel(r"$\mathrm{ES}_{95}$ of P&L on Heston paths")
save(fig, "fig_heston.pdf")

# ==========================================================================
# Robustness statistics quoted in the text (no figure)
# ==========================================================================
# (i) Whalley-Wilmott risk aversion tuned for ES95 on an independent tuning set,
#     then re-evaluated on the common evaluation set.
torch.manual_seed(77)
tune_paths = simulate_gbm(100_000, n, S0, r, sigma, T)
ww_sweep = {lam: expected_shortfall_eval(whalley_wilmott_hedge_pnl(tune_paths, K, r, sigma, T, c, lam)).item()
            for lam in [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]}
lam_best = min(ww_sweep, key=ww_sweep.get)
pnl_ww_best = whalley_wilmott_hedge_pnl(paths, K, r, sigma, T, c, lam_best)
# (ii) bootstrap standard errors of ES95 on the evaluation set (paired for differences)
gen = torch.Generator().manual_seed(0)
boot = {"bs": [], "ww": [], "ww_best": [], "dh": [], "ww_best_minus_dh": []}
for _ in range(100):
    idx = torch.randint(0, paths.shape[0], (paths.shape[0],), generator=gen)
    e = {k: expected_shortfall_eval(v[idx]).item()
         for k, v in [("bs", pnl_bs), ("ww", pnl_ww), ("ww_best", pnl_ww_best), ("dh", pnl_dh)]}
    for k, v in e.items():
        boot[k].append(v)
    boot["ww_best_minus_dh"].append(e["ww_best"] - e["dh"])
stats["exp3"]["ww_lambda_sweep_tuning_set"] = {str(k): v for k, v in ww_sweep.items()}
stats["exp3"]["ww_best_lambda"] = lam_best
stats["exp3"]["ww_best_eval"] = {"mean": pnl_ww_best.mean().item(), "std": pnl_ww_best.std().item(),
                                 "skew": skew(pnl_ww_best), "ES": expected_shortfall_eval(pnl_ww_best).item(),
                                 **trading_stats(paths, ww_positions(paths, K, r, sigma, T, c, lam_best), c)}
stats["exp3"]["bootstrap_se_ES"] = {k: float(np.std(v)) for k, v in boot.items()}
stats["exp3"]["ww_best_minus_dh_mean"] = float(np.mean(boot["ww_best_minus_dh"]))
# (iii) zero-cost entropic risk is tail-driven: re-estimate on independent sample sets
ent = {"deep": [], "bs": []}
for seed in [1, 2, 3]:
    torch.manual_seed(seed)
    pp = simulate_gbm(200_000, n0, S0, r, sigma, T)
    with torch.no_grad():
        ent["deep"].append(entropic_risk(rollout(pol0, pp, K, T), 10.0).item())
    ent["bs"].append(entropic_risk(discrete_bs_delta_hedge_pnl(pp, K, r, sigma, T), 10.0).item())
stats["exp2"]["entropic10_other_seeds"] = ent

with open(HERE / "figure_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2))
