# Deep Hedging under Transaction Costs

Learning risk-optimal option hedges by differentiating through a market simulator.

This is a from-scratch PyTorch implementation of deep hedging ([Buehler et al., 2019](https://doi.org/10.1080/14697688.2019.1571683)). Before trusting any result, I validate it against analytical scaling laws, then compare it with the Black–Scholes delta and the Whalley–Wilmott no-transaction band. A neural network outputs the hedge ratios and is trained without labels to minimise the expected shortfall of the terminal P&L, with gradients obtained by backpropagating through the simulated hedging programme.

**Full report:** [`report/Deep_Hedging_Report.pdf`](report/Deep_Hedging_Report.pdf) (16 pages). The LaTeX source is in [`report/latex/`](report/latex/).

## Key results

The setting is a 30-day at-the-money call with σ = 20%, proportional costs c = 0.5% and 80 rebalancing dates, evaluated on 200,000 out-of-sample paths. ES₉₅ is the risk-adjusted premium the hedger must charge to make the short call acceptable. The Black–Scholes price is 2.287.

| Strategy | ES₉₅ (lower is better) | std of P&L | mean trading cost |
|---|---:|---:|---:|
| Black–Scholes delta | 5.616 | 0.638 | 1.93 |
| Whalley–Wilmott band (λ = 10) | 4.462 | 0.545 | 0.96 |
| Whalley–Wilmott band (λ tuned for ES₉₅) | 4.453 | 0.591 | 0.89 |
| **Deep hedging** | **4.218** | **0.479** | 1.15 |

- **24.9% lower ES₉₅ than the delta hedge, 5.3% lower than the tuned band.** The gap with the tuned band is 0.235 ± 0.004 (bootstrap standard error).
- **The network learns inertia.** At the money it follows a partial-adjustment rule, δₖ ≈ 0.26 + 0.53 δₖ₋₁, rather than a hard no-trade band.
- **Validated against theory.**
  - Without costs, the discrete-hedging error matches the derived law σS₀√T/√(8n).
  - The delta hedge's trading cost matches the derived cK√n/π to within 1%.
  - The rollout matches an independent analytical replay to 2×10⁻⁶.
- **Pathwise gradients rather than REINFORCE.** The score-function estimator is 30× to 255× noisier, and the gap widens with the horizon.
- **Robust out of distribution.** On Heston stochastic-volatility paths, the policy trained on GBM (ES₉₅ 4.662) still beats both classical benchmarks. Retraining on the Heston simulator brings it to 4.486.

![Learned hedging policy versus the Black–Scholes delta and the Whalley–Wilmott band](report/latex/figures/fig_policy.png)

## Repository layout

```
src/                 core library and experiments
  simulator.py         exact GBM paths
  heston.py            Heston paths (full-truncation Euler)
  black_scholes.py     price, delta, gamma, discrete delta-hedge replay
  costs.py             proportional costs, Whalley–Wilmott band
  risk_measures.py     entropic risk, expected shortfall (trainable threshold)
  network.py           time-shared MLP policy
  hedging_env.py       differentiable hedging rollout
  train.py             training loop
  test_consistency.py  numerical consistency checks
  exp1..exp5_*.py      the five experiments
report/
  Deep_Hedging_Report.pdf   the report (English)
  latex/                    LaTeX source, figure script, figures
  exp*_results.json         raw experiment results
notebooks/           narrative notebooks (in French)
```

## Reproducing

```bash
pip install -r requirements.txt
cd src
python test_consistency.py            # sanity checks
python exp1_costs_scaling.py          # then exp2 ... exp5, in order
cd ..
python report/latex/make_figures.py   # all report figures and statistics, no retraining
cd report/latex && tectonic main.tex  # or: latexmk -xelatex main.tex
```

All experiments are seeded. Experiment 4 reloads the policy trained in experiment 3.
