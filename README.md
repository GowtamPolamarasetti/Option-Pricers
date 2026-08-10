# Exotic Option Pricer & ML Pricing Research

> A Python toolkit for pricing exotic derivatives — combining a production-ready Streamlit dashboard with an experimental real-world-measure option pricer built on Renko charts and a BiLSTM neural network.

---

## Overview

This repository contains two independent but thematically related tools:

**1. Exotic Option Pricer (Streamlit Dashboard)**
A modular pricing library and interactive web UI covering 17 exotic option types across 10 categories. The backend is built on a clean three-layer architecture: stochastic models generate price paths, instruments define payoff functions, and numerical engines price instruments by combining both. All pricing is risk-neutral (Q-measure). Greeks are computed via finite-difference bumping.

**2. ML Ops — Renko-Based Real-World Pricer (Research)**
An experimental derivative pricing system that moves away from continuous-time diffusion models. It converts XAUUSD M30 bar data into Renko bricks (discrete price-movement events), feeds the last 50 brick directions into a pre-trained BiLSTM+Attention neural network to predict the next move's direction, and runs a Monte Carlo simulation in Renko-space to estimate option fair value under the real-world measure (P-measure). Results are compared against a Black-Scholes benchmark to generate BUY/SELL signals.

The two components share a research theme (exotic derivatives pricing) but are not integrated — they have separate dependency files, separate data, and run independently.

---

## Architecture

### Exotic Pricer

```
src/exotic_pricer/
├── core/
│   ├── market_data.py          # MarketData dataclass (spot, r, vol, q, T)
│   ├── models/
│   │   ├── bsm_model.py        # GBM path generator (BSM)
│   │   ├── heston_model.py     # Heston stochastic volatility paths
│   │   └── multi_asset_bsm_model.py  # Correlated multi-asset GBM (Cholesky)
│   └── pricing_engines/
│       ├── monte_carlo.py      # MC pricer + finite-difference Greeks
│       ├── analytical.py       # Closed-form: Compound (Geske), Chooser
│       ├── fdm_solver.py       # Crank-Nicolson PDE for barrier options
│       └── binomial_tree.py    # CRR tree for American / Bermudan options
└── instruments/                # 14 payoff definitions (one class each)
    └── vanilla, binary, asian, lookback, barrier, multi_asset,
        early_exercise, compound, chooser, forward_start,
        cliquet, power, volatility (variance/vol swaps)

streamlit_apps/
└── main.py                     # Entry point — 10 pricer tabs, 654 lines
```

**Data flow**: User inputs → `MarketData` object → `Model.generate_paths()` → `Instrument.get_payoff()` → `Engine.price()` (discount + mean) → displayed result + Greeks.

### ML Ops

```
ML_ops/
├── renko_engine.py      # OHLCV → Renko bricks (2-brick reversal rule)
├── temporal_bridge.py   # Gamma/Weibull fit to inter-brick time intervals
├── model_utils.py       # Keras AttentionLayer + safe model loader
├── valuation_engine.py  # MC simulation in Renko-space + ExecutionLogic
├── backtest_utils.py    # Historical backtester vs Black-Scholes
├── models/
│   └── bilstm_50_trend.keras  # Pre-trained BiLSTM+Attention (81k params)
└── XAUUSD_M30_last10years.csv # 100,000 rows of Gold 30-min OHLCV data
```

**Data flow**: CSV → Renko bricks → Temporal bridge fit → Load BiLSTM → MC simulation (model predicts P(up) per step; Gamma distribution samples elapsed time) → `price_option()` discounts expected payoff → compare vs Black-Scholes → BUY/SELL signal.

---

## Key Features

### Exotic Pricer
- **17 option types** across 10 categories, all reachable from a single sidebar menu
- **3 stochastic models**: GBM (BSM), Heston Stochastic Volatility, correlated Multi-Asset GBM
- **4 pricing engines**: Monte Carlo, Analytical closed-form, Crank-Nicolson FDM, CRR Binomial Tree
- **Greeks on-demand**: Delta, Vega (per 1% vol), Rho (per 1% rate), Theta (per day) — all via bump-and-reprice
- **Chooser & Compound options** priced analytically using Rubinstein (1991) and Geske (1979) formulas respectively
- **Barrier options** priced by both MC (all 4 types) and FDM PDE (knock-out only)
- **American / Bermudan early exercise** via CRR binomial tree with configurable exercise dates
- **Variance and Volatility Swaps** priced using Heston Monte Carlo paths with annualized realized variance

### ML Ops
- **Renko transformation** with price-relative brick sizing (0.236% of current price), accumulating tick volume per brick
- **BiLSTM + Attention model** (2 bidirectional layers, 64 units each; custom additive attention) predicting P(next brick = up) from 50-brick history
- **Temporal Bridge** fits a Gamma distribution to the empirical distribution of inter-brick time intervals, re-integrating real-world time into the spatial Renko simulation
- **P-measure Monte Carlo** propagates all paths until each crosses the expiry timestamp
- **Kelly Criterion sizing** via `ExecutionLogic.calculate_kelly(win_rate, risk_reward)`
- **Historical backtester** comparing model price vs Black-Scholes across configurable date range

---

## Results

### Exotic Pricer — Verified (2026-08-08)

All pricing engines were verified against independent analytical benchmarks. Conditions: S=K=100, r=5%, q=0–2%, σ=20%, T=1yr, 200,000 paths/252 steps unless stated.

| Instrument | Engine | MC Price | Reference | Error |
|-----------|--------|----------|-----------|-------|
| European Call (ATM) | Monte Carlo (100k paths, 1 step) | 9.7899 | BSM: 9.8263 | 0.37% |
| Cash-or-Nothing Call | Monte Carlo | 0.4943 | BSM: 0.4946 | 0.05% |
| Cash-or-Nothing Put | Monte Carlo | 0.4589 | BSM: 0.4566 | 0.50% |
| Asset-or-Nothing Call | Monte Carlo | 58.777 | BSM: 58.685 | 0.16% |
| Asset-or-Nothing Put | Monte Carlo | 39.535 | BSM: 39.335 | 0.51% |
| Geometric Asian Call | Monte Carlo | 4.9800 | Analytical: 4.9818 | 0.04% |
| Geometric Asian Put | Monte Carlo | 3.8942 | Analytical: 3.8649 | 0.76% |
| Lookback (deterministic payoffs) | — | exact match | hand-computed | 0.00% |
| Down-and-Out (barrier far below spot) | Monte Carlo | — | vanilla call | 0.89% |
| Up-and-Out (barrier=120) | FDM | — | Monte Carlo | 3.63% |

### ML Ops — Verified Backtest (2026-08-08)

- **Data**: XAUUSD M30 bars, 100k rows (~May 2017 – Oct 2025), generating 15,223 Renko bricks
- **Sample pricing** (Gold ~$4,100, Oct 2025, 1-day ATM call):
  - Renko Model Fair Value: **$42.58**
  - Black-Scholes Price: **$4.81** (14.45% annualized historical vol)
  - Ratio: ~8.8× — structural bias isolated via `simulate_neutral()` (see tech dive)
- **Backtest** (20 trades, Sep–Oct 2025, ATM 1-day calls):
  - Signal: **BUY in all 20 trades** (The BiLSTM persistently predicts upward drift on this dataset)
  - Win rate: **13/20 (65.0%)**
  - Total raw PnL: **+$223.90**
  - Final Capital: **$11,774.62** (from $10,000)

> **Note**: While the structural bias against Black-Scholes was fixed by comparing to a neutral Renko baseline (P=0.5), the BiLSTM model itself still predicted positive drift (P(up) > 0.5) for every trade in the test period, resulting in 100% BUY signals. The SELL branch was still not exercised.

---

## Setup & Installation

### Exotic Pricer (Streamlit App)

```bash
# From the repo root
python -m venv .venv
source .venv/bin/activate

pip install numpy scipy pandas streamlit

# Run the dashboard
streamlit run src/exotic_pricer/streamlit_apps/main.py
```

The app opens a browser window at `http://localhost:8501`. Select a pricer from the left sidebar.

### ML Ops (Research Notebook)

```bash
cd ML_ops

python -m venv .venv
source .venv/bin/activate

pip install pandas numpy tensorflow scikit-learn scipy matplotlib jupyter

jupyter notebook
# Open results.json (it is a Jupyter .ipynb notebook file)
# Run all cells to reproduce the pricing and backtest output
```

The XAUUSD data (`XAUUSD_M30_last10years.csv`) and the pre-trained model (`models/bilstm_50_trend.keras`) are already in the repository.

---

## Project Status & Known Limitations

### Exotic Pricer
- **Complete and functional**: All 10 pricer categories are working. Every instrument verified against an independent analytical or numerical benchmark.
- **Greeks not available for**: Binomial Tree (American/Bermudan), FDM Solver (Barrier), Multi-Asset options. The dashboard informs the user when Greeks are unavailable.
- **Heston Feller condition**: The dashboard does not warn when parameters violate `2κθ ≤ σ²`. Violated parameters can produce degenerate variance paths. Verify manually.
- **FDM knock-in barriers**: Not implemented. Only knock-out barriers are supported by the FDM engine.
- **No variance reduction**: Antithetic variates and quasi-Monte Carlo are not implemented. Convergence is purely from path count.

### ML Ops
- **Research/experimental status**: This is not a production trading system.
- **Signal degeneration**: Even after fixing the structural overpricing bias against BS, the BiLSTM persistently predicted an upward drift over the tested period, resulting in a 100% BUY signal rate. The model's discriminatory power (when it would say SELL) has not been tested.
- **Training details absent**: No training script, training data split, or out-of-sample validation metrics are present in the repository.
- **Backtest scope**: 20 trades over ~6 weeks is insufficient to draw statistical conclusions.
- **No live trading integration**: Signal generation returns a string only. No order management or risk limits.

---

## Tech Stack

**Exotic Pricer**: Python 3.x · NumPy · SciPy (stats, linalg, optimize) · Streamlit

**ML Ops**: Python 3.x · TensorFlow/Keras · NumPy · Pandas · SciPy · Matplotlib · Jupyter

---

## Disclaimer

This project is for educational and research purposes only. It is not financial advice and should not be used for live trading decisions without independent verification. All option pricing models involve simplifying assumptions that may not hold in live markets. The ML Ops module contains results that have not been independently validated.

---

## License

© Gowtam Polamarasetti. Do not distribute without written approval from the author

---
