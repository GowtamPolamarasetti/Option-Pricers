# Exotic Option Pricer & ML Ops

## Overview
This project is a comprehensive suite for pricing exotic options, combining traditional quantitative finance models with modern machine learning techniques. It consists of two main components:
1.  **Exotic Option Pricer**: A Streamlit-based dashboard for pricing a wide range of exotic options using models like Black-Scholes-Merton (BSM), Heston, and various numerical methods (Monte Carlo, Finite Difference, Binomial Trees).
2.  **ML Ops**: An experimental module that leverages Renko charts and Deep Learning (BiLSTM) to model price movements and price derivatives under the Real-World Measure (P-Measure).

## Features

### 1. Exotic Option Pricer (Streamlit App)
Located in `src/exotic_pricer/streamlit_apps`, this interactive dashboard supports:

*   **Vanilla Options**: European Call/Put (Monte Carlo).
*   **Binary Options**: Cash-or-Nothing, Asset-or-Nothing.
*   **Asian Options**: Arithmetic/Geometric Average, Average Price/Strike.
*   **Lookback Options**: Fixed/Floating Strike.
*   **Barrier Options**: Knock-in/Knock-out (Monte Carlo & PDE Solver).
*   **Multi-Asset Options**: Basket, Spread, Rainbow, Quanto.
*   **Early Exercise**: American, Bermudan (Binomial Tree).
*   **Analytical Exotics**: Compound, Chooser.
*   **MC Exotics**: Forward Start, Cliquet, Power Options.
*   **Volatility Derivatives**: Variance Swaps, Volatility Swaps (Heston Model).

### 2. ML Ops (Renko-Based Pricing)
Located in `ML_ops`, this module implements an algorithmic pricing system:

*   **Renko Transformation**: Converts time-series data into discrete price bricks.
*   **BiLSTM Model**: Predicts directional probabilities.
*   **Temporal Bridge**: Models time intervals between price moves.
*   **Monte Carlo Valuation**: Simulates paths based on Renko bricks.
*   **Backtesting**: Historical performance analysis against Black-Scholes.

*See `ML_ops/README.md` for detailed documentation on this module.*

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/GowtamPolamarasetti/Option-Pricers.git
    cd Exotic_Option_Pricer
    ```

2.  **Create and activate a virtual environment** (recommended):
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```

3.  **Install Dependencies**:
    The project has requirements for both the core app and the ML module.
    ```bash
    pip install -r requirements.txt
    pip install -r ML_ops/requirements.txt
    ```

## Usage

### Running the Streamlit App
To launch the Exotic Option Pricer dashboard:

```bash
https://optionpricers.streamlit.app/
```

```bash
streamlit run src/exotic_pricer/streamlit_apps/main.py
```

### Running the ML Ops Workflow
The ML Ops module is primarily designed to be run via Jupyter Notebooks.

1.  Navigate to the `ML_ops` directory:
    ```bash
    cd ML_ops
    ```
2.  Launch Jupyter:
    ```bash
    jupyter notebook
    ```
3.  Open `results.ipynb` to see the full workflow.

## Project Structure

```
Exotic_Option_Pricer/
├── src/
│   └── exotic_pricer/
│       ├── streamlit_apps/   # Streamlit dashboard entry point
│       ├── core/             # Pricing engines and models
│       └── instruments/      # Option instrument definitions
├── ML_ops/                   # Renko-based ML pricing module
│   ├── renko_engine.py
│   ├── models/
│   └── results.ipynb
├── requirements.txt          # Core dependencies
└── README.md                 # This file
```
