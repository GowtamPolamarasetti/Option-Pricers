# Renko-Based Algorithmic Derivative Pricing System

## Overview
This project implements a novel **Algorithmic Derivative Pricing System** that moves beyond standard continuous-time models (like Black-Scholes) by leveraging **Renko Charts** and **Deep Learning**.

Instead of modeling price as a function of time ($S_t$), we model price as a function of discrete price movements (Bricks) and re-inject time stochastically. This allows us to capture:
1.  **Market Microstructure**: The "bursty" nature of volatility.
2.  **Directional Drift (Alpha)**: Real-world trends predicted by a BiLSTM model (P-Measure).

## Key Features
*   **Renko Transformation**: Converts noisy time-series data (M30 bars) into clean, discrete price "bricks" based on volatility.
*   **Predictive Core (BiLSTM)**: A Bidirectional LSTM neural network that predicts the probability of the next brick being UP or DOWN based on the recent trend sequence.
*   **Temporal Bridge**: Fits Gamma/Weibull distributions to the time intervals between bricks to accurately simulate the *time* it takes for price to move.
*   **Monte Carlo Valuation**: Simulates thousands of future price paths by combining the BiLSTM's directional predictions with the Temporal Bridge's time sampling.
*   **Risk & Execution**: Includes Kelly Criterion logic for optimal position sizing and a historical backtester.

## Project Structure

| File | Description |
|------|-------------|
| `renko_engine.py` | Handles data ingestion and transformation of OHLCV data into Renko bricks. |
| `model_utils.py` | Utilities for loading the Keras model and custom layers (`AttentionLayer`). |
| `temporal_bridge.py` | Fits statistical distributions to the time deltas between bricks. |
| `valuation_engine.py` | The core Monte Carlo engine for simulating paths and pricing options. |
| `backtest_utils.py` | Utility class for running historical backtests against Black-Scholes. |
| `results.ipynb` | **Main Entry Point**. Jupyter notebook demonstrating the full workflow, pricing analysis, and backtest results. |
| `theory.md` | Detailed architectural specification and theoretical background. |
| `requirements.txt` | List of Python dependencies. |

## Installation

1.  **Prerequisites**: Python 3.8+
2.  **Clone/Navigate** to the project directory:
    ```bash
    cd "/Users/gopo/Quant Projects/Exotic_Option_Pricer/ML_ops"
    ```
3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The primary way to interact with this project is through the **Jupyter Notebook**.

1.  Start Jupyter:
    ```bash
    jupyter notebook
    ```
2.  Open `results.ipynb`.
3.  Run all cells to:
    *   Load and transform the XAUUSD data.
    *   Fit the Temporal Bridge.
    *   Load the pre-trained BiLSTM model.
    *   Run the Monte Carlo Simulation to price a 1-Day ATM Call Option.
    *   Compare the result with the Black-Scholes benchmark.
    *   View the Historical Backtest performance.

## Methodology: P-Measure vs. Q-Measure

A key distinction in this project is the source of the "Fair Value":

*   **Black-Scholes (Q-Measure)**: Assumes a "Risk-Neutral" world where the expected return of the asset is the risk-free rate. It ignores real-world trends.
*   **Renko Model (P-Measure)**: Uses a Deep Learning model trained on historical data to predict the *actual* probability of price moves (Real-World Measure).

**Pricing Discrepancy**: You will often see the Renko Price > Black-Scholes Price. This is interpreted as:
1.  **Drift Premium**: The model predicts a trend (Alpha) that BS ignores.
2.  **Volatility Premium**: Renko's discrete structure captures "fat tails" better than BS's log-normal assumption.

## Data
The project uses `XAUUSD_M30_last10years.csv` containing 30-minute OHLCV data for Gold.


---

## License

© Gowtam Polamarasetti. Do not distribute without written approval from the author

---
