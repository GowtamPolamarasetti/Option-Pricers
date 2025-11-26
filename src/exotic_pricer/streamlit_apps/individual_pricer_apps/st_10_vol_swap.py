# Filepath: src/exotic_pricer/streamlit_apps/individual_pricer_apps/st_10_vol_swap.py
import streamlit as st
import numpy as np
import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.exotic_pricer.core.market_data import MarketData
from src.exotic_pricer.core.models.heston_model import HestonModel
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.instruments.volatility import VarianceSwap, VolatilitySwap

def display_greeks(greeks_dict):
    st.subheader("Greeks (Sensitivities to BSM inputs, not Heston params)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delta", f"{greeks_dict['delta']:.5f}")
    col2.metric("Vega (1% move)", f"{greeks_dict['vega']:.5f}")
    col3.metric("Rho (1% move)", f"{greeks_dict['rho']:.5f}")
    col4.metric("Theta (per day)", f"{greeks_dict['theta_per_day']:.5f}")

def main():
    st.set_page_config(page_title="Volatility Pricer", layout="wide")
    st.title("10. Volatility Derivatives Pricer (Heston)")
    st.sidebar.header("Market & Heston Parameters")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        S0 = st.number_input("Spot Price ($)", 0.01, 10000.0, 100.0)
        T = st.number_input("Tenor (Years)", 0.01, 10.0, 1.0)
        r = st.number_input("Risk-Free Rate (r)", -0.05, 1.0, 0.05, format="%.4f")
        q = st.number_input("Dividend Yield (q)", 0.0, 1.0, 0.0, format="%.4f")
    with col2:
        v0 = st.number_input("Initial Variance (v0)", 0.001, 1.0, 0.04, format="%.4f")
        kappa = st.number_input("Mean Reversion (κ)", 0.01, 10.0, 2.0)
        theta = st.number_input("Long-Term Var (θ)", 0.001, 1.0, 0.04, format="%.4f")
        sigma = st.number_input("Vol-of-Vol (σ)", 0.01, 2.0, 0.3)
        rho = st.number_input("Correlation (ρ)", -1.0, 1.0, -0.7)
    market_data = MarketData(S0, r, np.sqrt(v0), q, T)

    st.sidebar.header("Instrument Parameters")
    swap_type = st.sidebar.selectbox("Swap Type", ["Variance Swap", "Volatility Swap"])
    if swap_type == "Variance Swap":
        strike = st.sidebar.number_input("Strike Variance (K_var)", 0.001, 1.0, 0.04, format="%.4f")
    else:
        strike = st.sidebar.number_input("Strike Volatility (K_vol)", 0.01, 1.0, 0.20, format="%.3f")
    notional = st.sidebar.number_input("Notional", 1, 1000000000, 1000000)

    st.sidebar.header("Monte Carlo Engine")
    engine_params = {}
    engine_params['num_paths'] = st.sidebar.number_input("Number of Paths", 1000, 200000, 50000, 1000)
    engine_params['num_steps'] = st.sidebar.number_input("Number of Time Steps", 2, 1000, 252, 10)

    if st.button(f"Price {swap_type} and Greeks", type="primary"):
        with st.spinner("Simulating Heston paths..."):
            try:
                model = HestonModel(market_data, v0, kappa, theta, sigma, rho)
                
                if swap_type == "Variance Swap":
                    instrument = VarianceSwap(strike, notional)
                else:
                    instrument = VolatilitySwap(strike, notional)
                
                instrument.model = model
                engine = MonteCarloEngine(model, instrument, **engine_params)
                
                total_payoff = engine.price()
                st.metric(f"Estimated Payoff for {swap_type}", f"${total_payoff:,.2f}")
                
                greeks = engine.greeks()
                display_greeks(greeks)
                st.caption("Note: 'Vega' for a Vol Swap is the sensitivity to the *BSM* vol "
                           "(sqrt(v0)), not the vol-of-vol (sigma).")

            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()

