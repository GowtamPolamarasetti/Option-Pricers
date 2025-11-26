# Filepath: src/exotic_pricer/streamlit_apps/individual_pricer_apps/st_02_binary.py
import streamlit as st
import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.exotic_pricer.streamlit_apps.ui_components.sidebar import get_market_data_inputs
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.instruments.binary import CashOrNothing, AssetOrNothing

def display_greeks(greeks_dict):
    st.subheader("Greeks")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delta", f"{greeks_dict['delta']:.5f}")
    col2.metric("Vega (1% move)", f"{greeks_dict['vega']:.5f}")
    col3.metric("Rho (1% move)", f"{greeks_dict['rho']:.5f}")
    col4.metric("Theta (per day)", f"{greeks_dict['theta_per_day']:.5f}")

def main():
    st.set_page_config(page_title="Binary Option Pricer", layout="wide")
    st.title("2. Binary (Digital) Option Pricer")
    st.info("This app prices Cash-or-Nothing or Asset-or-Nothing binary options.")

    market_data = get_market_data_inputs()

    st.sidebar.header("Option Parameters")
    option_type = st.sidebar.radio("Option Type", ["Call", "Put"])
    strike = st.sidebar.number_input("Strike Price ($)", 0.01, 1000.0, 100.0, 1.0)
    binary_type = st.sidebar.selectbox("Payoff Type", ["Cash-or-Nothing", "Asset-or-Nothing"])
    
    payoff = 0.0
    if binary_type == "Cash-or-Nothing":
        payoff = st.sidebar.number_input("Cash Payoff ($)", 0.01, 1000.0, 10.0, 1.0)

    st.sidebar.header("Monte Carlo Engine")
    engine_params = {}
    engine_params['num_paths'] = st.sidebar.number_input("Number of Paths", 1000, 200000, 50000, 1000)
    engine_params['num_steps'] = st.sidebar.number_input("Number of Time Steps", 2, 1000, 100, 10)

    if st.button("Calculate Price and Greeks", type="primary"):
        with st.spinner("Pricing option..."):
            try:
                model = BsmModel(market_data)
                
                if binary_type == "Cash-or-Nothing":
                    instrument = CashOrNothing(strike, option_type.lower(), payoff)
                else: 
                    instrument = AssetOrNothing(strike, option_type.lower())
                
                engine = MonteCarloEngine(model, instrument, **engine_params)
                
                price = engine.price()
                st.metric("Estimated Option Price", f"${price:,.5f}")
                
                greeks = engine.greeks()
                display_greeks(greeks)
                st.warning("Greeks for digital options can be unstable due to discontinuous payoffs.")

            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()

