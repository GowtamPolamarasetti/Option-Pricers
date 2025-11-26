# Filepath: src/exotic_pricer/streamlit_apps/individual_pricer_apps/st_09_mc_exotics.py
import streamlit as st
import numpy as np
import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.exotic_pricer.streamlit_apps.ui_components.sidebar import get_market_data_inputs
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.instruments.forward_start import ForwardStartOption
from src.exotic_pricer.instruments.cliquet import CliquetOption
from src.exotic_pricer.instruments.power import PowerOption

def display_greeks(greeks_dict):
    st.subheader("Greeks")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delta", f"{greeks_dict['delta']:.5f}")
    col2.metric("Vega (1% move)", f"{greeks_dict['vega']:.5f}")
    col3.metric("Rho (1% move)", f"{greeks_dict['rho']:.5f}")
    col4.metric("Theta (per day)", f"{greeks_dict['theta_per_day']:.5f}")

def main():
    st.set_page_config(page_title="MC Exotics Pricer", layout="wide")
    st.title("9. MC-Priced Exotics")
    option_type = st.sidebar.selectbox("Select Option Type", ["Forward Start", "Cliquet", "Power Option"])
    market_data = get_market_data_inputs()
    st.sidebar.header("Option Parameters")
    instrument = None
    if option_type == "Forward Start":
        st.header("Forward Start Option")
        col1, col2 = st.columns(2)
        with col1:
            ot = st.radio("Option Type", ["Call", "Put"])
            start_date = st.number_input("Start Date (Years)", 0.01, 5.0, 0.5)
        with col2:
            strike_ratio = st.number_input("Strike Ratio (K/S_start)", 0.1, 2.0, 1.0)
        if start_date >= market_data.time_to_maturity:
            st.error("Error: Start date must be before maturity.")
            st.stop()
        instrument = ForwardStartOption(start_date, strike_ratio, ot.lower())
    elif option_type == "Cliquet":
        st.header("Cliquet Option")
        dates_str = st.text_input("Reset Dates (Years, comma-separated)", "0.25, 0.5, 0.75")
        col1, col2 = st.columns(2)
        with col1:
            local_floor = st.number_input("Local Floor", -1.0, 1.0, 0.0)
            local_cap = st.number_input("Local Cap", 0.0, 1.0, 0.10)
        with col2:
            global_floor = st.number_input("Global Floor", -10.0, 10.0, 0.0)
            global_cap = st.number_input("Global Cap", 0.0, 10.0, 1.0)
        try: reset_dates = [float(t.strip()) for t in dates_str.split(',') if t.strip()]
        except ValueError: st.error("Invalid date format."); st.stop()
        if any(t >= market_data.time_to_maturity for t in reset_dates):
            st.error("Error: All reset dates must be before maturity.")
            st.stop()
        instrument = CliquetOption(reset_dates, local_floor, local_cap, global_floor, global_cap)
    elif option_type == "Power Option":
        st.header("Power Option")
        col1, col2 = st.columns(2)
        with col1:
            ot = st.radio("Option Type", ["Call", "Put"])
            strike = st.number_input("Strike", 0.01, 10000.0, 100.0)
        with col2:
            power = st.number_input("Power (S^N)", 0.1, 5.0, 2.0)
        instrument = PowerOption(strike, ot.lower(), power)

    st.sidebar.header("Monte Carlo Engine")
    engine_params = {}
    engine_params['num_paths'] = st.sidebar.number_input("Number of Paths", 1000, 200000, 50000, 1000)
    engine_params['num_steps'] = st.sidebar.number_input("Number of Time Steps", 2, 1000, 252, 10)
    
    if st.button(f"Price {option_type} and Greeks", type="primary"):
        with st.spinner("Pricing option..."):
            try:
                model = BsmModel(market_data)
                instrument.model = model 
                engine = MonteCarloEngine(model, instrument, **engine_params)
                
                price = engine.price()
                st.metric(f"Estimated {option_type} Price", f"${price:,.6f}")
                
                greeks = engine.greeks()
                display_greeks(greeks)

            except Exception as e:
                st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()

