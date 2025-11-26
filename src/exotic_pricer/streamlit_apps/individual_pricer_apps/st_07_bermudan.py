# Filepath: src/exotic_pricer/streamlit_apps/individual_pricer_apps/st_07_bermudan.py
import streamlit as st
import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.exotic_pricer.streamlit_apps.ui_components.sidebar import get_market_data_inputs
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.pricing_engines.binomial_tree import BinomialTreeEngine
from src.exotic_pricer.instruments.early_exercise import AmericanOption, BermudanOption

def display_greeks(greeks_dict):
    st.subheader("Greeks")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delta", f"{greeks_dict['delta']:.5f}")
    col2.metric("Vega (1% move)", f"{greeks_dict['vega']:.5f}")
    col3.metric("Rho (1% move)", f"{greeks_dict['rho']:.5f}")
    col4.metric("Theta (per day)", f"{greeks_dict['theta_per_day']:.5f}")

def main():
    st.set_page_config(page_title="Early Exercise Pricer", layout="wide")
    st.title("7. Early Exercise Option Pricer (American & Bermudan)")
    market_data = get_market_data_inputs()
    st.sidebar.header("Option Parameters")
    exercise_type = st.sidebar.selectbox("Exercise Type", ["American", "Bermudan"])
    option_type = st.sidebar.radio("Option Type", ["Call", "Put"])
    strike = st.sidebar.number_input("Strike Price ($)", 0.01, 100.0, 100.0, 1.0)
    exercise_dates = []
    if exercise_type == "Bermudan":
        dates_str = st.sidebar.text_input("Exercise Dates (Years, comma-separated)", "0.25, 0.5, 0.75")
        try:
            exercise_dates = [float(t.strip()) for t in dates_str.split(',') if t.strip()]
        except ValueError:
            st.sidebar.error("Invalid date format.")
            st.stop()
    st.sidebar.header("Pricing Engine")
    st.sidebar.info("Using Binomial Tree Engine (CRR)")
    engine_params = {}
    engine_params['num_steps'] = st.sidebar.number_input("Number of Tree Steps (N)", 10, 5000, 100, 10)

    if st.button(f"Price {exercise_type} Option and Greeks", type="primary"):
        if exercise_type == "Bermudan":
            if not exercise_dates:
                st.error("Error: Please enter at least one valid exercise date.")
                st.stop()
            if any(t > market_data.time_to_maturity for t in exercise_dates):
                st.error("Error: All exercise dates must be on or before the maturity date.")
                st.stop()
            if any(t <= 0 for t in exercise_dates):
                st.error("Error: All exercise dates must be positive (t > 0).")
                st.stop()

        with st.spinner("Pricing option..."):
            try:
                model = BsmModel(market_data)
                
                if exercise_type == "American":
                    instrument = AmericanOption(strike, option_type.lower())
                else: 
                    instrument = BermudanOption(strike, option_type.lower(), exercise_dates)
                
                engine = BinomialTreeEngine(model, instrument, **engine_params)
                
                price = engine.price()
                st.metric(f"Estimated {exercise_type} Option Price", f"${price:,.4f}")
                
                try:
                    greeks = engine.greeks()
                    display_greeks(greeks)
                except NotImplementedError:
                    st.info("Greeks calculation is not implemented for the BinomialTreeEngine.")
                except Exception as e_greeks:
                    st.error(f"Error calculating Greeks: {e_greeks}")

            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()

