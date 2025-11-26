# Filepath: src/exotic_pricer/streamlit_apps/individual_pricer_apps/st_08_analytical_exotics.py
# ... (imports) ...
import streamlit as st
import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.exotic_pricer.streamlit_apps.ui_components.sidebar import get_market_data_inputs
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.pricing_engines.analytical import AnalyticalEngine
from src.exotic_pricer.instruments.compound import CompoundOption
from src.exotic_pricer.instruments.chooser import ChooserOption

def display_greeks(greeks_dict):
    st.subheader("Greeks")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delta", f"{greeks_dict['delta']:.5f}")
    col2.metric("Vega (1% move)", f"{greeks_dict['vega']:.5f}")
    col3.metric("Rho (1% move)", f"{greeks_dict['rho']:.5f}")
    col4.metric("Theta (per day)", f"{greeks_dict['theta_per_day']:.5f}")

def main():
    st.set_page_config(page_title="Analytical Pricer", layout="wide")
    st.title("8. Analytical Exotics Pricer (Compound & Chooser)")
    option_type = st.sidebar.selectbox("Select Option Type", ["Compound Option", "Chooser Option"])
    market_data = get_market_data_inputs()
    st.sidebar.header("Option Parameters")
    instrument = None
    if option_type == "Compound Option":
        st.header("Compound Option")
        col1, col2 = st.columns(2)
        with col1:
            ot_c = st.radio("Compound Option Type", ["Call", "Put"])
            k_c = st.number_input("Compound Strike (Price of option)", 0.01, 100.0, 5.0)
            t_c = st.number_input("Compound Maturity (Years)", 0.01, 5.0, 0.5)
        with col2:
            ot_u = st.radio("Underlying Option Type", ["Call", "Put"])
            k_u = st.number_input("Underlying Strike", 0.01, 200.0, 100.0)
        if t_c >= market_data.time_to_maturity:
            st.error("Error: Compound maturity must be less than underlying maturity.")
            st.stop()
        instrument = CompoundOption(k_u, k_c, t_c, ot_u.lower(), ot_c.lower())
    elif option_type == "Chooser Option":
        st.header("Chooser Option")
        k = st.number_input("Strike (for final option)", 0.01, 200.0, 100.0)
        t_c = st.number_input("Choice Date (Years)", 0.01, 5.0, 0.5)
        if t_c >= market_data.time_to_maturity:
            st.error("Error: Choice date must be before maturity.")
            st.stop()
        instrument = ChooserOption(k, t_c)

    if st.button(f"Price {option_type} and Greeks", type="primary"):
        with st.spinner("Calculating..."):
            try:
                model = BsmModel(market_data)
                engine = AnalyticalEngine(model, instrument)
                
                price = engine.price()
                st.metric(f"Estimated {option_type} Price", f"${price:,.6f}")
                
                greeks = engine.greeks()
                display_greeks(greeks)
                
            except Exception as e:
                st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()

