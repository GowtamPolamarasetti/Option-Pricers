# Filepath: src/exotic_pricer/streamlit_apps/individual_pricer_apps/st_05_barrier.py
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
from src.exotic_pricer.core.pricing_engines.fdm_solver import FdmSolver
from src.exotic_pricer.instruments.barrier import BarrierOption
def display_greeks(greeks_dict):
    st.subheader("Greeks")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delta", f"{greeks_dict['delta']:.5f}")
    col2.metric("Vega (1% move)", f"{greeks_dict['vega']:.5f}")
    col3.metric("Rho (1% move)", f"{greeks_dict['rho']:.5f}")
    col4.metric("Theta (per day)", f"{greeks_dict['theta_per_day']:.5f}")

def main():
    st.set_page_config(page_title="Barrier Option Pricer", layout="wide")
    st.title("5. Barrier Option Pricer")
    
    market_data = get_market_data_inputs()

    st.sidebar.header("Option Parameters")
    opt_type = st.sidebar.radio("Option Type", ["Call", "Put"])
    strike = st.sidebar.number_input("Strike Price ($)", 0.01, 1000.0, 100.0, 1.0)
    
    st.sidebar.subheader("Barrier")
    barrier_level = st.sidebar.number_input("Barrier Level ($)", 0.01, 1000.0, 120.0, 1.0)
    barrier_type = st.sidebar.selectbox("Barrier Type", 
                                        ["Down-and-Out", "Up-and-Out", "Down-and-In", "Up-and-In"])
    rebate = st.sidebar.number_input("Rebate ($)", 0.0, 100.0, 0.0, 1.0)

    st.sidebar.header("Pricing Engine")
    engine_choice = st.sidebar.selectbox("Engine", ["Monte Carlo", "Finite Difference (PDE)"])
    
    engine_params = {}
    if engine_choice == "Monte Carlo":
        engine_params['num_paths'] = st.sidebar.number_input("Number of Paths", 1000, 200000, 50000, 1000)
        engine_params['num_steps'] = st.sidebar.number_input("Number of Time Steps", 2, 1000, 252, 10)
    else: # FDM
        engine_params['num_steps_price'] = st.sidebar.number_input("Price Steps (M)", 10, 1000, 200, 10)
        engine_params['num_steps_time'] = st.sidebar.number_input("Time Steps (N)", 10, 1000, 200, 10)

    if st.button("Calculate Price and Greeks", type="primary"):
        with st.spinner("Pricing option..."):
            try:
                model = BsmModel(market_data)
                instrument = BarrierOption(strike, opt_type.lower(), barrier_level, barrier_type.lower(), rebate)
                
                if engine_choice == "Monte Carlo":
                    engine = MonteCarloEngine(model, instrument, **engine_params)
                else:
                    engine = FdmSolver(model, instrument, **engine_params)
                
                price = engine.price()
                st.metric("Estimated Option Price", f"${price:,.5f}")
                try:
                    greeks = engine.greeks()
                    display_greeks(greeks)
                    if engine_choice == "Monte Carlo":
                        st.warning("Greeks for barrier options can be unstable in Monte Carlo.")
                except NotImplementedError:
                    st.info("Greeks calculation is not implemented for this pricing engine.")
                except Exception as e_greeks:
                    st.error(f"Error calculating Greeks: {e_greeks}")

            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()

