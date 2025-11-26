import streamlit as st
import os
import sys
import pandas as pd
import numpy as np
from scipy.stats import gmean

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.exotic_pricer.streamlit_apps.ui_components.sidebar import get_market_data_inputs

from src.exotic_pricer.core.market_data import MarketData
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.models.multi_asset_bsm_model import MultiAssetBsmModel
from src.exotic_pricer.core.models.heston_model import HestonModel

from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.core.pricing_engines.fdm_solver import FdmSolver
from src.exotic_pricer.core.pricing_engines.binomial_tree import BinomialTreeEngine
from src.exotic_pricer.core.pricing_engines.analytical import AnalyticalEngine

from src.exotic_pricer.instruments.vanilla import VanillaOption
from src.exotic_pricer.instruments.binary import CashOrNothing, AssetOrNothing
from src.exotic_pricer.instruments.asian import AsianOption
from src.exotic_pricer.instruments.lookback import LookbackOption
from src.exotic_pricer.instruments.barrier import BarrierOption
from src.exotic_pricer.instruments.multi_asset import (
    BasketOption, SpreadOption, RainbowOption, QuantoOption
)
from src.exotic_pricer.instruments.early_exercise import AmericanOption, BermudanOption
from src.exotic_pricer.instruments.compound import CompoundOption
from src.exotic_pricer.instruments.chooser import ChooserOption
from src.exotic_pricer.instruments.forward_start import ForwardStartOption
from src.exotic_pricer.instruments.cliquet import CliquetOption
from src.exotic_pricer.instruments.power import PowerOption
from src.exotic_pricer.instruments.volatility import VarianceSwap, VolatilitySwap


def display_greeks(greeks_dict, title="Greeks"):
    st.subheader(title)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delta", f"{greeks_dict.get('delta', 0.0):.5f}")
    col2.metric("Vega (1% move)", f"{greeks_dict.get('vega', 0.0):.5f}")
    col3.metric("Rho (1% move)", f"{greeks_dict.get('rho', 0.0):.5f}")
    col4.metric("Theta (per day)", f"{greeks_dict.get('theta_per_day', 0.0):.5f}")

def get_bsm_market_data_inputs():
    st.sidebar.header("BSM Market Data")
    return get_market_data_inputs()

def get_heston_market_data_inputs():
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
    
    bsm_market_data = MarketData(S0, r, np.sqrt(v0), q, T)
    heston_params = {"v0": v0, "kappa": kappa, "theta": theta, "sigma": sigma, "rho": rho}
    
    return bsm_market_data, heston_params

def show_vanilla_pricer():
    st.title("1. Vanilla Option Pricer")
    st.info("This app prices a simple European Call or Put option using a Monte Carlo engine.")

    market_data = get_bsm_market_data_inputs()

    st.sidebar.header("Option Parameters")
    option_type = st.sidebar.radio("Option Type", ["Call", "Put"])
    strike = st.sidebar.number_input("Strike Price ($)", min_value=0.01, value=100.0, step=1.0)
    
    st.sidebar.header("Monte Carlo Engine")
    engine_params = {}
    engine_params['num_paths'] = st.sidebar.number_input("Number of Paths", 1000, 200000, 10000, 1000)
    engine_params['num_steps'] = st.sidebar.number_input("Number of Time Steps", 2, 1000, 100, 10)

    if st.button("Calculate Price and Greeks", type="primary"):
        with st.spinner("Pricing option..."):
            try:
                model = BsmModel(market_data)
                instrument = VanillaOption(strike=strike, option_type=option_type.lower())
                engine = MonteCarloEngine(model, instrument, **engine_params)
                
                price = engine.price()
                st.metric("Estimated Option Price", f"${price:,.5f}")
                
                greeks = engine.greeks()
                display_greeks(greeks)
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

def show_binary_pricer():
    st.title("2. Binary (Digital) Option Pricer")
    st.info("This app prices Cash-or-Nothing or Asset-or-Nothing binary options.")

    market_data = get_bsm_market_data_inputs()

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

def show_asian_pricer():
    st.title("3. Asian Option Pricer")
    st.info("This app prices Asian options with various average and payoff types.")

    market_data = get_bsm_market_data_inputs()

    st.sidebar.header("Option Parameters")
    avg_type = st.sidebar.selectbox("Averaging Type", ["Arithmetic", "Geometric"])
    opt_type = st.sidebar.selectbox("Option Type (Payoff)", ["Average Price", "Average Strike"])
    strike = st.sidebar.number_input("Strike Price ($)", 0.01, 1000.0, 100.0, 1.0)
    
    call_put = "Call"
    if opt_type == "Average Strike":
        call_put = st.sidebar.radio("Call/Put", ["Call", "Put"])

    st.sidebar.header("Monte Carlo Engine")
    engine_params = {}
    engine_params['num_paths'] = st.sidebar.number_input("Number of Paths", 1000, 200000, 50000, 1000)
    engine_params['num_steps'] = st.sidebar.number_input("Number of Time Steps", 2, 1000, 252, 10)

    if st.button("Calculate Price and Greeks", type="primary"):
        with st.spinner("Pricing option..."):
            try:
                model = BsmModel(market_data)
                instrument = AsianOption(
                    strike=strike,
                    average_type=avg_type.lower(),
                    payoff_type=opt_type.lower().replace("average ", ""),
                    option_type=call_put.lower()
                )
                engine = MonteCarloEngine(model, instrument, **engine_params)
                
                price = engine.price()
                st.metric("Estimated Option Price", f"${price:,.5f}")
                
                greeks = engine.greeks()
                display_greeks(greeks)
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

def show_lookback_pricer():
    st.title("4. Lookback Option Pricer")

    market_data = get_bsm_market_data_inputs()

    st.sidebar.header("Option Parameters")
    strike_type = st.sidebar.selectbox("Strike Type", ["Fixed", "Floating"])
    call_put = st.sidebar.radio("Call/Put", ["Call", "Put"])
    
    strike = 0.0
    if strike_type == "Fixed":
        strike = st.sidebar.number_input("Strike Price ($)", 0.01, 1000.0, 100.0, 1.0)
    else:
        st.sidebar.info("Strike is determined by the path (S_min or S_max).")

    st.sidebar.header("Monte Carlo Engine")
    engine_params = {}
    engine_params['num_paths'] = st.sidebar.number_input("Number of Paths", 1000, 200000, 50000, 1000)
    engine_params['num_steps'] = st.sidebar.number_input("Number of Time Steps", 2, 1000, 252, 10)
    
    if st.button("Calculate Price and Greeks", type="primary"):
        with st.spinner("Pricing option..."):
            try:
                model = BsmModel(market_data)
                instrument = LookbackOption(
                    strike=strike, 
                    payoff_type=strike_type.lower(), 
                    option_type=call_put.lower()
                )
                engine = MonteCarloEngine(model, instrument, **engine_params)
                
                price = engine.price()
                st.metric("Estimated Option Price", f"${price:,.5f}")
                
                greeks = engine.greeks()
                display_greeks(greeks)
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

def show_barrier_pricer():
    st.title("5. Barrier Option Pricer")
    
    market_data = get_bsm_market_data_inputs()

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

def show_multi_asset_pricer():
    st.title("6. Multi-Asset Option Pricer")

    def get_correlation_matrix(num_assets):
        """Helper function to get correlation matrix input."""
        corr_matrix = np.identity(num_assets)
        if num_assets == 2:
            rho = st.sidebar.slider("Correlation (ρ₁₂)", -1.0, 1.0, 0.5, 0.05)
            corr_matrix[0, 1] = corr_matrix[1, 0] = rho
        else:
            st.sidebar.markdown("Correlation Matrix (CSV format)")
            default_matrix_str = "1.0, 0.5, 0.3\n0.5, 1.0, 0.4\n0.3, 0.4, 1.0"
            matrix_str = st.sidebar.text_area("Matrix", 
                                              default_matrix_str if num_assets == 3 else np.identity(num_assets), 
                                              height=100)
            try:
                rows = matrix_str.strip().split('\n')
                matrix_data = [list(map(float, row.split(','))) for row in rows]
                corr_matrix = np.array(matrix_data)
                if corr_matrix.shape != (num_assets, num_assets):
                    st.sidebar.error(f"Matrix must be {num_assets}x{num_assets}")
                    return None
            except Exception as e:
                st.sidebar.error(f"Error parsing matrix: {e}")
                return None
        return corr_matrix

    option_choice = st.sidebar.selectbox(
        "Select Option Type", 
        ["Basket", "Spread", "Rainbow", "Quanto"]
    )
    st.sidebar.header("Market Data")
    
    market_data_list = []
    weights = []
    num_assets = 2
    
    if option_choice == "Quanto":
        st.sidebar.info("Quanto Model: Asset 1 = Domestic (Payoff) Currency, Asset 2 = Foreign (Underlying) Asset.")
        num_assets = 2
        with st.sidebar.expander("Asset 1: Domestic (e.g., USD)", expanded=True):
            r_d = st.number_input("Risk-Free Rate (r_d)", 0.0, 1.0, 0.05, 0.001, format="%.4f", key="q_r_d")
            T = st.number_input("Tenor (Years)", 0.01, 10.0, 1.0, 0.25, key="q_T")
            md_d = MarketData(spot=1.0, risk_free_rate=r_d, volatility=0.0, dividend_yield=0.0, time_to_maturity=T)
            
        with st.sidebar.expander("Asset 2: Foreign (e.g., Nikkei)", expanded=True):
            s_f = st.number_input("Spot Price (Foreign)", 0.01, 50000.0, 20000.0, 100.0, key="q_s_f")
            vol_f = st.number_input("Volatility (σ_f)", 0.01, 1.0, 0.2, 0.01, key="q_vol_f")
            q_f = st.number_input("Dividend Yield (q_f)", 0.0, 1.0, 0.01, 0.001, format="%.4f", key="q_q_f")
            r_f = st.number_input("Risk-Free Rate (r_f)", 0.0, 1.0, 0.01, 0.001, format="%.4f", key="q_r_f")
            md_f = MarketData(spot=s_f, risk_free_rate=r_f, volatility=vol_f, dividend_yield=q_f, time_to_maturity=T)
        
        market_data_list = [md_d, md_f] # Domestic first for discounting!
        
    else: # Basket, Spread, Rainbow
        if option_choice == "Spread":
            st.sidebar.info("Spread Option: Prices (Asset 1 - Asset 2)")
            num_assets = 2
        else:
            num_assets = st.sidebar.number_input("Number of Assets", 2, 10, 2)
        
        r = st.sidebar.number_input("Risk-Free Rate (r)", 0.0, 1.0, 0.05, 0.001, format="%.4f", key="ma_r")
        T = st.sidebar.number_input("Tenor (Years)", 0.01, 10.0, 1.0, 0.25, key="ma_T")
        
        cols = st.columns(num_assets)
        for i in range(num_assets):
            with cols[i]:
                st.subheader(f"Asset {i+1}")
                spot = st.number_input(f"Spot {i+1}", 0.01, 10000.0, 100.0, 1.0, key=f"ma_spot_{i}")
                vol = st.number_input(f"Vol {i+1}", 0.01, 1.0, 0.2, 0.01, key=f"ma_vol_{i}")
                div = st.number_input(f"Div {i+1}", 0.0, 1.0, 0.0, 0.001, format="%.4f", key=f"ma_div_{i}")
                md = MarketData(spot=spot, risk_free_rate=r, volatility=vol, dividend_yield=div, time_to_maturity=T)
                market_data_list.append(md)
                
                if option_choice == "Basket":
                    w = st.number_input(f"Weight {i+1}", 0.0, 1.0, 1.0/num_assets, 0.01, key=f"ma_w_{i}")
                    weights.append(w)

    st.sidebar.subheader("Correlation")
    corr_matrix = get_correlation_matrix(num_assets)

    st.sidebar.header("Option Parameters")
    strike = st.sidebar.number_input("Strike Price ($)", 0.01, 10000.0, 100.0, 1.0, key="ma_strike")
    
    option_type = "Call"
    if option_choice == "Quanto":
        option_type = st.sidebar.radio("Option Type", ["Call", "Put"], key="ma_opt_type")
        fixed_fx = st.sidebar.number_input("Fixed FX Rate", 0.01, 200.0, 1.0, 0.01)
    elif option_choice == "Basket" or option_choice == "Spread":
        option_type = st.sidebar.radio("Option Type", ["Call", "Put"], key="ma_opt_type")
    elif option_choice == "Rainbow":
        rainbow_type = st.sidebar.radio("Rainbow Type", ["Best-of", "Worst-of"])
        option_type = st.sidebar.radio("Option Type", ["Call", "Put"], key="ma_opt_type")

    st.sidebar.header("Monte Carlo Engine")
    num_paths = st.sidebar.number_input("Number of Paths", 1000, 200000, 50000, 1000, key="ma_paths")
    num_steps = st.sidebar.number_input("Number of Time Steps", 2, 1000, 252, 10, key="ma_steps")
    
    if st.button(f"Price {option_choice} Option", type="primary"):
        if corr_matrix is None:
            st.error("Invalid correlation matrix.")
            st.stop()
            
        with st.spinner("Calculating price..."):
            try:
                model = MultiAssetBsmModel(market_data_list, corr_matrix)
                
                if option_choice == "Basket":
                    instrument = BasketOption(strike, option_type.lower(), weights)
                elif option_choice == "Spread":
                    instrument = SpreadOption(strike, option_type.lower())
                elif option_choice == "Rainbow":
                    instrument = RainbowOption(strike, rainbow_type.lower(), option_type.lower())
                elif option_choice == "Quanto":
                    instrument = QuantoOption(strike, option_type.lower(), fixed_fx)
                
                engine = MonteCarloEngine(model, instrument, num_paths=num_paths, num_steps=num_steps)
                
                price = engine.price()
                st.metric(f"Estimated {option_choice} Price", f"${price:,.4f}")
                st.info("Greeks calculation is not currently supported for multi-asset options in this dashboard.")

            except Exception as e:
                st.error(f"An error occurred: {e}")
                import traceback
                st.exception(traceback.format_exc())


def show_early_exercise_pricer():
    st.title("7. Early Exercise Option Pricer (American & Bermudan)")

    market_data = get_bsm_market_data_inputs()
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
                else: # Bermudan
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

def show_analytical_exotics_pricer():
    st.title("8. Analytical Exotics Pricer (Compound & Chooser)")

    option_type = st.sidebar.selectbox("Select Option Type", ["Compound Option", "Chooser Option"])
    market_data = get_bsm_market_data_inputs()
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
def show_mc_exotics_pricer():
    st.title("9. MC-Priced Exotics")
    
    option_type = st.sidebar.selectbox("Select Option Type", ["Forward Start", "Cliquet", "Power Option"])
    market_data = get_bsm_market_data_inputs()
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
        
        if not reset_dates:
             st.error("Please enter at least one reset date."); st.stop()
        elif any(t >= market_data.time_to_maturity for t in reset_dates):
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
                instrument.model = model # Some instruments need the model for setup
                engine = MonteCarloEngine(model, instrument, **engine_params)
                
                price = engine.price()
                st.metric(f"Estimated {option_type} Price", f"${price:,.6f}")
                
                greeks = engine.greeks()
                display_greeks(greeks)
            except Exception as e:
                st.error(f"An error occurred: {e}")

def show_vol_swap_pricer():
    st.title("10. Volatility Derivatives Pricer (Heston)")

    market_data, heston_params = get_heston_market_data_inputs()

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
                model = HestonModel(market_data, **heston_params)
                
                if swap_type == "Variance Swap":
                    instrument = VarianceSwap(strike, notional)
                else:
                    instrument = VolatilitySwap(strike, notional)
                
                instrument.model = model
                engine = MonteCarloEngine(model, instrument, **engine_params)
                
                total_payoff = engine.price()
                st.metric(f"Estimated Payoff for {swap_type}", f"${total_payoff:,.2f}")
                
                greeks = engine.greeks()
                display_greeks(greeks, "Greeks (Sensitivities to BSM inputs, not Heston params)")
                st.caption("Note: 'Vega' is the sensitivity to the *BSM* vol (sqrt(v0)), not the Heston vol-of-vol (sigma).")

            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")


def main():
    st.set_page_config(page_title="Exotic Option Pricer", layout="wide")
    
    PRICER_MAP = {
        "1. Vanilla": show_vanilla_pricer,
        "2. Binary": show_binary_pricer,
        "3. Asian": show_asian_pricer,
        "4. Lookback": show_lookback_pricer,
        "5. Barrier": show_barrier_pricer,
        "6. Multi-Asset": show_multi_asset_pricer,
        "7. Early Exercise": show_early_exercise_pricer,
        "8. Analytical Exotics": show_analytical_exotics_pricer,
        "9. MC Exotics": show_mc_exotics_pricer,
        "10. Volatility Swap": show_vol_swap_pricer,
    }

    st.sidebar.title("Exotic Option Pricer Dashboard")
  
    pricer_choice = st.sidebar.selectbox(
        "Select Pricer Module",
        options=PRICER_MAP.keys()
    )
    
    st.sidebar.markdown("---")
    
    pricer_function = PRICER_MAP[pricer_choice]
    pricer_function()


if __name__ == "__main__":
    main()