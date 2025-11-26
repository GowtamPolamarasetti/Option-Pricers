# Filepath: src/exotic_pricer/streamlit_apps/individual_pricer_apps/st_06_multi_asset.py
import streamlit as st
import numpy as np
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.exotic_pricer.core.market_data import MarketData
from src.exotic_pricer.core.models.multi_asset_bsm_model import MultiAssetBsmModel
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.instruments.multi_asset import (
    BasketOption, SpreadOption, RainbowOption, QuantoOption
)

def get_correlation_matrix(num_assets):
    corr_matrix = np.identity(num_assets)
    if num_assets == 2:
        rho = st.sidebar.slider("Correlation (ρ₁₂)", -1.0, 1.0, 0.5, 0.05)
        corr_matrix[0, 1] = corr_matrix[1, 0] = rho
    else:
        st.sidebar.markdown("Correlation Matrix (CSV format)")
        default_matrix_str = "1.0, 0.5, 0.3\n0.5, 1.0, 0.4\n0.3, 0.4, 1.0"
        matrix_str = st.sidebar.text_area("Matrix", 
                                          default_matrix_str, 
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

def main():
    st.set_page_config(page_title="Multi-Asset Pricer", layout="wide")
    st.title("6. Multi-Asset Option Pricer")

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
            r_d = st.number_input("Risk-Free Rate (r_d)", 0.0, 1.0, 0.05, 0.001, format="%.4f")
            T = st.number_input("Tenor (Years)", 0.01, 10.0, 1.0, 0.25)
            md_d = MarketData(spot=1.0, risk_free_rate=r_d, volatility=0.0, dividend_yield=0.0, time_to_maturity=T)
            
        with st.sidebar.expander("Asset 2: Foreign (e.g., Nikkei)", expanded=True):
            s_f = st.number_input("Spot Price (Foreign)", 0.01, 50000.0, 20000.0, 100.0)
            vol_f = st.number_input("Volatility (σ_f)", 0.01, 1.0, 0.2, 0.01)
            q_f = st.number_input("Dividend Yield (q_f)", 0.0, 1.0, 0.01, 0.001, format="%.4f")
            r_f = st.number_input("Risk-Free Rate (r_f)", 0.0, 1.0, 0.01, 0.001, format="%.4f")
            md_f = MarketData(spot=s_f, risk_free_rate=r_f, volatility=vol_f, dividend_yield=q_f, time_to_maturity=T)
        
        market_data_list = [md_d, md_f] 
        
    else:
        if option_choice == "Spread":
            st.sidebar.info("Spread Option: Prices (Asset 1 - Asset 2)")
            num_assets = 2
        else:
            num_assets = st.sidebar.number_input("Number of Assets", 2, 10, 2)
        
        r = st.sidebar.number_input("Risk-Free Rate (r)", 0.0, 1.0, 0.05, 0.001, format="%.4f")
        T = st.sidebar.number_input("Tenor (Years)", 0.01, 10.0, 1.0, 0.25)
        
        cols = st.columns(num_assets)
        for i in range(num_assets):
            with cols[i]:
                st.subheader(f"Asset {i+1}")
                spot = st.number_input(f"Spot {i+1}", 0.01, 10000.0, 100.0, 1.0)
                vol = st.number_input(f"Vol {i+1}", 0.01, 1.0, 0.2, 0.01)
                div = st.number_input(f"Div {i+1}", 0.0, 1.0, 0.0, 0.001, format="%.4f")
                md = MarketData(spot=spot, risk_free_rate=r, volatility=vol, dividend_yield=div, time_to_maturity=T)
                market_data_list.append(md)
                
                if option_choice == "Basket":
                    w = st.number_input(f"Weight {i+1}", 0.0, 1.0, 1.0/num_assets, 0.01)
                    weights.append(w)


    st.sidebar.subheader("Correlation")
    corr_matrix = get_correlation_matrix(num_assets)

    st.sidebar.header("Option Parameters")
    strike = st.sidebar.number_input("Strike Price ($)", 0.01, 10000.0, 100.0, 1.0)
    
    if option_choice == "Quanto":
        option_type = st.sidebar.radio("Option Type", ["Call", "Put"])
        fixed_fx = st.sidebar.number_input("Fixed FX Rate", 0.01, 200.0, 1.0, 0.01)
    elif option_choice == "Basket" or option_choice == "Spread":
        option_type = st.sidebar.radio("Option Type", ["Call", "Put"])
    elif option_choice == "Rainbow":
        rainbow_type = st.sidebar.radio("Rainbow Type", ["Best-of", "Worst-of"])
        option_type = st.sidebar.radio("Option Type", ["Call", "Put"])

    st.sidebar.header("Monte Carlo Engine")
    num_paths = st.sidebar.number_input("Number of Paths", 1000, 200000, 50000, 1000)
    num_steps = st.sidebar.number_input("Number of Time Steps", 2, 1000, 252, 10)
    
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
                
                engine = MonteCarloEngine(
                    model, 
                    instrument, 
                    num_paths=num_paths, 
                    num_steps=num_steps
                )
                
                price = engine.price()
                st.metric(f"Estimated {option_choice} Price", f"${price:,.4f}")

            except Exception as e:
                st.error(f"An error occurred: {e}")
                import traceback
                st.exception(traceback.format_exc())

if __name__ == "__main__":
    main()
