# Filepath: src/exotic_pricer/streamlit_apps/ui_components/sidebar.py
import streamlit as st
from src.exotic_pricer.core.market_data import MarketData

def get_market_data_inputs() -> MarketData:
    st.sidebar.header("Market Data Parameters")
    
    spot = st.sidebar.number_input("Spot Price ($)", min_value=0.01, value=100.0, step=1.0)
    rate = st.sidebar.number_input("Risk-Free Rate (e.g., 0.05)", min_value=0.0, value=0.05, step=0.001, format="%.4f")
    vol = st.sidebar.number_input("Volatility (e.g., 0.20)", min_value=0.01, value=0.20, step=0.01, format="%.3f")
    div = st.sidebar.number_input("Dividend Yield (e.g., 0.01)", min_value=0.0, value=0.01, step=0.001, format="%.4f")
    tenor = st.sidebar.number_input("Tenor (Years)", min_value=0.01, value=1.0, step=0.25)
    
    return MarketData(
        spot=spot,
        risk_free_rate=rate,
        volatility=vol,
        dividend_yield=div,
        time_to_maturity=tenor
    )

