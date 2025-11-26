# File: verify_binary_pricer_full.py

import numpy as np
from scipy.stats import norm
from src.exotic_pricer.core.market_data import MarketData
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.instruments.binary import CashOrNothing, AssetOrNothing



def bs_d1_d2(S, K, r, q, sigma, T):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def cash_or_nothing_bs(S, K, r, q, sigma, T, option_type, Q=1.0):
    d1, d2 = bs_d1_d2(S, K, r, q, sigma, T)
    if option_type == "call":
        return Q * np.exp(-r * T) * norm.cdf(d2)
    else:  # put
        return Q * np.exp(-r * T) * norm.cdf(-d2)


def asset_or_nothing_bs(S, K, r, q, sigma, T, option_type):
    d1, d2 = bs_d1_d2(S, K, r, q, sigma, T)
    if option_type == "call":
        return S * np.exp(-q * T) * norm.cdf(d1)
    else:  # put
        return S * np.exp(-q * T) * norm.cdf(-d1)



def verify_binary_option_monte_carlo():
    market = MarketData(
        spot=100,
        risk_free_rate=0.05,
        dividend_yield=0.02,
        volatility=0.2,
        time_to_maturity=1.0
    )

    model = BsmModel(market)
    np.random.seed(42)
    N_PATHS = 200000
    N_STEPS = 252

    print("\n=== Monte Carlo vs Black–Scholes Verification for Binary Options ===\n")

    def compare_prices(name, mc_price, bs_price):
        rel_error = abs(mc_price - bs_price) / bs_price
        print(f"{name}")
        print(f"  Monte Carlo Price: {mc_price:.6f}")
        print(f"  Black–Scholes Price: {bs_price:.6f}")
        print(f"  Relative Error: {rel_error * 100:.3f}%\n")
        return rel_error

    results = []
    option1 = CashOrNothing(strike=100, option_type="call", cash_payment=1.0)
    engine1 = MonteCarloEngine(model, option1, num_paths=N_PATHS, num_steps=N_STEPS)
    mc_price1 = engine1.price()
    bs_price1 = cash_or_nothing_bs(100, 100, 0.05, 0.02, 0.2, 1.0, "call")
    results.append(compare_prices("Cash-or-Nothing Call", mc_price1, bs_price1))
    option2 = CashOrNothing(strike=100, option_type="put", cash_payment=1.0)
    engine2 = MonteCarloEngine(model, option2, num_paths=N_PATHS, num_steps=N_STEPS)
    mc_price2 = engine2.price()
    bs_price2 = cash_or_nothing_bs(100, 100, 0.05, 0.02, 0.2, 1.0, "put")
    results.append(compare_prices("Cash-or-Nothing Put", mc_price2, bs_price2))
    option3 = AssetOrNothing(strike=100, option_type="call")
    engine3 = MonteCarloEngine(model, option3, num_paths=N_PATHS, num_steps=N_STEPS)
    mc_price3 = engine3.price()
    bs_price3 = asset_or_nothing_bs(100, 100, 0.05, 0.02, 0.2, 1.0, "call")
    results.append(compare_prices("Asset-or-Nothing Call", mc_price3, bs_price3))
    option4 = AssetOrNothing(strike=100, option_type="put")
    engine4 = MonteCarloEngine(model, option4, num_paths=N_PATHS, num_steps=N_STEPS)
    mc_price4 = engine4.price()
    bs_price4 = asset_or_nothing_bs(100, 100, 0.05, 0.02, 0.2, 1.0, "put")
    results.append(compare_prices("Asset-or-Nothing Put", mc_price4, bs_price4))

    if all(err < 0.02 for err in results):
        print("✅ All Monte Carlo prices are within 2% of analytical Black–Scholes values.")
    else:
        print("⚠️ One or more Monte Carlo prices deviate by more than 2%. Consider increasing paths or reviewing numerical parameters.")


if __name__ == "__main__":
    verify_binary_option_monte_carlo()
