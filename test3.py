
# File: verify_asian_pricer_full.py

import numpy as np
from scipy.stats import norm
from src.exotic_pricer.core.market_data import MarketData
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.instruments.asian import AsianOption

def geometric_asian_bs(S, K, r, q, sigma, T, option_type, n_obs=252):
    b = r - q
    sigma_g = sigma * np.sqrt((2 * n_obs + 1) / (6 * (n_obs + 1)))
    mu_g = (b - 0.5 * sigma**2) * ((n_obs + 1) / (2 * n_obs)) + 0.5 * sigma_g**2

    d1 = (np.log(S / K) + (mu_g + 0.5 * sigma_g**2) * T) / (sigma_g * np.sqrt(T))
    d2 = d1 - sigma_g * np.sqrt(T)

    if option_type == "call":
        price = np.exp(-r * T) * (S * np.exp(mu_g * T) * norm.cdf(d1) - K * norm.cdf(d2))
    else:  # put
        price = np.exp(-r * T) * (K * norm.cdf(-d2) - S * np.exp(mu_g * T) * norm.cdf(-d1))
    return price

def verify_asian_monte_carlo():
    market = MarketData(spot=100, risk_free_rate=0.05, dividend_yield=0.02,
                        volatility=0.2, time_to_maturity=1.0)
    model = BsmModel(market)

    np.random.seed(42)
    N_PATHS = 200000
    N_STEPS = 252

    print("\n=== Monte Carlo vs Analytical Check for Asian Options ===\n")

    def compare(name, mc, bs):
        rel_err = abs(mc - bs) / bs
        print(f"{name}")
        print(f"  Monte Carlo: {mc:.6f}")
        print(f"  Analytical:  {bs:.6f}")
        print(f"  Rel. Error:  {rel_err * 100:.3f}%\n")
        return rel_err

    results = []
    opt1 = AsianOption(strike=100, option_type="call", payoff_type="price", average_type="geometric")
    eng1 = MonteCarloEngine(model, opt1, num_paths=N_PATHS, num_steps=N_STEPS)
    mc1 = eng1.price()
    bs1 = geometric_asian_bs(100, 100, 0.05, 0.02, 0.2, 1.0, "call", N_STEPS)
    results.append(compare("Geometric Average Price Call", mc1, bs1))

    opt2 = AsianOption(strike=100, option_type="put", payoff_type="price", average_type="geometric")
    eng2 = MonteCarloEngine(model, opt2, num_paths=N_PATHS, num_steps=N_STEPS)
    mc2 = eng2.price()
    bs2 = geometric_asian_bs(100, 100, 0.05, 0.02, 0.2, 1.0, "put", N_STEPS)
    results.append(compare("Geometric Average Price Put", mc2, bs2))

    opt3 = AsianOption(strike=100, option_type="call", payoff_type="price", average_type="arithmetic")
    eng3 = MonteCarloEngine(model, opt3, num_paths=N_PATHS, num_steps=N_STEPS)
    mc3 = eng3.price()
    print(f"Arithmetic Average Price Call (MC only): {mc3:.6f}\n")

    opt4 = AsianOption(strike=100, option_type="call", payoff_type="strike", average_type="geometric")
    eng4 = MonteCarloEngine(model, opt4, num_paths=N_PATHS, num_steps=N_STEPS)
    mc4 = eng4.price()
    print(f"Geometric Average Strike Call (MC only): {mc4:.6f}\n")

    if all(err < 0.02 for err in results):
        print("Geometric Asian MC matches analytical within 2%.")
    else:
        print("Some deviation exceeds 2% — adjust paths/time steps if needed.")


if __name__ == "__main__":
    verify_asian_monte_carlo()
