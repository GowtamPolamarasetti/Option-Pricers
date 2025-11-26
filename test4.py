
import numpy as np
from math import sqrt
from src.exotic_pricer.core.market_data import MarketData
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.instruments.lookback import LookbackOption
from src.exotic_pricer.instruments.vanilla import VanillaOption

def deterministic_payoff_tests():
    paths = np.array([
        [100.0, 105.0, 110.0, 120.0, 130.0],  # strictly increasing
        [100.0, 95.0, 90.0, 85.0, 80.0],      # strictly decreasing
        [100.0, 110.0, 90.0, 120.0, 115.0],   # up & down
        [100.0, 100.0, 100.0, 100.0, 100.0],  # flat
    ])

    fixed_call = LookbackOption(strike=100.0, option_type="call", payoff_type="fixed")
    fixed_put  = LookbackOption(strike=100.0, option_type="put",  payoff_type="fixed")

    expected_fixed_call = np.array([
        max(np.max(paths[0]) - 100.0, 0),
        max(np.max(paths[1]) - 100.0, 0),
        max(np.max(paths[2]) - 100.0, 0),
        max(np.max(paths[3]) - 100.0, 0),
    ])
    expected_fixed_put = np.array([
        max(100.0 - np.min(paths[0]), 0),
        max(100.0 - np.min(paths[1]), 0),
        max(100.0 - np.min(paths[2]), 0),
        max(100.0 - np.min(paths[3]), 0),
    ])

    calc_fixed_call = fixed_call.get_payoff(paths)
    calc_fixed_put  = fixed_put.get_payoff(paths)

    assert np.allclose(calc_fixed_call, expected_fixed_call), (
        f"Fixed-call payoff mismatch.\nExpected: {expected_fixed_call}\nGot: {calc_fixed_call}"
    )
    assert np.allclose(calc_fixed_put, expected_fixed_put), (
        f"Fixed-put payoff mismatch.\nExpected: {expected_fixed_put}\nGot: {calc_fixed_put}"
    )

    float_call = LookbackOption(strike=0.0, option_type="call", payoff_type="floating")
    float_put  = LookbackOption(strike=0.0, option_type="put",  payoff_type="floating")

    expected_float_call = np.array([
        max(paths[0, -1] - np.min(paths[0]), 0),
        max(paths[1, -1] - np.min(paths[1]), 0),
        max(paths[2, -1] - np.min(paths[2]), 0),
        max(paths[3, -1] - np.min(paths[3]), 0),
    ])
    expected_float_put = np.array([
        max(np.max(paths[0]) - paths[0, -1], 0),
        max(np.max(paths[1]) - paths[1, -1], 0),
        max(np.max(paths[2]) - paths[2, -1], 0),
        max(np.max(paths[3]) - paths[3, -1], 0),
    ])

    calc_float_call = float_call.get_payoff(paths)
    calc_float_put  = float_put.get_payoff(paths)

    assert np.allclose(calc_float_call, expected_float_call), (
        f"Floating-call payoff mismatch.\nExpected: {expected_float_call}\nGot: {calc_float_call}"
    )
    assert np.allclose(calc_float_put, expected_float_put), (
        f"Floating-put payoff mismatch.\nExpected: {expected_float_put}\nGot: {calc_float_put}"
    )

    print("Deterministic payoff tests passed.")


def monte_carlo_consistency_tests():
    market = MarketData(
        spot=100.0,
        risk_free_rate=0.05,
        dividend_yield=0.02,
        volatility=0.2,
        time_to_maturity=1.0
    )
    model = BsmModel(market)

    N_PATHS = 100_000  
    N_STEPS = 252
    np.random.seed(42)

    instrument = LookbackOption(strike=100.0, option_type="call", payoff_type="fixed")

    engine = MonteCarloEngine(model=model, instrument=instrument, num_paths=N_PATHS, num_steps=N_STEPS)
    price_engine = engine.price()

    
    np.random.seed(42)  
    paths = model.generate_paths(N_PATHS, N_STEPS)
    payoffs = instrument.get_payoff(paths)
    discount = np.exp(-market.risk_free_rate * market.time_to_maturity)
    manual_price = np.mean(payoffs) * discount
    manual_std_err = np.std(payoffs, ddof=1) / sqrt(N_PATHS) * discount

   
    diff = abs(price_engine - manual_price)
    allowed = 3.0 * manual_std_err + 1e-12  
    assert diff <= allowed, (
        f"Engine price {price_engine} and manual price {manual_price} differ by {diff}, "
        f"which exceeds allowed {allowed} (3 sigma)."
    )

    print(f"Engine vs manual MC price consistency check passed. Diff={diff:.6g}, 3*SE={allowed:.6g}")

    np.random.seed(100) 
    paths1 = model.generate_paths(N_PATHS, N_STEPS)
    payoffs1 = instrument.get_payoff(paths1)
    price1 = np.mean(payoffs1) * discount
    se1 = np.std(payoffs1, ddof=1) / sqrt(N_PATHS) * discount

    np.random.seed(200)  
    paths2 = model.generate_paths(N_PATHS, N_STEPS)
    payoffs2 = instrument.get_payoff(paths2)
    price2 = np.mean(payoffs2) * discount
    se2 = np.std(payoffs2, ddof=1) / sqrt(N_PATHS) * discount

    diff_runs = abs(price1 - price2)
    combined_se = sqrt(se1**2 + se2**2)
    allowed_runs = 3.0 * combined_se + 1e-12

    assert diff_runs <= allowed_runs, (
        f"Two independent MC runs differ by {diff_runs:.6g} which exceeds allowed {allowed_runs:.6g} "
        f"(3 * combined SE). se1={se1:.6g}, se2={se2:.6g}"
    )

    print(f"Statistical convergence check passed. Diff_runs={diff_runs:.6g}, 3*combined_SE={allowed_runs:.6g}")

if __name__ == "__main__":
    deterministic_payoff_tests()
    monte_carlo_consistency_tests()
    print("\nAll lookback pricer validations passed.")
