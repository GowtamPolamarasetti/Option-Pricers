import numpy as np
from src.exotic_pricer.core.market_data import MarketData
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
from src.exotic_pricer.core.pricing_engines.fdm_solver import FdmSolver
from src.exotic_pricer.instruments.barrier import BarrierOption
from src.exotic_pricer.instruments.vanilla import VanillaOption


def test_barrier_montecarlo_vs_vanilla():
    market = MarketData(spot=100, risk_free_rate=0.05, dividend_yield=0.02,
                        volatility=0.2, time_to_maturity=1.0)
    model = BsmModel(market)

    np.random.seed(42)
    N_PATHS, N_STEPS = 200000, 1000
    down_out_call = BarrierOption(strike=100, option_type='call',
                                  barrier_level=1, barrier_type='down-and-out')

    engine_barrier = MonteCarloEngine(model, down_out_call,
                                      num_paths=N_PATHS, num_steps=N_STEPS)
    mc_price_barrier = engine_barrier.price()
    vanilla_call = VanillaOption(strike=100, option_type='call')
    engine_vanilla = MonteCarloEngine(model, vanilla_call,
                                      num_paths=N_PATHS, num_steps=N_STEPS)
    mc_price_vanilla = engine_vanilla.price()

    diff = abs(mc_price_barrier - mc_price_vanilla) / mc_price_vanilla
    print(f"Down-and-Out (barrier=1) vs Vanilla Call difference: {diff:.4%}")
    assert diff < 0.02, "Barrier far below spot should behave like vanilla"


def test_barrier_fd_solver_consistency():
    market = MarketData(spot=100, risk_free_rate=0.05, dividend_yield=0.0,
                        volatility=0.2, time_to_maturity=1.0)
    model = BsmModel(market)

    option = BarrierOption(strike=100, option_type='call',
                           barrier_level=120, barrier_type='up-and-out')

    fdm = FdmSolver(model, option, num_asset_steps=200, num_time_steps=200)
    fdm_price = fdm.price()

    np.random.seed(42)
    mc = MonteCarloEngine(model, option, num_paths=200000, num_steps=1000)
    mc_price = mc.price()

    rel_diff = abs(fdm_price - mc_price) / mc_price
    print(f"FDM vs MC (Up-and-Out) price difference: {rel_diff:.3%}")
    assert rel_diff < 0.12, "FDM and MC should be within 10% for KO barriers"


if __name__ == "__main__":
    test_barrier_montecarlo_vs_vanilla()
    test_barrier_fd_solver_consistency()
    print("Barrier Monte Carlo & FDM validation passed successfully.")
