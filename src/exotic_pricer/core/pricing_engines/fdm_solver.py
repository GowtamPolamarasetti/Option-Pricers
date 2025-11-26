# Filepath: src/exotic_pricer/core/pricing_engines/fdm_solver.py
import numpy as np
from scipy.linalg import solve_banded
from src.exotic_pricer.core.pricing_engines.base_engine import BaseEngine
from src.exotic_pricer.core.models.base_model import BaseModel
from src.exotic_pricer.instruments.base_option import BaseOption
from src.exotic_pricer.instruments.barrier import BarrierOption

class FdmSolver(BaseEngine):


    def __init__(self,
                 model: BaseModel,
                 instrument: BaseOption,
                 **kwargs):
        super().__init__(model, instrument)

        self.N_asset = kwargs.get('num_asset_steps', 100)  
        self.M_time = kwargs.get('num_time_steps', 100)  

    def price(self) -> float:
        md = self.model.market_data
        K = self.instrument.strike
        S = md.spot
        r = md.risk_free_rate
        q = md.dividend_yield
        vol = md.volatility
        T = md.time_to_maturity
        is_call = True
        if hasattr(self.instrument, 'option_type'):
            is_call = self.instrument.option_type == 'call'

        is_barrier = isinstance(self.instrument, BarrierOption)
        barrier_level = 0.0
        barrier_type = None
        if is_barrier:
            barrier_level = self.instrument.barrier_level
            barrier_type = self.instrument.barrier_type
            if 'in' in barrier_type:
                raise ValueError("FDM solver is only for European or Knock-Out options.")
        dt = T / self.M_time

        S_max = max(K * 2.0, S * 2.0)
        if is_barrier and 'up' in barrier_type:
            S_max = barrier_level

        S_min = 0.0
        if is_barrier and 'down' in barrier_type:
            S_min = barrier_level

        if S_min >= S_max:
            raise ValueError("S_min must be less than S_max. Check barrier levels.")

        S_grid = np.linspace(S_min, S_max, self.N_asset + 1)
        dS = S_grid[1] - S_grid[0]

        V = np.zeros(self.N_asset + 1)

        if is_call:
            V = np.maximum(S_grid - K, 0.0)
        else:  # Put
            V = np.maximum(K - S_grid, 0.0)

        j_idx = np.arange(1, self.N_asset)
        S_j = S_grid[j_idx]

        A_j = 0.5 * (vol ** 2) * (S_j ** 2) / (dS ** 2)
        B_j = 0.5 * (r - q) * S_j / dS

        alpha = 0.25 * dt * (2.0 * A_j - 2.0 * B_j) 
        beta = -0.5 * dt * (2.0 * A_j + r)           
        gamma = 0.25 * dt * (2.0 * A_j + 2.0 * B_j) 

        M1_diag = 1.0 - beta
        M1_upper = -gamma
        M1_lower = -alpha

        M2_diag = 1.0 + beta
        M2_upper = gamma
        M2_lower = alpha

        n_interior = self.N_asset - 1
        if n_interior <= 0:
            raise ValueError("N_asset must be at least 2 to have interior nodes.")

        A = np.zeros((3, n_interior))
        if n_interior > 1:
            A[0, 1:] = M1_upper[:-1]
        A[1, :] = M1_diag
        if n_interior > 1:
            A[2, :-1] = M1_lower[1:]
        for i in range(self.M_time - 1, -1, -1):
            t = i * dt
            if is_call:
                default_BC_min = 0.0
                default_BC_max = S_max - K * np.exp(-r * (T - t))
            else:
                default_BC_min = K * np.exp(-r * (T - t))
                default_BC_max = 0.0
            BC_min = default_BC_min
            BC_max = default_BC_max
            if is_barrier:
                if barrier_type == 'up-and-out':
                    BC_max = 0.0
                elif barrier_type == 'down-and-out':
                    BC_min = 0.0
           
            B = np.zeros(n_interior)

            B = M2_lower * V[:-2] + M2_diag * V[1:-1] + M2_upper * V[2:]

            B[0] += alpha[0] * (V[0] + BC_min)
            B[-1] += gamma[-1] * (V[-1] + BC_max)

            V[1:-1] = solve_banded((1, 1), A, B)

            V[0] = BC_min
            V[-1] = BC_max

            if is_barrier:
                if barrier_type == 'up-and-out':
                    knocked = S_grid >= barrier_level
                    if np.any(knocked):
                        V[knocked] = 0.0
                elif barrier_type == 'down-and-out':
                    knocked = S_grid <= barrier_level
                    if np.any(knocked):
                        V[knocked] = 0.0

        price = np.interp(S, S_grid, V)
        return price
    def greeks(self) -> dict:
        raise NotImplementedError(
            "Greeks calculation is not implemented for the FdmSolver. "
            "Use the MonteCarloEngine for Greeks on Barrier Options."
        )

