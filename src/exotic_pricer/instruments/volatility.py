# Filepath: src/exotic_pricer/instruments/volatility.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class VarianceSwap(BaseOption):
    def __init__(self, 
                 strike: float, 
                 notional: float = 1.0):
        
        super().__init__(strike)
        self.notional = notional
        
    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        S_paths = paths[..., 0]
        num_paths, num_steps_plus_1 = S_paths.shape
        num_steps = num_steps_plus_1 - 1
        T = self.model.market_data.time_to_maturity
        log_returns = np.log(S_paths[:, 1:] / S_paths[:, :-1])
        realized_variance = np.sum(log_returns**2, axis=1) / T
        payoffs = self.notional * (realized_variance - self.strike)
        return payoffs

class VolatilitySwap(BaseOption):
    def __init__(self, 
                 strike: float, 
                 notional: float = 1.0):
        
        super().__init__(strike)
        self.notional = notional
        
    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
 
        var_swap = VarianceSwap(strike=0.0, notional=self.notional)
        var_swap.model = self.model 
        
        realized_variance = var_swap.get_payoff(paths) / self.notional
        realized_vol = np.sqrt(realized_variance)
        
        payoffs = self.notional * (realized_vol - self.strike)
        return payoffs
