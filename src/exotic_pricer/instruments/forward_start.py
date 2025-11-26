# Filepath: src/exotic_pricer/instruments/forward_start.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class ForwardStartOption(BaseOption):
    def __init__(self, 
                 start_date: float,
                 strike_ratio: float, 
                 option_type: str):
        super().__init__(strike=0.0) 
        self.start_date = start_date
        self.strike_ratio = strike_ratio
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot
        
    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        num_steps = paths.shape[1] - 1
        T = self.model.market_data.time_to_maturity
        start_step = int(round(self.start_date / (T / num_steps)))
        S_start = paths[:, start_step]
        K_path = self.strike_ratio * S_start
        S_T = paths[:, -1]
        
        if self.option_type == 'call':
            payoffs = np.maximum(S_T - K_path, 0)
        else: 
            payoffs = np.maximum(K_path - S_T, 0)
        return payoffs
