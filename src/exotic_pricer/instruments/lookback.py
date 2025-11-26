# Filepath: src/exotic_pricer/instruments/lookback.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class LookbackOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 option_type: str = "call",
                 payoff_type: str = "fixed"):
        super().__init__(strike)
        
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot
        
        _pt = payoff_type.lower()
        if _pt not in ['fixed', 'floating']:
            raise ValueError("payoff_type must be 'fixed' or 'floating'")
        self.payoff_type = _pt

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        S_T = paths[:, -1]
        S_max = np.max(paths, axis=1)
        S_min = np.min(paths, axis=1)
        
        if self.payoff_type == 'fixed':
            if self.option_type == 'call':
                payoffs = np.maximum(S_max - self.strike, 0)
            else:
                payoffs = np.maximum(self.strike - S_min, 0)
                
        else: 
            if self.option_type == 'call':
                payoffs = np.maximum(S_T - S_min, 0)
            else:
                payoffs = np.maximum(S_max - S_T, 0)
            
        return payoffs

