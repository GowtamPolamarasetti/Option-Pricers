# Filepath: src/exotic_pricer/instruments/vanilla.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class VanillaOption(BaseOption):
    
    def __init__(self, strike: float, option_type: str = "call"):
        super().__init__(strike)
        _type = option_type.lower()
        if _type not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _type

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        S_T = paths[:, -1]
        
        if self.option_type == 'call':
            payoffs = np.maximum(S_T - self.strike, 0)
        else:
            payoffs = np.maximum(self.strike - S_T, 0)
            
        return payoffs
