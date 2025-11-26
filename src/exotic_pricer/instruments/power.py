# Filepath: src/exotic_pricer/instruments/power.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class PowerOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 option_type: str,
                 power: float):
        
        super().__init__(strike)
        self.power = power
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot
        
    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        S_T = paths[:, -1]
        
        S_T_powered = np.power(S_T, self.power)
        
        if self.option_type == 'call':
            payoffs = np.maximum(S_T_powered - self.strike, 0)
        else: 
            payoffs = np.maximum(self.strike - S_T_powered, 0)
        return payoffs
