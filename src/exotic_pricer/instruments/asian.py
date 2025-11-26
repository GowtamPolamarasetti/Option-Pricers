# Filepath: src/exotic_pricer/instruments/asian.py
import numpy as np
from scipy.stats import gmean
from src.exotic_pricer.instruments.base_option import BaseOption

class AsianOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 option_type: str = "call",
                 payoff_type: str = "price",
                 average_type: str = "arithmetic"):

        super().__init__(strike)
        
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot
        
        _pt = payoff_type.lower()
        if _pt not in ['price', 'strike']:
            raise ValueError("payoff_type must be 'price' or 'strike'")
        self.payoff_type = _pt
        
        _at = average_type.lower()
        if _at not in ['arithmetic', 'geometric']:
            raise ValueError("average_type must be 'arithmetic' or 'geometric'")
        self.average_type = _at

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        if self.average_type == 'arithmetic':

            path_averages = np.mean(paths[:, 1:], axis=1)
        else: 
            path_averages = gmean(paths[:, 1:], axis=1)

        if self.payoff_type == 'price':
            if self.option_type == 'call':
                payoffs = np.maximum(path_averages - self.strike, 0)
            else: 
                payoffs = np.maximum(self.strike - path_averages, 0)
                
        else: 
            S_T = paths[:, -1]
            if self.option_type == 'call':
                payoffs = np.maximum(S_T - path_averages, 0)
            else: 
                payoffs = np.maximum(path_averages - S_T, 0)
            
        return payoffs

