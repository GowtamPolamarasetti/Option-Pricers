# Filepath: src/exotic_pricer/instruments/multi_asset.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption
from typing import List

class BasketOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 option_type: str, 
                 weights: List[float]):
        
        super().__init__(strike)
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot
        self.weights = np.array(weights)
        
    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        S_T = paths[:, -1, :]  
        basket_value = np.sum(S_T * self.weights, axis=1)
        
        if self.option_type == 'call':
            payoffs = np.maximum(basket_value - self.strike, 0)
        else: # put
            payoffs = np.maximum(self.strike - basket_value, 0)
        return payoffs

class SpreadOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 option_type: str):
        
        super().__init__(strike)
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        if paths.shape[2] != 2:
            raise ValueError("SpreadOption only supports 2 assets.")
            
        S1_T = paths[:, -1, 0] 
        S2_T = paths[:, -1, 1] 
        
        spread = S1_T - S2_T
        
        if self.option_type == 'call':
            payoffs = np.maximum(spread - self.strike, 0)
        else: 
            payoffs = np.maximum(self.strike - spread, 0)
        return payoffs

class RainbowOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 rainbow_type: str,
                 option_type: str):
        
        super().__init__(strike)
        _rt = rainbow_type.lower()
        if _rt not in ['best-of', 'worst-of']:
            raise ValueError("rainbow_type must be 'best-of' or 'worst-of'")
        self.rainbow_type = _rt
        
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        S_T = paths[:, -1, :] 
        
        if self.rainbow_type == 'best-of':
            chosen_asset_value = np.max(S_T, axis=1)
        else: 
            chosen_asset_value = np.min(S_T, axis=1)
            
        if self.option_type == 'call':
            payoffs = np.maximum(chosen_asset_value - self.strike, 0)
        else: 
            payoffs = np.maximum(self.strike - chosen_asset_value, 0)
        return payoffs

class QuantoOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 option_type: str,
                 fixed_fx_rate: float):
        
        super().__init__(strike)
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot
        self.fixed_fx_rate = fixed_fx_rate

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        if paths.shape[2] != 2:
            raise ValueError("QuantoOption requires a 2-asset model (Domestic, Foreign).")
        S_foreign_T = paths[:, -1, 1] 
        
        if self.option_type == 'call':
            payoff_foreign = np.maximum(S_foreign_T - self.strike, 0)
        else: 
            payoff_foreign = np.maximum(self.strike - S_foreign_T, 0)
            
        payoff_domestic = payoff_foreign * self.fixed_fx_rate
        return payoff_domestic
