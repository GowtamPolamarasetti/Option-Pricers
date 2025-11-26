# Filepath: src/exotic_pricer/instruments/binary.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class CashOrNothing(BaseOption):
    def __init__(self, strike: float, option_type: str = "call", cash_payment: float = 1.0):
        super().__init__(strike)
        _type = option_type.lower()
        if _type not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _type
        self.cash_payment = cash_payment

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        S_T = paths[:, -1]
        
        if self.option_type == 'call':
            payoffs = np.where(S_T > self.strike, self.cash_payment, 0)
        else: 
            payoffs = np.where(S_T < self.strike, self.cash_payment, 0)
            
        return payoffs

class AssetOrNothing(BaseOption):
    def __init__(self, strike: float, option_type: str = "call"):
        super().__init__(strike)
        _type = option_type.lower()
        if _type not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _type

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        S_T = paths[:, -1]
        
        if self.option_type == 'call':
           
            payoffs = np.where(S_T > self.strike, S_T, 0)
        else:
            payoffs = np.where(S_T < self.strike, S_T, 0)
            
        return payoffs
