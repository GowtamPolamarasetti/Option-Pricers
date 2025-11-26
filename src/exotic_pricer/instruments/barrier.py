# Filepath: src/exotic_pricer/instruments/barrier.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class BarrierOption(BaseOption):
    
    def __init__(self, 
                 strike: float, 
                 option_type: str,
                 barrier_level: float,
                 barrier_type: str,
                 rebate: float = 0.0):
        super().__init__(strike)
        
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot
        
        _bt = barrier_type.lower()
        if _bt not in ['down-and-in', 'up-and-in', 'down-and-out', 'up-and-out']:
            raise ValueError("Invalid barrier_type")
        self.barrier_type = _bt
        
        self.barrier_level = barrier_level
        self.rebate = rebate

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
     
        S_T = paths[:, -1]
        if self.option_type == 'call':
            standard_payoff = np.maximum(S_T - self.strike, 0)
        else:
            standard_payoff = np.maximum(self.strike - S_T, 0)

        path_min = np.min(paths, axis=1)
        path_max = np.max(paths, axis=1)
        
        payoffs = np.full_like(standard_payoff, self.rebate)

        if self.barrier_type == 'down-and-out':
            not_breached = path_min > self.barrier_level
            payoffs = np.where(not_breached, standard_payoff, self.rebate)
            
        elif self.barrier_type == 'up-and-out':
            not_breached = path_max < self.barrier_level
            payoffs = np.where(not_breached, standard_payoff, self.rebate)
            
        elif self.barrier_type == 'down-and-in':
            breached = path_min <= self.barrier_level
            payoffs = np.where(breached, standard_payoff, self.rebate)
            
        elif self.barrier_type == 'up-and-in':
            breached = path_max >= self.barrier_level
            payoffs = np.where(breached, standard_payoff, self.rebate)
            
        return payoffs
