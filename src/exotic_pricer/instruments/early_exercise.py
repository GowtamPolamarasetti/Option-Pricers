# Filepath: src/exotic_pricer/instruments/early_exercise.py
import numpy as np
from typing import List
from src.exotic_pricer.instruments.base_option import BaseOption

class AmericanOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 option_type: str):
        
        super().__init__(strike)
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "American options cannot be priced with standard Monte Carlo. "
            "Please use an engine like BinomialTreeEngine."
        )

class BermudanOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 option_type: str,
                 exercise_dates: List[float]):
        super().__init__(strike)
        _ot = option_type.lower()
        if _ot not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        self.option_type = _ot
        self.exercise_dates = sorted(exercise_dates)

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "Bermudan options cannot be priced with standard Monte Carlo. "
            "Please use an engine like BinomialTreeEngine."
        )
