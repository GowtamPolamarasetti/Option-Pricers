# Filepath: src/exotic_pricer/instruments/base_option.py
from abc import ABC, abstractmethod
import numpy as np

class BaseOption(ABC):
    def __init__(self, strike: float):
        self.strike = strike

    @abstractmethod
    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        pass

