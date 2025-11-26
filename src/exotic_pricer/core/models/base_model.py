# Filepath: src/exotic_pricer/core/models/base_model.py
import numpy as np
from abc import ABC, abstractmethod
from src.exotic_pricer.core.market_data import MarketData

class BaseModel(ABC):

    def __init__(self, market_data: MarketData):
        self.market_data = market_data

    @abstractmethod
    def generate_paths(self, num_paths: int, num_steps: int) -> np.ndarray:

        pass
        
    @abstractmethod
    def get_params(self) -> dict:

        pass

