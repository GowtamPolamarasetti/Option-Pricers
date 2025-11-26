# Filepath: src/exotic_pricer/core/models/bsm_model.py
import numpy as np
from src.exotic_pricer.core.models.base_model import BaseModel
from src.exotic_pricer.core.market_data import MarketData

class BsmModel(BaseModel):

    def __init__(self, market_data: MarketData):
        super().__init__(market_data)

    def generate_paths(self, num_paths: int, num_steps: int) -> np.ndarray:
        T = self.market_data.time_to_maturity
        r = self.market_data.risk_free_rate
        q = self.market_data.dividend_yield
        vol = self.market_data.volatility
        S0 = self.market_data.spot
        
        dt = T / num_steps
        paths = np.zeros((num_paths, num_steps + 1))
        paths[:, 0] = S0
        
        Z = np.random.standard_normal((num_paths, num_steps))
        
        drift = (r - q - 0.5 * vol**2) * dt
        diffusion = vol * np.sqrt(dt)
        
        for i in range(1, num_steps + 1):
            paths[:, i] = paths[:, i-1] * np.exp(drift + diffusion * Z[:, i-1])
            
        return paths

    def get_params(self) -> dict:
        return {}

