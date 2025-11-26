# Filepath: src/exotic_pricer/core/models/heston_model.py
import numpy as np
from src.exotic_pricer.core.models.base_model import BaseModel
from src.exotic_pricer.core.market_data import MarketData

class HestonModel(BaseModel):

    
    def __init__(self, 
                 market_data: MarketData,
                 v0: float, 
                 kappa: float, 
                 theta: float, 
                 sigma: float, 
                 rho: float):

        super().__init__(market_data)
        self.v0 = v0
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        
        if 2 * self.kappa * self.theta <= self.sigma**2:

            pass

    def generate_paths(self, num_paths: int, num_steps: int) -> np.ndarray:

        
        T = self.market_data.time_to_maturity
        r = self.market_data.risk_free_rate
        q = self.market_data.dividend_yield
        S0 = self.market_data.spot
        dt = T / num_steps
        sqrt_dt = np.sqrt(dt)

        paths = np.zeros((num_paths, num_steps + 1, 2))
        paths[:, 0, 0] = S0
        paths[:, 0, 1] = self.v0

        Z1 = np.random.standard_normal((num_paths, num_steps))
        Z2 = np.random.standard_normal((num_paths, num_steps))
        W1 = Z1
        W2 = self.rho * Z1 + np.sqrt(1 - self.rho**2) * Z2
        
        for i in range(1, num_steps + 1):
            # Get S(t-1) and v(t-1)
            S_prev = paths[:, i-1, 0]
            v_prev = paths[:, i-1, 1]
            
            v_prev_trunc = np.maximum(v_prev, 0)
            v_t = v_prev + self.kappa * (self.theta - v_prev_trunc) * dt \
                  + self.sigma * np.sqrt(v_prev_trunc) * W2[:, i-1] * sqrt_dt

            paths[:, i, 1] = np.maximum(v_t, 0)

            v_sqrt = np.sqrt(v_prev_trunc)
            S_t = S_prev * np.exp( (r - q - 0.5 * v_prev_trunc) * dt 
                                  + v_sqrt * W1[:, i-1] * sqrt_dt )
            
            paths[:, i, 0] = S_t
            
        return paths
    
    def get_params(self) -> dict:
        return {
            'v0': self.v0,
            'kappa': self.kappa,
            'theta': self.theta,
            'sigma': self.sigma,
            'rho': self.rho
        }
