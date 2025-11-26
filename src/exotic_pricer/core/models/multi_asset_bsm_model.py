# Filepath: src/exotic_pricer/core/models/multi_asset_bsm_model.py
import numpy as np
from typing import List
from src.exotic_pricer.core.models.base_model import BaseModel
from src.exotic_pricer.core.market_data import MarketData

class MultiAssetBsmModel(BaseModel):

    def __init__(self, 
                 market_data_list: List[MarketData], 
                 correlation_matrix: np.ndarray):
        
        super().__init__(market_data_list[0])
        

        self.market_data_list = market_data_list
        self.num_assets = len(market_data_list)
        
        if correlation_matrix.shape != (self.num_assets, self.num_assets):
            raise ValueError("Correlation matrix shape must match number of assets")
        self.correlation_matrix = correlation_matrix
        
        try:
            self.cholesky_matrix = np.linalg.cholesky(self.correlation_matrix)
        except np.linalg.LinAlgError:
            raise ValueError("Correlation matrix is not positive-definite")

    def generate_paths(self, num_paths: int, num_steps: int) -> np.ndarray:

        T = self.market_data.time_to_maturity 
        dt = T / num_steps
        
        S0 = np.array([md.spot for md in self.market_data_list])
        r = np.array([md.risk_free_rate for md in self.market_data_list])
        q = np.array([md.dividend_yield for md in self.market_data_list])
        vol = np.array([md.volatility for md in self.market_data_list])

        paths = np.zeros((num_paths, num_steps + 1, self.num_assets))
        paths[:, 0, :] = S0  
        drift = (r - q - 0.5 * vol**2) * dt
        
        for i in range(1, num_steps + 1):

            Z = np.random.standard_normal((num_paths, self.num_assets))

            correlated_Z = Z @ self.cholesky_matrix.T

            shock = (vol * np.sqrt(dt)) * correlated_Z
            
            paths[:, i, :] = paths[:, i-1, :] * np.exp(drift + shock)
            
        return paths
    
    def get_params(self) -> dict:
        return {
            "market_data_list": self.market_data_list,
            "correlation_matrix": self.correlation_matrix
        }

