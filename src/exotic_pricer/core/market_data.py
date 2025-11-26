# Filepath: src/exotic_pricer/core/market_data.py
from dataclasses import dataclass

@dataclass
class MarketData:

    spot: float
    risk_free_rate: float
    volatility: float
    dividend_yield: float
    time_to_maturity: float

    def clone_with(self, **kwargs) -> 'MarketData':
        data = self.__dict__.copy()

        for key, value in kwargs.items():
            if key in data:
                data[key] = value
            else:
                raise AttributeError(f"'{key}' is not a valid attribute of MarketData")
                
        return MarketData(**data)

