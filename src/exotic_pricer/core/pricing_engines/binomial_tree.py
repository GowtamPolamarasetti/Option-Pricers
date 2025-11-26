# Filepath: src/exotic_pricer/core/pricing_engines/binomial_tree.py
import numpy as np
from src.exotic_pricer.core.pricing_engines.base_engine import BaseEngine
from src.exotic_pricer.core.models.base_model import BaseModel
from src.exotic_pricer.instruments.base_option import BaseOption
from src.exotic_pricer.instruments.early_exercise import AmericanOption, BermudanOption

class BinomialTreeEngine(BaseEngine):
    
    def __init__(self, 
                 model: BaseModel, 
                 instrument: BaseOption, 
                 **kwargs):

        super().__init__(model, instrument)
        

        self.num_steps = kwargs.get('num_steps', 100)
        
        if not isinstance(instrument, (AmericanOption, BermudanOption)):
            pass

    def price(self) -> float:

        md = self.model.market_data
        K = self.instrument.strike
        S = md.spot
        r = md.risk_free_rate
        q = md.dividend_yield
        vol = md.volatility
        T = md.time_to_maturity
        
        is_call = True
        if hasattr(self.instrument, 'option_type'):
            is_call = self.instrument.option_type == 'call'
            
        is_american = isinstance(self.instrument, AmericanOption)
        is_bermudan = isinstance(self.instrument, BermudanOption)

        dt = T / self.num_steps
        u = np.exp(vol * np.sqrt(dt))  
        d = 1.0 / u                     
        p = (np.exp((r - q) * dt) - d) / (u - d)
        
        if not (0 < p < 1):
            raise ValueError(f"Risk-neutral probability 'p' is {p:.4f}, "
                             "which is outside (0, 1). "
                             "Check for arbitrage (e.g., r-q vs vol).")
        
        discount = np.exp(-r * dt)
        exercise_steps = set()
        if is_bermudan:
            for t in self.instrument.exercise_dates:
                if 0 <= t <= T:

                    step = int(round(t / dt))
                    if step < self.num_steps:
                        exercise_steps.add(step)

        V = np.zeros(self.num_steps + 1)
        for j in range(self.num_steps + 1):
            S_T = S * (u**j) * (d**(self.num_steps - j))
            if is_call:
                V[j] = np.maximum(S_T - K, 0)
            else: 
                V[j] = np.maximum(K - S_T, 0)

        for i in range(self.num_steps - 1, -1, -1):
            V[:i+1] = discount * (p * V[1:i+2] + (1 - p) * V[:i+1])

            if is_american or (i in exercise_steps):
                for j in range(i + 1):
                    S_ij = S * (u**j) * (d**(i - j))
                    
                    if is_call:
                        intrinsic_value = np.maximum(S_ij - K, 0)
                    else:
                        intrinsic_value = np.maximum(K - S_ij, 0)
                        
                    V[j] = np.maximum(V[j], intrinsic_value)
        

        return V[0]
    def greeks(self) -> dict:
        raise NotImplementedError(
            "Greeks calculation is not implemented for the BinomialTreeEngine."
        )