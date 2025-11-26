# Filepath: src/exotic_pricer/core/pricing_engines/monte_carlo.py
import numpy as np
import copy
from src.exotic_pricer.core.pricing_engines.base_engine import BaseEngine
from src.exotic_pricer.core.models.base_model import BaseModel
from src.exotic_pricer.instruments.base_option import BaseOption

class MonteCarloEngine(BaseEngine):
    
    def __init__(self, 
                 model: BaseModel, 
                 instrument: BaseOption, 
                 **kwargs):
        
        super().__init__(model, instrument)
        
        
        self.engine_kwargs = kwargs
        self.model_params = model.get_params()
        
        self.num_paths = kwargs.get('num_paths', 10000)
        self.num_steps = kwargs.get('num_steps', 100)
        
        self.cached_price = None 

    def price(self, force_recalc: bool = False) -> float:

        if self.cached_price is not None and not force_recalc:
            return self.cached_price

        paths = self.model.generate_paths(self.num_paths, self.num_steps)
        payoffs = self.instrument.get_payoff(paths)
        
        avg_payoff = np.mean(payoffs)
        
        T = self.model.market_data.time_to_maturity
        r = self.model.market_data.risk_free_rate
        discount_factor = np.exp(-r * T)
        
        price = avg_payoff * discount_factor
        
        if not force_recalc:
            self.cached_price = price
            
        return price

    def _get_bumped_price(self, new_md: 'MarketData') -> float:
        new_model = self.model.__class__(new_md, **self.model_params)
 
        new_engine = self.__class__(
            new_model, 
            self.instrument, 
            **self.engine_kwargs
        )
        
        return new_engine.price(force_recalc=True)

    def greeks(self) -> dict:
        base_price = self.price(force_recalc=False)
        original_md = self.model.market_data
        
        greeks = {}
        spot_bump = original_md.spot * 0.001
        vol_bump = 0.0001 
        rate_bump = 0.0001
        time_bump = 1 / 365.0 

        md_up = original_md.clone_with(spot=original_md.spot + spot_bump)
        md_down = original_md.clone_with(spot=original_md.spot - spot_bump)
        price_up = self._get_bumped_price(md_up)
        price_down = self._get_bumped_price(md_down)
        greeks['delta'] = (price_up - price_down) / (2 * spot_bump)

 
        md_up = original_md.clone_with(volatility=original_md.volatility + vol_bump)
        md_down = original_md.clone_with(volatility=original_md.volatility - vol_bump)
        price_up = self._get_bumped_price(md_up)
        price_down = self._get_bumped_price(md_down)
        greeks['vega'] = ((price_up - price_down) / (2 * vol_bump)) * 0.01

        md_up = original_md.clone_with(risk_free_rate=original_md.risk_free_rate + rate_bump)
        md_down = original_md.clone_with(risk_free_rate=original_md.risk_free_rate - rate_bump)
        price_up = self._get_bumped_price(md_up)
        price_down = self._get_bumped_price(md_down)
        greeks['rho'] = ((price_up - price_down) / (2 * rate_bump)) * 0.01
        
        if original_md.time_to_maturity > time_bump:
            md_down = original_md.clone_with(
                time_to_maturity=original_md.time_to_maturity - time_bump
            )
            price_down = self._get_bumped_price(md_down)
            greeks['theta_per_day'] = price_down - base_price
        else:
            greeks['theta_per_day'] = -base_price # Expires worthless
            
        return greeks




