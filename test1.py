import numpy as np
from src.exotic_pricer.core.market_data import MarketData
from src.exotic_pricer.core.models.bsm_model import BsmModel
from src.exotic_pricer.instruments.vanilla import VanillaOption
from src.exotic_pricer.core.pricing_engines.monte_carlo import MonteCarloEngine
import math
from scipy.stats import norm

def bs_price(spot, K, r, q, vol, T, option_type='call'):
    d1 = (math.log(spot/K) + (r - q + 0.5*vol**2)*T) / (vol*math.sqrt(T))
    d2 = d1 - vol*math.sqrt(T)
    if option_type == 'call':
        return spot * math.exp(-q*T) * norm.cdf(d1) - K * math.exp(-r*T) * norm.cdf(d2)
    else:
        return K * math.exp(-r*T) * norm.cdf(-d2) - spot * math.exp(-q*T) * norm.cdf(-d1)

md = MarketData(spot=100.0, risk_free_rate=0.05, volatility=0.2, dividend_yield=0.01, time_to_maturity=1.0)
model = BsmModel(md)
option = VanillaOption(strike=100.0, option_type='call')
engine = MonteCarloEngine(model=model, instrument=option, num_paths=100_000, num_steps=1)

res = engine.price()  
mc_price = res
bs = bs_price(100, 100, 0.05, 0.01, 0.2, 1.0, 'call')
print("BS:", bs)
print("MC:", mc_price)
