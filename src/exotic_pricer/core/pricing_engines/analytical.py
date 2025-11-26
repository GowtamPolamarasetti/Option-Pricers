# Filepath: src/exotic_pricer/core/pricing_engines/analytical.py
import numpy as np
from scipy.stats import norm
from src.exotic_pricer.core.pricing_engines.base_engine import BaseEngine
from src.exotic_pricer.core.models.base_model import BaseModel
from src.exotic_pricer.instruments.base_option import BaseOption
from src.exotic_pricer.instruments.compound import CompoundOption
from src.exotic_pricer.instruments.chooser import ChooserOption

def N(x):
    return norm.cdf(x)

def Nd(x):
    return norm.pdf(x)

def M(a, b, rho):
    from scipy.stats import multivariate_normal

    if np.isclose(rho, 1.0):
        return N(min(a, b))
    if np.isclose(rho, -1.0):
        return max(0.0, N(a) + N(b) - 1.0)
        
    mvn = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]])
    return mvn.cdf([a, b])


class AnalyticalEngine(BaseEngine):
    
    def __init__(self, 
                 model: BaseModel, 
                 instrument: BaseOption, 
                 **kwargs):
        super().__init__(model, instrument)
        self.model_params = model.get_params()
        self.cached_price = None

    def _bsm_price(self, S, K, T, r, q, vol, option_type):

        if T <= 0:
            if option_type == 'call':
                return max(0.0, S - K)
            else:
                return max(0.0, K - S)
                
        d1 = (np.log(S / K) + (r - q + 0.5 * vol**2) * T) / (vol * np.sqrt(T))
        d2 = d1 - vol * np.sqrt(T)
        
        if option_type == 'call':
            price = (S * np.exp(-q * T) * N(d1)) - (K * np.exp(-r * T) * N(d2))
        elif option_type == 'put':
            price = (K * np.exp(-r * T) * N(-d2)) - (S * np.exp(-q * T) * N(-d1))
        else:
            raise ValueError("option_type must be 'call' or 'put'")
        return price

    def _price_compound(self):
        instr: CompoundOption = self.instrument
        md = self.model.market_data
        
        S = md.spot
        K_underlying = instr.strike
        T_underlying = md.time_to_maturity
        K_compound = instr.strike_compound
        T_compound = instr.maturity_compound
        
        r = md.risk_free_rate
        q = md.dividend_yield
        vol = md.volatility
        

        def f(S_star):
            time_remaining = T_underlying - T_compound
            if time_remaining <= 0:
                if instr.option_type_underlying == 'call':
                    val = max(0.0, S_star - K_underlying)
                else: # put
                    val = max(0.0, K_underlying - S_star)
                return val - K_compound
                
            return self._bsm_price(
                S=S_star, 
                K=K_underlying, 
                T=time_remaining, 
                r=r, 
                q=q, 
                vol=vol, 
                option_type=instr.option_type_underlying
            ) - K_compound
        
        from scipy.optimize import newton
        try:
            S_star = newton(f, K_underlying)
        except (RuntimeError, TypeError):
            S_star = K_underlying 
            
   
        a1 = (np.log(S / S_star) + (r - q + 0.5 * vol**2) * T_compound) / (vol * np.sqrt(T_compound))
        a2 = a1 - vol * np.sqrt(T_compound)
        
        b1 = (np.log(S / K_underlying) + (r - q + 0.5 * vol**2) * T_underlying) / (vol * np.sqrt(T_underlying))
        b2 = b1 - vol * np.sqrt(T_underlying)
        
        rho = np.sqrt(T_compound / T_underlying)
        
      
        if instr.option_type_compound == 'call' and instr.option_type_underlying == 'call':
    
            price = S * np.exp(-q * T_underlying) * M(a1, b1, rho) \
                    - K_underlying * np.exp(-r * T_underlying) * M(a2, b2, rho) \
                    - K_compound * np.exp(-r * T_compound) * N(a2)
                    
        elif instr.option_type_compound == 'put' and instr.option_type_underlying == 'call':
      
            price = K_underlying * np.exp(-r * T_underlying) * M(-a2, b2, -rho) \
                    - S * np.exp(-q * T_underlying) * M(-a1, b1, -rho) \
                    + K_compound * np.exp(-r * T_compound) * N(-a2)

        elif instr.option_type_compound == 'call' and instr.option_type_underlying == 'put':
 
            price = K_underlying * np.exp(-r * T_underlying) * M(-a2, -b2, rho) \
                    - S * np.exp(-q * T_underlying) * M(-a1, -b1, rho) \
                    - K_compound * np.exp(-r * T_compound) * N(a2)
                    
        elif instr.option_type_compound == 'put' and instr.option_type_underlying == 'put':

            price = S * np.exp(-q * T_underlying) * M(a1, -b1, -rho) \
                    - K_underlying * np.exp(-r * T_underlying) * M(a2, -b2, -rho) \
                    + K_compound * np.exp(-r * T_compound) * N(-a2)
        else:
            raise ValueError("Invalid compound option type combination")

        return price

    def _price_chooser(self):

        instr: ChooserOption = self.instrument
        md = self.model.market_data
        
        S = md.spot
        K = instr.strike
        T = md.time_to_maturity
        t_c = instr.choice_date
        r = md.risk_free_rate
        q = md.dividend_yield
        vol = md.volatility
        
        call_T = self._bsm_price(S, K, T, r, q, vol, 'call')
        
        adjusted_strike = K * np.exp(-(r - q) * (T - t_c))
        
        put_t = self._bsm_price(
            S = S,
            K = adjusted_strike,
            T = t_c,
            r = r,
            q = q,
            vol = vol,
            option_type = 'put'
        )
        
        return call_T + put_t

    def price(self) -> float:
        if self.cached_price is not None:
            return self.cached_price
            
        if isinstance(self.instrument, CompoundOption):
            self.cached_price = self._price_compound()
        elif isinstance(self.instrument, ChooserOption):
            self.cached_price = self._price_chooser()
        else:
            raise NotImplementedError(f"No analytical pricer for {type(self.instrument).__name__}")
        
        return self.cached_price

    def _get_bumped_price(self, new_md: 'MarketData') -> float:
        """Helper to price with new market data."""
        new_model = self.model.__class__(new_md, **self.model_params)
        new_engine = AnalyticalEngine(new_model, self.instrument)
        return new_engine.price()

    def greeks(self) -> dict:

        if self.cached_price is None:
            self.price()
        base_price = self.cached_price

        original_md = self.model.market_data
        greeks = {}
        
        spot_bump = original_md.spot * 0.001
        vol_bump = 0.0001
        rate_bump = 0.0001
        time_bump = 1 / 365.0

        md_up = original_md.clone_with(spot=original_md.spot + spot_bump)
        md_down = original_md.clone_with(spot=original_md.spot - spot_bump)
        greeks['delta'] = (self._get_bumped_price(md_up) - self._get_bumped_price(md_down)) / (2 * spot_bump)

        md_up = original_md.clone_with(volatility=original_md.volatility + vol_bump)
        md_down = original_md.clone_with(volatility=original_md.volatility - vol_bump)
        greeks['vega'] = ((self._get_bumped_price(md_up) - self._get_bumped_price(md_down)) / (2 * vol_bump)) * 0.01

        md_up = original_md.clone_with(risk_free_rate=original_md.risk_free_rate + rate_bump)
        md_down = original_md.clone_with(risk_free_rate=original_md.risk_free_rate - rate_bump)
        greeks['rho'] = ((self._get_bumped_price(md_up) - self._get_bumped_price(md_down)) / (2 * rate_bump)) * 0.01
        
        if original_md.time_to_maturity > time_bump:
            md_down = original_md.clone_with(time_to_maturity=original_md.time_to_maturity - time_bump)
       
            greeks['theta_per_day'] = self._get_bumped_price(md_down) - base_price
        else:
        
            greeks['theta_per_day'] = -base_price
            
        return greeks



