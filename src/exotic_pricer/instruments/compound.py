# Filepath: src/exotic_pricer/instruments/compound.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class CompoundOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 strike_compound: float,
                 maturity_compound: float,
                 option_type_underlying: str,
                 option_type_compound: str):

        super().__init__(strike)
        self.strike_compound = strike_compound
        self.maturity_compound = maturity_compound
        
        _ot_u = option_type_underlying.lower()
        _ot_c = option_type_compound.lower()
        if _ot_u not in ['call', 'put'] or _ot_c not in ['call', 'put']:
            raise ValueError("option_types must be 'call' or 'put'")
            
        self.option_type_underlying = _ot_u
        self.option_type_compound = _ot_c

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "Compound options must be priced with an AnalyticalEngine."
        )
