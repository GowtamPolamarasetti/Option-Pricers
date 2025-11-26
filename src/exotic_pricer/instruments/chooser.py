# Filepath: src/exotic_pricer/instruments/chooser.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class ChooserOption(BaseOption):
    def __init__(self, 
                 strike: float, 
                 choice_date: float):
        super().__init__(strike)
        self.choice_date = choice_date

    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "Chooser options are best priced with an AnalyticalEngine."
        )
