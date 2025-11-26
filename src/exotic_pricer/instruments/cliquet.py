# Filepath: src/exotic_pricer/instruments/cliquet.py
import numpy as np
from src.exotic_pricer.instruments.base_option import BaseOption

class CliquetOption(BaseOption):
    def __init__(self, 
                 reset_dates: list,
                 local_floor: float = -np.inf,
                 local_cap: float = np.inf,
                 global_floor: float = -np.inf,
                 global_cap: float = np.inf):
        super().__init__(strike=0.0)
        self.reset_dates = sorted(reset_dates)
        self.local_floor = local_floor
        self.local_cap = local_cap
        self.global_floor = global_floor
        self.global_cap = global_cap
        
    def get_payoff(self, paths: np.ndarray) -> np.ndarray:
        num_paths, num_steps_plus_1 = paths.shape
        num_steps = num_steps_plus_1 - 1
        
        T = self.model.market_data.time_to_maturity
        dt = T / num_steps
        all_dates = [0.0] + self.reset_dates + [T]
        time_steps = [0]
        for t in self.reset_dates:
            step = int(round(t / dt))
            if step > 0 and step <= num_steps:
                if step not in time_steps:
                    time_steps.append(step)
        
        if time_steps[-1] != num_steps:
            time_steps.append(num_steps) 
        total_return = np.zeros(num_paths)
        
        for i in range(len(time_steps) - 1):
            start_step = time_steps[i]
            end_step = time_steps[i+1]
            
            S_start = paths[:, start_step]
            S_end = paths[:, end_step]
            period_return = (S_end / S_start) - 1.0

            period_return = np.maximum(self.local_floor, period_return)
            period_return = np.minimum(self.local_cap, period_return)
            
            total_return += period_return

        total_return = np.maximum(self.global_floor, total_return)
        total_return = np.minimum(self.global_cap, total_return)

        payoffs = np.maximum(0, total_return)
        
        return payoffs
