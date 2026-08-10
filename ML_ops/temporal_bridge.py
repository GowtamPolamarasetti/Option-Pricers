import numpy as np
from scipy.stats import gamma, weibull_min

class TemporalBridge:
    def __init__(self):
        self.dist_params = None
        self.dist_type = 'gamma'

    def fit(self, brick_times):
        data = np.array(brick_times)
        data[data <= 0] = 1.0
        
        if len(data) < 10:
            print("Not enough data to fit distribution. Using default.")
            self.dist_params = (1, 0, 1) 
            return

        try:
            self.dist_params = gamma.fit(data)
            self.dist_type = 'gamma'
        except (RuntimeError, ValueError, FloatingPointError):
            try:
                self.dist_params = weibull_min.fit(data)
                self.dist_type = 'weibull'
            except (RuntimeError, ValueError, FloatingPointError):
                print("Distribution fitting failed. Falling back to empirical mean.")
                self.dist_params = (np.mean(data),)
                self.dist_type = 'mean'

    def sample_next_time_interval(self):
        """Sample a single inter-brick time interval from the fitted distribution."""
        if self.dist_type == 'gamma':
            return gamma.rvs(*self.dist_params)
        elif self.dist_type == 'weibull':
            return weibull_min.rvs(*self.dist_params)
        elif self.dist_type == 'mean':
            return self.dist_params[0]
        else:
            return 1.0 

    def sample_batch(self, n):
        """
        Sample n inter-brick time intervals from the fitted distribution.
        Uses all fitted parameters (including loc) — fixes the bug in the
        original valuation_engine.py that dropped the loc parameter when
        calling np.random.gamma directly.
        """
        if self.dist_type == 'gamma':
            return gamma.rvs(*self.dist_params, size=n)
        elif self.dist_type == 'weibull':
            return weibull_min.rvs(*self.dist_params, size=n)
        elif self.dist_type == 'mean':
            return np.full(n, self.dist_params[0])
        else:
            return np.ones(n)
