import numpy as np
import pandas as pd

class MonteCarloEngine:
    def __init__(self, model, temporal_bridge, brick_size_pct=0.00236):
        self.model = model
        self.temporal_bridge = temporal_bridge
        self.brick_size_pct = brick_size_pct

    def simulate(self, start_price, start_time, expiry_time, num_paths=1000, sequence=None):
        paths = []
        final_prices = []
        
        if sequence is None:
            raise ValueError("Initial sequence required for prediction.")

        current_prices = np.full(num_paths, start_price)
        current_times = np.full(num_paths, start_time.timestamp())
        expiry_timestamp = expiry_time.timestamp()
        
        current_sequences = np.tile(sequence, (num_paths, 1, 1))
        
        active_paths = np.ones(num_paths, dtype=bool)
        
        while np.any(active_paths):
            
            
            
            probs = self.model.predict(current_sequences, verbose=0, batch_size=num_paths)
            probs = probs.flatten()
            
            random_vals = np.random.random(num_paths)
            moves = np.where(random_vals < probs, 1, -1) 
            
            brick_sizes = current_prices * self.brick_size_pct
            current_prices += moves * brick_sizes
            
            
            if self.temporal_bridge.dist_type == 'gamma':
                deltas = np.random.gamma(shape=self.temporal_bridge.dist_params[0], scale=self.temporal_bridge.dist_params[2], size=num_paths)
            elif self.temporal_bridge.dist_type == 'weibull':
                deltas = self.temporal_bridge.dist_params[1] * np.random.weibull(self.temporal_bridge.dist_params[0], size=num_paths)
            else:
                deltas = np.full(num_paths, self.temporal_bridge.dist_params[0])
                
            current_times += deltas
            
            trends = (moves == 1).astype(float).reshape(-1, 1, 1) 
            
            current_sequences = np.concatenate([current_sequences[:, 1:, :], trends], axis=1)
            
            finished = current_times >= expiry_timestamp
            
            
            just_finished = finished & active_paths
            if np.any(just_finished):
                pass 
                
            active_paths = ~finished
            
            if not np.any(active_paths):
                break
                
        return current_prices

    def price_option(self, final_prices, strike, option_type='call', risk_free_rate=0.02, time_to_expiry_years=0):
        if option_type == 'call':
            payoffs = np.maximum(final_prices - strike, 0)
        else:
            payoffs = np.maximum(strike - final_prices, 0)
            
        discounted_payoff = np.mean(payoffs) * np.exp(-risk_free_rate * time_to_expiry_years)
        return discounted_payoff

class ExecutionLogic:
    def calculate_kelly(self, win_rate, risk_reward):
        return win_rate - (1 - win_rate) / risk_reward

    def generate_signal(self, model_price, market_price, transaction_cost=0):
        if model_price > market_price + transaction_cost:
            return "BUY"
        elif model_price < market_price - transaction_cost:
            return "SELL" 
        return "HOLD"
