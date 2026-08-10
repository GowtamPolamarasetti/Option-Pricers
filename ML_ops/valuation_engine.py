import numpy as np
import pandas as pd

class MonteCarloEngine:
    def __init__(self, model, temporal_bridge, brick_size_pct=0.00236):
        self.model = model
        self.temporal_bridge = temporal_bridge
        self.brick_size_pct = brick_size_pct

    def simulate(self, start_price, start_time, expiry_time, num_paths=1000, sequence=None):
        """
        Simulate future price paths using the BiLSTM's directional predictions.
        At each step, the model predicts P(next brick = up) for every live path.
        Time between bricks is sampled from the fitted TemporalBridge distribution.

        Returns: final_prices (np.ndarray, shape (num_paths,))
        """
        if sequence is None:
            raise ValueError("Initial sequence required for prediction.")

        current_prices = np.full(num_paths, float(start_price))
        current_times = np.full(num_paths, start_time.timestamp())
        expiry_timestamp = expiry_time.timestamp()

        current_sequences = np.tile(sequence, (num_paths, 1, 1))
        active_paths = np.ones(num_paths, dtype=bool)

        while np.any(active_paths):
            # Model predicts P(up) for all paths simultaneously
            probs = self.model.predict(current_sequences, verbose=0, batch_size=num_paths)
            probs = probs.flatten()

            # Bernoulli draw: +1 brick up, -1 brick down
            random_vals = np.random.random(num_paths)
            moves = np.where(random_vals < probs, 1, -1)

            # Price update: discrete brick step (price-relative)
            brick_sizes = current_prices * self.brick_size_pct
            current_prices += moves * brick_sizes

            # Time advance: vectorised batch sample from TemporalBridge.
            # Uses temporal_bridge.sample_batch() which correctly includes
            # all fitted parameters (shape, loc, scale) — not just shape+scale.
            deltas = self.temporal_bridge.sample_batch(num_paths)
            current_times += deltas

            # Slide the look-back window: drop oldest brick, append new one
            trends = (moves == 1).astype(float).reshape(-1, 1, 1)
            current_sequences = np.concatenate(
                [current_sequences[:, 1:, :], trends], axis=1
            )

            # Stop paths that have crossed expiry
            active_paths = current_times < expiry_timestamp
            if not np.any(active_paths):
                break

        return current_prices

    def simulate_neutral(self, start_price, start_time, expiry_time, num_paths=1000):
        """
        Simulate with P(up) = 0.5 at every step (no directional bias).

        Purpose: establish the Renko framework's *structural* baseline price —
        the option value the simulation produces even when the BiLSTM has zero
        edge. Comparing simulate() vs simulate_neutral() isolates the value of
        the model's directional predictions, eliminating the systematic
        overpricing caused by Renko's discrete-brick mechanics.

        Comparing model_price (from simulate) vs neutral_price (from here)
        gives a calibrated BUY/SELL signal:
          model_price > neutral_price  →  model predicts upward drift  →  BUY calls
          model_price < neutral_price  →  model predicts downward drift →  SELL calls
        """
        current_prices = np.full(num_paths, float(start_price))
        current_times = np.full(num_paths, start_time.timestamp())
        expiry_timestamp = expiry_time.timestamp()
        active_paths = np.ones(num_paths, dtype=bool)

        while np.any(active_paths):
            # Fixed 50/50 probability — no model, no bias
            moves = np.where(np.random.random(num_paths) < 0.5, 1, -1)

            brick_sizes = current_prices * self.brick_size_pct
            current_prices += moves * brick_sizes

            deltas = self.temporal_bridge.sample_batch(num_paths)
            current_times += deltas

            active_paths = current_times < expiry_timestamp
            if not np.any(active_paths):
                break

        return current_prices

    def price_option(self, final_prices, strike, option_type='call',
                     risk_free_rate=0.02, time_to_expiry_years=0):
        if option_type == 'call':
            payoffs = np.maximum(final_prices - strike, 0)
        else:
            payoffs = np.maximum(strike - final_prices, 0)

        discounted_payoff = np.mean(payoffs) * np.exp(-risk_free_rate * time_to_expiry_years)
        return discounted_payoff


class ExecutionLogic:
    def calculate_kelly(self, win_rate, risk_reward):
        """Standard Kelly fraction: p - (1-p)/RR."""
        return win_rate - (1 - win_rate) / risk_reward

    def generate_signal(self, model_price, neutral_price, transaction_cost=0):
        """
        Compare the BiLSTM-driven Renko price against the neutral (P=0.5)
        Renko price — NOT against Black-Scholes.

        Rationale: Renko's discrete brick mechanics cause structural overpricing
        vs BS regardless of directional forecast. Comparing model_price to BS
        always yields BUY. Comparing model_price to neutral_price removes this
        structural bias and isolates the value of the BiLSTM's directional
        signal.

        model_price > neutral_price  →  BiLSTM predicts net upward drift  →  BUY calls
        model_price < neutral_price  →  BiLSTM predicts net downward drift →  SELL calls
        Otherwise                    →  No material edge detected           →  HOLD
        """
        if model_price > neutral_price + transaction_cost:
            return "BUY"
        elif model_price < neutral_price - transaction_cost:
            return "SELL"
        return "HOLD"
