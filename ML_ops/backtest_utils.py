import pandas as pd
import numpy as np
from datetime import timedelta
from scipy.stats import norm
from renko_engine import RenkoEngine
from temporal_bridge import TemporalBridge
from valuation_engine import MonteCarloEngine, ExecutionLogic
from model_utils import load_model_safe

# Single source of truth for brick size — used for both RenkoEngine
# (data transformation) and MonteCarloEngine (simulation). Previously
# this magic number was duplicated in two separate files.
BRICK_SIZE_PCT = 0.00236

class Backtester:
    def __init__(self, data_path, model_path, initial_capital=10000):
        self.data_path = data_path
        self.model_path = model_path
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.history = []

        # Load components
        self.df = pd.read_csv(data_path)
        self.df['date'] = pd.to_datetime(self.df['date'])

        # load_model_safe now raises RuntimeError on failure (no silent None)
        self.model = load_model_safe(model_path)

        self.renko_engine = RenkoEngine(brick_size_pct=BRICK_SIZE_PCT)
        self.temporal_bridge = TemporalBridge()
        self.exec_logic = ExecutionLogic()

    def run(self, num_trades=50, start_idx=-1000):
        """
        Run a historical backtest across `num_trades` evenly spaced dates.

        Signal logic (updated):
        - Runs TWO Renko MC simulations per trade date:
            1. simulate()         — driven by BiLSTM's directional predictions
            2. simulate_neutral() — driven by P(up)=0.5 (no model, pure framework)
        - Signal = sign(model_price - neutral_price)
          This removes the Renko framework's structural overpricing vs Black-Scholes
          and isolates the value of the BiLSTM's directional forecast.

        PnL accounting:
        - Option is traded at market price (Black-Scholes with 30-day historical vol)
        - BUY: pay bs_price, receive realized_payoff
        - SELL: receive bs_price, pay realized_payoff
        - Position size: $100 notional per trade → units = 100 / bs_price
        """
        print(f"Starting Backtest: Capital=${self.capital}, Trades={num_trades}")

        full_renko_df = self.renko_engine.transform(self.df)
        full_renko_df['time_delta'] = full_renko_df['date'].diff().dt.total_seconds()
        brick_times = full_renko_df['time_delta'].dropna().values
        self.temporal_bridge.fit(brick_times)

        daily_indices = range(len(self.df) + start_idx, len(self.df), 48)
        daily_indices = list(daily_indices)[:num_trades]

        for i, idx in enumerate(daily_indices):
            current_row = self.df.iloc[idx]
            current_time = current_row['date']
            current_price = current_row['close']

            history_bricks = full_renko_df[full_renko_df['date'] <= current_time]

            if len(history_bricks) < 50:
                continue

            last_50 = history_bricks.iloc[-50:]
            sequence = last_50['uptrend'].astype(float).values.reshape(1, 50, 1)

            expiry_time = current_time + timedelta(days=1)
            strike_price = current_price
            risk_free_rate = 0.02

            mc_engine = MonteCarloEngine(
                self.model, self.temporal_bridge, brick_size_pct=BRICK_SIZE_PCT
            )

            # --- Model simulation (BiLSTM-driven) ---
            final_prices = mc_engine.simulate(
                current_price, current_time, expiry_time,
                num_paths=50, sequence=sequence
            )
            model_price = mc_engine.price_option(
                final_prices, strike_price, 'call', risk_free_rate, 1/365
            )

            # --- Neutral simulation (P=0.5, Renko structural baseline) ---
            neutral_prices = mc_engine.simulate_neutral(
                current_price, current_time, expiry_time, num_paths=200
            )
            neutral_price = mc_engine.price_option(
                neutral_prices, strike_price, 'call', risk_free_rate, 1/365
            )

            # --- Market price (Black-Scholes with 30-day historical vol) ---
            lookback = 30 * 48
            hist_slice = self.df.iloc[max(0, idx-lookback):idx].copy()
            hist_slice['log_ret'] = np.log(
                hist_slice['close'] / hist_slice['close'].shift(1)
            )
            vol = hist_slice['log_ret'].std() * np.sqrt(48 * 252)
            if np.isnan(vol):
                vol = 0.15

            bs_price = self.black_scholes(
                current_price, strike_price, 1/365, risk_free_rate, vol, 'call'
            )

            # --- Signal: model vs neutral (not model vs BS) ---
            signal = self.exec_logic.generate_signal(model_price, neutral_price)

            # --- Settlement ---
            future_slice = self.df[self.df['date'] >= expiry_time]
            if future_slice.empty:
                break
            settlement_price = future_slice.iloc[0]['close']
            realized_payoff = max(settlement_price - strike_price, 0)

            # --- PnL (trade against BS market price) ---
            pnl = 0
            if signal == "BUY":
                pnl = realized_payoff - bs_price
            elif signal == "SELL":
                pnl = bs_price - realized_payoff

            bet_size = 100
            self.capital += pnl * (bet_size / bs_price)

            self.history.append({
                'date': current_time,
                'price': current_price,
                'model_val': model_price,
                'neutral_val': neutral_price,
                'market_val': bs_price,
                'vol': vol,
                'signal': signal,
                'pnl': pnl,
                'capital': self.capital
            })

            print(
                f"Trade {i+1}/{num_trades}: {signal} | "
                f"Mod: {model_price:.2f} vs Neutral: {neutral_price:.2f} "
                f"vs BS: {bs_price:.2f} | PnL: {pnl:.2f}"
            )

        return pd.DataFrame(self.history)

    def black_scholes(self, S, K, T, r, sigma, option_type='call'):
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        if option_type == 'call':
            return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
