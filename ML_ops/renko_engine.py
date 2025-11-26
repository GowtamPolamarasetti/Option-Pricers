import pandas as pd
import numpy as np

class RenkoEngine:
    def __init__(self, brick_size_pct=0.00236):
        self.brick_size_pct = brick_size_pct

    def transform(self, df):

        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        
        bricks = []
        
        if df.empty:
            return pd.DataFrame()
            
        current_price = df.iloc[0]['open']
        
        uptrend = None 
        
        
        accumulated_volume = 0
        brick_start_date = df.iloc[0]['date']
        
        for index, row in df.iterrows():
            price_open = row['open']
            price_high = row['high']
            price_low = row['low']
            price_close = row['close']
            volume = row['tick_volume']
            
            accumulated_volume += volume
            
            
            prices_to_check = []
            if price_close >= price_open:
                prices_to_check = [price_low, price_high, price_close]
            else:
                prices_to_check = [price_high, price_low, price_close]
                
            for price in prices_to_check:
                brick_size = current_price * self.brick_size_pct
                
                if uptrend is None:
                    if price >= current_price + brick_size:
                        while price >= current_price + brick_size:
                            current_price += brick_size
                            bricks.append({
                                'date': row['date'], 
                                'open': current_price - brick_size,
                                'high': current_price,
                                'low': current_price - brick_size,
                                'close': current_price,
                                'volume': accumulated_volume,
                                'uptrend': True,
                                'brick_size': brick_size
                            })
                            accumulated_volume = 0 
                            brick_size = current_price * self.brick_size_pct 
                        uptrend = True
                    elif price <= current_price - brick_size:
                        while price <= current_price - brick_size:
                            current_price -= brick_size
                            bricks.append({
                                'date': row['date'],
                                'open': current_price + brick_size,
                                'high': current_price + brick_size,
                                'low': current_price,
                                'close': current_price,
                                'volume': accumulated_volume,
                                'uptrend': False,
                                'brick_size': brick_size
                            })
                            accumulated_volume = 0
                            brick_size = current_price * self.brick_size_pct
                        uptrend = False
                else:
                    if uptrend:
                        if price >= current_price + brick_size:
                            while price >= current_price + brick_size:
                                current_price += brick_size
                                bricks.append({
                                    'date': row['date'],
                                    'open': current_price - brick_size,
                                    'high': current_price,
                                    'low': current_price - brick_size,
                                    'close': current_price,
                                    'volume': accumulated_volume,
                                    'uptrend': True,
                                    'brick_size': brick_size
                                })
                                accumulated_volume = 0
                                brick_size = current_price * self.brick_size_pct
                        elif price <= current_price - 2 * brick_size:
                            current_price -= 2 * brick_size
                            bricks.append({
                                'date': row['date'],
                                'open': current_price + brick_size,
                                'high': current_price + brick_size,
                                'low': current_price,
                                'close': current_price,
                                'volume': accumulated_volume,
                                'uptrend': False,
                                'brick_size': brick_size
                            })
                            accumulated_volume = 0
                            uptrend = False
                            brick_size = current_price * self.brick_size_pct
                            
                            while price <= current_price - brick_size:
                                current_price -= brick_size
                                bricks.append({
                                    'date': row['date'],
                                    'open': current_price + brick_size,
                                    'high': current_price + brick_size,
                                    'low': current_price,
                                    'close': current_price,
                                    'volume': accumulated_volume,
                                    'uptrend': False,
                                    'brick_size': brick_size
                                })
                                accumulated_volume = 0
                                brick_size = current_price * self.brick_size_pct
                                
                    else: # Downtrend
                        if price <= current_price - brick_size:
                            while price <= current_price - brick_size:
                                current_price -= brick_size
                                bricks.append({
                                    'date': row['date'],
                                    'open': current_price + brick_size,
                                    'high': current_price + brick_size,
                                    'low': current_price,
                                    'close': current_price,
                                    'volume': accumulated_volume,
                                    'uptrend': False,
                                    'brick_size': brick_size
                                })
                                accumulated_volume = 0
                                brick_size = current_price * self.brick_size_pct
                        elif price >= current_price + 2 * brick_size:
                            current_price += 2 * brick_size
                            bricks.append({
                                'date': row['date'],
                                'open': current_price - brick_size,
                                'high': current_price,
                                'low': current_price - brick_size,
                                'close': current_price,
                                'volume': accumulated_volume,
                                'uptrend': True,
                                'brick_size': brick_size
                            })
                            accumulated_volume = 0
                            uptrend = True
                            brick_size = current_price * self.brick_size_pct
                            
                            while price >= current_price + brick_size:
                                current_price += brick_size
                                bricks.append({
                                    'date': row['date'],
                                    'open': current_price - brick_size,
                                    'high': current_price,
                                    'low': current_price - brick_size,
                                    'close': current_price,
                                    'volume': accumulated_volume,
                                    'uptrend': True,
                                    'brick_size': brick_size
                                })
                                accumulated_volume = 0
                                brick_size = current_price * self.brick_size_pct

        return pd.DataFrame(bricks)
