# Default Strategy Templates for the Stock Analysis Application

SMA_CROSSOVER = """import numpy as np
import pandas as pd

# SMA Crossover Strategy
# The variable 'df' is already available with columns: DATE, OPEN, HIGH, LOW, CLOSE, VOLUME

short_ma = df["CLOSE"].rolling(window=10).mean()
long_ma = df["CLOSE"].rolling(window=30).mean()

buy_signals = (short_ma > long_ma) & (short_ma.shift(1) <= long_ma.shift(1))
sell_signals = (short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))

buy_signals = buy_signals.values
sell_signals = sell_signals.values
"""

RSI_OVERSOLD = """import numpy as np
import pandas as pd

# RSI Oversold/Overbought Strategy

delta = df["CLOSE"].diff()
gain = delta.clip(lower=0).rolling(window=14).mean()
loss = (-delta.clip(upper=0)).rolling(window=14).mean()
rs = gain / loss.replace(0, np.nan)
rsi = 100 - (100 / (1 + rs))

buy_signals = (rsi < 30).values
sell_signals = (rsi > 70).values
"""

MACD_CROSSOVER = """import numpy as np
import pandas as pd

# MACD Crossover Strategy

exp1 = df["CLOSE"].ewm(span=12, adjust=False).mean()
exp2 = df["CLOSE"].ewm(span=26, adjust=False).mean()
macd = exp1 - exp2
signal = macd.ewm(span=9, adjust=False).mean()

buy_signals = (macd > signal) & (macd.shift(1) <= signal.shift(1))
sell_signals = (macd < signal) & (macd.shift(1) >= signal.shift(1))

buy_signals = buy_signals.values
sell_signals = sell_signals.values
"""

BOLLINGER_BREAKOUT = """import numpy as np
import pandas as pd

# Bollinger Bands Breakout Strategy

sma = df["CLOSE"].rolling(window=20).mean()
std = df["CLOSE"].rolling(window=20).std()
upper = sma + 2 * std
lower = sma - 2 * std

buy_signals = (df["CLOSE"] < lower).values
sell_signals = (df["CLOSE"] > upper).values
"""

DEFAULT_STRATEGIES = {
    "SMA Crossover": SMA_CROSSOVER,
    "RSI Oversold": RSI_OVERSOLD,
    "MACD Crossover": MACD_CROSSOVER,
    "Bollinger Breakout": BOLLINGER_BREAKOUT
}
