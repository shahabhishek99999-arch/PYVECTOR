"""
Stock Analysis Application
A local Streamlit app for stock data analysis, charting, technical indicators,
strategy creation, and backtesting using VectorBT.
"""

import json
import os
import traceback
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
import requests
import io
import matplotlib.pyplot as plt
import matplotlib.figure
import seaborn as sns
from plotly.subplots import make_subplots
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Stock Analysis Platform",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STRATEGIES_FILE = "strategies.json"
REQUIRED_COLUMNS = {"date", "open", "high", "low", "close", "volume"}

DEFAULT_STRATEGY_CODE = """\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8")

# df is provided by the app and already:
# - has columns: date, open, high, low, close, volume
# - is filtered to the selected timeframe (if any)
# - is sorted by date

df = df.copy()

# Simple moving average crossover example
short_win = 20
long_win = 50

df["ma_short"] = df["close"].rolling(short_win).mean()
df["ma_long"] = df["close"].rolling(long_win).mean()

df["signal"] = 0
df.loc[(df["ma_short"] > df["ma_long"]), "signal"] = 1
df.loc[(df["ma_short"] < df["ma_long"]), "signal"] = 0

df["position"] = df["signal"].shift(1).fillna(0)
df["ret"] = df["close"].pct_change()
df["strategy_ret"] = df["position"] * df["ret"]

df["buy_hold_equity"] = (1 + df["ret"]).cumprod()
df["strategy_equity"] = (1 + df["strategy_ret"]).cumprod()

stats = {
    "total_return_strategy": df["strategy_equity"].iloc[-1] - 1,
    "total_return_buy_hold": df["buy_hold_equity"].iloc[-1] - 1,
}

signals_df = df[["date", "signal", "position"]].copy()

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df["date"], df["buy_hold_equity"], label="Buy & Hold")
ax.plot(df["date"], df["strategy_equity"], label="Strategy")
ax.legend()
plt.tight_layout()
"""



# ---------------------------------------------------------------------------
# Data Persistence Helpers
# ---------------------------------------------------------------------------


def load_strategies() -> dict:
    """Load saved strategies from the local JSON file."""
    if os.path.exists(STRATEGIES_FILE):
        try:
            with open(STRATEGIES_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def save_strategy(name: str, code: str) -> None:
    """Save a named strategy to the local JSON file."""
    strategies = load_strategies()
    strategies[name] = code
    with open(STRATEGIES_FILE, "w") as f:
        json.dump(strategies, f, indent=2)


def delete_strategy(name: str) -> None:
    """Delete a named strategy from the local JSON file."""
    strategies = load_strategies()
    if name in strategies:
        del strategies[name]
        with open(STRATEGIES_FILE, "w") as f:
            json.dump(strategies, f, indent=2)


# ---------------------------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------------------------


def detect_file_format(filepath_or_name):
    """Auto-detect file format from extension."""
    if filepath_or_name is None:
        return None
    name = str(filepath_or_name).lower()
    if name.endswith('.csv'): return 'csv'
    if name.endswith(('.xlsx', '.xls')): return 'excel'
    if name.endswith('.json'): return 'json'
    if name.endswith('.parquet'): return 'parquet'
    if name.endswith(('.hdf', '.h5')): return 'hdf5'
    if name.endswith('.feather'): return 'feather'
    if name.endswith(('.pkl', '.pickle')): return 'pickle'
    if name.endswith('.txt'): return 'txt'
    return 'unknown'

def normalize_columns(df):
    """Map various column names to standard OHLCV format (lowercase)."""
    original_columns = list(df.columns)
    df.columns = [str(c).strip().lower().replace(' ', '_').replace('-', '_') for c in df.columns]

    mapped_columns = {}
    for c in df.columns:
        if c in {"date", "open", "high", "low", "close", "volume"}:
            continue
        if c in ["date", "datetime", "timestamp", "time", "unnamed:_0"]:
            mapped_columns[c] = "date"
        elif c in ["open", "open_price", "ask"]:
            mapped_columns[c] = "open"
        elif c in ["high", "high_price", "max"]:
            mapped_columns[c] = "high"
        elif c in ["low", "low_price", "min"]:
            mapped_columns[c] = "low"
        elif c in ["close", "close_price", "last", "price"]:
            mapped_columns[c] = "close"
        elif c in ["volume", "vol", "trade_volume"]:
            mapped_columns[c] = "volume"

    for old_col, new_col in mapped_columns.items():
        if new_col not in df.columns:
            df.rename(columns={old_col: new_col}, inplace=True)

    # If date column found, set as datetime with robust parsing
    if "date" in df.columns:
        # Store original date values for diagnostics
        original_dates = df["date"].copy()
        # Try DD-MM-YYYY format first (common in many regions)
        try:
            df["date"] = pd.to_datetime(df["date"], format='%d-%m-%Y', errors='raise')
        except (ValueError, TypeError):
            # Fall back to ISO format (YYYY-MM-DD)
            try:
                df["date"] = pd.to_datetime(df["date"], format='%Y-%m-%d', errors='raise')
            except (ValueError, TypeError):
                # Fall back to MM-DD-YYYY format (US format)
                try:
                    df["date"] = pd.to_datetime(df["date"], format='%m-%d-%Y', errors='raise')
                except (ValueError, TypeError):
                    # Last resort: let pandas infer (but this is risky)
                    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    else:
        # Try to use first column if no date found
        first_col = df.columns[0]
        try:
            df["date"] = pd.to_datetime(df[first_col])
        except Exception:
            pass

    if "volume" not in df.columns:
        df["volume"] = 0

    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Could not find required columns or variations of: {', '.join(missing)}. "
                         f"Your file has: {', '.join(original_columns)}")

    df = df.dropna(subset=["date", "open", "high", "low", "close"]).copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])

    # Enforce sorting and deduplication BEFORE validation
    df = (
        df.sort_values('date')
          .drop_duplicates(subset='date')
          .reset_index(drop=True)
    )

    # DIAGNOSTIC LOGGING
    print("=" * 80)
    print("NORMALIZE_COLUMNS DIAGNOSTICS")
    print("=" * 80)
    print(f"Original columns: {original_columns}")
    print(f"DataFrame shape after initial processing: {df.shape}")
    print(f"DataFrame dtypes:\n{df.dtypes}")
    print(f"First 5 rows:\n{df.head()}")
    print(f"Date column dtype: {df['date'].dtype}")
    print(f"Duplicate dates count: {df['date'].duplicated().sum()}")
    print(f"Unique dates count: {df['date'].nunique()}")
    print(f"Is monotonic increasing: {df['date'].is_monotonic_increasing}")
    print(f"Is monotonic decreasing: {df['date'].is_monotonic_decreasing}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"First 5 dates: {df['date'].head().tolist()}")
    print(f"Last 5 dates: {df['date'].tail().tolist()}")
    print("=" * 80)

    # VALIDATION ASSERTIONS (AFTER sorting/deduplication)
    assert pd.api.types.is_datetime64_any_dtype(df['date']), "Date column must be datetime64"
    assert df['date'].duplicated().sum() == 0, f"Duplicate dates found: {df['date'].duplicated().sum()}"
    assert df['date'].is_monotonic_increasing, "Dates must be sorted in ascending order"

    print(f"Final shape after sorting/deduplication: {df.shape}")
    print("=" * 80)

    return df

def fetch_from_yfinance(symbol, start_date, end_date, interval='1d'):
    """Download data from Yahoo Finance"""
    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start_date, end=end_date, interval=interval)
    if df.empty:
        raise ValueError(f"No data found for {symbol} on Yahoo Finance")
    df.reset_index(inplace=True)
    return normalize_columns(df)

def fetch_from_alpha_vantage(symbol, api_key, interval='daily'):
    """Download data from Alpha Vantage API"""
    if interval == 'daily':
        url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={symbol}&apikey={api_key}&datatype=csv'
    else:
        url = f'https://www.alphavantage.co/query?function=TIME_SERIES_INTRADAY&symbol={symbol}&interval={interval}&apikey={api_key}&datatype=csv'
    
    res = requests.get(url)
    if res.status_code != 200 or 'Error' in res.text:
        raise ValueError(f"Error fetching from Alpha Vantage: {res.text[:100]}")
    
    df = pd.read_csv(io.StringIO(res.text))
    return normalize_columns(df)

def fetch_from_kite(symbol, from_date, to_date, api_key=None):
    """Download data from Kite Connect API"""
    raise NotImplementedError("Kite Connect requires active session token integration")

def load_data_from_any_source(file=None, filepath=None, url=None, 
                               symbol=None, source=None, api_key=None,
                               start_date=None, end_date=None, interval='1d') -> Optional[pd.DataFrame]:
    """Universal data loader that handles all formats and sources"""
    df = None
    try:
        if source == 'yfinance':
            df = fetch_from_yfinance(symbol, start_date, end_date, interval)
        elif source == 'alpha_vantage':
            df = fetch_from_alpha_vantage(symbol, api_key, interval)
        elif source == 'kite':
            df = fetch_from_kite(symbol, start_date, end_date, api_key)
        elif file is not None:
            fmt = detect_file_format(file.name)
            if fmt == 'csv' or fmt == 'unknown': df = pd.read_csv(file)
            elif fmt == 'excel': df = pd.read_excel(file)
            elif fmt == 'json': df = pd.read_json(file)
            elif fmt == 'parquet': df = pd.read_parquet(file)
            elif fmt == 'hdf5': df = pd.read_hdf(file)
            elif fmt == 'feather': df = pd.read_feather(file)
            elif fmt == 'pickle': df = pd.read_pickle(file)
            elif fmt == 'txt': df = pd.read_csv(file, sep='\t')
        elif filepath is not None:
            fmt = detect_file_format(filepath)
            if fmt == 'csv' or fmt == 'unknown': df = pd.read_csv(filepath)
            elif fmt == 'excel': df = pd.read_excel(filepath)
            elif fmt == 'json': df = pd.read_json(filepath)
            elif fmt == 'parquet': df = pd.read_parquet(filepath)
            elif fmt == 'hdf5': df = pd.read_hdf(filepath)
            elif fmt == 'feather': df = pd.read_feather(filepath)
            elif fmt == 'pickle': df = pd.read_pickle(filepath)
            elif fmt == 'txt': df = pd.read_csv(filepath, sep='\t')
        elif url is not None:
            fmt = detect_file_format(url)
            res = requests.get(url)
            res.raise_for_status()
            content = io.BytesIO(res.content)
            if fmt == 'csv' or fmt == 'unknown': df = pd.read_csv(content)
            elif fmt == 'excel': df = pd.read_excel(content)
            elif fmt == 'json': df = pd.read_json(content)
            elif fmt == 'parquet': df = pd.read_parquet(content)
            else: df = pd.read_csv(content)
                
        if df is None or df.empty:
            raise ValueError("No data loaded")
                
        if source not in ['yfinance', 'alpha_vantage', 'kite']:
            return normalize_columns(df)
        return df
            
    except Exception as exc:
        st.error(f"Error loading data: {exc}")
        return None


def _prepare_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        pass
    else:
        date_col = "date" if "date" in df.columns else df.columns[0]
        # Try DD-MM-YYYY format first (common in many regions)
        try:
            df["date"] = pd.to_datetime(df[date_col], format='%d-%m-%Y', errors='raise')
        except (ValueError, TypeError):
            # Fall back to ISO format (YYYY-MM-DD)
            try:
                df["date"] = pd.to_datetime(df[date_col], format='%Y-%m-%d', errors='raise')
            except (ValueError, TypeError):
                # Fall back to MM-DD-YYYY format (US format)
                try:
                    df["date"] = pd.to_datetime(df[date_col], format='%m-%d-%Y', errors='raise')
                except (ValueError, TypeError):
                    # Last resort: let pandas infer
                    df["date"] = pd.to_datetime(df[date_col])

    # Enforce sorting and deduplication BEFORE validation
    df = (
        df.sort_values('date')
          .drop_duplicates(subset='date')
          .reset_index(drop=True)
    )

    # DIAGNOSTIC LOGGING
    print("=" * 80)
    print("_PREPARE_DF DIAGNOSTICS")
    print("=" * 80)
    print(f"DataFrame shape: {df.shape}")
    print(f"DataFrame dtypes:\n{df.dtypes}")
    print(f"First 5 rows:\n{df.head()}")
    print(f"Date column dtype: {df['date'].dtype}")
    print(f"Duplicate dates count: {df['date'].duplicated().sum()}")
    print(f"Unique dates count: {df['date'].nunique()}")
    print(f"Is monotonic increasing: {df['date'].is_monotonic_increasing}")
    print(f"Is monotonic decreasing: {df['date'].is_monotonic_decreasing}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"First 5 dates: {df['date'].head().tolist()}")
    print(f"Last 5 dates: {df['date'].tail().tolist()}")
    print("=" * 80)

    # VALIDATION ASSERTIONS (AFTER sorting/deduplication)
    assert pd.api.types.is_datetime64_any_dtype(df['date']), "Date column must be datetime64"
    assert df['date'].duplicated().sum() == 0, f"Duplicate dates found: {df['date'].duplicated().sum()}"
    assert df['date'].is_monotonic_increasing, "Dates must be sorted in ascending order"

    print(f"Final shape after sorting/deduplication: {df.shape}")
    print("=" * 80)

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {missing} in df columns {df.columns.tolist()}")

    return df


def get_date_series(df: pd.DataFrame):
    """
    Robust helper function to get the date series from a DataFrame.
    Handles:
    - DatetimeIndex (returns df.index)
    - Various date column names (case-insensitive): date, datetime, timestamp, time
    """
    # Check if DataFrame has a DatetimeIndex
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index
    
    # Check for common date column names (case-insensitive)
    date_col_candidates = ["date", "datetime", "timestamp", "time"]
    for col in df.columns:
        if col.lower() in date_col_candidates:
            return df[col]
    
    # Fallback: try to use first column if it looks like a date
    first_col = df.columns[0]
    try:
        pd.to_datetime(df[first_col].iloc[0])
        return df[first_col]
    except Exception:
        pass
    
    # Last resort: return index (may fail if not datetime)
    return df.index


def _is_safe_code(code: str) -> Tuple[bool, str]:
    blocked_patterns = [
        "import os", "import sys", "subprocess", "shutil", "open(", "eval(", "exec(", 
        "os.system", "os.popen", "builtins", "socket", "urllib", "requests"
    ]
    for pattern in blocked_patterns:
        if pattern in code:
            return False, f"Blocked keyword '{pattern}' found in strategy code. Direct OS, file, and network operations are restricted for security reasons."
    return True, ""


def generate_sample_csv() -> str:
    """Generate a sample stock CSV string for testing purposes."""
    np.random.seed(42)
    dates = pd.date_range(start="2020-01-01", periods=500, freq="B")
    close = 100.0
    rows = []
    for date in dates:
        change = np.random.normal(0, 1.5)
        open_ = close * (1 + np.random.normal(0, 0.003))
        close = max(open_ * (1 + change / 100), 1)
        high = max(open_, close) * (1 + abs(np.random.normal(0, 0.005)))
        low = min(open_, close) * (1 - abs(np.random.normal(0, 0.005)))
        volume = int(np.random.randint(500_000, 5_000_000))
        rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "open": round(open_, 4),
                "high": round(high, 4),
                "low": round(low, 4),
                "close": round(close, 4),
                "volume": volume,
            }
        )
    return pd.DataFrame(rows).to_csv(index=False)


# ---------------------------------------------------------------------------
# Indicator Calculation Helpers
# ---------------------------------------------------------------------------


def calc_sma(series: pd.Series, period: int) -> pd.Series:
    """Calculate Simple Moving Average."""
    return series.rolling(window=period).mean()


def calc_ema(series: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Relative Strength Index."""
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate MACD line, signal line, and histogram."""
    ema_fast = calc_ema(series, fast)
    ema_slow = calc_ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = calc_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def calc_bollinger_bands(
    series: pd.Series, period: int = 20, std_dev: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate Bollinger Bands (upper, middle, lower)."""
    middle = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    return upper, middle, lower


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average True Range."""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def calc_stochastic(
    df: pd.DataFrame, k_period: int = 14, d_period: int = 3
) -> Tuple[pd.Series, pd.Series]:
    """Calculate Stochastic Oscillator %K and %D."""
    low_min = df["low"].rolling(window=k_period).min()
    high_max = df["high"].rolling(window=k_period).max()
    k = 100 * (df["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d = k.rolling(window=d_period).mean()
    return k, d


def calc_vwap(df: pd.DataFrame) -> pd.Series:
    """Calculate Volume Weighted Average Price (daily reset not applicable; running VWAP)."""
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    cumulative_tp_vol = (typical_price * df["volume"]).cumsum()
    cumulative_vol = df["volume"].cumsum()
    return cumulative_tp_vol / cumulative_vol


def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average Directional Index."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0
    mask = plus_dm < minus_dm
    plus_dm[mask] = 0
    mask2 = minus_dm < plus_dm
    minus_dm[mask2] = 0

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=period).mean()
    plus_di = 100 * plus_dm.rolling(window=period).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.rolling(window=period).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.rolling(window=period).mean()
    return adx


# ---------------------------------------------------------------------------
# Chart Builder
# ---------------------------------------------------------------------------


def build_candlestick_chart(df: pd.DataFrame, title: str = "Price Chart") -> go.Figure:
    """Build a basic interactive candlestick chart."""
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=get_date_series(df),
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                name="OHLC",
                increasing_line_color="#000000",
                decreasing_line_color="#888888",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        height=500,
        template="simple_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Page 1: Data Upload & Overview
# ---------------------------------------------------------------------------


def page_data_overview():
    """Render the Data Upload and Overview page."""
    st.header("Data Ingestion & Overview")
    
    if "datasets" not in st.session_state:
        st.session_state["datasets"] = {}
        
    if "df" in st.session_state and st.session_state["df"] is not None:
        if "default_stock" not in st.session_state["datasets"]:
            st.session_state["datasets"]["default_stock"] = st.session_state["df"]
            
    # Data Loading Section
    st.subheader("Load Data")
    tab1, tab2, tab3, tab4 = st.tabs(["Upload File", "Enter File Path", "Download from URL", "Download from Stock API"])
    
    with tab1:
        st.markdown("**Upload CSV, Excel, JSON, Parquet, HDF5, Feather, Pickle, or TXT file.**")
        uploaded_files = st.file_uploader(
            "Upload stock data", 
            accept_multiple_files=True,
            type=["csv", "xlsx", "xls", "json", "parquet", "hdf", "h5", "feather", "pkl", "pickle", "txt"]
        )
        if uploaded_files:
            for uf in uploaded_files:
                if st.button(f"Load {uf.name}"):
                    try:
                        loaded = load_data_from_any_source(file=uf)
                        if loaded is not None:
                            st.session_state["datasets"][uf.name.split('.')[0]] = loaded
                            st.success(f"Successfully loaded {uf.name}!")
                    except Exception as e:
                        st.error(f"Error loading {uf.name}: {e}")
                        
    with tab2:
        local_path = st.text_input("Enter local file path")
        path_name = st.text_input("Assign a name for this stock (e.g. AAPL)", key="path_name")
        if st.button("Load from Path"):
            if os.path.exists(local_path):
                try:
                    loaded = load_data_from_any_source(filepath=local_path)
                    if loaded is not None:
                        name = path_name if path_name else os.path.basename(local_path).split('.')[0]
                        st.session_state["datasets"][name] = loaded
                        st.success(f"Successfully loaded {name} from path!")
                except Exception as e:
                    st.error(f"Error loading from path: {e}")
            else:
                st.error("File not found! Check the path and try again.")
                
    with tab3:
        url_input = st.text_input("Enter URL (HTTP/HTTPS) to data file")
        url_name = st.text_input("Assign a name for this stock", key="url_name")
        if st.button("Load from URL"):
            if url_input:
                try:
                    loaded = load_data_from_any_source(url=url_input)
                    if loaded is not None:
                        name = url_name if url_name else "URL_Data"
                        st.session_state["datasets"][name] = loaded
                        st.success(f"Successfully loaded {name} from URL!")
                except Exception as e:
                    st.error(f"Error loading from URL: {e}")
                    
    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            api_source = st.selectbox("API Source", ["Yahoo Finance", "Alpha Vantage", "Kite Connect"])
            api_symbol = st.text_input("Stock Symbol (e.g. AAPL, RELIANCE.NS)")
        with col2:
            start_d = st.date_input("Start Date", pd.to_datetime("2023-01-01"))
            end_d = st.date_input("End Date", pd.to_datetime("today"))
            interval_sel = st.selectbox("Interval", ["1m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"], index=5)
            
        api_key_input = ""
        if api_source in ["Alpha Vantage", "Kite Connect"]:
            api_key_input = st.text_input("API Key (Required)", type="password")
            
        if st.button("Download from API"):
            if not api_symbol:
                st.error("Please enter a stock symbol")
            else:
                try:
                    source_key = 'yfinance' if api_source == 'Yahoo Finance' else ('alpha_vantage' if api_source == 'Alpha Vantage' else 'kite')
                    loaded = load_data_from_any_source(
                        symbol=api_symbol,
                        source=source_key,
                        start_date=start_d.strftime("%Y-%m-%d"),
                        end_date=end_d.strftime("%Y-%m-%d"),
                        interval=interval_sel,
                        api_key=api_key_input
                    )
                    if loaded is not None:
                        st.session_state["datasets"][api_symbol] = loaded
                        st.success(f"Successfully loaded {api_symbol} from {api_source}!")
                except Exception as e:
                    st.error(f"Error loading from API: {e}")
                    if api_source == 'Kite Connect':
                        st.info("Note: Kite Connect requires a valid session token flow which is complex for a generic loader without a web app callback setup.")

    st.markdown("---")
    
    if not st.session_state["datasets"]:
        st.info("Please load at least one dataset to begin analysis.")
        return
        
    st.subheader("Data Cleaning & Inspection")
    selected_ds = st.selectbox("Select Active Stock to Inspect", list(st.session_state["datasets"].keys()))
    df = st.session_state["datasets"][selected_ds]
    
    # Store legacy df for backward compatibility temporarily
    st.session_state["df"] = df
    
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    col_stat1.metric("Start Date", str(df["date"].min().date()))
    col_stat2.metric("End Date", str(df["date"].max().date()))
    col_stat3.metric("Total Rows", f"{len(df):,}")
    col_stat4.metric("Columns", f"{len(df.columns)}")
    
    st.write("**Data Preview (First 10 Rows)**")
    st.dataframe(df.head(10), use_container_width=True)
    
    with st.expander("Data Types & Missing Values"):
        info_df = pd.DataFrame({
            "Data Type": df.dtypes,
            "Missing Values": df.isnull().sum(),
            "% Missing": (df.isnull().sum() / len(df) * 100).round(2)
        })
        st.dataframe(info_df, use_container_width=True)
        
    with st.expander("Data Cleaning Options"):
        clean_ffill = st.checkbox("Fill missing values with forward fill")
        clean_drop_dup = st.checkbox("Remove duplicate dates")
        clean_sort = st.checkbox("Sort by date ascending", value=True)
        
        if st.button("Apply cleaning operations"):
            cleaned = df.copy()
            if clean_drop_dup:
                cleaned = cleaned.drop_duplicates(subset=["date"])
            if clean_sort:
                cleaned = cleaned.sort_values("date")
            if clean_ffill:
                cleaned = cleaned.ffill()
            st.session_state["datasets"][selected_ds] = cleaned
            st.session_state["df"] = cleaned
            st.success("Cleaning operations applied!")
            st.rerun()
            
    with st.expander("Export Data"):
        export_fmt = st.selectbox("Export Format", ["CSV", "Excel", "Parquet", "JSON"])
        
        @st.cache_data
        def convert_df(df_to_export, fmt):
            if fmt == "CSV":
                return df_to_export.to_csv(index=False).encode('utf-8')
            elif fmt == "Excel":
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    df_to_export.to_excel(writer, index=False)
                return output.getvalue()
            elif fmt == "Parquet":
                output = io.BytesIO()
                df_to_export.to_parquet(output, index=False)
                return output.getvalue()
            elif fmt == "JSON":
                return df_to_export.to_json(orient="records").encode('utf-8')
                
        export_data = convert_df(df, export_fmt)
        mime_types = {
            "CSV": "text/csv",
            "Excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "Parquet": "application/octet-stream",
            "JSON": "application/json"
        }
        exts = {"CSV": ".csv", "Excel": ".xlsx", "Parquet": ".parquet", "JSON": ".json"}
        
        st.download_button(
            label=f"Download as {export_fmt}",
            data=export_data,
            file_name=f"{selected_ds}_cleaned{exts[export_fmt]}",
            mime=mime_types[export_fmt]
        )


# ---------------------------------------------------------------------------
# Page 2: Chart with Technical Indicators
# ---------------------------------------------------------------------------


def page_indicators():
    """Render the Chart with Technical Indicators page."""
    st.header("Chart with Technical Indicators")

    if "df" not in st.session_state:
        st.warning("No data loaded. Please upload a CSV file on the Data Upload page.")
        return

    df = st.session_state["df"].copy()

    st.sidebar.markdown("---")
    st.sidebar.subheader("Indicators")

    # Collect indicator selections
    indicators_added = {}

    with st.sidebar.expander("Moving Averages"):
        show_sma = st.checkbox("SMA", value=False)
        if show_sma:
            sma_period = st.number_input("SMA Period", min_value=2, max_value=500, value=20, key="sma_period")
            indicators_added["SMA"] = {"period": int(sma_period)}

        show_ema = st.checkbox("EMA", value=False)
        if show_ema:
            ema_period = st.number_input("EMA Period", min_value=2, max_value=500, value=20, key="ema_period")
            indicators_added["EMA"] = {"period": int(ema_period)}

    with st.sidebar.expander("Bollinger Bands"):
        show_bb = st.checkbox("Bollinger Bands", value=False)
        if show_bb:
            bb_period = st.number_input("BB Period", min_value=2, max_value=200, value=20, key="bb_period")
            bb_std = st.number_input("BB Std Dev", min_value=0.5, max_value=5.0, value=2.0, step=0.1, key="bb_std")
            indicators_added["BB"] = {"period": int(bb_period), "std": float(bb_std)}

    with st.sidebar.expander("VWAP"):
        show_vwap = st.checkbox("VWAP", value=False)
        if show_vwap:
            indicators_added["VWAP"] = {}

    with st.sidebar.expander("RSI"):
        show_rsi = st.checkbox("RSI", value=False)
        if show_rsi:
            rsi_period = st.number_input("RSI Period", min_value=2, max_value=100, value=14, key="rsi_period")
            indicators_added["RSI"] = {"period": int(rsi_period)}

    with st.sidebar.expander("MACD"):
        show_macd = st.checkbox("MACD", value=False)
        if show_macd:
            macd_fast = st.number_input("Fast Period", min_value=2, max_value=100, value=12, key="macd_fast")
            macd_slow = st.number_input("Slow Period", min_value=2, max_value=200, value=26, key="macd_slow")
            macd_signal = st.number_input("Signal Period", min_value=2, max_value=50, value=9, key="macd_signal")
            indicators_added["MACD"] = {
                "fast": int(macd_fast),
                "slow": int(macd_slow),
                "signal": int(macd_signal),
            }

    with st.sidebar.expander("ATR"):
        show_atr = st.checkbox("ATR", value=False)
        if show_atr:
            atr_period = st.number_input("ATR Period", min_value=2, max_value=100, value=14, key="atr_period")
            indicators_added["ATR"] = {"period": int(atr_period)}

    with st.sidebar.expander("Stochastic"):
        show_stoch = st.checkbox("Stochastic Oscillator", value=False)
        if show_stoch:
            stoch_k = st.number_input("K Period", min_value=2, max_value=100, value=14, key="stoch_k")
            stoch_d = st.number_input("D Period", min_value=2, max_value=50, value=3, key="stoch_d")
            indicators_added["STOCH"] = {"k": int(stoch_k), "d": int(stoch_d)}

    with st.sidebar.expander("ADX"):
        show_adx = st.checkbox("ADX", value=False)
        if show_adx:
            adx_period = st.number_input("ADX Period", min_value=2, max_value=100, value=14, key="adx_period")
            indicators_added["ADX"] = {"period": int(adx_period)}

    # Build subplot layout
    # Determine how many subplots are needed
    oscillators = [k for k in indicators_added if k in ("RSI", "MACD", "ATR", "STOCH", "ADX")]
    num_subplots = 1 + len(oscillators)

    subplot_specs = [[{"secondary_y": False}]] * num_subplots
    subplot_heights = [0.55] + [0.45 / max(len(oscillators), 1)] * len(oscillators)
    if not oscillators:
        subplot_heights = [1.0]

    fig = make_subplots(
        rows=num_subplots,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=subplot_heights,
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=get_date_series(df),
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="OHLC",
            increasing_line_color="#000000",
            decreasing_line_color="#888888",
            showlegend=True,
        ),
        row=1,
        col=1,
    )

    # Latest indicator values for the table
    latest_values = {}

    # Overlay indicators on main chart
    if "SMA" in indicators_added:
        sma = calc_sma(df["close"], indicators_added["SMA"]["period"])
        fig.add_trace(
            go.Scatter(x=get_date_series(df), y=sma, name=f"SMA({indicators_added['SMA']['period']})", line=dict(width=1.5)),
            row=1,
            col=1,
        )
        latest_values[f"SMA({indicators_added['SMA']['period']})"] = round(sma.dropna().iloc[-1], 4) if not sma.dropna().empty else "N/A"

    if "EMA" in indicators_added:
        ema = calc_ema(df["close"], indicators_added["EMA"]["period"])
        fig.add_trace(
            go.Scatter(x=get_date_series(df), y=ema, name=f"EMA({indicators_added['EMA']['period']})", line=dict(width=1.5)),
            row=1,
            col=1,
        )
        latest_values[f"EMA({indicators_added['EMA']['period']})"] = round(ema.dropna().iloc[-1], 4) if not ema.dropna().empty else "N/A"

    if "BB" in indicators_added:
        bb_upper, bb_mid, bb_lower = calc_bollinger_bands(
            df["close"],
            indicators_added["BB"]["period"],
            indicators_added["BB"]["std"],
        )
        fig.add_trace(go.Scatter(x=get_date_series(df), y=bb_upper, name="BB Upper", line=dict(dash="dash", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=get_date_series(df), y=bb_mid, name="BB Mid", line=dict(dash="dot", width=1)), row=1, col=1)
        fig.add_trace(
            go.Scatter(
                x=get_date_series(df),
                y=bb_lower,
                name="BB Lower",
                line=dict(dash="dash", width=1),
                fill="tonexty",
                fillcolor="rgba(100,100,200,0.05)",
            ),
            row=1,
            col=1,
        )
        latest_values["BB Upper"] = round(bb_upper.dropna().iloc[-1], 4) if not bb_upper.dropna().empty else "N/A"
        latest_values["BB Lower"] = round(bb_lower.dropna().iloc[-1], 4) if not bb_lower.dropna().empty else "N/A"

    if "VWAP" in indicators_added:
        vwap = calc_vwap(df)
        fig.add_trace(
            go.Scatter(x=get_date_series(df), y=vwap, name="VWAP", line=dict(width=1.5, color="#666666")),
            row=1,
            col=1,
        )
        latest_values["VWAP"] = round(vwap.dropna().iloc[-1], 4) if not vwap.dropna().empty else "N/A"

    # Oscillators in subplots
    osc_row = 2
    for osc_name in oscillators:
        if osc_name == "RSI":
            rsi = calc_rsi(df["close"], indicators_added["RSI"]["period"])
            fig.add_trace(
                go.Scatter(x=get_date_series(df), y=rsi, name=f"RSI({indicators_added['RSI']['period']})", line=dict(color="#333333")),
                row=osc_row,
                col=1,
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=osc_row, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=osc_row, col=1)
            latest_values[f"RSI({indicators_added['RSI']['period']})"] = round(rsi.dropna().iloc[-1], 2) if not rsi.dropna().empty else "N/A"

        elif osc_name == "MACD":
            cfg = indicators_added["MACD"]
            macd_line, signal_line, histogram = calc_macd(df["close"], cfg["fast"], cfg["slow"], cfg["signal"])
            fig.add_trace(
                go.Scatter(x=get_date_series(df), y=macd_line, name="MACD", line=dict(color="#000000")),
                row=osc_row,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=get_date_series(df), y=signal_line, name="Signal", line=dict(color="#999999")),
                row=osc_row,
                col=1,
            )
            colors = ["#000000" if v >= 0 else "#888888" for v in histogram.fillna(0)]
            fig.add_trace(
                go.Bar(x=get_date_series(df), y=histogram, name="Histogram", marker_color=colors),
                row=osc_row,
                col=1,
            )
            latest_values["MACD"] = round(macd_line.dropna().iloc[-1], 4) if not macd_line.dropna().empty else "N/A"
            latest_values["Signal"] = round(signal_line.dropna().iloc[-1], 4) if not signal_line.dropna().empty else "N/A"

        elif osc_name == "ATR":
            atr = calc_atr(df, indicators_added["ATR"]["period"])
            fig.add_trace(
                go.Scatter(x=get_date_series(df), y=atr, name=f"ATR({indicators_added['ATR']['period']})", line=dict(color="#555555")),
                row=osc_row,
                col=1,
            )
            latest_values[f"ATR({indicators_added['ATR']['period']})"] = round(atr.dropna().iloc[-1], 4) if not atr.dropna().empty else "N/A"

        elif osc_name == "STOCH":
            cfg = indicators_added["STOCH"]
            stoch_k_vals, stoch_d_vals = calc_stochastic(df, cfg["k"], cfg["d"])
            fig.add_trace(
                go.Scatter(x=get_date_series(df), y=stoch_k_vals, name=f"Stoch %K", line=dict(color="#222222")),
                row=osc_row,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=get_date_series(df), y=stoch_d_vals, name=f"Stoch %D", line=dict(color="#777777")),
                row=osc_row,
                col=1,
            )
            fig.add_hline(y=80, line_dash="dash", line_color="red", row=osc_row, col=1)
            fig.add_hline(y=20, line_dash="dash", line_color="green", row=osc_row, col=1)
            latest_values["Stoch %K"] = round(stoch_k_vals.dropna().iloc[-1], 2) if not stoch_k_vals.dropna().empty else "N/A"

        elif osc_name == "ADX":
            adx = calc_adx(df, indicators_added["ADX"]["period"])
            fig.add_trace(
                go.Scatter(x=get_date_series(df), y=adx, name=f"ADX({indicators_added['ADX']['period']})", line=dict(color="#444444")),
                row=osc_row,
                col=1,
            )
            latest_values[f"ADX({indicators_added['ADX']['period']})"] = round(adx.dropna().iloc[-1], 2) if not adx.dropna().empty else "N/A"

        osc_row += 1

    fig.update_layout(
        height=200 + 400 * num_subplots,
        xaxis_rangeslider_visible=False,
        template="simple_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )

    st.plotly_chart(fig, use_container_width=True)

    # Export chart
    col_exp, _ = st.columns([1, 3])
    with col_exp:
        chart_bytes = fig.to_image(format="png", width=1400, height=800) if False else None  # requires kaleido

    # Latest values table
    if latest_values:
        st.subheader("Latest Indicator Values")
        lv_df = pd.DataFrame(
            {"Indicator": list(latest_values.keys()), "Latest Value": list(latest_values.values())}
        )
        st.dataframe(lv_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 3: Strategy Editor & Backtest
# ---------------------------------------------------------------------------


def page_strategy_editor():
    """Render the Strategy Editor and Backtesting page."""
    st.header("Strategy Editor and Backtest")

    if "df" not in st.session_state:
        st.warning("No data loaded. Please upload a CSV file on the Data Upload page.")
        return

    df = st.session_state["df"].copy()

    try:
        from streamlit_ace import st_ace
        ace_available = True
    except ImportError:
        ace_available = False

    strategy_name = st.text_input("Strategy Name", value="My Strategy")

    st.subheader("Strategy Code")
    st.info(
        "- `df` is already provided: it has columns `date`, `open`, `high`, `low`, `close`, `volume`\n"
        "- Just write Python using `df`.\n"
        "- If you set `signals_df`, `stats`, or `fig`, the app will show them."
    )

    if ace_available:
        code = st_ace(
            value=st.session_state.get("strategy_code", DEFAULT_STRATEGY_CODE),
            language="python",
            theme="monokai",
            height=350,
            key="strategy_editor",
            auto_update=True,
            font_size=14,
        )
    else:
        code = st.text_area(
            "Strategy Code",
            value=st.session_state.get("strategy_code", DEFAULT_STRATEGY_CODE),
            height=350,
            key="strategy_editor_textarea",
        )

    st.session_state["strategy_code"] = code

    # Timeframe selection
    st.subheader("Timeframe Selection")
    col_date1, col_date2, col_date3 = st.columns(3)
    
    with col_date1:
        start_date = st.date_input("Start Date", value=None, key="start_date")
    with col_date2:
        end_date = st.date_input("End Date", value=None, key="end_date")
    with col_date3:
        timeframe_preset = st.selectbox(
            "Quick Preset",
            ["Custom", "1 Year", "3 Years", "5 Years", "Max"],
            key="timeframe_preset"
        )
    
    # Handle preset selection
    if timeframe_preset != "Custom":
        if "df" in st.session_state and not st.session_state["df"].empty:
            df_temp = st.session_state["df"].copy()
            df_temp.columns = [c.strip().lower() for c in df_temp.columns]
            if "date" in df_temp.columns:
                try:
                    df_temp["date"] = pd.to_datetime(df_temp["date"])
                    max_date = df_temp["date"].max()
                    
                    if timeframe_preset == "1 Year":
                        start_date = max_date - pd.DateOffset(years=1)
                        end_date = None
                    elif timeframe_preset == "3 Years":
                        start_date = max_date - pd.DateOffset(years=3)
                        end_date = None
                    elif timeframe_preset == "5 Years":
                        start_date = max_date - pd.DateOffset(years=5)
                        end_date = None
                    elif timeframe_preset == "Max":
                        start_date = None
                        end_date = None
                except Exception:
                    pass
    
    # Show available date range
    if "df" in st.session_state and not st.session_state["df"].empty:
        df_temp = st.session_state["df"].copy()
        df_temp.columns = [c.strip().lower() for c in df_temp.columns]
        if "date" in df_temp.columns:
            try:
                df_temp["date"] = pd.to_datetime(df_temp["date"])
                min_date = df_temp["date"].min()
                max_date = df_temp["date"].max()
                st.caption(f"Available data: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")
            except Exception:
                pass

    with st.expander("Example: Manual Execution with Custom Visuals"):
        st.markdown(
            "Use this template to run custom logic, output console logs, compute custom metrics in "
            "a `stats` dictionary, generate Matplotlib figures in a `figs` list, and download an enriched `df`."
        )
        st.code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

short_win = 50
long_win = 200

df['ma_short'] = df['CLOSE'].rolling(short_win).mean()
df['ma_long'] = df['CLOSE'].rolling(long_win).mean()

df['signal'] = 0
cross_up = (df['ma_short'] > df['ma_long']) & (df['ma_short'].shift(1) <= df['ma_long'].shift(1))
cross_down = (df['ma_short'] < df['ma_long']) & (df['ma_short'].shift(1) >= df['ma_long'].shift(1))
df.loc[cross_up, 'signal'] = 1
df.loc[cross_down, 'signal'] = 0
df['position'] = df['signal'].replace(to_replace=0, method='ffill').fillna(0)

df['ret'] = df['CLOSE'].pct_change()
df['strategy_ret'] = df['position'].shift(1) * df['ret']

df['buy_hold_equity'] = (1 + df['ret']).cumprod()
df['strategy_equity'] = (1 + df['strategy_ret']).cumprod()

def max_drawdown(equity_series):
    roll_max = equity_series.cummax()
    dd = equity_series / roll_max - 1
    return dd.min()

stats = {}
stats['total_return_strategy'] = df['strategy_equity'].iloc[-1] - 1
stats['total_return_buy_hold'] = df['buy_hold_equity'].iloc[-1] - 1
stats['ann_vol_strategy'] = df['strategy_ret'].std() * np.sqrt(252)
stats['ann_vol_buy_hold'] = df['ret'].std() * np.sqrt(252)
stats['max_dd_strategy'] = max_drawdown(df['strategy_equity'])
stats['max_dd_buy_hold'] = max_drawdown(df['buy_hold_equity'])

# A) Price with moving averages and buy/sell signals
fig1, ax = plt.subplots(figsize=(14, 6))
ax.plot(df.index, df['CLOSE'], label='Close', color='black', linewidth=1)
ax.plot(df.index, df['ma_short'], label=f'MA {short_win}', color='blue', linewidth=1)
ax.plot(df.index, df['ma_long'], label=f'MA {long_win}', color='orange', linewidth=1)
buy_points = df[cross_up]
sell_points = df[cross_down]
ax.scatter(buy_points.index, buy_points['CLOSE'], marker='^', color='green', s=50, label='Buy')
ax.scatter(sell_points.index, sell_points['CLOSE'], marker='v', color='red', s=50, label='Sell')
ax.set_title('Close Price with 50/200 MA Crossover Signals')
ax.set_xlabel('Date')
ax.set_ylabel('Price')
ax.legend()
plt.tight_layout()

# B) Equity curves: strategy vs buy & hold
fig2, ax = plt.subplots(figsize=(14, 6))
ax.plot(df.index, df['buy_hold_equity'], label='Buy & Hold', color='grey')
ax.plot(df.index, df['strategy_equity'], label='MA Crossover Strategy', color='purple')
ax.set_title('Equity Curves (Starting at 1.0)')
ax.set_xlabel('Date')
ax.set_ylabel('Equity')
ax.legend()
plt.tight_layout()

# C) Strategy drawdown
roll_max = df['strategy_equity'].cummax()
strategy_dd = df['strategy_equity'] / roll_max - 1
fig3, ax = plt.subplots(figsize=(14, 4))
ax.fill_between(df.index, strategy_dd, 0, color='red', alpha=0.4)
ax.set_title('Strategy Drawdown')
ax.set_xlabel('Date')
ax.set_ylabel('Drawdown')
plt.tight_layout()

# D) Distribution of daily strategy returns
fig4, ax = plt.subplots(figsize=(8, 4))
ax.hist(df['strategy_ret'].dropna(), bins=50, color='steelblue', edgecolor='k', alpha=0.7)
ax.set_title('Distribution of Daily Strategy Returns')
ax.set_xlabel('Daily return')
ax.set_ylabel('Frequency')
plt.tight_layout()

# Expose figures and stats to Streamlit
figs = [fig1, fig2, fig3, fig4]
""", language="python")

    col_save, col_backtest, col_manual, _ = st.columns([1.2, 1.2, 2.5, 3.1])

    with col_save:
        if st.button("Save Strategy"):
            if not strategy_name.strip():
                st.error("Please enter a strategy name.")
            elif not code.strip():
                st.error("Strategy code cannot be empty.")
            else:
                save_strategy(strategy_name.strip(), code)
                st.success(f"Strategy '{strategy_name}' saved.")

    with col_backtest:
        run_backtest = st.button("Run Backtest")

    with col_manual:
        run_manual = st.button("Run Code Manually (visual output)")

    st.markdown("---")
    st.subheader("Parameter Optimization")
    st.caption("Use placeholders like `{param1}` in your code. Example: `short_ma = df['CLOSE'].rolling(window={param1}).mean()`")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.write("Parameter 1 ({param1})")
        p1_min = st.number_input("Min##1", value=10)
        p1_max = st.number_input("Max##1", value=50)
        p1_step = st.number_input("Step##1", value=10)
    with col_p2:
        st.write("Parameter 2 ({param2})")
        p2_min = st.number_input("Min##2", value=50)
        p2_max = st.number_input("Max##2", value=200)
        p2_step = st.number_input("Step##2", value=50)
        
    run_opt = st.button("Run Grid Search Optimization")

    if run_backtest:
        clean_code = code.replace("{param1}", str(p1_min)).replace("{param2}", str(p2_min))
        start_date_str = start_date.strftime('%Y-%m-%d') if start_date else None
        end_date_str = end_date.strftime('%Y-%m-%d') if end_date else None
        _run_backtest(df, clean_code, start_date=start_date_str, end_date=end_date_str)

    if run_manual:
        clean_code = code.replace("{param1}", str(p1_min)).replace("{param2}", str(p2_min))
        start_date_str = start_date.strftime('%Y-%m-%d') if start_date else None
        end_date_str = end_date.strftime('%Y-%m-%d') if end_date else None
        _run_manual(df, clean_code, start_date=start_date_str, end_date=end_date_str)
        
    if run_opt:
        _run_optimization(df, code, p1_min, p1_max, p1_step, p2_min, p2_max, p2_step)


def _run_optimization(df, code, p1_min, p1_max, p1_step, p2_min, p2_max, p2_step):
    try:
        import vectorbt as vbt
    except ImportError:
        st.error("VectorBT is not installed.")
        return
        
    st.write("Running Grid Search...")
    results = []
    
    p1_range = list(range(int(p1_min), int(p1_max) + 1, int(p1_step)))
    p2_range = list(range(int(p2_min), int(p2_max) + 1, int(p2_step)))
    
    progress_bar = st.progress(0)
    total_iters = len(p1_range) * len(p2_range)
    current_iter = 0
    
    for p1 in p1_range:
        for p2 in p2_range:
            try:
                iter_code = code.replace("{param1}", str(p1)).replace("{param2}", str(p2))
                local_vars = {"df": df.copy(), "np": np, "pd": pd}
                exec(iter_code, {}, local_vars)
                
                buy_signals = np.asarray(local_vars.get("buy_signals"), dtype=bool)
                sell_signals = np.asarray(local_vars.get("sell_signals"), dtype=bool)
                
                portfolio = vbt.Portfolio.from_signals(
                    close=df["CLOSE"].values,
                    entries=buy_signals,
                    exits=sell_signals,
                    freq="1D",
                    init_cash=100_000,
                )
                
                ret = portfolio.total_return() * 100
                results.append({"param1": p1, "param2": p2, "return": ret})
            except Exception:
                pass
                
            current_iter += 1
            progress_bar.progress(current_iter / total_iters)
            
    if results:
        res_df = pd.DataFrame(results)
        pivot = res_df.pivot(index="param1", columns="param2", values="return")
        
        st.subheader("Optimization Heatmap (Total Return %)")
        fig = px.imshow(pivot, text_auto=".1f", color_continuous_scale="RdYlGn", 
                        labels=dict(x="Param 2", y="Param 1", color="Return (%)"),
                        template="simple_white")
        st.plotly_chart(fig, use_container_width=True)
        
        best = res_df.loc[res_df['return'].idxmax()]
        st.success(f"Best Parameters: Param1 = {best['param1']}, Param2 = {best['param2']} (Return: {best['return']:.2f}%)")
    else:
        st.error("Optimization failed. Ensure your code uses {param1} and {param2} and runs without errors.")


def _run_backtest(df: pd.DataFrame, code: str, start_date: Optional[str] = None, end_date: Optional[str] = None):
    """Execute strategy code and run VectorBT backtest."""
    try:
        import vectorbt as vbt
    except ImportError:
        st.error(
            "VectorBT is not installed. Please run: pip install vectorbt"
        )
        return

    st.subheader("Backtest Results")

    # Normalize df
    try:
        df = _prepare_df(df)
    except Exception as e:
        st.error(f"Error during data normalization: {e}")
        return

    # Apply timeframe filter if provided
    if start_date is not None:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    # Safety check: avoid running on empty data
    if df.empty:
        st.error(
            f"No data in the selected date range. "
            f"Start: {start_date}, End: {end_date}"
        )
        return

    # Execute strategy code
    local_vars = {"df": df, "np": np, "pd": pd, "vbt": vbt}
    try:
        exec(code, {}, local_vars)  # noqa: S102
    except Exception:
        st.error("Error in strategy code:")
        st.code(traceback.format_exc(), language="text")
        return

    buy_signals = local_vars.get("buy_signals")
    sell_signals = local_vars.get("sell_signals")

    if buy_signals is None or sell_signals is None:
        st.error(
            "Strategy code must define both `buy_signals` and `sell_signals` as NumPy boolean arrays."
        )
        return

    # Ensure arrays are boolean numpy arrays of correct length
    try:
        buy_signals = np.asarray(buy_signals, dtype=bool)
        sell_signals = np.asarray(sell_signals, dtype=bool)
        assert len(buy_signals) == len(df)
        assert len(sell_signals) == len(df)
    except (AssertionError, ValueError, TypeError):
        st.error(
            "buy_signals and sell_signals must be boolean arrays with the same length as the dataset."
        )
        return

    close_prices = df["close"].values

    try:
        portfolio = vbt.Portfolio.from_signals(
            close=close_prices,
            entries=buy_signals,
            exits=sell_signals,
            freq="1D",
            init_cash=100_000,
        )
    except Exception:
        st.error("VectorBT error during backtest:")
        st.code(traceback.format_exc(), language="text")
        return

    # Metrics
    stats = portfolio.stats()
    total_return = portfolio.total_return() * 100
    sharpe = portfolio.sharpe_ratio()
    max_dd = portfolio.max_drawdown() * 100

    try:
        num_trades = int(portfolio.trades.count())
    except Exception:
        num_trades = "N/A"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Return", f"{total_return:.2f}%")
    col2.metric("Sharpe Ratio", f"{sharpe:.2f}" if not np.isnan(float(str(sharpe))) else "N/A")
    col3.metric("Max Drawdown", f"{max_dd:.2f}%")
    col4.metric("Total Trades", str(num_trades))

    # Portfolio value chart
    try:
        portfolio_value = portfolio.value()
        pv_series = pd.Series(portfolio_value, index=df["date"])
        fig_pv = px.line(
            pv_series,
            title="Portfolio Value Over Time",
            labels={"value": "Portfolio Value (USD)", "index": "Date"},
            template="simple_white",
        )
        fig_pv.update_layout(showlegend=False)
        st.plotly_chart(fig_pv, use_container_width=True)
    except Exception:
        st.warning("Could not plot portfolio value.")

    # Trades table
    try:
        trades_df = portfolio.trades.records_readable
        if len(trades_df) > 0:
            st.subheader("Top 20 Trades")
            display_cols = [c for c in trades_df.columns if c in (
                "Entry Index", "Exit Index", "Entry Price", "Exit Price",
                "PnL", "Return", "Direction", "Status"
            )]
            st.dataframe(trades_df[display_cols].head(20) if display_cols else trades_df.head(20), use_container_width=True)

            # Export trades
            csv_trades = trades_df.to_csv(index=False)
            st.download_button(
                label="Export Full Trade Log to CSV",
                data=csv_trades,
                file_name="trade_log.csv",
                mime="text/csv",
            )
        else:
            st.info("No trades were generated by this strategy.")
    except Exception:
        st.warning("Could not display trades table.")

    # Additional metrics
    with st.expander("Full Statistics"):
        try:
            st.text(str(stats))
        except Exception:
            st.warning("Could not display full statistics.")

    # Win rate and profit factor
    try:
        winning_trades = portfolio.trades.records_readable[portfolio.trades.records_readable["PnL"] > 0]
        losing_trades = portfolio.trades.records_readable[portfolio.trades.records_readable["PnL"] <= 0]
        win_rate = len(winning_trades) / max(len(portfolio.trades.records_readable), 1) * 100
        gross_profit = winning_trades["PnL"].sum()
        gross_loss = abs(losing_trades["PnL"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        avg_win = winning_trades["PnL"].mean() if len(winning_trades) > 0 else 0
        avg_loss = losing_trades["PnL"].mean() if len(losing_trades) > 0 else 0

        st.subheader("Performance Metrics")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Win Rate", f"{win_rate:.1f}%")
        mc2.metric("Profit Factor", f"{profit_factor:.2f}")
        mc3.metric("Avg Win", f"${avg_win:,.2f}")
    except Exception:
        pass


def _run_manual(df: pd.DataFrame, code: str, start_date: Optional[str] = None, end_date: Optional[str] = None):
    """Execute strategy code with a simple interface: df in, optional signals_df/stats/fig out."""
    import io
    import contextlib
    import matplotlib.pyplot as plt

    st.subheader("Manual Execution Results")

    # 1. Pre-scan for safety
    is_safe, error_msg = _is_safe_code(code)
    if not is_safe:
        st.error(error_msg)
        return

    # 2. Prepare df
    try:
        norm_df = _prepare_df(df)
    except Exception as e:
        st.error(f"Error during data preparation: {e}")
        return

    # 3. Apply timeframe filter if provided
    if start_date is not None:
        norm_df = norm_df[norm_df["date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        norm_df = norm_df[norm_df["date"] <= pd.to_datetime(end_date)]

    # 4. Safety check: avoid running on empty data
    if norm_df.empty:
        st.error(
            f"No data in the selected date range. "
            f"Start: {start_date}, End: {end_date}"
        )
        return

    # 5. Setup single shared namespace (globals and locals are the same dict)
    env = {
        "__name__": "__main__",
        "df": norm_df,
        "symbol": st.session_state.get("active_stock", "STOCK"),
        "np": np,
        "pd": pd,
        "plt": plt,
    }

    stdout_buffer = io.StringIO()

    with contextlib.redirect_stdout(stdout_buffer):
        try:
            exec(code, env, env)  # Single shared namespace for both globals and locals
        except Exception as e:
            st.error("Error in strategy code:")
            st.code(traceback.format_exc(), language="text")
            return

    # Render captured print statements
    output_text = stdout_buffer.getvalue()
    if output_text.strip():
        st.subheader("Console Output")
        st.text(output_text)

    # Render figures
    fig = env.get("fig")
    figs = env.get("figs")
    rendered_figs = []

    if fig is not None:
        st.subheader("Figure")
        # Matplotlib Figure → use st.pyplot
        if isinstance(fig, matplotlib.figure.Figure) or hasattr(fig, "savefig"):
            st.pyplot(fig)
        # Plotly Figure → use st.plotly_chart
        elif isinstance(fig, go.Figure):
            st.plotly_chart(fig, use_container_width=True)
        # Fallback: try pyplot; if it fails, show a clear error
        else:
            try:
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Unsupported figure type {type(fig)}: {e}")
        rendered_figs.append(fig)

    if isinstance(figs, (list, tuple)):
        st.subheader("Figures")
        for f in figs:
            if f is not None:
                # Matplotlib Figure → use st.pyplot
                if isinstance(f, matplotlib.figure.Figure) or hasattr(f, "savefig"):
                    st.pyplot(f)
                # Plotly Figure → use st.plotly_chart
                elif isinstance(f, go.Figure):
                    st.plotly_chart(f, use_container_width=True)
                # Fallback: try pyplot; if it fails, show a clear error
                else:
                    try:
                        st.pyplot(f)
                    except Exception as e:
                        st.error(f"Unsupported figure type {type(f)}: {e}")
                rendered_figs.append(f)

    try:
        curr_fig = plt.gcf()
        if curr_fig and len(curr_fig.get_axes()) > 0 and curr_fig not in rendered_figs:
            st.subheader("Active Figure")
            st.pyplot(curr_fig)
    except Exception:
        pass

    plt.close('all')

    # Render results
    enriched_df = env.get("df")
    signals_df = env.get("signals_df")
    stats = env.get("stats")

    if isinstance(signals_df, pd.DataFrame) and not signals_df.empty:
        st.subheader("Signals")
        st.dataframe(signals_df.head(), use_container_width=True)
        csv_signals = signals_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Signals CSV", csv_signals, "strategy_signals.csv", "text/csv")

    if isinstance(enriched_df, pd.DataFrame):
        st.subheader("Enriched Data (head)")
        st.dataframe(enriched_df.head())
        csv_bytes = enriched_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download enriched CSV", csv_bytes, "strategy_enriched.csv", "text/csv")

    if isinstance(stats, dict):
        st.subheader("Stats")
        st.json(stats)


# ---------------------------------------------------------------------------
# Page 4: Technical Analysis Dashboard
# ---------------------------------------------------------------------------


DASHBOARD_LAYOUT_FILE = "dashboard_layout.json"

def load_dashboard_layout():
    if os.path.exists(DASHBOARD_LAYOUT_FILE):
        try:
            with open(DASHBOARD_LAYOUT_FILE, "r") as f:
                return json.load(f)
        except:
            return []
    return []

def save_dashboard_layout(layout):
    with open(DASHBOARD_LAYOUT_FILE, "w") as f:
        json.dump(layout, f, indent=2)

def generate_chart(df, config):
    ctype = config.get("type", "Candlestick")
    title = config.get("title", f"{ctype} Chart")
    
    if ctype == "Candlestick":
        fig = go.Figure(data=[go.Candlestick(
            x=get_date_series(df), open=df['open'], high=df['high'], low=df['low'], close=df['close']
        )])
        fig.update_layout(title=title, template="simple_white", margin=dict(l=0, r=0, b=0, t=30))
        return fig
    
    elif ctype == "Line chart":
        y_col = config.get("y", "close")
        fig = px.line(df, x=get_date_series(df), y=df[y_col], title=title, template="simple_white")
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=30))
        return fig
        
    elif ctype == "Bar chart":
        y_col = config.get("y", "volume")
        fig = px.bar(df, x=get_date_series(df), y=df[y_col], title=title, template="simple_white")
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=30))
        return fig
        
    elif ctype == "Distribution (Seaborn)":
        fig, ax = plt.subplots(figsize=(6, 4))
        y_col = config.get("y", "close")
        sns.histplot(df[y_col].dropna(), kde=True, ax=ax, color='black')
        ax.set_title(title)
        return fig
        
    elif ctype == "Correlation Heatmap (Seaborn)":
        fig, ax = plt.subplots(figsize=(6, 4))
        cols = ["open", "high", "low", "close", "volume"]
        sns.heatmap(df[cols].corr(), annot=True, cmap="Greys", ax=ax)
        ax.set_title(title)
        return fig

    # Fallback
    fig = px.line(df, x=get_date_series(df), y=df["close"], title=title, template="simple_white")
    return fig

def render_chart_builder():
    st.sidebar.subheader("CHART BUILDER")
    with st.sidebar.expander("Add New Chart", expanded=True):
        ctype = st.selectbox("Chart Type", [
            "Candlestick", "Line chart", "Bar chart", "Distribution (Seaborn)", "Correlation Heatmap (Seaborn)"
        ])
        title = st.text_input("Chart Title", f"Custom {ctype}")
        y_col = st.selectbox("Y-Axis Column", ["close", "open", "high", "low", "volume"])
        
        if st.button("Add Chart to Dashboard"):
            chart_id = f"chart_{len(st.session_state['dashboard_charts'])}"
            st.session_state["dashboard_charts"].append({
                "id": chart_id,
                "type": ctype,
                "title": title,
                "y": y_col
            })
            st.rerun()

def apply_template(template_name):
    if template_name == "Price Action Dashboard":
        st.session_state["dashboard_charts"] = [
            {"id": "c1", "type": "Candlestick", "title": "Price Action"},
            {"id": "c2", "type": "Bar chart", "title": "Volume Analysis", "y": "VOLUME"}
        ]
    elif template_name == "Statistical Analysis Dashboard":
        st.session_state["dashboard_charts"] = [
            {"id": "c1", "type": "Distribution (Seaborn)", "title": "Price Distribution", "y": "CLOSE"},
            {"id": "c2", "type": "Correlation Heatmap (Seaborn)", "title": "Feature Correlation"}
        ]

def page_dashboard():
    st.header("Dynamic Technical Dashboard")
    
    if "df" not in st.session_state or st.session_state["df"] is None:
        st.warning("Please load data in the Data Ingestion page first.")
        return
        
    df = st.session_state["df"]
    
    if "dashboard_charts" not in st.session_state:
        st.session_state["dashboard_charts"] = load_dashboard_layout()
        
    render_chart_builder()
    
    # Controls
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        cols_count = st.radio("Grid Columns", [1, 2, 3], index=1, horizontal=True)
    with col2:
        if st.button("Save Layout"):
            save_dashboard_layout(st.session_state["dashboard_charts"])
            st.success("Layout saved!")
    with col3:
        if st.button("Clear All"):
            st.session_state["dashboard_charts"] = []
            st.rerun()
    with col4:
        template = st.selectbox("Load Template", ["Custom", "Price Action Dashboard", "Statistical Analysis Dashboard"])
        if template != "Custom" and st.button("Apply Template"):
            apply_template(template)
            st.rerun()
            
    st.markdown("---")
    
    # Render Grid
    if not st.session_state["dashboard_charts"]:
        st.info("Your dashboard is empty. Add charts from the sidebar Chart Builder!")
        return
        
    grid_cols = st.columns(cols_count)
    for i, chart_config in enumerate(st.session_state["dashboard_charts"]):
        col = grid_cols[i % cols_count]
        with col:
            st.write(f"**{chart_config['title']}**")
            fig = generate_chart(df, chart_config)
            
            if isinstance(fig, go.Figure):
                st.plotly_chart(fig, use_container_width=True, key=f"plot_{chart_config['id']}")
            else:
                st.pyplot(fig, use_container_width=True)
                
            if st.button(f"Remove Chart", key=f"rm_{chart_config['id']}"):
                st.session_state["dashboard_charts"] = [c for c in st.session_state["dashboard_charts"] if c["id"] != chart_config["id"]]
                st.rerun()


# ---------------------------------------------------------------------------
# Page 5: Saved Strategies Management
# ---------------------------------------------------------------------------


def page_saved_strategies():
    """Render the Saved Strategies Management page."""
    st.header("Saved Strategies")

    strategies = load_strategies()

    if not strategies:
        st.info("No saved strategies found. Create and save strategies on the Strategy Editor page.")
        return

    st.write(f"{len(strategies)} saved strategy/strategies found.")

    for name, code in strategies.items():
        with st.expander(f"Strategy: {name}"):
            st.code(code, language="python")

            col_load, col_delete, col_download = st.columns([1, 1, 2])

            with col_load:
                if st.button(f"Load into Editor", key=f"load_{name}"):
                    st.session_state["strategy_code"] = code
                    st.success(f"Loaded '{name}' into the Strategy Editor.")

            with col_delete:
                if st.button(f"Delete", key=f"delete_{name}"):
                    delete_strategy(name)
                    st.success(f"Deleted strategy '{name}'.")
                    st.rerun()

            with col_download:
                st.download_button(
                    label=f"Download as .py",
                    data=code,
                    file_name=f"{name.replace(' ', '_')}.py",
                    mime="text/x-python",
                    key=f"download_{name}",
                )


# ---------------------------------------------------------------------------
# Page 6: Multi-Stock Comparison
# ---------------------------------------------------------------------------


def page_compare():
    """Render the Multi-Stock Comparison page."""
    st.header("Multi-Stock Comparison")
    st.caption("Upload multiple CSV files to compare their performance.")

    uploaded_files = st.file_uploader(
        "Upload multiple CSV files",
        type=["csv"],
        accept_multiple_files=True,
        key="compare_uploader",
    )

    if not uploaded_files:
        st.info("Upload two or more CSV files to begin comparison.")
        return

    datasets = {}
    for f in uploaded_files:
        df = load_data_from_any_source(file=f)
        if df is not None:
            label = os.path.splitext(f.name)[0].upper()
            datasets[label] = df

    if len(datasets) < 2:
        st.warning("Please upload at least two valid CSV files.")
        return

    # Normalize cumulative returns
    st.subheader("Normalized Cumulative Returns")
    fig_cmp = go.Figure()
    for label, df in datasets.items():
        cum_ret = (1 + df["close"].pct_change()).cumprod()
        fig_cmp.add_trace(
            go.Scatter(x=get_date_series(df), y=cum_ret, name=label, mode="lines")
        )
    fig_cmp.update_layout(
        title="Normalized Cumulative Returns (Base = 1.0)",
        xaxis_title="Date",
        yaxis_title="Value (Start = 1.0)",
        template="simple_white",
        height=450,
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Summary comparison table
    st.subheader("Summary Comparison")
    rows = []
    for label, df in datasets.items():
        returns = df["close"].pct_change().dropna()
        total_ret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
        ann_vol = returns.std() * np.sqrt(252) * 100
        sharpe_approx = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else np.nan
        max_dd = ((df["close"] / df["close"].cummax()) - 1).min() * 100
        rows.append({
            "Stock": label,
            "Total Return (%)": round(total_ret, 2),
            "Ann. Volatility (%)": round(ann_vol, 2),
            "Approx. Sharpe": round(sharpe_approx, 2),
            "Max Drawdown (%)": round(max_dd, 2),
            "Days": len(df),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Volume comparison
    st.subheader("Volume Comparison")
    fig_vol = go.Figure()
    for label, df in datasets.items():
        fig_vol.add_trace(
            go.Bar(x=get_date_series(df), y=df["volume"], name=label, opacity=0.7)
        )
    fig_vol.update_layout(barmode="overlay", template="simple_white", height=350)
    st.plotly_chart(fig_vol, use_container_width=True)


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------


def main():
    """Entry point for the Streamlit application."""
    st.title("Stock Analysis Platform")

    if os.path.exists("logo.png"):
        import base64
        with open("logo.png", "rb") as f:
            b64_logo = base64.b64encode(f.read()).decode("utf-8")
        st.sidebar.markdown(
            f'<img src="data:image/png;base64,{b64_logo}" style="mix-blend-mode: multiply; width: 100%; border-radius: 10px; margin-bottom: 20px;">',
            unsafe_allow_html=True
        )

    st.sidebar.title("Navigation")
    
    if "datasets" in st.session_state and st.session_state["datasets"]:
        st.sidebar.markdown("---")
        active_ds = st.sidebar.selectbox("Active Stock", list(st.session_state["datasets"].keys()))
        st.session_state["df"] = st.session_state["datasets"][active_ds]
    
    pages = {
        "Data Upload and Overview": page_data_overview,
        "Chart with Indicators": page_indicators,
        "Strategy Editor and Backtest": page_strategy_editor,
        "Technical Analysis Dashboard": page_dashboard,
        "Saved Strategies": page_saved_strategies,
        "Multi-Stock Comparison": page_compare,
    }

    selected_page = st.sidebar.radio("Go to", list(pages.keys()))
    pages[selected_page]()


if __name__ == "__main__":
    main()
