# Stock Analysis Platform

A complete, production-ready local Python application for stock market analysis built with Streamlit.

## Features

### Universal Data Input System
- **Supported File Formats**: Automatically detects and parses CSV, Excel (`.xlsx`, `.xls`), JSON, Parquet (`.parquet`), HDF5, Feather, Pickle, and TXT files.
- **Data Sources**: Upload local files, input local file paths, load from URLs, or pull data directly from Yahoo Finance, Alpha Vantage, and Kite Connect APIs.
- **Auto Normalization**: Maps dozens of column name variations (e.g., Ask, Max, Min, Last) to standard OHLCV format.
- **Data Cleaning**: One-click missing value fill, duplicate removal, and chronological sorting.

### Dynamic Technical Analysis Dashboard
- **Chart Builder Panel**: Create Candlestick, Line, Bar, Distribution, and Heatmap charts across Plotly, Matplotlib, and Seaborn.
- **Responsive Grid Layout**: Arrange your custom charts in 1, 2, or 3 columns.
- **Save/Load Layouts**: Save your dashboard configurations to JSON.
- **Pre-built Templates**: Instantly load Price Action or Statistical Analysis dashboard templates.

### Technical Indicators & Overlays
- **Moving Averages**: SMA, EMA
- **Volatility**: Bollinger Bands, ATR
- **Momentum/Volume**: RSI, MACD, Stochastic Oscillator, ADX, VWAP
- Advanced visualization overlays across main charts and subplots.

### Strategy Editor & Backtesting
- **Code Editor**: Write custom trading logic using a built-in code editor (with `streamlit-ace`).
- **VectorBT Engine**: Execute high-performance backtests using VectorBT.
- **Parameter Optimization**: Grid search over `{param1}` and `{param2}` to automatically find the best moving average periods or thresholds, visualized with a heatmap.
- **Metrics & Trade Logs**: Sharpe ratio, Max Drawdown, Win Rate, and detailed trade entry/exit logs.
- **Strategy Management**: Save, run, and delete custom strategies persistently.

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Generate the sample dataset:
```bash
python3 -c "import pandas as pd, numpy as np; np.random.seed(42); dates = pd.date_range(start='2020-01-01', periods=500, freq='B'); close = 100.0; rows = [{'DATE': d.strftime('%Y-%m-%d'), 'OPEN': round(close*(1+np.random.normal(0,0.003)), 4), 'HIGH': round(close*1.02, 4), 'LOW': round(close*0.98, 4), 'CLOSE': round(close*(1+np.random.normal(0, 1.5)/100), 4), 'VOLUME': np.random.randint(500_000, 5_000_000)} for d in dates]; pd.DataFrame(rows).to_csv('sample_data.csv', index=False)"
```

## Running the App

Execute the following command in your terminal:

```bash
streamlit run stock_analysis_app.py
```

## How to Use

### 1. Data Ingestion
Start on the "Data Ingestion & Overview" page. Upload `sample_data.csv`, download data via the Yahoo Finance tab, or upload Parquet files. Use the data cleaning expander if your dataset is messy.

### 2. Strategy Optimization
Navigate to "Strategy Editor". Load a default template or write your own. Add `{param1}` and `{param2}` in place of hardcoded integers (e.g., `window={param1}`), define the minimum, maximum, and step sizes, and click "Run Grid Search Optimization" to see the returns heatmap.

### 3. Dynamic Dashboard
Navigate to "Dynamic Technical Dashboard". Use the sidebar "Chart Builder" to add customized charts to your grid. Choose from Plotly Candlesticks or Seaborn Distributions. Click "Save Layout" to persist your dashboard structure for next time.
