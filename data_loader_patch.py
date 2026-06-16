import pandas as pd
import numpy as np
import yfinance as yf
import requests
import io
import os
import streamlit as st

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
    """Map various column names to standard OHLCV format."""
    original_columns = list(df.columns)
    df.columns = [str(c).strip().upper().replace(' ', '_').replace('-', '_') for c in df.columns]
    
    mapped_columns = {}
    for c in df.columns:
        if c in {"DATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"}:
            continue
        if c in ["DATE", "DATETIME", "TIMESTAMP", "TIME", "UNNAMED:_0"]:
            mapped_columns[c] = "DATE"
        elif c in ["OPEN", "OPEN_PRICE", "ASK"]:
            mapped_columns[c] = "OPEN"
        elif c in ["HIGH", "HIGH_PRICE", "MAX"]:
            mapped_columns[c] = "HIGH"
        elif c in ["LOW", "LOW_PRICE", "MIN"]:
            mapped_columns[c] = "LOW"
        elif c in ["CLOSE", "CLOSE_PRICE", "LAST", "PRICE"]:
            mapped_columns[c] = "CLOSE"
        elif c in ["VOLUME", "VOL", "TRADE_VOLUME"]:
            mapped_columns[c] = "VOLUME"
            
    for old_col, new_col in mapped_columns.items():
        if new_col not in df.columns:
            df.rename(columns={old_col: new_col}, inplace=True)
            
    # If date column found, set as datetime
    if "DATE" in df.columns:
        df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    else:
        # Try to use first column if no date found
        first_col = df.columns[0]
        try:
            df["DATE"] = pd.to_datetime(df[first_col])
        except Exception:
            pass
            
    if "VOLUME" not in df.columns:
        df["VOLUME"] = 0
        
    required = {"DATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"}
    missing = required - set(df.columns)
    
    if missing:
        raise ValueError(f"Could not find required columns or variations of: {', '.join(missing)}. "
                         f"Your file has: {', '.join(original_columns)}")
        
    df = df.dropna(subset=["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]).copy()
    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["OPEN", "HIGH", "LOW", "CLOSE"])
    df = df.sort_values("DATE").reset_index(drop=True)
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
        # Assuming intraday requires interval like 5min
        url = f'https://www.alphavantage.co/query?function=TIME_SERIES_INTRADAY&symbol={symbol}&interval={interval}&apikey={api_key}&datatype=csv'
    
    res = requests.get(url)
    if res.status_code != 200 or 'Error' in res.text:
        raise ValueError(f"Error fetching from Alpha Vantage: {res.text[:100]}")
    
    df = pd.read_csv(io.StringIO(res.text))
    return normalize_columns(df)

def fetch_from_kite(symbol, from_date, to_date, api_key=None):
    """Download data from Kite Connect API"""
    # Placeholder for actual Kite Connect logic, since it requires request token workflow
    raise NotImplementedError("Kite Connect requires active session token integration")

def load_data_from_any_source(file=None, filepath=None, url=None, 
                               symbol=None, source=None, api_key=None,
                               start_date=None, end_date=None, interval='1d'):
    """Universal data loader that handles all formats and sources"""
    df = None
    
    if source == 'yfinance':
        return fetch_from_yfinance(symbol, start_date, end_date, interval)
    elif source == 'alpha_vantage':
        return fetch_from_alpha_vantage(symbol, api_key, interval)
    elif source == 'kite':
        return fetch_from_kite(symbol, start_date, end_date, api_key)
        
    # File reading
    try:
        if file is not None:
            # streamlit UploadedFile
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
            else: df = pd.read_csv(content) # Fallback
            
        if df is None or df.empty:
            raise ValueError("No data loaded")
            
        return normalize_columns(df)
        
    except Exception as e:
        raise ValueError(f"Error loading data: {str(e)}")
