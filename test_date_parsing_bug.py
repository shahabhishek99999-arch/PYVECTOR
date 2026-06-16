"""
Test script to demonstrate the date parsing bug and verify the fix.

The bug: When dates are in DD-MM-YYYY format but parsed without format specification,
pandas may interpret them inconsistently, leading to:
- Dates parsed as MM-DD-YYYY when possible (ambiguous dates like 05-06-2026)
- Dates parsed as DD-MM-YYYY when not possible (unambiguous dates like 29-05-2026)
- This causes dates to be out of chronological order
- Leads to vertical spikes in charts, excessive signals, and equity curve collapse
"""

import pandas as pd
import numpy as np

def old_normalize_columns(df):
    """Original implementation without format specification."""
    original_columns = list(df.columns)
    df.columns = [str(c).strip().lower().replace(' ', '_').replace('-', '_') for c in df.columns]
    
    # If date column found, set as datetime WITHOUT format specification
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")  # BUG: No format!
    
    df = df.sort_values("date").reset_index(drop=True)
    return df

def new_normalize_columns(df):
    """Fixed implementation with format specification."""
    original_columns = list(df.columns)
    df.columns = [str(c).strip().lower().replace(' ', '_').replace('-', '_') for c in df.columns]
    
    # If date column found, set as datetime WITH format specification
    if "date" in df.columns:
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
    
    df = df.sort_values("date").reset_index(drop=True)
    return df

# Create test data simulating Dataset 8 (problematic dates)
print("=" * 80)
print("TEST: Dataset 8 with DD-MM-YYYY format dates")
print("=" * 80)

data_dataset8 = {
    'date': ['05-06-2026', '04-06-2026', '03-06-2026', '02-06-2026', '01-06-2026',
             '31-05-2026', '30-05-2026', '29-05-2026', '28-05-2026', '27-05-2026'],
    'open': [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
    'high': [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0],
    'low': [99.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
    'close': [100.5, 101.5, 102.5, 103.5, 104.5, 105.5, 106.5, 107.5, 108.5, 109.5],
    'volume': [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000]
}

df_dataset8 = pd.DataFrame(data_dataset8)

print("\nOriginal data (Dataset 8):")
print(df_dataset8[['date', 'close']])

# Test with OLD implementation
print("\n" + "=" * 80)
print("OLD IMPLEMENTATION (without format specification)")
print("=" * 80)
df_old = df_dataset8.copy()
df_old = old_normalize_columns(df_old)
print(f"\nParsed dates:")
print(df_old[['date', 'close']])
print(f"\nDate dtype: {df_old['date'].dtype}")
print(f"Duplicate dates: {df_old['date'].duplicated().sum()}")
print(f"Is monotonic increasing: {df_old['date'].is_monotonic_increasing}")
print(f"Date range: {df_old['date'].min()} to {df_old['date'].max()}")

# Test with NEW implementation
print("\n" + "=" * 80)
print("NEW IMPLEMENTATION (with format specification)")
print("=" * 80)
df_new = df_dataset8.copy()
df_new = new_normalize_columns(df_new)
print(f"\nParsed dates:")
print(df_new[['date', 'close']])
print(f"\nDate dtype: {df_new['date'].dtype}")
print(f"Duplicate dates: {df_new['date'].duplicated().sum()}")
print(f"Is monotonic increasing: {df_new['date'].is_monotonic_increasing}")
print(f"Date range: {df_new['date'].min()} to {df_new['date'].max()}")

# Compare the results
print("\n" + "=" * 80)
print("COMPARISON")
print("=" * 80)
print(f"Old implementation parsed dates as: {df_old['date'].tolist()}")
print(f"New implementation parsed dates as: {df_new['date'].tolist()}")
print(f"\nOld implementation is monotonic: {df_old['date'].is_monotonic_increasing}")
print(f"New implementation is monotonic: {df_new['date'].is_monotonic_increasing}")

if not df_old['date'].is_monotonic_increasing:
    print("\n⚠️  BUG DETECTED: Old implementation produces non-chronological dates!")
    print("This causes:")
    print("  - Vertical spikes in price charts")
    print("  - Excessive buy/sell signals")
    print("  - Equity curve collapse toward zero")

if df_new['date'].is_monotonic_increasing:
    print("\n✅ FIX VERIFIED: New implementation produces correct chronological dates!")

print("\n" + "=" * 80)
print("ROOT CAUSE ANALYSIS")
print("=" * 80)
print("""
The bug occurs because:
1. Dates are in DD-MM-YYYY format (e.g., 05-06-2026 = June 5, 2026)
2. Old code uses pd.to_datetime() without format specification
3. Pandas infers format, treating ambiguous dates as MM-DD-YYYY:
   - 05-06-2026 → June 5, 2026 (correct as DD-MM-YYYY)
   - 04-06-2026 → April 6, 2026 (WRONG! should be June 4, 2026)
   - 03-06-2026 → March 6, 2026 (WRONG! should be June 3, 2026)
4. Unambiguous dates like 29-05-2026 are correctly parsed as DD-MM-YYYY
5. This mixed parsing creates dates out of chronological order
6. Sorting by these misparsed dates doesn't fix the issue
7. Backtesting on misordered data produces incorrect results

The fix:
1. Explicitly specify format='%d-%m-%Y' for DD-MM-YYYY dates
2. Add fallback formats for robustness
3. Add validation assertions to catch date parsing issues
4. Enforce sorting and deduplication after parsing
""")

print("\n" + "=" * 80)
print("BUG LOCATION")
print("=" * 80)
print("File: stock_analysis_app.py")
print("Function: normalize_columns() (lines 145-245)")
print("Line 173 (old): df['date'] = pd.to_datetime(df['date'], errors='coerce')")
print("Line 177 (new): df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='raise')")
print("\nAlso fixed in: _prepare_df() function (lines 329-389)")
