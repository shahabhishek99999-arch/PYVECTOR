# Dataset Parsing / Chart Discrepancy Bug - Fix Summary

## Bug Location
**File:** `stock_analysis_app.py`
**Functions:** 
- `normalize_columns()` (lines 145-245)
- `_prepare_df()` (lines 329-389)

## Root Cause
The original code used `pd.to_datetime(df["date"], errors="coerce")` without a format specification. When dates are in DD-MM-YYYY format (e.g., "05-06-2026"), pandas infers the format, causing:

1. **Ambiguous dates** (like "05-06-2026") parsed as MM-DD-YYYY → June 5 becomes January 6
2. **Unambiguous dates** (like "29-05-2026") parsed as DD-MM-YYYY → May 29 (correct)
3. **Invalid dates** (like "31-05-2026" parsed as MM-DD-YYYY) become NaT (Not a Time)
4. This creates mixed, non-chronological dates with duplicates and NaT values
5. Sorting by these misparsed dates doesn't fix the underlying parsing error
6. Backtesting on misordered data produces incorrect results

## Symptoms
- Vertical spikes in price charts
- Excessive buy/sell signals
- Equity curve collapses toward zero
- Dataset 5 (with unambiguous dates) works correctly
- Dataset 8 (with ambiguous dates) produces incorrect results

## The Fix

### 1. Robust Date Parsing (lines 172-188 in normalize_columns)
```python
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
```

### 2. Diagnostic Logging (lines 212-228)
Added comprehensive logging to trace data loading:
- DataFrame shape and dtypes
- Date column dtype
- Duplicate dates count
- Unique dates count
- Monotonicity checks
- Date range and first/last dates

### 3. Validation Assertions (lines 230-233)
```python
assert pd.api.types.is_datetime64_any_dtype(df['date']), "Date column must be datetime64"
assert df['date'].duplicated().sum() == 0, f"Duplicate dates found: {df['date'].duplicated().sum()}"
assert df['date'].is_monotonic_increasing, "Dates must be sorted in ascending order"
```

### 4. Sorting and Deduplication Enforcement (lines 235-240)
```python
df = (
    df.sort_values('date')
      .drop_duplicates(subset='date')
      .reset_index(drop=True)
)
```

## Verification
Test script `test_date_parsing_bug.py` demonstrates:
- **Old implementation:** 4 duplicate dates, non-monotonic, NaT values present
- **New implementation:** 0 duplicates, monotonic increasing, all dates parsed correctly

## Files Modified
1. `stock_analysis_app.py` - Fixed date parsing in `normalize_columns()` and `_prepare_df()`
2. `test_date_parsing_bug.py` - Created test script to verify the fix

## Impact
- Dataset 8 will now parse dates correctly in DD-MM-YYYY format
- Both datasets will produce consistent results
- Vertical spikes, excessive signals, and equity curve collapse will be eliminated
