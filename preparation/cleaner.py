"""
cleaner.py — Data cleaning: deduplication, null handling, type fixing, outlier removal.
"""

from typing import Optional
import numpy as np
import pandas as pd


def remove_duplicates(df: pd.DataFrame, subset: Optional[list] = None) -> pd.DataFrame:
    """Remove duplicate rows. If subset given, deduplicate on those columns."""
    before = len(df)
    df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"    [clean] Removed {removed:,} duplicate rows")
    return df


def handle_nulls(df: pd.DataFrame, strategy: dict) -> pd.DataFrame:
    """
    Handle nulls per column using a strategy dict.
    Strategy values: 'drop', 'mean', 'median', 'mode', 'zero', or a literal fill value.
    """
    df = df.copy()
    for col, strat in strategy.items():
        if col not in df.columns:
            continue
        null_count = df[col].isnull().sum()
        if null_count == 0:
            continue

        if strat == "drop":
            df = df.dropna(subset=[col])
        elif strat == "mean":
            df[col] = df[col].fillna(df[col].mean())
        elif strat == "median":
            df[col] = df[col].fillna(df[col].median())
        elif strat == "mode":
            mode_val = df[col].mode()
            df[col] = df[col].fillna(mode_val[0] if len(mode_val) else np.nan)
        elif strat == "zero":
            df[col] = df[col].fillna(0)
        else:
            df[col] = df[col].fillna(strat)

        print(f"    [clean] '{col}': filled {null_count} nulls with strategy='{strat}'")

    return df.reset_index(drop=True)


def fix_dtypes(df: pd.DataFrame, type_map: dict) -> pd.DataFrame:
    """
    Cast columns to specified types.
    type_map: {column: target_dtype_string}
    """
    df = df.copy()
    for col, dtype in type_map.items():
        if col not in df.columns:
            continue
        try:
            df[col] = df[col].astype(dtype)
        except (ValueError, TypeError) as e:
            print(f"    [clean] WARNING: Could not cast '{col}' to {dtype}: {e}")
    return df


def remove_outliers(
    df: pd.DataFrame, col: str, method: str = "iqr", multiplier: float = 1.5
) -> pd.DataFrame:
    """
    Remove outliers from a numeric column.
    method: 'iqr' or 'zscore'
    """
    if col not in df.columns:
        return df
    s = df[col].dropna()
    before = len(df)

    if method == "iqr":
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        df = df[(df[col].isnull()) | ((df[col] >= lower) & (df[col] <= upper))]
    elif method == "zscore":
        from scipy import stats
        z = np.abs(stats.zscore(df[col].dropna()))
        keep_idx = df[col].dropna().index[z <= 3]
        df = df[df.index.isin(keep_idx) | df[col].isnull()]

    removed = before - len(df)
    if removed:
        print(f"    [clean] Removed {removed} outliers from '{col}' via {method}")
    return df.reset_index(drop=True)


def clamp_range(df: pd.DataFrame, col: str, lo: float, hi: float) -> pd.DataFrame:
    """Clamp a numeric column to [lo, hi] instead of dropping."""
    if col not in df.columns:
        return df
    df = df.copy()
    out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
    df[col] = df[col].clip(lo, hi)
    if out_of_range:
        print(f"    [clean] Clamped {out_of_range} values in '{col}' to [{lo}, {hi}]")
    return df


# ── Dataset-specific cleaners ─────────────────────────────────────────────────

def clean_clickstream(df: pd.DataFrame) -> pd.DataFrame:
    print("  Cleaning clickstream...")
    df = remove_duplicates(df)
    df = handle_nulls(df, {"user_id": "drop"})
    df = fix_dtypes(df, {"duration_seconds": "float64"})
    df = remove_outliers(df, "duration_seconds", method="iqr")
    # Normalise timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).reset_index(drop=True)
    return df


def clean_purchases(df: pd.DataFrame) -> pd.DataFrame:
    print("  Cleaning purchases...")
    df = remove_duplicates(df)
    df = handle_nulls(df, {
        "user_id": "drop",
        "rating": "median",
    })
    df = fix_dtypes(df, {
        "quantity": "int64",
        "unit_price": "float64",
        "total_price": "float64",
        "rating": "float64",
    })
    df = clamp_range(df, "rating", 1.0, 5.0)
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], errors="coerce")
    df = df.dropna(subset=["purchase_date"]).reset_index(drop=True)
    return df


def clean_products(df: pd.DataFrame) -> pd.DataFrame:
    print("  Cleaning products...")
    df = remove_duplicates(df, subset=["product_id"])
    df = handle_nulls(df, {"name": "Unknown", "category": "mode"})
    df = fix_dtypes(df, {"price": "float64", "avg_rating": "float64", "stock": "int64"})
    df = clamp_range(df, "avg_rating", 1.0, 5.0)
    return df


def clean_users(df: pd.DataFrame) -> pd.DataFrame:
    print("  Cleaning users...")
    df = remove_duplicates(df, subset=["user_id"])
    df = handle_nulls(df, {"age": "median", "gender": "mode", "city": "Unknown"})
    df = fix_dtypes(df, {"age": "int64"})
    df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")
    return df
