"""
normalizer.py — Min-max and z-score normalization for numeric features.
"""

from typing import Tuple
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def normalize_minmax(df: pd.DataFrame, columns: list) -> Tuple[pd.DataFrame, MinMaxScaler]:
    """Scale specified numeric columns to [0, 1]. Returns (df, fitted scaler)."""
    df = df.copy()
    valid_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not valid_cols:
        return df, None
    scaler = MinMaxScaler()
    df[valid_cols] = scaler.fit_transform(df[valid_cols])
    return df, scaler


def normalize_zscore(df: pd.DataFrame, columns: list) -> Tuple[pd.DataFrame, StandardScaler]:
    """Standardize specified numeric columns (mean=0, std=1). Returns (df, fitted scaler)."""
    df = df.copy()
    valid_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not valid_cols:
        return df, None
    scaler = StandardScaler()
    df[valid_cols] = scaler.fit_transform(df[valid_cols])
    return df, scaler


def normalize_all(df: pd.DataFrame, schema_name: str) -> Tuple[pd.DataFrame, dict]:
    """
    Apply schema-specific normalization rules.
    Returns (normalized df, dict of scalers).
    """
    scalers = {}

    if schema_name == "clickstream":
        df, s = normalize_minmax(df, ["duration_seconds"])
        if s:
            scalers["duration_seconds_minmax"] = s

    elif schema_name == "purchases":
        df, s = normalize_minmax(df, ["unit_price", "total_price"])
        if s:
            scalers["price_minmax"] = s
        df, s2 = normalize_zscore(df, ["quantity"])
        if s2:
            scalers["quantity_zscore"] = s2

    elif schema_name == "products":
        df, s = normalize_minmax(df, ["price", "stock"])
        if s:
            scalers["products_minmax"] = s

    elif schema_name == "users":
        df, s = normalize_zscore(df, ["age"])
        if s:
            scalers["age_zscore"] = s

    return df, scalers
