"""
validator.py — Schema, null, range, and duplicate validation checks.
"""

from typing import Optional
import numpy as np
import pandas as pd

# ── Schema definitions ────────────────────────────────────────────────────────
SCHEMAS = {
    "clickstream": {
        "required_columns": [
            "session_id", "user_id", "product_id", "event_type",
            "timestamp", "duration_seconds", "device",
        ],
        "dtype_checks": {
            "duration_seconds": "numeric",
        },
        "allowed_values": {
            "event_type": ["view", "add_to_cart", "wishlist", "search", "share"],
            "device": ["mobile", "desktop", "tablet"],
        },
        "range_checks": {
            "duration_seconds": {"min": 0, "max": 7200},
        },
        "not_null": ["session_id", "product_id", "event_type", "timestamp"],
    },
    "purchases": {
        "required_columns": [
            "purchase_id", "user_id", "product_id", "quantity",
            "unit_price", "total_price", "purchase_date", "payment_method", "rating",
        ],
        "dtype_checks": {
            "quantity": "numeric",
            "unit_price": "numeric",
            "total_price": "numeric",
            "rating": "numeric",
        },
        "allowed_values": {
            "payment_method": ["Credit Card", "Debit Card", "UPI", "Netbanking", "COD"],
        },
        "range_checks": {
            "quantity": {"min": 1, "max": 100},
            "unit_price": {"min": 0.01, "max": 100000},
            "total_price": {"min": 0.01, "max": 500000},
            "rating": {"min": 1.0, "max": 5.0},
        },
        "not_null": ["purchase_id", "user_id", "product_id", "quantity", "unit_price"],
    },
    "products": {
        "required_columns": [
            "product_id", "name", "category", "price", "avg_rating", "stock",
        ],
        "dtype_checks": {
            "price": "numeric",
            "avg_rating": "numeric",
            "stock": "numeric",
        },
        "allowed_values": {
            "category": ["Electronics", "Clothing", "Books", "Home", "Sports", "Beauty", "Toys"],
        },
        "range_checks": {
            "price": {"min": 0.01, "max": 1_000_000},
            "avg_rating": {"min": 1.0, "max": 5.0},
            "stock": {"min": 0, "max": 100_000},
        },
        "not_null": ["product_id", "name", "category", "price"],
    },
    "users": {
        "required_columns": [
            "user_id", "age", "gender", "city", "signup_date", "membership_tier",
        ],
        "dtype_checks": {
            "age": "numeric",
        },
        "allowed_values": {
            "gender": ["M", "F", "Other"],
            "membership_tier": ["Bronze", "Silver", "Gold", "Platinum"],
        },
        "range_checks": {
            "age": {"min": 0, "max": 120},
        },
        "not_null": ["user_id", "age"],
    },
}


def check_schema(df: pd.DataFrame, schema_name: str) -> list:
    """Check that all required columns exist. Returns list of violation strings."""
    schema = SCHEMAS.get(schema_name, {})
    required = schema.get("required_columns", [])
    missing = [col for col in required if col not in df.columns]
    violations = []
    if missing:
        violations.append(f"SCHEMA: Missing required columns: {missing}")
    return violations


def check_nulls(df: pd.DataFrame, schema_name: str) -> list:
    """Check not-null constraints. Returns violations."""
    schema = SCHEMAS.get(schema_name, {})
    not_null_cols = schema.get("not_null", [])
    violations = []
    for col in not_null_cols:
        if col not in df.columns:
            continue
        null_count = int(df[col].isnull().sum())
        if null_count > 0:
            pct = round(null_count / len(df) * 100, 2)
            violations.append(
                f"NULL_CONSTRAINT: '{col}' has {null_count} nulls ({pct}%)"
            )
    return violations


def check_ranges(df: pd.DataFrame, schema_name: str) -> list:
    """Check numeric range constraints. Returns violations."""
    schema = SCHEMAS.get(schema_name, {})
    range_checks = schema.get("range_checks", {})
    violations = []
    for col, bounds in range_checks.items():
        if col not in df.columns:
            continue
        s = df[col].dropna()
        if not pd.api.types.is_numeric_dtype(s):
            continue
        lo, hi = bounds.get("min"), bounds.get("max")
        if lo is not None:
            below = int((s < lo).sum())
            if below > 0:
                violations.append(
                    f"RANGE: '{col}' has {below} value(s) below min={lo}"
                )
        if hi is not None:
            above = int((s > hi).sum())
            if above > 0:
                violations.append(
                    f"RANGE: '{col}' has {above} value(s) above max={hi}"
                )
    return violations


def check_allowed_values(df: pd.DataFrame, schema_name: str) -> list:
    """Check categorical allowed-value constraints. Returns violations."""
    schema = SCHEMAS.get(schema_name, {})
    allowed = schema.get("allowed_values", {})
    violations = []
    for col, values in allowed.items():
        if col not in df.columns:
            continue
        unexpected = df[col].dropna()[~df[col].dropna().isin(values)].unique()
        if len(unexpected) > 0:
            violations.append(
                f"ALLOWED_VALUES: '{col}' has unexpected values: {list(unexpected[:5])}"
            )
    return violations


def check_duplicates(df: pd.DataFrame, schema_name: str) -> list:
    """Check for duplicate rows. Returns violations."""
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        pct = round(dup_count / len(df) * 100, 2)
        return [f"DUPLICATES: {dup_count} duplicate rows ({pct}%)"]
    return []


def validate_dataset(df: pd.DataFrame, name: str) -> dict:
    """
    Run all checks for a dataset. Returns validation result dict.
    """
    all_violations = []
    warnings = []

    all_violations += check_schema(df, name)
    all_violations += check_nulls(df, name)
    all_violations += check_ranges(df, name)
    all_violations += check_allowed_values(df, name)

    dup_violations = check_duplicates(df, name)
    warnings += dup_violations  # Duplicates are warnings, not critical failures

    passed = len(all_violations) == 0

    return {
        "name": name,
        "rows": len(df),
        "passed": passed,
        "violation_count": len(all_violations),
        "warning_count": len(warnings),
        "violations": all_violations,
        "warnings": warnings,
        "stats": {
            "total_nulls": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        },
    }
