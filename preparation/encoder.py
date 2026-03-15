"""
encoder.py — Label encoding and one-hot encoding for categorical features.
"""

from typing import Tuple, Dict
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def label_encode(df: pd.DataFrame, columns: list) -> Tuple[pd.DataFrame, Dict]:
    """
    Apply LabelEncoder to specified columns.
    Returns (modified DataFrame, dict of {column: fitted LabelEncoder}).
    """
    df = df.copy()
    encoders = {}
    for col in columns:
        if col not in df.columns:
            continue
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


def onehot_encode(df: pd.DataFrame, columns: list) -> Tuple[pd.DataFrame, Dict]:
    """
    Apply pandas get_dummies (one-hot encoding) to specified columns.
    Returns (modified DataFrame, dict of {column: list of new column names}).
    """
    df = df.copy()
    encoder_info = {}
    for col in columns:
        if col not in df.columns:
            continue
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
        encoder_info[col] = list(dummies.columns)
        df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
    return df, encoder_info


def encode_all(df: pd.DataFrame, schema_name: str) -> Tuple[pd.DataFrame, Dict]:
    """
    Auto-select encoding strategy by cardinality:
      - OHE for ≤10 unique values
      - Label encoding otherwise
    """
    df = df.copy()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    ohe_cols = [c for c in cat_cols if df[c].nunique() <= 10]
    label_cols = [c for c in cat_cols if df[c].nunique() > 10]

    all_encoders = {}

    if ohe_cols:
        df, ohe_enc = onehot_encode(df, ohe_cols)
        all_encoders["ohe"] = ohe_enc

    if label_cols:
        df, lbl_enc = label_encode(df, label_cols)
        all_encoders["label"] = lbl_enc

    return df, all_encoders
