"""
engineer.py — Feature engineering for RecoMart recommendation pipeline.
"""

from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd


def compute_user_activity_features(
    clicks_df: pd.DataFrame, purchases_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute user-level activity features.
    Returns DataFrame with user_id as index.
    """
    now = pd.Timestamp.now()

    # Ensure timestamp column is datetime
    clicks = clicks_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(clicks.get("timestamp", pd.Series())):
        clicks["timestamp"] = pd.to_datetime(clicks["timestamp"], errors="coerce")

    # Click-based features
    click_features = clicks.groupby("user_id").agg(
        click_count=("session_id", "count"),
        avg_session_duration=("duration_seconds", "mean"),
        unique_products_viewed=("product_id", "nunique"),
        last_click_ts=("timestamp", "max"),
    ).reset_index()

    # Preferred device (mode)
    if "device" in clicks.columns:
        device_mode = (
            clicks.groupby("user_id")["device"]
            .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "unknown")
            .reset_index()
            .rename(columns={"device": "preferred_device"})
        )
        click_features = click_features.merge(device_mode, on="user_id", how="left")
    else:
        click_features["preferred_device"] = "unknown"

    # Purchase-based features
    purchase_features = purchases_df.groupby("user_id").agg(
        purchase_count=("purchase_id", "count"),
    ).reset_index()

    # Merge
    user_features = click_features.merge(purchase_features, on="user_id", how="left")
    user_features["purchase_count"] = user_features["purchase_count"].fillna(0).astype(int)

    # Derived features
    user_features["purchase_to_click_ratio"] = (
        user_features["purchase_count"] / user_features["click_count"]
    ).round(4)

    user_features["days_since_last_click"] = (
        now - user_features["last_click_ts"]
    ).dt.days.fillna(9999).astype(int)

    # Activity tier based on click quantiles
    q33 = user_features["click_count"].quantile(0.33)
    q66 = user_features["click_count"].quantile(0.66)
    user_features["activity_tier"] = pd.cut(
        user_features["click_count"],
        bins=[-np.inf, q33, q66, np.inf],
        labels=["low", "medium", "high"],
    ).astype(str)

    # Round float columns
    user_features["avg_session_duration"] = user_features["avg_session_duration"].round(2)

    return user_features.drop(columns=["last_click_ts"], errors="ignore")


def compute_item_features(
    clicks_df: pd.DataFrame,
    purchases_df: pd.DataFrame,
    products_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute item-level features: popularity, conversion, revenue.
    """
    # View counts from clickstream
    view_counts = (
        clicks_df[clicks_df["event_type"] == "view"].groupby("product_id").size()
        if "event_type" in clicks_df.columns
        else clicks_df.groupby("product_id").size()
    )
    view_df = view_counts.reset_index().rename(columns={0: "view_count"})

    # Purchase counts and revenue
    purchase_agg = purchases_df.groupby("product_id").agg(
        purchase_count=("purchase_id", "count"),
        avg_rating=("rating", "mean"),
        rating_count=("rating", "count"),
        revenue_generated=("total_price", "sum"),
    ).reset_index()

    # Merge with products
    item_features = products_df[["product_id"]].merge(view_df, on="product_id", how="left")
    item_features = item_features.merge(purchase_agg, on="product_id", how="left")
    item_features = item_features.fillna(0)

    item_features["view_count"] = item_features["view_count"].astype(int)
    item_features["purchase_count"] = item_features["purchase_count"].astype(int)
    item_features["rating_count"] = item_features["rating_count"].astype(int)

    # Conversion rate
    item_features["conversion_rate"] = (
        item_features["purchase_count"] / item_features["view_count"].replace(0, np.nan)
    ).fillna(0).round(4)

    # Popularity score: log-scaled view count
    item_features["popularity_score"] = np.log1p(item_features["view_count"]).round(4)

    item_features["avg_rating"] = item_features["avg_rating"].round(3)
    item_features["revenue_generated"] = item_features["revenue_generated"].round(2)

    return item_features


def compute_cooccurrence_features(
    clicks_df: pd.DataFrame, top_n: int = 50
) -> pd.DataFrame:
    """
    Compute product co-occurrence from clickstream sessions.
    Returns DataFrame with product_a, product_b, cooccurrence_count.
    """
    # Use top_n most interacted products to keep the matrix manageable
    top_products = (
        clicks_df["product_id"].value_counts().head(top_n).index.tolist()
    )
    filtered = clicks_df[clicks_df["product_id"].isin(top_products)].copy()

    # Group by user_id — products the same user has interacted with co-occur
    session_products = (
        filtered.groupby("user_id")["product_id"]
        .apply(list)
        .reset_index()
    )

    # Build co-occurrence counts
    cooc = {}
    for _, row in session_products.iterrows():
        prods = list(set(row["product_id"]))
        for i in range(len(prods)):
            for j in range(i + 1, len(prods)):
                pair = tuple(sorted([prods[i], prods[j]]))
                cooc[pair] = cooc.get(pair, 0) + 1

    if not cooc:
        return pd.DataFrame(columns=["product_a", "product_b", "cooccurrence_count"])

    records = [
        {"product_a": a, "product_b": b, "cooccurrence_count": cnt}
        for (a, b), cnt in sorted(cooc.items(), key=lambda x: -x[1])
    ]
    return pd.DataFrame(records)


def build_interaction_matrix(purchases_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build user-item rating matrix (wide format).
    Uses explicit ratings where available; fills implicit interactions with 3.0.
    """
    ratings = purchases_df[["user_id", "product_id", "rating"]].copy()

    # Use median rating as implicit for missing
    median_rating = ratings["rating"].median()
    ratings["rating"] = ratings["rating"].fillna(median_rating if not np.isnan(median_rating) else 3.0)

    # Aggregate (a user may have bought the same product multiple times)
    ratings = ratings.groupby(["user_id", "product_id"])["rating"].mean().reset_index()

    # Pivot to wide format
    matrix = ratings.pivot(index="user_id", columns="product_id", values="rating")
    return matrix
