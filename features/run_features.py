"""
run_features.py — Feature engineering entry point.
Loads processed parquets, computes features, writes to SQLite + Parquet,
initializes FeatureStore, registers groups, pushes v1 and v2.
"""

import logging
import numpy as np
from datetime import datetime
from pathlib import Path

import pandas as pd

from ingestion.ingest_csv import setup_logging
from features.engineer import (
    compute_user_activity_features,
    compute_item_features,
    compute_cooccurrence_features,
    build_interaction_matrix,
)
from features.db_writer import write_features
from features.feature_store import FeatureStore

PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")


def load_processed(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed file not found: {path}. Run prepare.py first.")
    return pd.read_parquet(path)


def main():
    setup_logging()
    log = logging.getLogger("ingest_csv")
    log.info("=== RecoMart Feature Engineering Pipeline ===")

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load processed data ──────────────────────────────────────────────────
    clicks = load_processed("clickstream")
    purchases = load_processed("purchases")
    products = load_processed("products")

    # Restore user_id and product_id if encoded — look for them
    # The cleaned data should have user_id / product_id as strings
    log.info(f"Loaded: clicks={len(clicks):,}, purchases={len(purchases):,}, products={len(products):,}")

    # ── Restore original IDs if necessary ───────────────────────────────────
    # After label encoding, user_id / product_id become integers.
    # We re-load raw versions for ID columns only.
    raw_clicks = pd.read_csv("data/raw/synthetic/clickstream.csv")
    raw_purchases = pd.read_csv("data/raw/synthetic/purchases.csv")
    raw_products = pd.read_csv("data/raw/synthetic/products.csv")

    # Drop rows with null user_ids that were removed in preparation
    raw_clicks = raw_clicks.dropna(subset=["user_id"]).reset_index(drop=True)
    raw_purchases = raw_purchases.dropna(subset=["user_id"]).reset_index(drop=True)
    raw_clicks = raw_clicks.drop_duplicates().reset_index(drop=True)

    # Use raw data for ID-based feature computation (cleaner has same row order after drop)
    # Align lengths
    min_len_clicks = min(len(clicks), len(raw_clicks))
    min_len_purchases = min(len(purchases), len(raw_purchases))

    raw_clicks_aligned = raw_clicks.iloc[:min_len_clicks].copy()
    raw_purchases_aligned = raw_purchases.iloc[:min_len_purchases].copy()

    # Add numeric features from processed back
    for col in ["duration_seconds"]:
        if col in clicks.columns:
            raw_clicks_aligned[col] = clicks[col].values[:min_len_clicks]

    for col in ["rating", "unit_price", "total_price", "quantity"]:
        if col in purchases.columns:
            raw_purchases_aligned[col] = purchases[col].values[:min_len_purchases]

    # ── Compute features ─────────────────────────────────────────────────────
    log.info("Computing user activity features...")
    user_feats = compute_user_activity_features(raw_clicks_aligned, raw_purchases_aligned)
    log.info(f"  User features: {len(user_feats):,} users, {len(user_feats.columns)} features")

    log.info("Computing item features...")
    item_feats = compute_item_features(raw_clicks_aligned, raw_purchases_aligned, raw_products)
    log.info(f"  Item features: {len(item_feats):,} items, {len(item_feats.columns)} features")

    log.info("Computing co-occurrence features...")
    cooc_feats = compute_cooccurrence_features(raw_clicks_aligned, top_n=50)
    log.info(f"  Co-occurrence pairs: {len(cooc_feats):,}")

    log.info("Building interaction matrix...")
    interaction_matrix = build_interaction_matrix(raw_purchases_aligned)
    log.info(f"  Interaction matrix: {interaction_matrix.shape[0]} users x {interaction_matrix.shape[1]} items")

    # ── Save feature files ───────────────────────────────────────────────────
    user_feats.to_parquet(FEATURES_DIR / "user_features.parquet", index=False)
    item_feats.to_parquet(FEATURES_DIR / "item_features.parquet", index=False)
    cooc_feats.to_parquet(FEATURES_DIR / "cooccurrence_features.parquet", index=False)
    interaction_matrix.to_parquet(FEATURES_DIR / "interaction_matrix.parquet")
    log.info(f"Feature files saved to {FEATURES_DIR}")

    # ── Write to SQLite ──────────────────────────────────────────────────────
    log.info("Writing features to SQLite...")
    write_features(user_feats, item_feats, cooc_feats)

    # ── Initialize Feature Store ─────────────────────────────────────────────
    log.info("Initializing Feature Store...")
    store = FeatureStore()

    store.register_feature_group(
        name="user_features",
        entity="user_id",
        features=list(user_feats.columns),
        description="User-level activity and engagement features",
    )
    store.register_feature_group(
        name="item_features",
        entity="product_id",
        features=list(item_feats.columns),
        description="Item-level popularity, conversion, and revenue features",
    )
    store.register_feature_group(
        name="cooccurrence_features",
        entity="product_pair",
        features=list(cooc_feats.columns),
        description="Product co-occurrence counts from session data",
    )

    # Push v1
    log.info("Pushing v1 features...")
    store.push_features("user_features", user_feats)
    store.push_features("item_features", item_feats)
    store.push_features("cooccurrence_features", cooc_feats)

    # Push v2 with slight perturbation (simulate updated features)
    log.info("Pushing v2 features (simulated update)...")
    user_feats_v2 = user_feats.copy()
    user_feats_v2["click_count"] = (user_feats_v2["click_count"] * np.random.uniform(0.98, 1.02, len(user_feats_v2))).round().astype(int)
    user_feats_v2["avg_session_duration"] = (user_feats_v2["avg_session_duration"] * np.random.uniform(0.97, 1.03, len(user_feats_v2))).round(2)
    store.push_features("user_features", user_feats_v2)

    item_feats_v2 = item_feats.copy()
    item_feats_v2["popularity_score"] = (item_feats_v2["popularity_score"] * np.random.uniform(0.95, 1.05, len(item_feats_v2))).round(4)
    store.push_features("item_features", item_feats_v2)

    store.push_features("cooccurrence_features", cooc_feats)  # no change for v2

    # ── Describe registry ────────────────────────────────────────────────────
    store.describe()

    # ── Record lineage ────────────────────────────────────────────────────────
    try:
        from versioning.lineage import LineageTracker
        tracker = LineageTracker()
        for fg_name, df in [
            ("user_features", user_feats),
            ("item_features", item_feats),
            ("cooccurrence_features", cooc_feats),
        ]:
            tracker.record_feature_computation(
                feature_group=fg_name,
                input_files=[
                    str(PROCESSED_DIR / "clickstream.parquet"),
                    str(PROCESSED_DIR / "purchases.parquet"),
                ],
                output_path=str(FEATURES_DIR / f"{fg_name}.parquet"),
                version=2,
                row_count=len(df),
            )
    except Exception as e:
        log.warning(f"Lineage tracking skipped: {e}")

    log.info("Feature engineering complete.")
    print(f"\nFeature files: {FEATURES_DIR}")
    print(f"SQLite DB:     data/recomart.db")
    print(f"Feature store: feature_store/")


if __name__ == "__main__":
    main()
