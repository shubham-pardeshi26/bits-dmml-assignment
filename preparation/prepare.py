"""
prepare.py — Data preparation entry point.
Loads raw CSVs, cleans, encodes, normalizes, saves processed parquets.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from ingestion.ingest_csv import setup_logging
from preparation.cleaner import (
    clean_clickstream, clean_purchases, clean_products, clean_users
)
from preparation.encoder import encode_all
from preparation.normalizer import normalize_all

PROCESSED_DIR = Path("data/processed")
RAW_DIR = Path("data/raw/synthetic")


def load_raw(name: str) -> pd.DataFrame:
    """Load raw CSV from synthetic source."""
    path = RAW_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Raw file not found: {path}")
    return pd.read_csv(path)


def save_processed(df: pd.DataFrame, name: str) -> Path:
    """Save cleaned DataFrame as Parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(out_path, index=False)
    return out_path


def main():
    setup_logging()
    log = logging.getLogger("ingest_csv")
    log.info("=== RecoMart Data Preparation Pipeline ===")

    datasets = {
        "clickstream": (load_raw, clean_clickstream),
        "purchases": (load_raw, clean_purchases),
        "products": (load_raw, clean_products),
        "users": (load_raw, clean_users),
    }

    lineage_records = []

    for name, (loader, cleaner) in datasets.items():
        log.info(f"\nProcessing '{name}'...")

        # Load
        df = loader(name)
        rows_before = len(df)
        log.info(f"  Loaded {rows_before:,} rows")

        # Clean
        df = cleaner(df)
        rows_after_clean = len(df)

        # Encode (skip datetime columns — they can't be encoded numerically)
        df_enc, enc_info = encode_all(df, name)
        log.info(f"  Encoded {len(enc_info)} column groups")

        # Normalize
        df_norm, scalers = normalize_all(df_enc, name)
        log.info(f"  Normalized with {len(scalers)} scaler(s)")

        # Save
        out_path = save_processed(df_norm, name)
        log.info(f"  Saved -> {out_path} ({rows_after_clean:,} rows)")

        lineage_records.append({
            "stage": "preparation",
            "dataset": name,
            "rows_before": rows_before,
            "rows_after": rows_after_clean,
            "output_path": str(out_path),
            "processed_at": datetime.now().isoformat(),
        })

        print(f"  [{name}] {rows_before:,} → {rows_after_clean:,} rows  ->  {out_path}")

    # Record lineage
    try:
        from versioning.lineage import LineageTracker
        tracker = LineageTracker()
        for rec in lineage_records:
            tracker.record_transformation(
                stage=rec["stage"],
                inputs=[str(RAW_DIR / f"{rec['dataset']}.csv")],
                outputs=[rec["output_path"]],
                operation="clean+encode+normalize",
                rows_before=rec["rows_before"],
                rows_after=rec["rows_after"],
            )
    except Exception as e:
        log.warning(f"Lineage tracking skipped: {e}")

    log.info("\nData preparation complete.")
    print(f"\nProcessed files saved to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
