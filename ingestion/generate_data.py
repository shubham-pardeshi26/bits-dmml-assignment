"""
generate_data.py — Synthetic data generator for RecoMart pipeline.
Produces users, products, clickstream, and purchase CSVs with deliberate
data quality issues for downstream validation to detect.
"""

import os
import random
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUTPUT_DIR = Path("data/raw/synthetic")


def generate_users(n: int = 500) -> pd.DataFrame:
    genders = ["M", "F", "Other"]
    cities = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Pune", "Hyderabad", "Kolkata"]
    tiers = ["Bronze", "Silver", "Gold", "Platinum"]

    signup_start = datetime(2020, 1, 1)
    records = []
    for i in range(1, n + 1):
        signup = signup_start + timedelta(days=random.randint(0, 1460))
        records.append({
            "user_id": f"U{i:04d}",
            "age": random.randint(18, 65),
            "gender": random.choice(genders),
            "city": random.choice(cities),
            "signup_date": signup.strftime("%Y-%m-%d"),
            "membership_tier": random.choice(tiers),
        })
    return pd.DataFrame(records)


def generate_products(n: int = 200) -> pd.DataFrame:
    categories = ["Electronics", "Clothing", "Books", "Home", "Sports", "Beauty", "Toys"]
    records = []
    for i in range(1, n + 1):
        cat = random.choice(categories)
        records.append({
            "product_id": f"P{i:04d}",
            "name": f"{cat} Item {i}",
            "category": cat,
            "price": round(random.uniform(50, 5000), 2),
            "avg_rating": round(random.uniform(1.0, 5.0), 2),
            "stock": random.randint(0, 500),
        })
    return pd.DataFrame(records)


def generate_clickstream(
    users: pd.DataFrame, products: pd.DataFrame, n: int = 5000
) -> pd.DataFrame:
    """Generate clickstream with ~5% null user_ids and ~3% duplicate rows."""
    event_types = ["view", "add_to_cart", "wishlist", "search", "share"]
    devices = ["mobile", "desktop", "tablet"]
    user_ids = users["user_id"].tolist()
    product_ids = products["product_id"].tolist()
    start = datetime(2023, 1, 1)

    records = []
    for i in range(1, n + 1):
        ts = start + timedelta(
            days=random.randint(0, 365),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
        )
        records.append({
            "session_id": f"S{i:06d}",
            "user_id": random.choice(user_ids),
            "product_id": random.choice(product_ids),
            "event_type": random.choice(event_types),
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": random.randint(5, 600),
            "device": random.choice(devices),
        })

    df = pd.DataFrame(records)

    # Inject ~5% null user_ids
    null_mask = np.random.random(len(df)) < 0.05
    df.loc[null_mask, "user_id"] = np.nan

    # Inject ~3% duplicate rows
    n_dups = int(n * 0.03)
    dup_indices = np.random.choice(df.index, size=n_dups, replace=False)
    dup_rows = df.iloc[dup_indices].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)

    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def generate_purchases(
    users: pd.DataFrame, products: pd.DataFrame, n: int = 2000
) -> pd.DataFrame:
    """Generate purchases with ~20% null ratings and ~1% out-of-range ratings."""
    payment_methods = ["Credit Card", "Debit Card", "UPI", "Netbanking", "COD"]
    user_ids = users["user_id"].tolist()
    product_ids = products["product_id"].tolist()
    price_map = dict(zip(products["product_id"], products["price"]))
    start = datetime(2023, 1, 1)

    records = []
    for i in range(1, n + 1):
        pid = random.choice(product_ids)
        qty = random.randint(1, 5)
        unit = price_map[pid]
        ts = start + timedelta(
            days=random.randint(0, 365),
            hours=random.randint(0, 23),
        )
        records.append({
            "purchase_id": f"PUR{i:05d}",
            "user_id": random.choice(user_ids),
            "product_id": pid,
            "quantity": qty,
            "unit_price": unit,
            "total_price": round(unit * qty, 2),
            "purchase_date": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "payment_method": random.choice(payment_methods),
            "rating": round(random.uniform(1.0, 5.0), 1),
        })

    df = pd.DataFrame(records)

    # Inject ~20% null ratings
    null_mask = np.random.random(len(df)) < 0.20
    df.loc[null_mask, "rating"] = np.nan

    # Inject ~1% out-of-range ratings (>5.0)
    oor_mask = np.random.random(len(df)) < 0.01
    df.loc[oor_mask, "rating"] = round(random.uniform(5.1, 10.0), 1)

    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic data...")
    users = generate_users(500)
    products = generate_products(200)
    clicks = generate_clickstream(users, products, 5000)
    purchases = generate_purchases(users, products, 2000)

    users.to_csv(OUTPUT_DIR / "users.csv", index=False)
    products.to_csv(OUTPUT_DIR / "products.csv", index=False)
    clicks.to_csv(OUTPUT_DIR / "clickstream.csv", index=False)
    purchases.to_csv(OUTPUT_DIR / "purchases.csv", index=False)

    print(f"  users:      {len(users):,} rows  -> {OUTPUT_DIR}/users.csv")
    print(f"  products:   {len(products):,} rows  -> {OUTPUT_DIR}/products.csv")
    print(f"  clickstream:{len(clicks):,} rows  -> {OUTPUT_DIR}/clickstream.csv")
    print(f"  purchases:  {len(purchases):,} rows  -> {OUTPUT_DIR}/purchases.csv")
    print("Done.")


if __name__ == "__main__":
    main()
