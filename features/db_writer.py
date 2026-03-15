"""
db_writer.py — SQLAlchemy ORM models and SQLite writer for feature storage.
"""

from pathlib import Path
from typing import List, Optional

import pandas as pd
from sqlalchemy import create_engine, Column, String, Float, Integer, Text
from sqlalchemy.orm import DeclarativeBase, Session

DB_PATH = Path("data/recomart.db")


class Base(DeclarativeBase):
    pass


class UserFeature(Base):
    __tablename__ = "user_features"

    user_id = Column(String, primary_key=True)
    click_count = Column(Integer)
    purchase_count = Column(Integer)
    avg_session_duration = Column(Float)
    unique_products_viewed = Column(Integer)
    purchase_to_click_ratio = Column(Float)
    preferred_device = Column(String)
    days_since_last_click = Column(Integer)
    activity_tier = Column(String)


class ItemFeature(Base):
    __tablename__ = "item_features"

    product_id = Column(String, primary_key=True)
    view_count = Column(Integer)
    purchase_count = Column(Integer)
    avg_rating = Column(Float)
    rating_count = Column(Integer)
    conversion_rate = Column(Float)
    popularity_score = Column(Float)
    revenue_generated = Column(Float)


class CooccurrenceFeature(Base):
    __tablename__ = "cooccurrence_features"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_a = Column(String, index=True)
    product_b = Column(String, index=True)
    cooccurrence_count = Column(Integer)


def get_engine(db_path: Path = DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}", echo=False)


def write_features(
    user_df: pd.DataFrame,
    item_df: pd.DataFrame,
    cooc_df: pd.DataFrame,
    db_path: Path = DB_PATH,
) -> None:
    """Write all feature DataFrames to SQLite using replace strategy."""
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)

    user_df.to_sql("user_features", con=engine, if_exists="replace", index=False)
    item_df.to_sql("item_features", con=engine, if_exists="replace", index=False)
    cooc_df.to_sql("cooccurrence_features", con=engine, if_exists="replace", index=False)

    print(f"  Written to SQLite: {db_path}")
    print(f"    user_features:         {len(user_df):,} rows")
    print(f"    item_features:         {len(item_df):,} rows")
    print(f"    cooccurrence_features: {len(cooc_df):,} rows")


def read_user_features(
    user_ids: Optional[List[str]] = None,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    engine = get_engine(db_path)
    if user_ids:
        placeholders = ",".join(f"'{uid}'" for uid in user_ids)
        query = f"SELECT * FROM user_features WHERE user_id IN ({placeholders})"
    else:
        query = "SELECT * FROM user_features"
    return pd.read_sql(query, con=engine)


def read_item_features(
    product_ids: Optional[List[str]] = None,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    engine = get_engine(db_path)
    if product_ids:
        placeholders = ",".join(f"'{pid}'" for pid in product_ids)
        query = f"SELECT * FROM item_features WHERE product_id IN ({placeholders})"
    else:
        query = "SELECT * FROM item_features"
    return pd.read_sql(query, con=engine)
