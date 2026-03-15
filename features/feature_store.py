"""
feature_store.py — Custom feature store with versioned Parquet snapshots and JSON registry.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

STORE_ROOT = Path("feature_store")
REGISTRY_PATH = STORE_ROOT / "registry.json"


class FeatureStore:
    """
    Lightweight feature store backed by versioned Parquet files and a JSON registry.
    """

    def __init__(self, store_root: Path = STORE_ROOT):
        self.store_root = Path(store_root)
        self.store_root.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.store_root / "registry.json"
        self._load_registry()

    # ── Registry helpers ───────────────────────────────────────────────────

    def _load_registry(self):
        if self.registry_path.exists():
            with open(self.registry_path) as f:
                self._registry = json.load(f)
        else:
            self._registry = {"feature_groups": {}}

    def _save_registry(self):
        with open(self.registry_path, "w") as f:
            json.dump(self._registry, f, indent=2)

    # ── Public API ─────────────────────────────────────────────────────────

    def register_feature_group(
        self,
        name: str,
        entity: str,
        features: List[str],
        description: str = "",
    ) -> None:
        """Register a feature group in the registry (creates if not exists)."""
        if name not in self._registry["feature_groups"]:
            self._registry["feature_groups"][name] = {
                "entity": entity,
                "features": features,
                "description": description,
                "registered_at": datetime.now().isoformat(),
                "versions": [],
            }
            print(f"  [FeatureStore] Registered feature group: '{name}'")
        else:
            # Update metadata but keep versions
            self._registry["feature_groups"][name]["features"] = features
            self._registry["feature_groups"][name]["description"] = description
        self._save_registry()

    def push_features(self, name: str, df: pd.DataFrame) -> int:
        """
        Save a DataFrame as the next version of a feature group.
        Returns the new version number.
        """
        if name not in self._registry["feature_groups"]:
            raise KeyError(f"Feature group '{name}' not registered. Call register_feature_group first.")

        versions = self._registry["feature_groups"][name]["versions"]
        version_num = len(versions) + 1
        version_dir = self.store_root / "store" / f"v{version_num}"
        version_dir.mkdir(parents=True, exist_ok=True)

        parquet_path = version_dir / f"{name}.parquet"
        df.to_parquet(parquet_path, index=False)

        version_meta = {
            "version": version_num,
            "pushed_at": datetime.now().isoformat(),
            "row_count": len(df),
            "parquet_path": str(parquet_path),
            "schema": {col: str(dt) for col, dt in df.dtypes.items()},
        }
        versions.append(version_meta)
        self._save_registry()

        print(
            f"  [FeatureStore] Pushed '{name}' v{version_num}: "
            f"{len(df):,} rows -> {parquet_path}"
        )
        return version_num

    def get_features(self, name: str, version: str = "latest") -> pd.DataFrame:
        """
        Load features for a given group and version.
        version: 'latest' or integer version number.
        """
        if name not in self._registry["feature_groups"]:
            raise KeyError(f"Feature group '{name}' not found in registry.")

        versions = self._registry["feature_groups"][name]["versions"]
        if not versions:
            raise ValueError(f"No versions pushed for '{name}'.")

        if version == "latest":
            meta = versions[-1]
        else:
            v = int(version)
            matching = [m for m in versions if m["version"] == v]
            if not matching:
                raise ValueError(f"Version {v} not found for '{name}'.")
            meta = matching[0]

        return pd.read_parquet(meta["parquet_path"])

    def get_features_for_training(
        self, user_ids: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Join user features + item features with the interaction matrix for model training.
        Returns long-format: user_id, product_id, rating, + user features.
        """
        users_df = self.get_features("user_features")
        items_df = self.get_features("item_features")

        # Load interaction matrix
        interactions_path = Path("data/features/interaction_matrix.parquet")
        if not interactions_path.exists():
            raise FileNotFoundError("Interaction matrix not found. Run run_features.py first.")

        matrix = pd.read_parquet(interactions_path)
        # Convert wide matrix to long format
        ratings_long = matrix.reset_index().melt(
            id_vars="user_id", var_name="product_id", value_name="rating"
        ).dropna(subset=["rating"])

        if user_ids:
            ratings_long = ratings_long[ratings_long["user_id"].isin(user_ids)]

        # Merge with user features
        result = ratings_long.merge(
            users_df[["user_id", "click_count", "purchase_count",
                       "avg_session_duration", "activity_tier"]],
            on="user_id", how="left"
        )
        return result

    def get_features_for_inference(
        self, user_id: str, top_n: int = 20
    ) -> pd.DataFrame:
        """
        Point lookup for a single user + top candidate items.
        Returns merged user features + item features.
        """
        users_df = self.get_features("user_features")
        items_df = self.get_features("item_features")

        user_row = users_df[users_df["user_id"] == user_id]
        if user_row.empty:
            raise KeyError(f"User '{user_id}' not found in feature store.")

        top_items = items_df.nlargest(top_n, "popularity_score")

        # Cross join user with top items
        user_row = user_row.assign(_key=1)
        top_items = top_items.assign(_key=1)
        merged = user_row.merge(top_items, on="_key").drop(columns=["_key"])

        return merged

    def list_versions(self, name: str) -> List[dict]:
        """Return version metadata list for a feature group."""
        if name not in self._registry["feature_groups"]:
            return []
        return self._registry["feature_groups"][name]["versions"]

    def describe(self) -> None:
        """Print a summary table of the registry."""
        print("\n=== Feature Store Registry ===")
        groups = self._registry.get("feature_groups", {})
        if not groups:
            print("  (empty)")
            return

        print(f"  {'Group':<25} {'Entity':<15} {'Features':<5} {'Versions':<10} {'Latest Rows'}")
        print("  " + "-" * 70)
        for name, meta in groups.items():
            n_versions = len(meta["versions"])
            latest_rows = meta["versions"][-1]["row_count"] if n_versions else 0
            print(
                f"  {name:<25} {meta['entity']:<15} "
                f"{len(meta['features']):<5} {n_versions:<10} {latest_rows:,}"
            )
        print()
