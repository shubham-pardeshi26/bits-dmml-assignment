"""
dvc_setup.py — DVC initialization, file tracking, and pipeline YAML generation.
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

TRACKED_FILES = [
    "data/processed/clickstream.parquet",
    "data/processed/purchases.parquet",
    "data/processed/products.parquet",
    "data/processed/users.parquet",
    "data/features/user_features.parquet",
    "data/features/item_features.parquet",
    "data/features/cooccurrence_features.parquet",
    "data/features/interaction_matrix.parquet",
    "data/recomart.db",
    "feature_store/",
    "models/svd_model.pkl",
]

DVC_YAML = """stages:
  ingest:
    cmd: python ingestion/ingest.py
    deps:
      - ingestion/ingest.py
      - ingestion/generate_data.py
      - ingestion/ingest_csv.py
      - ingestion/ingest_api.py
    outs:
      - data/raw/synthetic/users.csv
      - data/raw/synthetic/products.csv
      - data/raw/synthetic/clickstream.csv
      - data/raw/synthetic/purchases.csv

  prepare:
    cmd: python preparation/prepare.py
    deps:
      - preparation/prepare.py
      - preparation/cleaner.py
      - preparation/encoder.py
      - preparation/normalizer.py
      - data/raw/synthetic/clickstream.csv
      - data/raw/synthetic/purchases.csv
      - data/raw/synthetic/products.csv
      - data/raw/synthetic/users.csv
    outs:
      - data/processed/clickstream.parquet
      - data/processed/purchases.parquet
      - data/processed/products.parquet
      - data/processed/users.parquet

  features:
    cmd: python features/run_features.py
    deps:
      - features/run_features.py
      - features/engineer.py
      - features/feature_store.py
      - features/db_writer.py
      - data/processed/clickstream.parquet
      - data/processed/purchases.parquet
      - data/processed/products.parquet
    outs:
      - data/features/user_features.parquet
      - data/features/item_features.parquet
      - data/features/interaction_matrix.parquet
      - data/recomart.db

  train:
    cmd: python training/train.py
    deps:
      - training/train.py
      - training/evaluate.py
      - data/features/user_features.parquet
      - data/features/interaction_matrix.parquet
    outs:
      - models/svd_model.pkl
    metrics:
      - reports/evaluation_report.txt:
          cache: false
"""


def _run(cmd: list, check: bool = True) -> subprocess.CompletedProcess:
    """Run a shell command and return the result."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        print(f"  [DVC] WARN: {' '.join(cmd)}\n  stderr: {result.stderr.strip()}")
    return result


def init_dvc_if_needed() -> bool:
    """Initialize DVC if .dvc/ directory is absent."""
    if not Path(".dvc").exists():
        result = _run(["dvc", "init"], check=False)
        if result.returncode == 0:
            print("  [DVC] Initialized DVC")
            return True
        else:
            print(f"  [DVC] init failed: {result.stderr.strip()}")
            return False
    print("  [DVC] Already initialized")
    return True


def add_to_dvc(filepath: str) -> dict:
    """
    Track a file or directory with DVC.
    Returns metadata dict with md5 and size if successful.
    """
    path = Path(filepath)
    if not path.exists():
        return {"path": str(path), "status": "skipped", "reason": "not found"}

    result = _run(["dvc", "add", str(path)], check=False)
    if result.returncode != 0:
        return {"path": str(path), "status": "error", "stderr": result.stderr.strip()}

    # Try to read the generated .dvc file for metadata
    dvc_file = Path(str(path) + ".dvc")
    if dvc_file.exists():
        import yaml
        try:
            with open(dvc_file) as f:
                dvc_meta = yaml.safe_load(f)
            outs = dvc_meta.get("outs", [{}])
            return {
                "path": str(path),
                "status": "tracked",
                "md5": outs[0].get("md5", "?") if outs else "?",
                "size": outs[0].get("size", 0) if outs else 0,
                "tracked_at": datetime.now().isoformat(),
            }
        except Exception:
            pass

    return {"path": str(path), "status": "tracked", "tracked_at": datetime.now().isoformat()}


def track_data_files() -> list:
    """Track all important data/feature/model files with DVC."""
    results = []
    for filepath in TRACKED_FILES:
        print(f"  [DVC] Tracking: {filepath}")
        meta = add_to_dvc(filepath)
        results.append(meta)
        print(f"         -> {meta['status']}")

    # Stage .dvc files with git
    dvc_files = list(Path(".").glob("**/*.dvc"))
    if dvc_files:
        _run(["git", "add"] + [str(f) for f in dvc_files] + [".gitignore"], check=False)
        print(f"  [DVC] Staged {len(dvc_files)} .dvc file(s) with git")

    return results


def create_dvc_pipeline_yaml() -> None:
    """Write dvc.yaml pipeline definition."""
    with open("dvc.yaml", "w") as f:
        f.write(DVC_YAML)
    print("  [DVC] Created dvc.yaml pipeline definition")


def main():
    print("=== DVC Setup & Data Versioning ===")

    if not init_dvc_if_needed():
        print("DVC not available. Install it with: pip install dvc")
        sys.exit(1)

    create_dvc_pipeline_yaml()

    results = track_data_files()

    tracked = sum(1 for r in results if r.get("status") == "tracked")
    skipped = sum(1 for r in results if r.get("status") == "skipped")
    print(f"\nTracked: {tracked}, Skipped (not yet created): {skipped}")
    print("Run 'dvc push' to upload to remote storage.")
    print("Run 'dvc repro' to reproduce the full pipeline.")


if __name__ == "__main__":
    main()
