"""
data_lake.py — Partitioned data lake manager.
Handles file storage with the scheme: data/raw/<source>/<type>/<timestamp>/
"""

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

LAKE_ROOT = Path("data/raw")


def get_partition_path(source: str, data_type: str, timestamp: Optional[str] = None) -> Path:
    """Return partition path: data/raw/<source>/<type>/<YYYYMMDD_HHMMSS>/"""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return LAKE_ROOT / source / data_type / timestamp


def store_file(
    source_path: Path,
    source: str,
    data_type: str,
    timestamp: Optional[str] = None,
) -> Path:
    """
    Copy a file into the partitioned data lake.
    Writes a _metadata.json sidecar alongside it.
    Returns the destination path.
    """
    source_path = Path(source_path)
    partition = get_partition_path(source, data_type, timestamp)
    partition.mkdir(parents=True, exist_ok=True)

    dest = partition / source_path.name
    shutil.copy2(source_path, dest)

    metadata = {
        "source": source,
        "type": data_type,
        "original_path": str(source_path),
        "stored_at": datetime.now().isoformat(),
        "file_size_bytes": dest.stat().st_size,
        "partition": str(partition),
    }
    with open(partition / "_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return dest


def store_dataframe(
    df: pd.DataFrame,
    source: str,
    data_type: str,
    filename: str,
    timestamp: Optional[str] = None,
) -> Path:
    """
    Save a DataFrame directly into the partitioned data lake as CSV.
    Writes a _metadata.json sidecar.
    Returns the destination path.
    """
    partition = get_partition_path(source, data_type, timestamp)
    partition.mkdir(parents=True, exist_ok=True)

    dest = partition / filename
    df.to_csv(dest, index=False)

    metadata = {
        "source": source,
        "type": data_type,
        "filename": filename,
        "rows": len(df),
        "columns": list(df.columns),
        "stored_at": datetime.now().isoformat(),
        "file_size_bytes": dest.stat().st_size,
        "partition": str(partition),
    }
    with open(partition / "_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return dest


def get_latest_partition(source: str, data_type: str) -> Optional[Path]:
    """Return the most recent partition directory for a source/type combination."""
    base = LAKE_ROOT / source / data_type
    if not base.exists():
        return None

    partitions = sorted(
        [p for p in base.iterdir() if p.is_dir()],
        key=lambda p: p.name,
    )
    return partitions[-1] if partitions else None


def list_partitions(source: Optional[str] = None) -> list:
    """
    List all partitions with their metadata.
    If source is given, filter to that source only.
    """
    results = []

    search_root = LAKE_ROOT / source if source else LAKE_ROOT
    if not search_root.exists():
        return results

    for meta_file in sorted(search_root.rglob("_metadata.json")):
        with open(meta_file) as f:
            meta = json.load(f)
        meta["partition_dir"] = str(meta_file.parent)
        results.append(meta)

    return results


if __name__ == "__main__":
    # Quick smoke test
    print("Partitions in data lake:")
    for p in list_partitions():
        print(f"  {p['source']}/{p['type']} @ {p.get('stored_at', '?')}")
