"""
ingest_csv.py — CSV ingestion with retry logic, checksum, and logging.
"""

import hashlib
import json
import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pandas as pd
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_log,
    after_log,
)

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("ingest_csv")


def setup_logging() -> logging.Logger:
    """Configure rotating file handler + console handler."""
    log = logging.getLogger("ingest_csv")
    log.setLevel(logging.DEBUG)

    if log.handlers:
        return log

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Rotating file handler (10 MB max, 5 backups)
    fh = RotatingFileHandler(
        LOGS_DIR / "ingestion.log", maxBytes=10 * 1024 * 1024, backupCount=5
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    log.addHandler(fh)
    log.addHandler(ch)
    return log


def compute_checksum(filepath: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


@retry(
    retry=retry_if_exception_type((IOError, OSError, pd.errors.ParserError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    before=before_log(logger, logging.DEBUG),
    after=after_log(logger, logging.DEBUG),
    reraise=True,
)
def read_csv_with_retry(filepath: Path) -> pd.DataFrame:
    """Read a CSV file with retry on transient IO errors."""
    log = logging.getLogger("ingest_csv")
    log.debug(f"Attempting to read CSV: {filepath}")
    df = pd.read_csv(filepath)
    log.info(f"Successfully read {filepath} — {len(df):,} rows, {len(df.columns)} cols")
    return df


def ingest_csv_source(
    source_name: str, filepath: Path, data_type: str
) -> dict:
    """
    Ingest a single CSV file. Returns metadata dict.
    """
    log = logging.getLogger("ingest_csv")
    log.info(f"Ingesting CSV source: source={source_name}, type={data_type}, file={filepath}")

    filepath = Path(filepath)
    if not filepath.exists():
        log.error(f"File not found: {filepath}")
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    df = read_csv_with_retry(filepath)
    checksum = compute_checksum(filepath)
    file_size = filepath.stat().st_size

    metadata = {
        "source": source_name,
        "type": data_type,
        "rows": len(df),
        "cols": len(df.columns),
        "columns": list(df.columns),
        "checksum_sha256": checksum,
        "filepath": str(filepath),
        "file_size_bytes": file_size,
        "ingested_at": datetime.now().isoformat(),
    }

    log.info(
        f"Ingested {source_name}/{data_type}: {metadata['rows']:,} rows, "
        f"checksum={checksum[:12]}..."
    )
    return metadata


if __name__ == "__main__":
    setup_logging()
    meta = ingest_csv_source(
        "synthetic", Path("data/raw/synthetic/users.csv"), "users"
    )
    print(json.dumps(meta, indent=2))
