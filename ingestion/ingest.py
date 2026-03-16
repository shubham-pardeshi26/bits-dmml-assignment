"""
ingest.py — Unified ingestion entry point.
Generates synthetic data if absent, ingests all sources, saves manifest.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from ingestion.ingest_csv import setup_logging, ingest_csv_source
from ingestion.ingest_api import ingest_api_source


def main():
    setup_logging()
    log = logging.getLogger("ingest_csv")
    log.info("=== RecoMart Data Ingestion Pipeline ===")

    # ── Step 1: Generate synthetic CSVs if missing ──────────────────────────
    raw_dir = Path("data/raw/synthetic")
    needed = ["users.csv", "products.csv", "clickstream.csv", "purchases.csv"]
    missing = [f for f in needed if not (raw_dir / f).exists()]

    if missing:
        log.info(f"Synthetic CSVs missing ({missing}), generating now...")
        from ingestion.generate_data import main as generate
        generate()
    else:
        log.info("Synthetic CSVs already present, skipping generation.")

    # ── Step 2: Ingest CSV sources ───────────────────────────────────────────
    manifest = {
        "pipeline": "RecoMart Ingestion",
        "run_at": datetime.now().isoformat(),
        "sources": [],
    }

    csv_sources = [
        ("synthetic", raw_dir / "users.csv", "users"),
        ("synthetic", raw_dir / "products.csv", "products"),
        ("synthetic", raw_dir / "clickstream.csv", "clickstream"),
        ("synthetic", raw_dir / "purchases.csv", "purchases"),
    ]

    for source_name, filepath, data_type in csv_sources:
        try:
            meta = ingest_csv_source(source_name, filepath, data_type)
            meta["status"] = "success"
        except Exception as e:
            log.error(f"Failed to ingest {filepath}: {e}")
            meta = {
                "source": source_name,
                "type": data_type,
                "filepath": str(filepath),
                "status": "error",
                "error": str(e),
                "ingested_at": datetime.now().isoformat(),
            }
        manifest["sources"].append(meta)

    # ── Step 3: Ingest API source ────────────────────────────────────────────
    try:
        api_meta = ingest_api_source()
        api_meta["status"] = "success"
    except Exception as e:
        log.error(f"API ingestion failed: {e}")
        api_meta = {
            "source": "api",
            "status": "error",
            "error": str(e),
            "ingested_at": datetime.now().isoformat(),
        }
    manifest["sources"].append(api_meta)

    # ── Step 4: Save manifest ────────────────────────────────────────────────
    Path("logs").mkdir(parents=True, exist_ok=True)
    manifest_path = Path("logs/ingestion_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # ── Step 5: Print summary ────────────────────────────────────────────────
    print("\n=== Ingestion Summary ===")
    for src in manifest["sources"]:
        status = src.get("status", "?")
        source = src.get("source", "?")
        stype = src.get("type", "?")
        rows = src.get("rows", src.get("reviews_count", "N/A"))
        print(f"  [{status.upper()}] {source}/{stype} — {rows} records")

    print(f"\nManifest saved to: {manifest_path}")
    log.info("Ingestion pipeline complete.")

    # Only fail if CSV sources (critical) errored; API is optional
    csv_errors = [
        s for s in manifest["sources"]
        if s.get("status") == "error" and s.get("source") != "api"
    ]
    api_errors = [s for s in manifest["sources"] if s.get("status") == "error" and s.get("source") == "api"]
    if api_errors:
        log.warning("API ingestion skipped (proxy/network unavailable) — continuing without it.")
    if csv_errors:
        log.error(f"{len(csv_errors)} critical CSV source(s) failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
