"""
pipeline.py — Prefect v2 orchestration DAG for the full RecoMart pipeline.

Run with: python orchestration/pipeline.py
"""

import sys
import time
from pathlib import Path

from prefect import flow, task, get_run_logger
from prefect.task_runners import SequentialTaskRunner


# ── Task definitions ──────────────────────────────────────────────────────────

@task(name="generate_data", retries=2, retry_delay_seconds=5)
def task_generate_data():
    logger = get_run_logger()
    logger.info("Generating synthetic data...")
    from ingestion.generate_data import main as gen_main
    gen_main()
    logger.info("Synthetic data generation complete.")


@task(name="ingest_csv", retries=3, retry_delay_seconds=10)
def task_ingest_csv():
    logger = get_run_logger()
    logger.info("Ingesting CSV sources...")
    from ingestion.ingest_csv import setup_logging, ingest_csv_source
    setup_logging()

    raw_dir = Path("data/raw/synthetic")
    sources = [
        ("synthetic", raw_dir / "users.csv", "users"),
        ("synthetic", raw_dir / "products.csv", "products"),
        ("synthetic", raw_dir / "clickstream.csv", "clickstream"),
        ("synthetic", raw_dir / "purchases.csv", "purchases"),
    ]
    results = []
    for source_name, filepath, data_type in sources:
        meta = ingest_csv_source(source_name, filepath, data_type)
        logger.info(f"  Ingested {source_name}/{data_type}: {meta['rows']:,} rows")
        results.append(meta)
    return results


@task(name="ingest_api", retries=5, retry_delay_seconds=15)
def task_ingest_api():
    logger = get_run_logger()
    logger.info("Ingesting REST API source...")
    from ingestion.ingest_api import ingest_api_source
    meta = ingest_api_source()
    logger.info(f"  API: {meta.get('reviews_count', 0)} reviews fetched")
    return meta


@task(name="store_to_lake", retries=2, retry_delay_seconds=5)
def task_store(csv_metas: list):
    logger = get_run_logger()
    logger.info("Storing files to partitioned data lake...")
    from storage.data_lake import store_file

    for meta in csv_metas:
        if meta.get("status") == "error":
            continue
        try:
            dest = store_file(
                source_path=Path(meta["filepath"]),
                source=meta["source"],
                data_type=meta["type"],
            )
            logger.info(f"  Stored {meta['type']} -> {dest}")
        except Exception as e:
            logger.warning(f"  Could not store {meta.get('filepath', '?')}: {e}")


@task(name="validate", retries=2, retry_delay_seconds=5)
def task_validate():
    logger = get_run_logger()
    logger.info("Running data validation...")
    import subprocess
    result = subprocess.run(
        [sys.executable, "validation/validate.py"],
        capture_output=True, text=True
    )
    if result.stdout:
        for line in result.stdout.strip().split("\n"):
            logger.info(f"  [validate] {line}")
    if result.returncode != 0 and result.returncode != 1:
        raise RuntimeError(f"Validation script failed with code {result.returncode}")
    logger.info("Validation complete.")


@task(name="prepare", retries=2, retry_delay_seconds=5)
def task_prepare():
    logger = get_run_logger()
    logger.info("Running data preparation...")
    from preparation.prepare import main as prepare_main
    prepare_main()
    logger.info("Preparation complete.")


@task(name="engineer_features", retries=2, retry_delay_seconds=10)
def task_engineer_features():
    logger = get_run_logger()
    logger.info("Engineering features...")
    from features.run_features import main as features_main
    features_main()
    logger.info("Feature engineering complete.")


@task(name="push_feature_store", retries=2, retry_delay_seconds=5)
def task_push_feature_store():
    logger = get_run_logger()
    logger.info("Feature store push already handled in run_features.py")
    # Feature store push is part of run_features.py; this task verifies it
    from features.feature_store import FeatureStore
    store = FeatureStore()
    groups = store._registry.get("feature_groups", {})
    for name, meta in groups.items():
        n_versions = len(meta.get("versions", []))
        logger.info(f"  Feature group '{name}': {n_versions} version(s)")


@task(name="version_data", retries=2, retry_delay_seconds=5)
def task_version_data():
    logger = get_run_logger()
    logger.info("Setting up DVC versioning...")
    try:
        from versioning.dvc_setup import init_dvc_if_needed, track_data_files, create_dvc_pipeline_yaml
        init_dvc_if_needed()
        create_dvc_pipeline_yaml()
        results = track_data_files()
        tracked = sum(1 for r in results if r.get("status") == "tracked")
        logger.info(f"  DVC: tracked {tracked} file(s)")
    except Exception as e:
        logger.warning(f"  DVC versioning skipped: {e}")


@task(name="train_model", retries=2, retry_delay_seconds=15)
def task_train_model():
    logger = get_run_logger()
    logger.info("Training SVD recommendation model...")
    from training.train import main as train_main
    train_main()
    logger.info("Training complete.")


# ── Main flow ─────────────────────────────────────────────────────────────────

@flow(
    name="recomart_pipeline",
    description="End-to-end RecoMart data management pipeline for DM4ML Assignment I",
    task_runner=SequentialTaskRunner(),
)
def recomart_pipeline():
    logger = get_run_logger()
    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║  RecoMart End-to-End Pipeline                   ║")
    logger.info("╚══════════════════════════════════════════════════╝")

    # Stage 1: Generate synthetic data
    task_generate_data()

    # Stage 2: Ingest (CSV and API run sequentially here;
    # swap to ConcurrentTaskRunner for parallelism)
    csv_metas = task_ingest_csv()
    api_meta = task_ingest_api()

    # Stage 3: Store to data lake
    task_store(csv_metas)

    # Stage 4: Validate
    task_validate()

    # Stage 5: Prepare
    task_prepare()

    # Stage 6: Feature engineering + feature store
    task_engineer_features()
    task_push_feature_store()

    # Stage 7: Data versioning
    task_version_data()

    # Stage 8: Model training
    task_train_model()

    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║  Pipeline Complete!                             ║")
    logger.info("╚══════════════════════════════════════════════════╝")


if __name__ == "__main__":
    recomart_pipeline()
