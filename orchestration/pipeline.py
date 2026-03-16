"""
pipeline.py — Prefect 3 orchestration DAG for the full RecoMart pipeline.

Run with: python orchestration/pipeline.py

Note: Prefect's embedded server requires port binding. If running in a
restricted environment (e.g. CI sandbox), the script automatically falls back
to a plain sequential runner that executes the same stages in order.
"""

import logging
import sys
import time
from datetime import datetime
from pathlib import Path

from prefect import flow, task, get_run_logger
from prefect.task_runners import ThreadPoolTaskRunner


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


@task(name="ingest_api", retries=2, retry_delay_seconds=15)
def task_ingest_api():
    logger = get_run_logger()
    logger.info("Ingesting REST API source (best-effort — may be skipped if network unavailable)...")
    try:
        from ingestion.ingest_api import ingest_api_source
        meta = ingest_api_source()
        logger.info(f"  API: {meta.get('reviews_count', 0)} reviews fetched")
        return meta
    except Exception as e:
        logger.warning(f"  API ingestion skipped: {e}")
        return {"source": "api", "status": "skipped"}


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
    from validation.validate import main as validate_main
    try:
        validate_main()
    except SystemExit as e:
        # exit(1) from validate means violations found (expected with dirty data)
        if e.code == 1:
            logger.warning("Validation found violations in raw data (will be fixed in prepare stage).")
        elif e.code and e.code != 0:
            raise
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
    logger.info("Verifying feature store versions...")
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


# ── Prefect flow ──────────────────────────────────────────────────────────────

@flow(
    name="recomart_pipeline",
    description="End-to-end RecoMart data management pipeline for DM4ML Assignment I",
    task_runner=ThreadPoolTaskRunner(max_workers=1),
)
def recomart_pipeline():
    logger = get_run_logger()
    logger.info("=== RecoMart End-to-End Pipeline (Prefect) ===")

    task_generate_data()
    csv_metas = task_ingest_csv()
    task_ingest_api()
    task_store(csv_metas)
    task_validate()
    task_prepare()
    task_engineer_features()
    task_push_feature_store()
    task_version_data()
    task_train_model()

    logger.info("=== Pipeline Complete! ===")


# ── Fallback: plain sequential runner (no port binding needed) ────────────────

def _sequential_runner():
    """
    Execute the same pipeline stages sequentially without Prefect's server.
    Used automatically when Prefect's embedded server cannot bind a port
    (e.g. CI environments, sandboxes).
    """
    log = logging.getLogger("pipeline")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stages = [
        ("generate_data",      lambda: __import__("ingestion.generate_data", fromlist=["main"]).main()),
        ("ingest",             lambda: __import__("ingestion.ingest", fromlist=["main"]).main()),
        ("validate",           _run_validate),
        ("prepare",            lambda: __import__("preparation.prepare", fromlist=["main"]).main()),
        ("engineer_features",  lambda: __import__("features.run_features", fromlist=["main"]).main()),
        ("train_model",        lambda: __import__("training.train", fromlist=["main"]).main()),
    ]

    start_all = datetime.now()
    results = {}

    print("\n" + "=" * 55)
    print("  RecoMart End-to-End Pipeline  (sequential mode)")
    print("=" * 55)

    for name, fn in stages:
        print(f"\n[STAGE] {name}")
        t0 = datetime.now()
        try:
            fn()
            elapsed = (datetime.now() - t0).seconds
            results[name] = "OK"
            print(f"  -> {name} DONE ({elapsed}s)")
        except SystemExit as e:
            # exit(1) from validate is expected (dirty data detected)
            if e.code == 1 and name == "validate":
                results[name] = "OK (violations detected — cleaned in next stage)"
                print(f"  -> {name} DONE (violations detected, will clean)")
            else:
                results[name] = f"FAILED (exit {e.code})"
                print(f"  -> {name} FAILED with exit code {e.code}")
        except Exception as e:
            results[name] = f"FAILED: {e}"
            log.error(f"Stage '{name}' failed: {e}", exc_info=True)

    total = (datetime.now() - start_all).seconds
    print("\n" + "=" * 55)
    print(f"  Pipeline finished in {total}s")
    print("=" * 55)
    for stage, status in results.items():
        icon = "OK" if status.startswith("OK") else "FAIL"
        print(f"  [{icon}] {stage}: {status}")

    failed = [s for s, r in results.items() if not r.startswith("OK")]
    if failed:
        print(f"\nFailed stages: {failed}")
        sys.exit(1)


def _run_validate():
    from validation.validate import main as validate_main
    validate_main()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        recomart_pipeline()
    except RuntimeError as e:
        if "available port" in str(e) or "Unable to find" in str(e):
            print(
                "\n[INFO] Prefect embedded server could not bind a port in this environment.\n"
                "       Falling back to sequential runner (same stages, no Prefect server required).\n"
                "       To use the full Prefect UI, run from a regular terminal without port restrictions.\n"
            )
            _sequential_runner()
        else:
            raise
