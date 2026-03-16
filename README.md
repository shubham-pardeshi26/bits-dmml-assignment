# RecoMart — End-to-End Data Management Pipeline

**Course:** Data Management for Machine Learning (DM4ML) — Assignment I (25%)

RecoMart is a complete ML data pipeline for a fictional e-commerce recommendation system. It covers every stage from raw data ingestion through to a trained collaborative filtering model, orchestrated end-to-end with Prefect.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Running the Pipeline](#running-the-pipeline)
  - [Full Pipeline](#full-pipeline)
  - [Individual Stages](#individual-stages)
- [Dataset](#dataset)
- [Data Validation Results](#data-validation-results)
- [Feature Store](#feature-store)
- [Model Results](#model-results)
- [Data Versioning](#data-versioning)
- [Experiment Tracking](#experiment-tracking)
- [Key Design Decisions](#key-design-decisions)

---

## Overview

| Component | Implementation |
|---|---|
| Ingestion | Python + `tenacity` retry logic, SHA-256 checksums |
| Storage | Partitioned data lake (`data/raw/<source>/<type>/<timestamp>/`) |
| Validation | Custom schema, null, range, and duplicate checks + HTML report |
| Preparation | Deduplication, null imputation, label/one-hot encoding, min-max/z-score scaling |
| Feature Engineering | User activity features, item popularity features, product co-occurrence |
| Feature Store | Custom versioned Parquet snapshots + JSON registry |
| Data Versioning | DVC with local remote + full lineage audit trail |
| Model Training | Truncated SVD (scipy) collaborative filtering |
| Experiment Tracking | MLflow (metrics, params, model artifact) |
| Orchestration | Prefect 3 `@flow` / `@task` with retry logic |

---

## Pipeline Architecture

```
Raw CSVs + REST API
       │
       ▼
  [1] Ingestion          CSV ingestion with retry & SHA-256 checksum
       │                 API ingestion (JSONPlaceholder /posts, /users)
       ▼
  [2] Raw Storage        Partitioned data lake: data/raw/<source>/<type>/<ts>/
       │
       ▼
  [3] Validation         Schema checks · null checks · range checks · HTML report
       │                 Detects injected dirty data (5% null user_ids,
       │                 1% out-of-range ratings, 3% duplicate rows)
       ▼
  [4] Preparation        Dedup · null imputation · type casting · encoding · scaling
       │                 Output: data/processed/*.parquet
       ▼
  [5] Feature Engineering
       │                 User activity features (9 features, 500 users)
       │                 Item features (8 features, 200 items)
       │                 Product co-occurrence (1,044 pairs)
       │                 User-item interaction matrix (488 × 200)
       ▼
  [6] Feature Store      Versioned Parquet snapshots · JSON registry
       │                 SQLite via SQLAlchemy (3 tables)
       ▼
  [7] Data Versioning    DVC tracking · dvc.yaml pipeline · lineage.json audit trail
       │
       ▼
  [8] Model Training     scipy SVD (n_factors=50) · 5-fold CV · MLflow tracking
                         Precision@K · Recall@K · NDCG@K evaluation
```

---

## Project Structure

```
DMML/
├── requirements.txt
├── setup.sh                        # One-shot bootstrap
├── pyproject.toml
├── dvc.yaml                        # DVC pipeline stages
│
├── ingestion/
│   ├── generate_data.py            # Synthetic data generator (with injected dirty data)
│   ├── ingest_csv.py               # CSV ingestion + retry + checksum
│   ├── ingest_api.py               # REST API ingestion + retry
│   └── ingest.py                   # Unified entry point
│
├── storage/
│   └── data_lake.py                # Partitioned lake manager
│
├── validation/
│   ├── profiler.py                 # Data profiling (nulls, stats, outliers)
│   ├── validator.py                # Schema / range / null / duplicate checks
│   └── validate.py                 # Entry point + HTML report generator
│
├── preparation/
│   ├── cleaner.py                  # Dedup, null handling, outlier removal
│   ├── encoder.py                  # Label encoding + one-hot encoding
│   ├── normalizer.py               # Min-max and z-score scaling
│   ├── prepare.py                  # Entry point
│   └── eda.ipynb                   # EDA notebook (8 figures)
│
├── features/
│   ├── engineer.py                 # User activity, item, co-occurrence features
│   ├── db_writer.py                # SQLAlchemy ORM → SQLite
│   ├── feature_store.py            # Versioned feature store class
│   └── run_features.py             # Entry point
│
├── versioning/
│   ├── lineage.py                  # LineageTracker (append-only JSON log)
│   └── dvc_setup.py                # DVC init + file tracking + dvc.yaml
│
├── training/
│   ├── evaluate.py                 # Precision@K, Recall@K, NDCG@K
│   └── train.py                    # SVD training + MLflow experiment logging
│
├── orchestration/
│   └── pipeline.py                 # Prefect 3 flow (with sequential fallback)
│
├── data/
│   ├── raw/                        # Partitioned lake (git-ignored, DVC-tracked)
│   ├── processed/                  # Cleaned parquets (git-ignored, DVC-tracked)
│   └── features/                   # Feature parquets + interaction matrix
│
├── feature_store/
│   ├── registry.json               # Feature group metadata (committed to git)
│   └── store/                      # Versioned parquet snapshots (DVC-tracked)
│
├── models/
│   └── svd_model.pkl               # Trained model (DVC-tracked)
│
├── logs/
│   ├── ingestion_manifest.json     # Per-run ingestion manifest
│   ├── lineage.json                # Full pipeline audit trail
│   └── validation.log              # Validation run log
│
└── reports/
    ├── data_quality_report.html    # Validation HTML report
    ├── evaluation_report.txt       # Model metrics
    └── eda_figures/                # EDA plots (8 PNGs)
```

---

## Tech Stack

| Layer | Library |
|---|---|
| Data manipulation | `pandas`, `numpy`, `pyarrow` |
| Feature storage | `sqlalchemy` (SQLite ORM) |
| HTTP / retry | `requests`, `tenacity` |
| Visualisation | `matplotlib`, `seaborn` |
| ML | `scipy` (SVD), `scikit-learn` (encoders, scalers, CV) |
| Experiment tracking | `mlflow` |
| Orchestration | `prefect` 3 |
| Data versioning | `dvc` |
| Model persistence | `joblib` |

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd DMML

# 2. Create virtual environment and install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the full pipeline
python orchestration/pipeline.py
```

> **Note:** The pipeline auto-generates all synthetic data on first run.
> No external datasets or API keys are required. The REST API ingestion
> (JSONPlaceholder) is best-effort and gracefully skipped if the network
> is unavailable.

---

## Running the Pipeline

### Full Pipeline

```bash
python orchestration/pipeline.py
```

This executes all stages sequentially via Prefect. If Prefect's embedded server
cannot bind a port (e.g. in a CI sandbox), it automatically falls back to a
plain sequential runner that runs the same stages in the same order.

### Individual Stages

```bash
# Stage 1-2: Ingestion + data lake storage
python ingestion/ingest.py

# Stage 3: Validation (produces reports/data_quality_report.html)
python validation/validate.py

# Stage 4: Cleaning, encoding, normalisation
python preparation/prepare.py

# Stage 5: EDA notebook (saves 8 figures to reports/eda_figures/)
jupyter notebook preparation/eda.ipynb

# Stage 6-7: Feature engineering + feature store
python features/run_features.py

# Stage 8: DVC versioning setup
python versioning/dvc_setup.py

# Stage 9: Model training + MLflow logging
python training/train.py

# View MLflow experiment results
mlflow ui   # open http://127.0.0.1:5000
```

---

## Dataset

All data is synthetically generated by `ingestion/generate_data.py`.
Dirty data is deliberately injected to validate the quality checks.

| Dataset | Rows | Columns | Injected issues |
|---|---|---|---|
| `users.csv` | 500 | 6 | — |
| `products.csv` | 200 | 6 | — |
| `clickstream.csv` | 5,150 | 7 | ~5% null `user_id`, ~3% duplicate rows |
| `purchases.csv` | 2,000 | 9 | ~20% null `rating`, ~1% out-of-range ratings (>5.0) |

**Data lake partition scheme:** `data/raw/<source>/<type>/<YYYYMMDD_HHMMSS>/`

---

## Data Validation Results

Validation runs against the raw data before any cleaning and produces a full HTML report at `reports/data_quality_report.html`.

| Dataset | Status | Findings |
|---|---|---|
| users | PASS | 0 violations |
| products | PASS | 0 violations |
| clickstream | WARN | 150 duplicate rows (2.9%) |
| purchases | FAIL | 19 ratings out of range (>5.0) |

The preparation stage fixes all of these: duplicates are dropped, out-of-range ratings are clamped to [1.0, 5.0], and null ratings are imputed with the median.

---

## Feature Store

Features are computed in `features/engineer.py`, written to SQLite via SQLAlchemy, and versioned in a custom Parquet-backed feature store.

| Feature Group | Entity | Features | Versions |
|---|---|---|---|
| `user_features` | `user_id` | 9 | 2 (v1 + perturbed v2) |
| `item_features` | `product_id` | 8 | 2 |
| `cooccurrence_features` | product pair | 3 | 2 |

**User features:** `click_count`, `purchase_count`, `avg_session_duration`, `unique_products_viewed`, `purchase_to_click_ratio`, `preferred_device`, `days_since_last_click`, `activity_tier`

**Item features:** `view_count`, `purchase_count`, `avg_rating`, `rating_count`, `conversion_rate`, `popularity_score`, `revenue_generated`

The registry is persisted at `feature_store/registry.json`. Versioned snapshots are stored under `feature_store/store/v<N>/` and tracked by DVC.

---

## Model Results

**Model:** Truncated SVD collaborative filtering (`scipy.sparse.linalg.svds`, `n_factors=50`)

| Metric | Value |
|---|---|
| CV RMSE (5-fold) | 1.2723 ± 0.0173 |
| CV MAE (5-fold) | 1.0139 ± 0.0146 |
| Test RMSE (80/20) | 1.2771 |
| Test MAE (80/20) | 1.0264 |
| Precision@5 | 0.0178 |
| Recall@5 | 0.0667 |
| NDCG@5 | 0.0474 |
| Precision@10 | 0.0133 |
| Recall@10 | 0.0852 |
| NDCG@10 | 0.0543 |

> Ranking metrics are evaluated on 45 users who had at least one item rated ≥ 3.5
> in the test split (sparse data with 1,982 ratings across 488 users × 200 items).

All parameters and metrics are logged to MLflow. Run `mlflow ui` to explore runs
at `http://127.0.0.1:5000`.

---

## Data Versioning

DVC is initialised with a local remote at `/tmp/recomart_dvc_remote`.

**Tracked files:**

```
data/processed/*.parquet     →  data/processed/
data/features/*.parquet      →  data/features/
data/recomart.db             →  data/recomart.db
feature_store/               →  feature_store.dvc
models/svd_model.pkl         →  models/
```

**Reproduce the full pipeline:**

```bash
dvc repro          # re-runs only changed stages
dvc push           # upload data to remote
dvc pull           # restore data from remote
```

A full audit trail of every pipeline run is written to `logs/lineage.json`,
recording ingestion checksums, transformation row counts, feature versions,
and model metrics.

---

## Experiment Tracking

MLflow is used to log every training run under the `recomart_svd` experiment.

```bash
mlflow ui   # http://127.0.0.1:5000
```

**Logged per run:** `n_factors`, `train_size`, `test_size`, `n_users`, `n_items`,
`cv_rmse_mean`, `cv_rmse_std`, `cv_mae_mean`, `test_rmse`, `test_mae`,
`precision_at_5`, `recall_at_5`, `ndcg_at_5`, `precision_at_10`, `recall_at_10`,
`ndcg_at_10`, plus the serialised model artifact and evaluation report.

---

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| ML model | scipy SVD | Python 3.14-compatible; no C extension build required |
| Feature store | Custom JSON + Parquet | No Redis/server dependency; fully controllable |
| Orchestration | Prefect 3 | Pure Python decorators; no Docker required |
| Validation | Custom pandas checks | Right-sized for the data volume; no heavy GE setup |
| Database | SQLite via SQLAlchemy | Zero-configuration; single file; sufficient for this scale |
| Data versioning | DVC local remote | Free; local; integrates with git |
