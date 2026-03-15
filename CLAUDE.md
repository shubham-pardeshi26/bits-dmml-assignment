# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is **Assignment I** for the "Data Management for Machine Learning" (DM4ML) course (25% weightage). The goal is to build an end-to-end data management pipeline for **RecoMart**, a fictional e-commerce recommendation system.

The pipeline covers: data ingestion → validation → preparation → feature engineering → feature store → model training → orchestration.

## Planned Project Structure

Source code should be organized by pipeline stage:

```
DMML/
├── ingestion/          # Task 2: Data collection scripts (CSV + REST API)
├── storage/            # Task 3: Data lake layout and upload scripts
├── validation/         # Task 4: Data profiling and quality checks
├── preparation/        # Task 5: Cleaning, EDA notebooks
├── features/           # Task 6 & 7: Feature engineering + feature store
├── versioning/         # Task 8: DVC config and lineage tracking
├── training/           # Task 9: Model training and MLflow tracking
├── orchestration/      # Task 10: Airflow/Prefect/Dagster DAGs
├── data/
│   └── raw/            # Partitioned by source/type/timestamp
├── logs/               # Ingestion and pipeline logs
└── reports/            # PDF reports and EDA outputs
```

## Key Technologies

- **Ingestion**: Python scripts with retry logic and logging
- **Validation**: `pandas`, `great_expectations`, or `pydeequ`
- **Feature Store**: Feast or custom metadata registry
- **Data Versioning**: DVC or Git LFS
- **Experiment Tracking**: MLflow
- **Orchestration**: Airflow, Prefect, or Dagster
- **Model**: Collaborative filtering (Matrix Factorization/SVD) or content-based filtering

## Data Sources

- Web/mobile clickstream logs (CSV)
- Transactional purchase history (CSV)
- Product metadata from catalogs
- External APIs (sentiment/popularity scores)

## Pipeline Architecture

The DAG flow is strictly linear:

```
Ingestion → Raw Storage → Validation → Preparation → Feature Engineering → Feature Store → Model Training
```

Data lake storage uses the partition scheme: `data/raw/<source>/<type>/<timestamp>/`

## Running Components

Once implemented, the typical run commands will be:

```bash
# Run ingestion
python ingestion/ingest.py

# Run validation
python validation/validate.py

# Run EDA notebook
jupyter notebook preparation/eda.ipynb

# Train model and track with MLflow
python training/train.py
mlflow ui  # View experiment results at localhost:5000

# Start orchestration (if using Airflow)
airflow standalone
```

## Evaluation Rubric

| Component | Weight |
|-----------|--------|
| Problem Formulation | 15% |
| Data Pipeline Implementation (ingestion, storage, validation, transformation) | 40% |
| Feature Store & Versioning | 20% |
| Model Training & Evaluation | 10% |
| Documentation & Demo | 15% |

## Evaluation Metrics

Recommendation model must be evaluated using: **Precision@K**, **Recall@K**, **NDCG**.

## Submission Format

Final deliverable is a `.zip` containing: source code, PDF report, and a 5–10 minute demo video.
