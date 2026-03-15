"""
train.py — SVD recommendation model using scipy (Python 3.14-compatible fallback).
Trains matrix factorization via scipy.sparse.linalg.svds, evaluates with
Precision@K, Recall@K, NDCG@K, and logs everything to MLflow.
"""

import logging
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import KFold

from ingestion.ingest_csv import setup_logging
from training.evaluate import evaluate_model

warnings.filterwarnings("ignore")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


# ── Scipy SVD Model wrapper ───────────────────────────────────────────────────

class SVDModel:
    """
    Collaborative filtering via truncated SVD (scipy.sparse.linalg.svds).
    Provides a .predict(user_id, item_id) interface compatible with evaluate.py.
    """

    def __init__(self, n_factors: int = 50):
        self.n_factors = n_factors
        self.user_factors = None
        self.item_factors = None
        self.user_biases = None
        self.item_biases = None
        self.global_mean = 0.0
        self._user_index: dict = {}
        self._item_index: dict = {}
        self._user_ids: list = []
        self._item_ids: list = []

    def fit(self, ratings_df: pd.DataFrame):
        """
        Fit SVD on a ratings DataFrame with columns [user_id, product_id, rating].
        """
        self._user_ids = sorted(ratings_df["user_id"].unique().tolist())
        self._item_ids = sorted(ratings_df["product_id"].unique().tolist())
        self._user_index = {u: i for i, u in enumerate(self._user_ids)}
        self._item_index = {p: i for i, p in enumerate(self._item_ids)}

        n_users = len(self._user_ids)
        n_items = len(self._item_ids)

        self.global_mean = float(ratings_df["rating"].mean())

        # Compute user and item biases
        user_means = ratings_df.groupby("user_id")["rating"].mean()
        item_means = ratings_df.groupby("product_id")["rating"].mean()
        self.user_biases = np.array(
            [user_means.get(u, self.global_mean) - self.global_mean for u in self._user_ids]
        )
        self.item_biases = np.array(
            [item_means.get(p, self.global_mean) - self.global_mean for p in self._item_ids]
        )

        # Build sparse matrix of residuals (rating - global_mean - user_bias - item_bias)
        rows = ratings_df["user_id"].map(self._user_index).values
        cols = ratings_df["product_id"].map(self._item_index).values
        vals = (
            ratings_df["rating"].values
            - self.global_mean
            - self.user_biases[rows]
            - self.item_biases[cols]
        )

        R = csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))

        k = min(self.n_factors, min(n_users, n_items) - 1)
        U, sigma, Vt = svds(R.astype(np.float64), k=k)

        # Sort by descending singular value
        idx = np.argsort(sigma)[::-1]
        sigma = sigma[idx]
        U = U[:, idx]
        Vt = Vt[idx, :]

        self.user_factors = U * sigma          # (n_users, k)
        self.item_factors = Vt.T               # (n_items, k)

        return self

    def predict(self, user_id: str, item_id: str):
        """
        Predict rating for a (user_id, item_id) pair.
        Returns a simple namespace with .est attribute for compatibility.
        """
        class _Pred:
            def __init__(self, est):
                self.est = est

        uid, iid = str(user_id), str(item_id)

        if uid not in self._user_index or iid not in self._item_index:
            return _Pred(self.global_mean)

        u = self._user_index[uid]
        i = self._item_index[iid]

        est = (
            self.global_mean
            + self.user_biases[u]
            + self.item_biases[i]
            + float(self.user_factors[u] @ self.item_factors[i])
        )
        est = float(np.clip(est, 1.0, 5.0))
        return _Pred(est)

    def test(self, testset: list) -> list:
        """
        Evaluate on a list of (user_id, item_id, true_rating) tuples.
        Returns list of prediction objects with .uid, .iid, .r_ui, .est.
        """
        class _FullPred:
            def __init__(self, uid, iid, r_ui, est):
                self.uid, self.iid, self.r_ui, self.est = uid, iid, r_ui, est

        results = []
        for uid, iid, r_ui in testset:
            pred = self.predict(str(uid), str(iid))
            results.append(_FullPred(str(uid), str(iid), r_ui, pred.est))
        return results


def rmse(predictions) -> float:
    errors = [(p.r_ui - p.est) ** 2 for p in predictions]
    return float(np.sqrt(np.mean(errors)))


def mae(predictions) -> float:
    errors = [abs(p.r_ui - p.est) for p in predictions]
    return float(np.mean(errors))


# ── Data loading ──────────────────────────────────────────────────────────────

def load_ratings_from_feature_store() -> pd.DataFrame:
    interaction_path = Path("data/features/interaction_matrix.parquet")
    if not interaction_path.exists():
        raise FileNotFoundError(
            "Interaction matrix not found. Run 'python features/run_features.py' first."
        )
    matrix = pd.read_parquet(interaction_path)
    ratings = (
        matrix.reset_index()
        .melt(id_vars="user_id", var_name="product_id", value_name="rating")
        .dropna(subset=["rating"])
    )
    return ratings[ratings["rating"] > 0].reset_index(drop=True)


# ── Cross-validation ──────────────────────────────────────────────────────────

def cross_validate_svd(ratings_df: pd.DataFrame, n_factors: int, n_splits: int = 5) -> dict:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_rmses, cv_maes = [], []

    for train_idx, test_idx in kf.split(ratings_df):
        train = ratings_df.iloc[train_idx]
        test = ratings_df.iloc[test_idx]

        model = SVDModel(n_factors=n_factors)
        model.fit(train)

        testset = list(zip(test["user_id"], test["product_id"], test["rating"]))
        preds = model.test(testset)
        cv_rmses.append(rmse(preds))
        cv_maes.append(mae(preds))

    return {
        "rmse_mean": float(np.mean(cv_rmses)),
        "rmse_std": float(np.std(cv_rmses)),
        "mae_mean": float(np.mean(cv_maes)),
        "mae_std": float(np.std(cv_maes)),
    }


def get_top_n_recommendations(model: SVDModel, user_id: str, all_item_ids: list, n: int = 10) -> list:
    preds = [(iid, model.predict(str(user_id), str(iid)).est) for iid in all_item_ids]
    preds.sort(key=lambda x: x[1], reverse=True)
    return [iid for iid, _ in preds[:n]]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    setup_logging()
    log = logging.getLogger("ingest_csv")
    log.info("=== RecoMart Model Training Pipeline (scipy SVD) ===")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load ratings
    log.info("Loading ratings...")
    ratings_df = load_ratings_from_feature_store()
    log.info(
        f"  {len(ratings_df):,} ratings | "
        f"{ratings_df['user_id'].nunique()} users | "
        f"{ratings_df['product_id'].nunique()} items"
    )

    # 80/20 train/test split (row-level)
    train_df = ratings_df.sample(frac=0.8, random_state=42)
    test_df = ratings_df.drop(train_df.index).reset_index(drop=True)
    train_df = train_df.reset_index(drop=True)

    SVD_PARAMS = {"n_factors": 50}

    mlflow.set_experiment("recomart_svd")

    with mlflow.start_run(run_name=f"svd_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        mlflow.log_params(SVD_PARAMS)
        mlflow.log_param("train_size", len(train_df))
        mlflow.log_param("test_size", len(test_df))
        mlflow.log_param("n_users", ratings_df["user_id"].nunique())
        mlflow.log_param("n_items", ratings_df["product_id"].nunique())
        mlflow.log_param("model_type", "scipy_SVD")

        # 5-fold cross-validation
        log.info("Running 5-fold cross-validation...")
        cv = cross_validate_svd(ratings_df, n_factors=SVD_PARAMS["n_factors"], n_splits=5)
        log.info(f"  CV RMSE: {cv['rmse_mean']:.4f} ± {cv['rmse_std']:.4f}")
        log.info(f"  CV MAE:  {cv['mae_mean']:.4f} ± {cv['mae_std']:.4f}")
        mlflow.log_metric("cv_rmse_mean", round(cv["rmse_mean"], 4))
        mlflow.log_metric("cv_rmse_std",  round(cv["rmse_std"],  4))
        mlflow.log_metric("cv_mae_mean",  round(cv["mae_mean"],  4))

        # Train final model on full training set
        log.info("Training final SVD model on full train split...")
        model = SVDModel(n_factors=SVD_PARAMS["n_factors"])
        model.fit(train_df)

        # Test set RMSE / MAE
        testset = list(zip(test_df["user_id"], test_df["product_id"], test_df["rating"]))
        predictions = model.test(testset)
        test_rmse = rmse(predictions)
        test_mae  = mae(predictions)
        log.info(f"  Test RMSE: {test_rmse:.4f}")
        log.info(f"  Test MAE:  {test_mae:.4f}")
        mlflow.log_metric("test_rmse", round(test_rmse, 4))
        mlflow.log_metric("test_mae",  round(test_mae,  4))

        # Ranking metrics
        log.info("Computing Precision@K, Recall@K, NDCG@K...")
        pred_df = pd.DataFrame(
            [(p.uid, p.iid, p.r_ui) for p in predictions],
            columns=["user_id", "product_id", "rating"],
        )
        eval_users = pred_df["user_id"].unique()[:100].tolist()
        all_item_ids = ratings_df["product_id"].unique().tolist()

        ranking_metrics = evaluate_model(
            model=model,
            test_data=pred_df,
            user_ids=eval_users,
            all_item_ids=all_item_ids,
            k_values=[5, 10],
        )

        for k, metrics in ranking_metrics.items():
            for mname, val in metrics.items():
                if isinstance(val, float):
                    mlflow.log_metric(f"{mname}_at_{k}", val)
                    log.info(f"  {mname.upper()}@{k}: {val:.4f}")

        # Save model
        model_path = MODELS_DIR / "svd_model.pkl"
        joblib.dump(model, model_path)
        log.info(f"  Model saved: {model_path}")

        # Write evaluation report
        report_path = REPORTS_DIR / "evaluation_report.txt"
        with open(report_path, "w") as f:
            f.write("RecoMart SVD Model — Evaluation Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model:     scipy SVD (n_factors={SVD_PARAMS['n_factors']})\n\n")
            f.write("Dataset:\n")
            f.write(f"  Total ratings:  {len(ratings_df):,}\n")
            f.write(f"  Unique users:   {ratings_df['user_id'].nunique():,}\n")
            f.write(f"  Unique items:   {ratings_df['product_id'].nunique():,}\n\n")
            f.write("Cross-Validation (5-fold):\n")
            f.write(f"  RMSE: {cv['rmse_mean']:.4f} ± {cv['rmse_std']:.4f}\n")
            f.write(f"  MAE:  {cv['mae_mean']:.4f} ± {cv['mae_std']:.4f}\n\n")
            f.write("Test Set (80/20 split):\n")
            f.write(f"  RMSE: {test_rmse:.4f}\n")
            f.write(f"  MAE:  {test_mae:.4f}\n\n")
            f.write(f"Ranking Metrics (evaluated on {len(eval_users)} users):\n")
            for k, metrics in ranking_metrics.items():
                f.write(f"\n  @K={k}:\n")
                f.write(f"    Precision@{k}: {metrics['precision']:.4f}\n")
                f.write(f"    Recall@{k}:    {metrics['recall']:.4f}\n")
                f.write(f"    NDCG@{k}:      {metrics['ndcg']:.4f}\n")
                f.write(f"    Users evaluated: {metrics['evaluated_users']}\n")
            f.write("\nSample Recommendations (first 3 users):\n")
            for uid in ratings_df["user_id"].unique()[:3]:
                recs = get_top_n_recommendations(model, str(uid), all_item_ids, n=5)
                f.write(f"  {uid}: {recs}\n")

        mlflow.log_artifact(str(report_path))

        print("\n=== Training Complete ===")
        print(f"  CV RMSE:   {cv['rmse_mean']:.4f}")
        print(f"  Test RMSE: {test_rmse:.4f}")
        for k, metrics in ranking_metrics.items():
            print(
                f"  P@{k}={metrics['precision']:.4f}  "
                f"R@{k}={metrics['recall']:.4f}  "
                f"NDCG@{k}={metrics['ndcg']:.4f}"
            )
        print(f"\nModel:  {model_path}")
        print(f"Report: {report_path}")
        print("MLflow: run 'mlflow ui' to view at http://127.0.0.1:5000")

    # Lineage
    try:
        from versioning.lineage import LineageTracker
        tracker = LineageTracker()
        all_metrics = {"cv_rmse": cv["rmse_mean"], "test_rmse": test_rmse}
        for k, m in ranking_metrics.items():
            all_metrics[f"precision_at_{k}"] = m["precision"]
            all_metrics[f"recall_at_{k}"]    = m["recall"]
            all_metrics[f"ndcg_at_{k}"]      = m["ndcg"]
        tracker.record_training(
            model_type="scipy_SVD",
            feature_version=2,
            train_rows=len(train_df),
            metrics=all_metrics,
            model_path=str(model_path),
        )
    except Exception as e:
        log.warning(f"Lineage tracking skipped: {e}")


if __name__ == "__main__":
    main()
