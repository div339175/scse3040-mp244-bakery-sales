"""
Stage 4 Retraining, Drift Monitoring, and Holdout Prediction Pipeline.
SCSE3040 MLOps Mini Project - Group G009 (MP244).

Implements:
1. Population Stability Index (PSI) drift detection across 10 bins for numeric columns.
2. Group-based MAE evaluation on later.csv across outlets.
3. Chronological 70/30 split of date-sorted later.csv.
4. v1 and v2 model training and tracking via MLflow SQLite backend (sqlite:///mlflow.db).
5. 10% MAE improvement promotion evaluation and @champion alias assignment.
6. Holdout predictions generation on holdout_features.csv saved to predictions/holdout_predictions.csv.
7. Findings serialization to findings.yaml and reports/findings.yaml.
"""

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml

from bakery_sales.cleaning import clean_training_data, standardize_day_type

try:
    import mlflow
    from mlflow.tracking import MlflowClient
except ImportError:
    mlflow = None
    MlflowClient = None


def compute_psi(
    expected_series: pd.Series,
    actual_series: pd.Series,
    num_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """
    Compute Population Stability Index (PSI) between reference (expected) and new (actual) series.
    Uses 10 quantile bins based on the reference distribution.
    Applies small epsilon smoothing to prevent zero divisions and log(0).
    """
    ref = np.asarray(expected_series.dropna(), dtype=float)
    act = np.asarray(actual_series.dropna(), dtype=float)

    if len(ref) == 0 or len(act) == 0:
        raise ValueError("Cannot compute PSI on empty series.")

    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(ref, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    bin_edges = np.unique(bin_edges)

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    act_counts, _ = np.histogram(act, bins=bin_edges)

    # Epsilon smoothing
    ref_pct = np.where(ref_counts == 0, epsilon, ref_counts) / len(ref)
    act_pct = np.where(act_counts == 0, epsilon, act_counts) / len(act)

    ref_pct = ref_pct / np.sum(ref_pct)
    act_pct = act_pct / np.sum(act_pct)

    psi_value = float(np.sum((act_pct - ref_pct) * np.log(act_pct / ref_pct)))
    return round(psi_value, 6)


def compute_all_psi(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    num_cols: List[str],
    num_bins: int = 10,
) -> Tuple[Dict[str, float], str]:
    """Compute PSI for all specified numeric columns and return dict plus most drifted feature."""
    psi_dict: Dict[str, float] = {}
    for col in num_cols:
        if col not in ref_df.columns or col not in curr_df.columns:
            raise KeyError(f"Numeric column '{col}' missing from one of the dataframes.")
        psi_dict[col] = compute_psi(ref_df[col], curr_df[col], num_bins=num_bins)

    most_drifted = max(psi_dict.items(), key=lambda kv: kv[1])[0]
    return psi_dict, most_drifted


def sort_and_split_chronological(
    df: pd.DataFrame,
    date_col: str = "date",
    train_ratio: float = 0.7,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sort dataframe chronologically by date and split into:
    - first train_ratio (e.g. 70%) for training
    - remaining (1 - train_ratio, e.g. 30%) for evaluation.
    Preserves exact chronological order without shuffling.
    """
    if date_col not in df.columns:
        raise KeyError(f"Date column '{date_col}' not found in dataframe.")

    df_sorted = df.copy()
    df_sorted[date_col] = pd.to_datetime(df_sorted[date_col])
    df_sorted = df_sorted.sort_values(by=date_col).reset_index(drop=True)

    n_total = len(df_sorted)
    n_train = int(n_total * train_ratio)

    train_slice = df_sorted.iloc[:n_train].copy().reset_index(drop=True)
    eval_slice = df_sorted.iloc[n_train:].copy().reset_index(drop=True)

    return train_slice, eval_slice


def build_pipeline(
    numeric_features: List[str],
    categorical_features: List[str],
    regressor: Optional[Any] = None,
) -> Pipeline:
    """Build scikit-learn Pipeline with preprocessing (scaling, one-hot encoding) and regressor."""
    if regressor is None:
        regressor = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=42,
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), categorical_features),
        ]
    )

    return Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])


def evaluate_by_group(
    model: Pipeline,
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    group_col: str = "outlet",
) -> Tuple[Dict[str, float], str]:
    """Evaluate MAE separately for each unique value of group_col, identifying the worst-served group."""
    preds = model.predict(df[feature_cols])
    df_eval = df.copy()
    df_eval["__pred"] = preds

    mae_by_group: Dict[str, float] = {}
    for group_val in sorted(df_eval[group_col].dropna().unique()):
        sub = df_eval[df_eval[group_col] == group_val]
        mae = float(mean_absolute_error(sub[target_col], sub["__pred"]))
        mae_by_group[str(group_val)] = round(mae, 4)

    worst_group = max(mae_by_group.items(), key=lambda kv: kv[1])[0]
    return mae_by_group, worst_group


def run_stage4_pipeline(
    params_path: str = "params.yaml",
    findings_path: str = "findings.yaml",
    reports_findings_path: str = "reports/findings.yaml",
) -> Dict[str, Any]:
    """
    Execute the complete Stage 4 operational pipeline:
    1. Data cleaning.
    2. MLflow tracking (3+ runs, logging data_sha256 and MAE).
    3. v1 model training, evaluation, and initial @champion registration.
    4. PSI drift computation across 10 bins.
    5. Evaluation of v1 on later.csv by outlet.
    6. Chronological 70/30 split on date-sorted later.csv.
    7. Retraining v2 on cleaned train + 70% later.
    8. 10% promotion rule evaluation and @champion alias assignment.
    9. Holdout predictions generation on holdout_features.csv.
    10. Updating findings.yaml and reports/findings.yaml.
    """
    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params.get("data", {})
    train_raw = data_cfg.get("train_raw_path", "data/raw/train.csv")
    later_raw = data_cfg.get("later_raw_path", "data/raw/later.csv")
    holdout_raw = data_cfg.get("holdout_raw_path", "data/raw/holdout_features.csv")
    train_clean_path = data_cfg.get("train_clean_path", "data/processed/train_cleaned.csv")
    target_col = data_cfg.get("target_col", "loaves_sold")
    group_col = data_cfg.get("group_col", "outlet")

    domain_cfg = params.get("domain", {})
    num_features = [
        "price_rs",
        "temp_c",
        "footfall_index",
        "competitor_shops",
        "shelf_hours",
        "orders_previous_day",
    ]
    cat_features = ["day_type", "outlet"]
    feature_cols = domain_cfg.get("feature_columns", num_features + cat_features)

    mlflow_cfg = params.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "mp244-bakery-bread-sales")
    registered_model_name = mlflow_cfg.get("registered_model_name", "mp244-bread-sales-model")
    champion_alias = mlflow_cfg.get("champion_alias", "champion")
    serialization_format = mlflow_cfg.get("serialization_format", "cloudpickle")

    # 1. Clean training data
    df_train_cleaned = clean_training_data(train_raw, train_clean_path)

    # Compute raw train SHA-256 for MLflow logging
    train_sha256 = hashlib.sha256(open(train_raw, "rb").read()).hexdigest()

    # Load later.csv and standardize day_type
    df_later = pd.read_csv(later_raw)
    df_later = standardize_day_type(df_later)

    # 2. Compute PSI Drift (10 bins)
    psi_dict, most_drifted_feature = compute_all_psi(df_train_cleaned, df_later, num_features, num_bins=10)

    # 3. Setup MLflow
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri)

    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        exp_id = client.create_experiment(experiment_name)
    else:
        exp_id = exp.experiment_id

    # 4. Train exploratory models (ensuring 3+ runs as per handbook Section 8)
    X_train_v1 = df_train_cleaned[feature_cols]
    y_train_v1 = df_train_cleaned[target_col]

    models_to_explore = [
        ("v1_ridge", Ridge()),
        ("v1_random_forest", RandomForestRegressor(n_estimators=100, random_state=42)),
        ("v1_gradient_boosting", GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)),
    ]

    best_v1_run_id = None
    best_v1_mae = float("inf")
    best_v1_pipeline = None

    for run_name, reg in models_to_explore:
        pipe = build_pipeline(num_features, cat_features, reg)
        pipe.fit(X_train_v1, y_train_v1)
        preds = pipe.predict(X_train_v1)
        train_mae = float(mean_absolute_error(y_train_v1, preds))

        with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
            mlflow.log_param("data_sha256", train_sha256)
            mlflow.log_param("algorithm", reg.__class__.__name__)
            mlflow.log_param("rows", len(X_train_v1))
            mlflow.log_metric("train_mae", round(train_mae, 4))
            mlflow.log_metric("mae", round(train_mae, 4))
            mlflow.sklearn.log_model(pipe, "model", serialization_format=serialization_format)

            if train_mae < best_v1_mae:
                best_v1_mae = train_mae
                best_v1_run_id = run.info.run_id
                best_v1_pipeline = pipe

    # Register best v1 model as Version 1
    v1_model_uri = f"runs:/{best_v1_run_id}/model"
    reg_v1 = mlflow.register_model(v1_model_uri, registered_model_name)
    v1_version = int(reg_v1.version)
    client.set_registered_model_alias(registered_model_name, champion_alias, v1_version)

    # 5. Evaluate v1 on later.csv by outlet
    mae_by_group, worst_served_group = evaluate_by_group(
        best_v1_pipeline,
        df_later,
        feature_cols,
        target_col,
        group_col,
    )

    # 6. Chronological 70/30 split on date-sorted later.csv
    later_train, later_check = sort_and_split_chronological(df_later, date_col="date", train_ratio=0.7)

    # 7. Evaluate v1 on the last 30% check set
    v1_check_preds = best_v1_pipeline.predict(later_check[feature_cols])
    mae_v1_on_check = float(mean_absolute_error(later_check[target_col], v1_check_preds))

    # 8. Retrain v2 on cleaned train + first 70% later
    v2_train_df = pd.concat([df_train_cleaned, later_train], ignore_index=True)
    X_train_v2 = v2_train_df[feature_cols]
    y_train_v2 = v2_train_df[target_col]

    v2_pipeline = build_pipeline(
        num_features,
        cat_features,
        GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    )
    v2_pipeline.fit(X_train_v2, y_train_v2)

    # Evaluate v2 on the same last 30% check set
    v2_check_preds = v2_pipeline.predict(later_check[feature_cols])
    mae_v2_on_check = float(mean_absolute_error(later_check[target_col], v2_check_preds))

    # Calculate improvement
    improvement = (mae_v1_on_check - mae_v2_on_check) / mae_v1_on_check

    # Log v2 to MLflow
    with mlflow.start_run(experiment_id=exp_id, run_name="v2_retrained_gradient_boosting") as run_v2:
        mlflow.log_param("data_sha256", train_sha256)
        mlflow.log_param("algorithm", "GradientBoostingRegressor")
        mlflow.log_param("rows", len(X_train_v2))
        mlflow.log_metric("mae_v1_on_check", round(mae_v1_on_check, 4))
        mlflow.log_metric("mae_v2_on_check", round(mae_v2_on_check, 4))
        mlflow.log_metric("mae", round(mae_v2_on_check, 4))
        mlflow.log_metric("improvement_ratio", round(improvement, 4))
        mlflow.sklearn.log_model(v2_pipeline, "model", serialization_format=serialization_format)
        v2_run_id = run_v2.info.run_id

    reg_v2 = mlflow.register_model(f"runs:/{v2_run_id}/model", registered_model_name)
    v2_version = int(reg_v2.version)

    # 9. 10% Promotion Rule
    if improvement >= 0.10:
        decision = "promote"
        champion_version = v2_version
        champion_model = v2_pipeline
        client.set_registered_model_alias(registered_model_name, champion_alias, champion_version)
    else:
        decision = "keep"
        champion_version = v1_version
        champion_model = best_v1_pipeline

    # Save champion model artifact for serving
    os.makedirs("models", exist_ok=True)
    joblib.dump(champion_model, "models/model.joblib")

    # 10. Predict on holdout_features.csv
    df_holdout = pd.read_csv(holdout_raw)
    holdout_preds = champion_model.predict(df_holdout[feature_cols])

    os.makedirs("predictions", exist_ok=True)
    predictions_df = pd.DataFrame(
        {
            "record_id": df_holdout["record_id"],
            "prediction": [round(float(p), 4) for p in holdout_preds],
        }
    )
    predictions_path = "predictions/holdout_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    # 11. Update findings.yaml and reports/findings.yaml
    stage4_results = {
        "psi": psi_dict,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": round(mae_v1_on_check, 4),
        "mae_v2_on_check": round(mae_v2_on_check, 4),
        "decision": decision,
        "best_run_id": best_v1_run_id,
        "registered_model_name": registered_model_name,
        "champion_version": champion_version,
        "experiment_name": experiment_name,
        "v2_train_count": len(X_train_v2),
        "v2_eval_count": len(later_check),
        "holdout_count": len(df_holdout),
        "prediction_count": len(predictions_df),
        "improvement_pct": round(improvement * 100, 2),
    }

    _update_findings_yaml(findings_path, stage4_results)
    _update_findings_yaml(reports_findings_path, stage4_results)

    return stage4_results


def _update_findings_yaml(filepath: str, results: Dict[str, Any]) -> None:
    """Update findings.yaml file preserving existing structure and data_issues."""
    if not os.path.exists(filepath):
        return

    with open(filepath, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    # Update tracking section
    if "tracking" not in data:
        data["tracking"] = {}
    data["tracking"]["experiment_name"] = results["experiment_name"]
    data["tracking"]["best_run_id"] = results["best_run_id"]
    data["tracking"]["registered_model_name"] = results["registered_model_name"]
    data["tracking"]["champion_version"] = results["champion_version"]

    # Update monitoring section
    if "monitoring" not in data:
        data["monitoring"] = {}
    data["monitoring"]["psi"] = {
        col: float(val) for col, val in results["psi"].items()
    }
    data["monitoring"]["most_drifted_feature"] = results["most_drifted_feature"]
    data["monitoring"]["mae_by_group"] = {
        outlet: float(val) for outlet, val in results["mae_by_group"].items()
    }
    data["monitoring"]["worst_served_group"] = results["worst_served_group"]
    data["monitoring"]["mae_v1_on_check"] = float(results["mae_v1_on_check"])
    data["monitoring"]["mae_v2_on_check"] = float(results["mae_v2_on_check"])
    data["monitoring"]["decision"] = results["decision"]

    with open(filepath, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


if __name__ == "__main__":
    results = run_stage4_pipeline()
    print("=" * 60)
    print("STAGE 4 PIPELINE EXECUTION COMPLETED")
    print(f"PSI: {results['psi']}")
    print(f"Most Drifted Feature: {results['most_drifted_feature']}")
    print(f"MAE by Group: {results['mae_by_group']}")
    print(f"Worst Served Group: {results['worst_served_group']}")
    print(f"v1 on Check: {results['mae_v1_on_check']}")
    print(f"v2 on Check: {results['mae_v2_on_check']}")
    print(f"Improvement: {results['improvement_pct']}%")
    print(f"Decision: {results['decision']}")
    print(f"Champion Version: {results['champion_version']}")
    print(f"Holdout Predictions: {results['prediction_count']} rows")
    print("=" * 60)
