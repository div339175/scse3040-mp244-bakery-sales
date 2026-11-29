import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

from bakery_sales.train import (
    load_params,
    load_cleaned_data,
    prepare_features,
    build_preprocessor,
    compute_sha256,
)


def chronological_split(later_df, date_col, train_fraction=0.70):
    """Split later.csv chronologically without shuffling."""

    if date_col not in later_df.columns:
        raise ValueError(f"Missing date column: {date_col}")

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")

    data = later_df.copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="raise")
    data = data.sort_values(date_col, kind="mergesort").reset_index(drop=True)

    split_index = int(len(data) * train_fraction)

    if split_index == 0 or split_index == len(data):
        raise ValueError("Chronological split produced an empty partition")

    train_part = data.iloc[:split_index].copy()
    evaluation_part = data.iloc[split_index:].copy()

    return train_part, evaluation_part


def calculate_mae(y_true, predictions):
    """Calculate and validate Mean Absolute Error."""

    score = mean_absolute_error(y_true, predictions)

    if not np.isfinite(score):
        raise ValueError("MAE is not finite")

    return float(score)


def calculate_improvement(v1_mae, v2_mae):
    """Calculate relative MAE improvement."""

    if not np.isfinite(v1_mae) or not np.isfinite(v2_mae):
        raise ValueError("MAE values must be finite")

    if v1_mae <= 0:
        raise ValueError("V1 MAE must be greater than zero")

    return (v1_mae - v2_mae) / v1_mae


def should_promote(v1_mae, v2_mae, threshold=0.10):
    """Return True only when improvement meets the threshold."""

    return calculate_improvement(v1_mae, v2_mae) >= threshold


def cast_model_features(X):
    """Match numerical input types expected by the registered model."""

    X = X.copy()

    for col in ["temp_c", "footfall_index", "shelf_hours"]:
        if col in X.columns:
            X[col] = X[col].astype("float64")

    return X


def main():

    params = load_params()

    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["mlflow"]["experiment_name"]
    model_name = params["mlflow"]["registered_model_name"]
    champion_alias = params["mlflow"]["champion_alias"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    client = MlflowClient()

    # --------------------------------------------------
    # 1. Load cleaned original training data
    # --------------------------------------------------

    cleaned_train = load_cleaned_data(params)

    # --------------------------------------------------
    # 2. Load later.csv and split chronologically
    # --------------------------------------------------

    later_path = params["data"]["later_raw_path"]
    later = pd.read_csv(later_path)

    target = params["model"]["target_col"]
    date_col = params["data"]["date_col"]

    if target not in later.columns:
        raise ValueError(f"Target column {target} missing from later.csv")

    later_train, evaluation_data = chronological_split(
        later,
        date_col,
        train_fraction=0.70,
    )

    # --------------------------------------------------
    # 3. Combine original cleaned data + first 70%
    # --------------------------------------------------

    training_data = pd.concat(
        [cleaned_train, later_train],
        ignore_index=True,
    )

    features = params["domain"]["feature_columns"]

    X_train, y_train = prepare_features(training_data, params)
    X_eval, y_eval = prepare_features(evaluation_data, params)

    X_train = cast_model_features(X_train)
    X_eval = cast_model_features(X_eval)

    # --------------------------------------------------
    # 4. Load registered V1 and reuse its estimator
    # --------------------------------------------------

    v1_uri = f"models:/{model_name}/1"

    v1_model = mlflow.sklearn.load_model(v1_uri)

    v1_estimator = v1_model.named_steps["regressor"]

    # Same estimator type and hyperparameters as V1,
    # but fit from scratch using the expanded dataset.
    v2_estimator = clone(v1_estimator)

    v2_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", v2_estimator),
        ]
    )

    # --------------------------------------------------
    # 5. Train V2 using 1,000 + 210 records
    # --------------------------------------------------

    print("\nTraining V2...")
    print("Original cleaned records:", len(cleaned_train))
    print("Additional later.csv records:", len(later_train))
    print("Total V2 training records:", len(training_data))
    print("Evaluation records:", len(evaluation_data))

    v2_model.fit(X_train, y_train)

    # --------------------------------------------------
    # 6. Evaluate V1 and V2 on identical final 30%
    # --------------------------------------------------

    v1_predictions = v1_model.predict(X_eval)
    v2_predictions = v2_model.predict(X_eval)

    v1_mae = calculate_mae(y_eval, v1_predictions)
    v2_mae = calculate_mae(y_eval, v2_predictions)

    improvement = calculate_improvement(v1_mae, v2_mae)
    promote = should_promote(v1_mae, v2_mae)

    print("\n========== STAGE 4 RESULTS ==========")
    print(f"V1 MAE: {v1_mae:.4f}")
    print(f"V2 MAE: {v2_mae:.4f}")
    print(f"Improvement: {improvement * 100:.2f}%")
    print(f"Promotion threshold: 10%")
    print(f"Promotion decision: {'PROMOTE V2' if promote else 'DO NOT PROMOTE V2'}")

    print("\nV2 MAE BY OUTLET")

    eval_results = evaluation_data.copy()
    eval_results["actual"] = y_eval.to_numpy()
    eval_results["prediction"] = v2_predictions

    for outlet, group in eval_results.groupby("outlet"):
        outlet_mae = calculate_mae(
            group["actual"],
            group["prediction"],
        )
        print(f"{outlet}: MAE={outlet_mae:.4f}, records={len(group)}")

    # --------------------------------------------------
    # 7. Log V2 experiment in MLflow
    # --------------------------------------------------

    train_hash = compute_sha256(params["data"]["train_raw_path"])
    later_hash = compute_sha256(later_path)

    with mlflow.start_run(run_name="stage4-v2-retraining") as run:

        mlflow.log_params({
            "model_version": "v2",
            "estimator": type(v2_estimator).__name__,
            "training_rows_original": len(cleaned_train),
            "training_rows_later": len(later_train),
            "training_rows_total": len(training_data),
            "evaluation_rows": len(evaluation_data),
            "chronological_train_fraction": 0.70,
            "evaluation_fraction": 0.30,
            "random_state": params["model"]["random_state"],
            "feature_count": len(features),
            "promotion_threshold": 0.10,
            "train_sha256": train_hash,
            "later_sha256": later_hash,
            "evaluation_start": str(evaluation_data[date_col].min()),
            "evaluation_end": str(evaluation_data[date_col].max()),
        })

        mlflow.log_metrics({
            "v1_mae": v1_mae,
            "v2_mae": v2_mae,
            "improvement_percentage": improvement * 100,
            "promotion_qualified": int(promote),
        })

        signature = infer_signature(X_train, v2_model.predict(X_train))

        model_info = mlflow.sklearn.log_model(
            sk_model=v2_model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.head(5),
            serialization_format="cloudpickle",
        )

        # Register V2 regardless of promotion decision.
        registered_version = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=model_name,
        )

        version = str(registered_version.version)

        # Wait for registry readiness.
        for _ in range(30):
            current_version = client.get_model_version(
                name=model_name,
                version=version,
            )

            if current_version.status == "READY":
                break

            if current_version.status == "FAILED_REGISTRATION":
                raise RuntimeError("V2 model registration failed")

            import time
            time.sleep(2)
        else:
            raise TimeoutError("V2 registration did not become READY")

        # Assign champion alias ONLY if V2 qualifies.
        if promote:
            client.set_registered_model_alias(
                name=model_name,
                alias=champion_alias,
                version=version,
            )
            print(f"\nV2 version {version} assigned @{champion_alias}.")
        else:
            print(
                f"\nV2 version {version} registered but NOT promoted."
            )
            print(
                f"No @{champion_alias} alias has been assigned to V2."
            )

        print("\nMLflow Run ID:", run.info.run_id)
        print("Registered Model:", model_name)
        print("Registered V2 Version:", version)

    # --------------------------------------------------
    # 8. Verify champion alias
    # --------------------------------------------------

    print("\n========== CHAMPION VERIFICATION ==========")

    try:
        champion = client.get_model_version_by_alias(
            model_name,
            champion_alias,
        )

        print("Champion version:", champion.version)
        print("Champion run ID:", champion.run_id)

    except Exception:
        print("No champion alias currently exists.")

    print("\nStage 4 V2 evaluation completed.")


if __name__ == "__main__":
    main()
