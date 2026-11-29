import os
import hashlib
import yaml
import time

import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PARAMS_PATH = "params.yaml"


def load_params():
    with open(PARAMS_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# --------------------------------------------------
# 2. SHA256 HASH
# --------------------------------------------------

def compute_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 3. LOAD CLEANED DATA
# --------------------------------------------------

def load_cleaned_data(params):
    data_path = params["data"]["train_clean_path"]

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Cleaned dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    return df


# --------------------------------------------------
# 4. FEATURE AND TARGET PREPARATION
# --------------------------------------------------

def prepare_features(df, params):

    feature_columns = params["domain"]["feature_columns"]
    target_column = params["model"]["target_col"]

    missing_features = [
        col for col in feature_columns if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    forbidden_columns = [
        "loaves_sold",
        "loaves_in_closing_register",
    ]

    for col in forbidden_columns:
        if col in X.columns:
            raise ValueError(
                f"Forbidden column found in X: {col}"
            )

    if X.isnull().any().any() or y.isnull().any():
        raise ValueError("Missing values found in features or target.")

    return X, y


# --------------------------------------------------
# 5. PREPROCESSING PIPELINE
# --------------------------------------------------

def build_preprocessor():

    numerical_features = [
        "price_rs",
        "temp_c",
        "footfall_index",
        "competitor_shops",
        "shelf_hours",
        "orders_previous_day",
    ]

    categorical_features = [
        "day_type",
        "outlet",
    ]

    numerical_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor


# --------------------------------------------------
# 6. MODEL DEFINITIONS
# --------------------------------------------------

def get_models(random_state):

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            random_state=random_state,
            n_jobs=-1,
        ),

        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=12,
            random_state=random_state,
            n_jobs=-1,
        ),

        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        ),
    }

    return models


# --------------------------------------------------
# 7. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

def train_models(X, y, params, raw_data_hash):

    random_state = params["model"]["random_state"]
    test_size = params["model"]["test_size"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    mlflow_cfg = params["mlflow"]

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])

    mlflow.set_experiment(
        mlflow_cfg["experiment_name"]
    )

    models = get_models(random_state)

    results = []

    best_mae = float("inf")
    best_model_uri = None
    best_model_name = None

    for model_name, regressor in models.items():

        print(f"\nTraining {model_name}...")

        preprocessor = build_preprocessor()

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", regressor),
            ]
        )

        with mlflow.start_run(run_name=model_name) as run:

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            mae = mean_absolute_error(
                y_test,
                predictions,
            )

            # Log parameters
            mlflow.log_params({
                "model_name": model_name,
                "test_size": test_size,
                "random_state": random_state,
                "feature_count": len(X.columns),
                "n_estimators": getattr(
                    regressor, "n_estimators", "NA"
                ),
                "data_sha256": raw_data_hash,
            })

            # Log metrics
            mlflow.log_metric("mae", float(mae))

            # Model signature
            signature = infer_signature(
                X_test,
                predictions,
            )

            # Log model using cloudpickle
            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
                signature=signature,
            )

            model_uri = model_info.model_uri

            results.append({
                "model": model_name,
                "mae": mae,
                "run_id": run.info.run_id,
            })

            print(f"{model_name} MAE: {mae:.4f}")
            print(f"Run ID: {run.info.run_id}")

            if mae < best_mae:
                best_mae = mae
                best_model_uri = model_uri
                best_model_name = model_name

    return results, best_model_uri, best_model_name, best_mae


# --------------------------------------------------
# 8. REGISTER BEST MODEL
# --------------------------------------------------

def register_best_model(model_uri, params):

    registered_model_name = params["mlflow"][
        "registered_model_name"
    ]

    client = MlflowClient(
        tracking_uri=params["mlflow"]["tracking_uri"]
    )

    try:
        client.get_registered_model(registered_model_name)

    except Exception:
        client.create_registered_model(registered_model_name)

    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=registered_model_name,
    )

    # Wait until registration is ready
    for _ in range(30):

        version = client.get_model_version(
            registered_model_name,
            model_version.version,
        )

        if version.status == "READY":
            break

        time.sleep(2)

    print("\nModel registered successfully!")
    print(f"Model name: {registered_model_name}")
    print(f"Model version: {model_version.version}")

    return model_version


# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("MP244 BAKERY SALES - MODEL TRAINING")
    print("=" * 60)

    params = load_params()

    # Hash of original raw training dataset
    raw_data_path = params["data"]["train_raw_path"]

    raw_data_hash = compute_sha256(raw_data_path)

    print(f"\nRaw dataset SHA256: {raw_data_hash}")

    # Load cleaned dataset
    df = load_cleaned_data(params)

    print(f"Cleaned dataset shape: {df.shape}")

    # Prepare X and y
    X, y = prepare_features(df, params)

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # Train three models
    results, best_uri, best_name, best_mae = train_models(
        X,
        y,
        params,
        raw_data_hash,
    )

    print("\nMODEL COMPARISON")
    print("-" * 40)

    for result in results:
        print(
            f"{result['model']}: "
            f"MAE = {result['mae']:.4f}"
        )

    print("\nBEST MODEL")
    print(f"Name: {best_name}")
    print(f"MAE: {best_mae:.4f}")

    # Register selected model
    register_best_model(best_uri, params)

    print("\nTraining and MLflow tracking completed!")


if __name__ == "__main__":
    main()