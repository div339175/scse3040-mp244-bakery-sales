import mlflow
import pandas as pd
from pathlib import Path
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT_DIR / "params.yaml"
MODEL_PATH = ROOT_DIR / "models" / "mp244-bread-sales-model-v1"

REQUIRED_FEATURES = [
    "price_rs",
    "temp_c",
    "footfall_index",
    "competitor_shops",
    "shelf_hours",
    "orders_previous_day",
    "day_type",
    "outlet",
]

FORBIDDEN_FEATURES = [
    "loaves_in_closing_register",
    "loaves_sold",
]


def load_params():
    with open(PARAMS_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_model():
    """Load the portable copy of the registered Stage 2 model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

    return mlflow.pyfunc.load_model(str(MODEL_PATH))


def prepare_input(data):
    """Validate API features and preserve training categories."""

    if isinstance(data, dict):
        data = pd.DataFrame([data])
    elif not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a dictionary or pandas DataFrame.")

    missing = set(REQUIRED_FEATURES) - set(data.columns)
    forbidden = set(FORBIDDEN_FEATURES) & set(data.columns)

    if missing:
        raise ValueError(f"Missing required features: {sorted(missing)}")

    if forbidden:
        raise ValueError(f"Forbidden features supplied: {sorted(forbidden)}")

    features = data[REQUIRED_FEATURES].copy()

    if features.isnull().any().any():
        raise ValueError("Input contains missing values.")

    params = load_params()

    invalid_day_types = sorted(
        set(features["day_type"]) - set(params["domain"]["day_types"])
    )
    invalid_outlets = sorted(
        set(features["outlet"]) - set(params["domain"]["outlets"])
    )

    if invalid_day_types:
        raise ValueError(f"Invalid day_type values: {invalid_day_types}")

    if invalid_outlets:
        raise ValueError(f"Invalid outlet values: {invalid_outlets}")

    return features


def predict(model, data):
    """Generate predictions using the trained pipeline."""

    features = prepare_input(data)
    return model.predict(features)
