"""Stage 4: predict all holdout rows with the registered @champion model."""

import sys
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient

FEATURES = [
    "price_rs", "temp_c", "footfall_index", "competitor_shops",
    "shelf_hours", "orders_previous_day", "day_type", "outlet",
]
FORBIDDEN = {"loaves_in_closing_register", "loaves_sold", "record_id"}
OUTPUT_COLUMNS = ["record_id", "prediction"]

HOLDOUT_PATH = Path("data/raw/holdout_features.csv")
OUTPUT_PATH = Path("predictions/holdout_predictions.csv")
NO_CHAMPION_MSG = (
    "Champion model is not available yet. "
    "Vishwas must complete the retraining/promotion step first."
)


class ChampionNotAvailableError(RuntimeError):
    pass


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_champion(params):
    """Load whatever model currently holds the champion alias. Never picks manually."""
    cfg = params["mlflow"]
    name, alias = cfg["registered_model_name"], cfg["champion_alias"]
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = MlflowClient()

    try:
        version = client.get_model_version_by_alias(name, alias)
    except Exception as exc:
        raise ChampionNotAvailableError(NO_CHAMPION_MSG) from exc

    uri = f"models:/{name}@{alias}"
    try:
        model = mlflow.sklearn.load_model(uri)
    except Exception:
        model = mlflow.pyfunc.load_model(uri)

    # Use the training-time input columns from the model signature if available
    columns = list(FEATURES)
    try:
        signature = mlflow.models.get_model_info(uri).signature
        if signature is not None and signature.inputs is not None:
            columns = list(signature.inputs.input_names())
    except Exception:
        pass

    return model, columns, {"name": name, "alias": alias, "version": version.version}


def prepare_features(df, columns):
    """Select prediction-time features only (same columns the champion was trained on)."""
    leaked = set(columns) & FORBIDDEN
    if leaked:
        raise ValueError(f"Model expects forbidden columns: {sorted(leaked)}")

    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Holdout is missing required feature columns: {missing}")

    X = df[columns].copy()

    # Same day_type normalisation used in training-data cleaning
    if "day_type" in X.columns:
        try:
            from bakery_sales.cleaning import standardize_day_type
            X = standardize_day_type(X)
        except ImportError:
            pass  # adjust the import above if your module has a different name
    return X


def build_predictions(record_ids, predictions):
    out = pd.DataFrame({"record_id": list(record_ids), "prediction": list(predictions)})
    return out[OUTPUT_COLUMNS]


def validate_predictions(holdout_ids, pred_df):
    """Return a list of problems (empty list = valid)."""
    problems = []
    holdout_ids = pd.Series(holdout_ids).astype(str)
    if list(pred_df.columns) != OUTPUT_COLUMNS:
        problems.append(f"Columns are {list(pred_df.columns)}, expected {OUTPUT_COLUMNS}")
        return problems

    if holdout_ids.duplicated().any():
        problems.append("Holdout itself contains duplicate record_ids")

    pred_ids = pred_df["record_id"].astype(str)
    if len(pred_df) != len(holdout_ids):
        problems.append(f"Row count {len(pred_df)} != holdout rows {len(holdout_ids)}")
    if pred_ids.duplicated().any():
        problems.append("Duplicate record_ids in predictions")
    missing = set(holdout_ids) - set(pred_ids)
    extra = set(pred_ids) - set(holdout_ids)
    if missing:
        problems.append(f"{len(missing)} holdout record_ids missing a prediction")
    if extra:
        problems.append(f"{len(extra)} unexpected record_ids in predictions")

    numeric = pd.to_numeric(pred_df["prediction"], errors="coerce")
    if numeric.isna().any():
        problems.append("Predictions contain null or non-numeric values")
    return problems


def run(holdout_path=HOLDOUT_PATH, output_path=OUTPUT_PATH, params_path="params.yaml"):
    params = load_params(params_path)
    model, columns, info = load_champion(params)  # raises if no champion

    holdout = pd.read_csv(holdout_path)  # read-only; never rewritten
    if "record_id" not in holdout.columns:
        raise ValueError("Holdout file has no record_id column")

    X = prepare_features(holdout, columns)
    preds = model.predict(X)  # let this fail loudly rather than invent values

    result = build_predictions(holdout["record_id"], preds)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    # Validate the file actually on disk, not the in-memory frame
    saved = pd.read_csv(output_path)
    problems = validate_predictions(holdout["record_id"], saved)

    print("Champion model   :", info["name"], f"@{info['alias']}", f"(version {info['version']})")
    print("Features used    :", columns)
    print("Holdout rows     :", len(holdout))
    print("Prediction rows  :", len(saved))
    print("Output file      :", output_path)
    if problems:
        print("VALIDATION FAILED:")
        for p in problems:
            print(" -", p)
        return 1
    print("VALIDATION PASSED")
    return 0


def main():
    try:
        return run()
    except ChampionNotAvailableError as exc:
        print(exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())