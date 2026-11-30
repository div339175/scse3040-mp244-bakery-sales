import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from bakery_sales.holdout import (
    FEATURES, OUTPUT_COLUMNS, build_predictions,
    prepare_features, validate_predictions,
)


def synthetic_holdout(n=5):
    return pd.DataFrame({
        "record_id": [f"R{i}" for i in range(n)],
        "price_rs": np.linspace(30, 50, n),
        "temp_c": np.linspace(20, 30, n),
        "footfall_index": np.linspace(50, 90, n),
        "competitor_shops": [1, 2, 3, 2, 1][:n],
        "shelf_hours": [5, 6, 7, 8, 9][:n],
        "orders_previous_day": [10, 20, 30, 40, 50][:n],
        "day_type": ["weekday", "weekend", "festival", "weekday", "weekend"][:n],
        "outlet": ["A", "B", "A", "B", "A"][:n],
        "loaves_in_closing_register": [1] * n,
    })


def test_exact_output_columns():
    h = synthetic_holdout()
    out = build_predictions(h["record_id"], np.ones(len(h)))
    assert list(out.columns) == OUTPUT_COLUMNS
    assert "loaves_sold" not in out.columns


def test_prediction_count_matches():
    h = synthetic_holdout()
    out = build_predictions(h["record_id"], np.ones(len(h)))
    assert len(out) == len(h)
    assert validate_predictions(h["record_id"], out) == []


def test_record_ids_unique_and_aligned():
    h = synthetic_holdout()
    out = build_predictions(h["record_id"], np.arange(len(h), dtype=float))
    assert out["record_id"].is_unique
    assert list(out["record_id"]) == list(h["record_id"])


def test_numeric_predictions():
    h = synthetic_holdout()
    out = build_predictions(h["record_id"], np.ones(len(h)))
    assert pd.api.types.is_numeric_dtype(out["prediction"])


def test_missing_prediction_detected():
    h = synthetic_holdout()
    out = build_predictions(h["record_id"], [1.0, np.nan, 1.0, 1.0, 1.0])
    assert any("null" in p for p in validate_predictions(h["record_id"], out))


def test_missing_and_extra_records_detected():
    h = synthetic_holdout()
    out = build_predictions(h["record_id"], np.ones(len(h))).iloc[:-1]
    assert validate_predictions(h["record_id"], out)
    out2 = build_predictions(list(h["record_id"][:-1]) + ["EXTRA"], np.ones(len(h)))
    assert validate_predictions(h["record_id"], out2)


def test_duplicate_record_id_detected():
    h = synthetic_holdout()
    out = build_predictions(["R0"] * len(h), np.ones(len(h)))
    assert validate_predictions(h["record_id"], out)


def test_leakage_column_not_used_as_feature():
    X = prepare_features(synthetic_holdout(), FEATURES)
    assert "loaves_in_closing_register" not in X.columns
    assert "record_id" not in X.columns
    assert list(X.columns) == FEATURES


def test_forbidden_feature_rejected():
    with pytest.raises(ValueError):
        prepare_features(synthetic_holdout(), FEATURES + ["loaves_in_closing_register"])


def test_missing_feature_column_rejected():
    with pytest.raises(ValueError):
        prepare_features(synthetic_holdout().drop(columns=["temp_c"]), FEATURES)


def test_end_to_end_with_dummy_model():
    h = synthetic_holdout()
    X = prepare_features(h, FEATURES)
    model = DummyRegressor(strategy="constant", constant=12.0).fit(X, np.zeros(len(X)))
    out = build_predictions(h["record_id"], model.predict(X))
    assert validate_predictions(h["record_id"], out) == []