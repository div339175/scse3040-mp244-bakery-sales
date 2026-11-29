import pandas as pd
import numpy as np
import pytest

from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor

from bakery_sales.train import (
    load_params,
    prepare_features,
    build_preprocessor,
)

from bakery_sales.stage2_verify import calculate_mae


@pytest.fixture
def sample_data():

    return pd.DataFrame({
        "price_rs": [20, 22, 21, 23, 24, 25],
        "temp_c": [30, 31, 29, 32, 28, 30],
        "footfall_index": [100, 120, 110, 130, 140, 150],
        "competitor_shops": [2, 3, 2, 4, 3, 2],
        "shelf_hours": [5, 6, 5, 7, 6, 5],
        "orders_previous_day": [200, 210, 190, 220, 230, 240],
        "day_type": [
            "weekday", "weekend", "weekday",
            "festival", "weekend", "weekday"
        ],
        "outlet": [
            "Station Road", "Mall Road", "College Gate",
            "Station Road", "Mall Road", "College Gate"
        ],
        "loaves_sold": [200, 220, 190, 250, 240, 260],
    })


def test_prepare_features(sample_data):

    params = load_params()

    X, y = prepare_features(sample_data, params)

    assert X.shape == (6, 8)
    assert len(y) == 6
    assert "loaves_sold" not in X.columns
    assert "loaves_in_closing_register" not in X.columns


def test_required_features_validation(sample_data):

    params = load_params()

    invalid_data = sample_data.drop(columns=["price_rs"])

    with pytest.raises(ValueError):
        prepare_features(invalid_data, params)


def test_preprocessor(sample_data):

    X = sample_data.drop(columns=["loaves_sold"])

    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > X.shape[1]


def test_prediction_shape(sample_data):

    X = sample_data.drop(columns=["loaves_sold"])
    y = sample_data["loaves_sold"]

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        (
            "regressor",
            GradientBoostingRegressor(
                n_estimators=10,
                random_state=42
            )
        ),
    ])

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert predictions.shape == y.shape
    assert np.isfinite(predictions).all()


def test_mae_calculation():

    actual = [100, 200, 300]
    predicted = [110, 190, 310]

    mae = calculate_mae(actual, predicted)

    assert mae == pytest.approx(10.0)