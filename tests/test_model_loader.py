import numpy as np
import pandas as pd
import pytest

from bakery_sales.model_loader import (
    load_model,
    prepare_input,
    predict,
    REQUIRED_FEATURES,
)


@pytest.fixture
def valid_input():
    return {
        "price_rs": 25,
        "temp_c": 30.0,
        "footfall_index": 75.0,
        "competitor_shops": 3,
        "shelf_hours": 8.0,
        "orders_previous_day": 250,
        "day_type": "weekday",
        "outlet": "Station Road",
    }


def test_prepare_input(valid_input):
    result = prepare_input(valid_input)

    assert list(result.columns) == REQUIRED_FEATURES
    assert result.shape == (1, 8)


def test_categorical_features_preserved(valid_input):
    result = prepare_input(valid_input)

    assert result.iloc[0]["day_type"] == "weekday"
    assert result.iloc[0]["outlet"] == "Station Road"


def test_missing_feature_rejected(valid_input):
    valid_input.pop("outlet")

    with pytest.raises(ValueError, match="Missing required features"):
        prepare_input(valid_input)


def test_leakage_feature_rejected(valid_input):
    valid_input["loaves_in_closing_register"] = 200

    with pytest.raises(ValueError, match="Forbidden features"):
        prepare_input(valid_input)


def test_prediction_from_portable_model(valid_input):
    model = load_model()
    result = predict(model, valid_input)

    assert len(result) == 1
    assert np.issubdtype(np.asarray(result).dtype, np.number)
    assert np.isfinite(result).all()

def test_invalid_day_type_rejected(valid_input):
    valid_input["day_type"] = "holiday"

    with pytest.raises(ValueError, match="Invalid day_type"):
        prepare_input(valid_input)


def test_invalid_outlet_rejected(valid_input):
    valid_input["outlet"] = "Unknown Outlet"

    with pytest.raises(ValueError, match="Invalid outlet"):
        prepare_input(valid_input)

