
import pandas as pd

from bakery_sales.train import build_preprocessor


NUMERIC_FEATURES = [
    "price_rs",
    "temp_c",
    "footfall_index",
    "competitor_shops",
    "shelf_hours",
    "orders_previous_day",
]

CATEGORICAL_FEATURES = ["day_type", "outlet"]

API_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def test_model_features_match_api_contract():
    preprocessor = build_preprocessor()

    transformers = {
        name: columns
        for name, _, columns in preprocessor.transformers
    }

    assert transformers["num"] == NUMERIC_FEATURES
    assert transformers["cat"] == CATEGORICAL_FEATURES

    assert "loaves_sold" not in API_FEATURES
    assert "loaves_in_closing_register" not in API_FEATURES


def test_preprocessor_handles_unseen_categories():
    sample = pd.DataFrame({
        "price_rs": [30, 32, 31],
        "temp_c": [28, 29, 30],
        "footfall_index": [100, 110, 120],
        "competitor_shops": [2, 3, 2],
        "shelf_hours": [8, 9, 7],
        "orders_previous_day": [100, 110, 120],
        "day_type": ["weekday", "weekend", "festival"],
        "outlet": ["A", "B", "A"],
    })

    preprocessor = build_preprocessor()
    preprocessor.fit(sample)

    new_sample = sample.iloc[[0]].copy()
    new_sample["day_type"] = "unseen_day"
    new_sample["outlet"] = "unseen_outlet"

    transformed = preprocessor.transform(new_sample)

    assert transformed.shape[0] == 1
    assert transformed.shape[1] > 0
