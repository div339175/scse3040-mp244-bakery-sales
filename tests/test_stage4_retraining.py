import pandas as pd
import pytest

from bakery_sales.stage4_retraining import (
    chronological_split,
    calculate_mae,
    calculate_improvement,
    should_promote,
)


def test_chronological_70_30_split():
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=10),
        "value": range(10),
    })

    train, evaluation = chronological_split(
        df.sample(frac=1, random_state=42),
        "date",
        0.70,
    )

    assert len(train) == 7
    assert len(evaluation) == 3
    assert train["date"].max() < evaluation["date"].min()


def test_mae_calculation():
    actual = [100, 200, 300]
    predicted = [110, 190, 310]

    assert calculate_mae(actual, predicted) == pytest.approx(10.0)


def test_improvement_calculation():
    improvement = calculate_improvement(100, 80)

    assert improvement == pytest.approx(0.20)


def test_promotion_when_improvement_is_at_least_10_percent():
    assert should_promote(100, 85) is True


def test_no_promotion_when_improvement_is_below_10_percent():
    assert should_promote(100, 95) is False


def test_no_promotion_when_v2_is_worse():
    assert should_promote(100, 110) is False


def test_invalid_train_fraction():
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=10)
    })

    with pytest.raises(ValueError):
        chronological_split(df, "date", 1.0)
