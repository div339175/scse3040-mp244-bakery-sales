
import numpy as np
import pandas as pd

from bakery_sales.drift import (
    calculate_psi,
    analyze_numeric_drift,
    prepare_retraining_data,
)


def test_identical_distributions():
    data = pd.Series(range(100))
    assert calculate_psi(data, data) == 0.0


def test_different_distributions():
    reference = pd.Series(range(100))
    current = pd.Series(range(100, 200))
    assert calculate_psi(reference, current) > 0


def test_zero_frequency_is_finite():
    reference = pd.Series(range(100))
    current = pd.Series([10, 20, 30, 40, 50])
    assert np.isfinite(calculate_psi(reference, current))


def test_ten_bin_requirement():
    reference = pd.Series(range(100))
    current = pd.Series(range(100))
    assert calculate_psi(reference, current, bins=10) == 0.0


def test_numeric_column_detection():
    reference = pd.DataFrame({
        "price": range(20),
        "category": ["A"] * 20,
    })
    later = pd.DataFrame({
        "price": range(20),
        "category": ["B"] * 20,
    })

    results = analyze_numeric_drift(reference, later)
    assert list(results.keys()) == ["price"]


def test_deterministic_results():
    reference = pd.Series(range(100))
    current = pd.Series(range(50, 150))
    assert calculate_psi(reference, current) == calculate_psi(
        reference, current
    )


def test_chronological_retraining_split():
    train = pd.DataFrame({
        "date": ["2026-01-01"],
        "value": [1],
    })
    later = pd.DataFrame({
        "date": pd.date_range("2026-02-01", periods=10),
        "value": range(10),
    })

    combined, evaluation = prepare_retraining_data(train, later)

    assert len(combined) == 8
    assert len(evaluation) == 3
    assert evaluation["date"].min() > combined["date"].max()
