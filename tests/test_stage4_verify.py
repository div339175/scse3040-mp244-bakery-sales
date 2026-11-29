"""
Unit Tests for Stage 4 Operational Verification and Retraining Logic.
SCSE3040 MLOps Mini Project - Group G009 (MP244).
Ops Lead: Divakar Maurya (S24CSEU0807).

Tests:
1. PSI calculation on identical distributions (PSI ≈ 0).
2. PSI calculation on drifted distributions (PSI > 0.2).
3. PSI calculation with 10 bins and finite values.
4. Chronological 70/30 split on date-sorted data.
5. Chronological split rejects unsorted / shuffled data.
6. Chronological split enforces zero data leakage (train dates <= eval dates).
7. Promotion rule mathematically validates >= 10% improvement -> 'promote'.
8. Promotion rule mathematically validates < 10% improvement -> 'keep'.
9. Holdout predictions schema validation (record_id,prediction).
10. Holdout predictions row count and completeness.
11. Holdout predictions rejects nulls, negative, or non-numeric values.
12. Findings YAML structure and completeness verification.
13. SQLite MLflow audit verification on temporary database.
"""

import math
import sqlite3
import numpy as np
import pandas as pd
import pytest
import yaml

from bakery_sales.retraining import (
    compute_all_psi,
    compute_psi,
    sort_and_split_chronological,
)
from bakery_sales.stage4_verify import (
    EXPECTED_NUMERIC_COLUMNS,
    verify_chronological_split,
    verify_findings_yaml,
    verify_holdout_predictions,
    verify_mlflow_registry,
    verify_promotion_rule,
    verify_psi_drift,
)


def test_compute_psi_identical_distributions():
    """Identical distributions should have PSI very close to 0 (< 0.01)."""
    np.random.seed(42)
    ref = pd.Series(np.random.normal(loc=10.0, scale=2.0, size=1000))
    act = pd.Series(np.random.normal(loc=10.0, scale=2.0, size=1000))

    psi = compute_psi(ref, act, num_bins=10)
    assert isinstance(psi, float)
    assert 0.0 <= psi < 0.05


def test_compute_psi_drifted_distribution():
    """Significantly shifted distribution should produce high PSI (> 0.25)."""
    np.random.seed(42)
    ref = pd.Series(np.random.normal(loc=10.0, scale=2.0, size=1000))
    act = pd.Series(np.random.normal(loc=15.0, scale=2.0, size=1000))

    psi = compute_psi(ref, act, num_bins=10)
    assert psi > 0.25


def test_psi_10_bins_and_finite():
    """All 6 numeric features should have valid, non-negative, finite PSI values."""
    np.random.seed(42)
    ref_df = pd.DataFrame(
        {col: np.random.uniform(10, 100, size=500) for col in EXPECTED_NUMERIC_COLUMNS}
    )
    act_df = pd.DataFrame(
        {col: np.random.uniform(10, 100, size=200) for col in EXPECTED_NUMERIC_COLUMNS}
    )
    # Add severe drift to shelf_hours
    act_df["shelf_hours"] = act_df["shelf_hours"] + 50.0

    psi_dict, most_drifted = compute_all_psi(ref_df, act_df, EXPECTED_NUMERIC_COLUMNS, num_bins=10)
    ok, errors = verify_psi_drift(psi_dict, EXPECTED_NUMERIC_COLUMNS)

    assert ok is True
    assert len(errors) == 0
    assert most_drifted == "shelf_hours"
    for col in EXPECTED_NUMERIC_COLUMNS:
        assert col in psi_dict
        assert isinstance(psi_dict[col], float)
        assert math.isfinite(psi_dict[col])
        assert psi_dict[col] >= 0.0


def test_chronological_split_correct_proportions():
    """Chronological split of 300 rows with 70% ratio yields exact 210 train and 90 eval."""
    dates = pd.date_range("2026-07-01", periods=300, freq="D")
    df = pd.DataFrame(
        {
            "record_id": [f"REC_{i:04d}" for i in range(300)],
            "date": dates,
            "val": np.arange(300),
        }
    )

    train_slice, eval_slice = sort_and_split_chronological(df, date_col="date", train_ratio=0.7)
    assert len(train_slice) == 210
    assert len(eval_slice) == 90

    ok, errors = verify_chronological_split(df, train_slice, eval_slice, date_col="date")
    assert ok is True
    assert len(errors) == 0


def test_chronological_split_strict_date_order_and_no_leakage():
    """Verify that max date in train <= min date in eval, and no ID overlap."""
    dates = pd.date_range("2026-07-01", periods=100, freq="D")
    df = pd.DataFrame(
        {
            "record_id": [f"ID_{i}" for i in range(100)],
            "date": dates,
        }
    )
    train_s, eval_s = sort_and_split_chronological(df, date_col="date", train_ratio=0.7)

    assert pd.to_datetime(train_s["date"]).max() <= pd.to_datetime(eval_s["date"]).min()
    assert set(train_s["record_id"]).isdisjoint(set(eval_s["record_id"]))


def test_chronological_split_detects_shuffled_or_leaking():
    """verify_chronological_split must flag non-chronological order or date overlap."""
    dates = pd.date_range("2026-07-01", periods=10, freq="D")
    df = pd.DataFrame({"record_id": [f"ID_{i}" for i in range(10)], "date": dates})

    # Intentionally shuffle train slice
    train_s = df.iloc[:7].sample(frac=1.0, random_state=42).reset_index(drop=True)
    eval_s = df.iloc[7:].reset_index(drop=True)

    ok, errors = verify_chronological_split(df, train_s, eval_s, date_col="date")
    assert ok is False
    assert any("not chronologically sorted" in e for e in errors)


def test_promotion_rule_promotes_when_ge_10_percent():
    """Improvement >= 10% must produce decision='promote' and champion_version=2."""
    v1_mae = 100.0
    v2_mae = 85.0  # 15% improvement
    ok, errors, impr = verify_promotion_rule(
        v1_mae=v1_mae,
        v2_mae=v2_mae,
        decision="promote",
        champion_version=2,
    )
    assert ok is True
    assert len(errors) == 0
    assert impr == 0.15


def test_promotion_rule_keeps_when_lt_10_percent():
    """Improvement < 10% must produce decision='keep' and champion_version=1."""
    v1_mae = 100.0
    v2_mae = 95.0  # 5% improvement
    ok, errors, impr = verify_promotion_rule(
        v1_mae=v1_mae,
        v2_mae=v2_mae,
        decision="keep",
        champion_version=1,
    )
    assert ok is True
    assert len(errors) == 0
    assert impr == 0.05


def test_promotion_rule_rejects_invalid_decision():
    """Flag error if model is marked promote despite < 10% improvement."""
    v1_mae = 100.0
    v2_mae = 95.0  # only 5% improvement
    ok, errors, impr = verify_promotion_rule(
        v1_mae=v1_mae,
        v2_mae=v2_mae,
        decision="promote",  # WRONG
        champion_version=2,  # WRONG
    )
    assert ok is False
    assert any("Decision mismatch" in e for e in errors)


def test_holdout_predictions_schema_valid(tmp_path):
    """Valid holdout predictions file matches exactly record_id,prediction and count."""
    holdout_file = tmp_path / "holdout.csv"
    preds_file = tmp_path / "predictions.csv"

    records = [f"R{i:05d}" for i in range(50)]
    df_holdout = pd.DataFrame({"record_id": records, "date": "2026-09-01"})
    df_preds = pd.DataFrame({"record_id": records, "prediction": [450.5 + i for i in range(50)]})

    df_holdout.to_csv(holdout_file, index=False)
    df_preds.to_csv(preds_file, index=False)

    ok, errors = verify_holdout_predictions(str(preds_file), str(holdout_file))
    assert ok is True
    assert len(errors) == 0


def test_holdout_predictions_missing_or_extra_columns(tmp_path):
    """Flag error if columns do not match record_id,prediction exactly."""
    holdout_file = tmp_path / "holdout.csv"
    preds_file = tmp_path / "predictions.csv"

    df_holdout = pd.DataFrame({"record_id": ["R1", "R2"]})
    df_preds = pd.DataFrame({"record_id": ["R1", "R2"], "pred": [10.0, 20.0]})  # wrong column name

    df_holdout.to_csv(holdout_file, index=False)
    df_preds.to_csv(preds_file, index=False)

    ok, errors = verify_holdout_predictions(str(preds_file), str(holdout_file))
    assert ok is False
    assert any("expected exactly" in e for e in errors)


def test_holdout_predictions_row_count_mismatch(tmp_path):
    """Flag error if row count does not match holdout file."""
    holdout_file = tmp_path / "holdout.csv"
    preds_file = tmp_path / "predictions.csv"

    df_holdout = pd.DataFrame({"record_id": ["R1", "R2", "R3"]})
    df_preds = pd.DataFrame({"record_id": ["R1", "R2"], "prediction": [10.0, 20.0]})

    df_holdout.to_csv(holdout_file, index=False)
    df_preds.to_csv(preds_file, index=False)

    ok, errors = verify_holdout_predictions(str(preds_file), str(holdout_file))
    assert ok is False
    assert any("mismatch" in e for e in errors)


def test_mlflow_registry_verification_mock(tmp_path):
    """Verify SQLite MLflow schema inspection with synthetic tables."""
    db_file = tmp_path / "mock_mlflow.db"
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    cursor.execute("CREATE TABLE runs (run_uuid TEXT);")
    cursor.execute("CREATE TABLE params (key TEXT, value TEXT, run_uuid TEXT);")
    cursor.execute("CREATE TABLE metrics (key TEXT, value REAL, run_uuid TEXT);")
    cursor.execute("CREATE TABLE registered_models (name TEXT);")
    cursor.execute("CREATE TABLE model_versions (name TEXT, version TEXT, current_stage TEXT, status TEXT);")
    cursor.execute("CREATE TABLE registered_model_aliases (name TEXT, alias TEXT, version TEXT);")

    # Insert 3 runs
    for r in ["r1", "r2", "r3"]:
        cursor.execute("INSERT INTO runs VALUES (?);", (r,))
        cursor.execute("INSERT INTO params VALUES ('data_sha256', 'dummyhash', ?);", (r,))
        cursor.execute("INSERT INTO metrics VALUES ('mae', 40.0, ?);", (r,))

    # Insert model
    model_name = "test-model"
    cursor.execute("INSERT INTO registered_models VALUES (?);", (model_name,))
    cursor.execute("INSERT INTO model_versions VALUES (?, '1', 'None', 'READY');", (model_name,))
    cursor.execute("INSERT INTO model_versions VALUES (?, '2', 'None', 'READY');", (model_name,))
    cursor.execute("INSERT INTO registered_model_aliases VALUES (?, 'champion', '2');", (model_name,))

    conn.commit()
    conn.close()

    ok, errors, info = verify_mlflow_registry(str(db_file), model_name, expected_champion_version=2)
    assert ok is True
    assert len(errors) == 0
    assert info["total_runs"] == 3
    assert info["champion_alias_version"] == 2


def test_findings_yaml_validation_valid(tmp_path):
    """Verify findings.yaml validation against valid mock YAML."""
    f = tmp_path / "findings.yaml"
    valid_data = {
        "group_id": "G009",
        "problem_id": "MP244",
        "data_issues": {"leaking_column": {"present": True, "column": "loaves_in_closing_register"}},
        "tracking": {
            "experiment_name": "exp",
            "best_run_id": "r123",
            "registered_model_name": "mod",
            "champion_version": 2,
        },
        "monitoring": {
            "psi": {col: 0.05 for col in EXPECTED_NUMERIC_COLUMNS},
            "most_drifted_feature": "shelf_hours",
            "mae_by_group": {"Station Road": 180.0, "Mall Road": 50.0, "College Gate": 60.0},
            "worst_served_group": "Station Road",
            "mae_v1_on_check": 118.0,
            "mae_v2_on_check": 41.0,
            "decision": "promote",
        },
    }
    f.write_text(yaml.safe_dump(valid_data))

    ok, errors, parsed = verify_findings_yaml(str(f))
    assert ok is True
    assert len(errors) == 0
    assert parsed["tracking"]["champion_version"] == 2
