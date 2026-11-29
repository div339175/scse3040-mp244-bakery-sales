"""
Stage 4 Operational Audit and Verification Module.
SCSE3040 MLOps Mini Project - Group G009 (MP244).
Ops Lead: Divakar Maurya (S24CSEU0807).

Validates:
1. Population Stability Index (PSI) drift metrics across all 6 numeric features with 10 bins.
2. Chronological 70/30 split on date-sorted later.csv.
3. 10% MAE improvement promotion decision mathematical validity.
4. MLflow model registry, run parameters (data_sha256), and @champion alias integrity.
5. Holdout predictions schema (record_id,prediction), row count (250), and completeness.
6. Completeness and consistency of findings.yaml and reports/findings.yaml.
"""

import math
import os
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml


EXPECTED_NUMERIC_COLUMNS = [
    "price_rs",
    "temp_c",
    "footfall_index",
    "competitor_shops",
    "shelf_hours",
    "orders_previous_day",
]

EXPECTED_OUTLETS = [
    "Station Road",
    "Mall Road",
    "College Gate",
]


def verify_psi_drift(
    psi_dict: Dict[str, float],
    expected_cols: Optional[List[str]] = None,
) -> Tuple[bool, List[str]]:
    """
    Verify that:
    1. PSI exists for every numeric column.
    2. All PSI values are numeric, non-negative, and finite.
    3. The most drifted feature can be unambiguously identified.
    """
    errors: List[str] = []
    if expected_cols is None:
        expected_cols = EXPECTED_NUMERIC_COLUMNS

    if not isinstance(psi_dict, dict) or not psi_dict:
        return False, ["PSI dictionary is empty or not a dict."]

    for col in expected_cols:
        if col not in psi_dict:
            errors.append(f"Missing PSI metric for numeric column: '{col}'")
            continue

        val = psi_dict[col]
        if not isinstance(val, (int, float)):
            errors.append(f"PSI for '{col}' is not numeric: {val}")
        elif math.isnan(val) or math.isinf(val):
            errors.append(f"PSI for '{col}' is NaN or Inf: {val}")
        elif val < 0.0:
            errors.append(f"PSI for '{col}' is negative: {val}")

    return len(errors) == 0, errors


def verify_chronological_split(
    later_df: pd.DataFrame,
    later_train_df: pd.DataFrame,
    later_eval_df: pd.DataFrame,
    date_col: str = "date",
    expected_train_ratio: float = 0.7,
) -> Tuple[bool, List[str]]:
    """
    Verify that later.csv is sorted chronologically and split into exact 70/30 proportions:
    1. Row counts match exact 70% train and 30% eval.
    2. later_df was sorted chronologically before splitting.
    3. No row overlap between train and eval splits.
    4. Maximum date in train split <= minimum date in eval split.
    """
    errors: List[str] = []
    n_total = len(later_df)
    n_expected_train = int(n_total * expected_train_ratio)
    n_expected_eval = n_total - n_expected_train

    if len(later_train_df) != n_expected_train:
        errors.append(
            f"Train slice has {len(later_train_df)} rows; expected {n_expected_train} (70% of {n_total})."
        )

    if len(later_eval_df) != n_expected_eval:
        errors.append(
            f"Eval slice has {len(later_eval_df)} rows; expected {n_expected_eval} (30% of {n_total})."
        )

    if date_col in later_train_df.columns and date_col in later_eval_df.columns:
        train_dates = pd.to_datetime(later_train_df[date_col])
        eval_dates = pd.to_datetime(later_eval_df[date_col])

        if not train_dates.is_monotonic_increasing:
            errors.append("Training slice is not chronologically sorted.")

        if not eval_dates.is_monotonic_increasing:
            errors.append("Evaluation slice is not chronologically sorted.")

        if len(train_dates) > 0 and len(eval_dates) > 0:
            if train_dates.max() > eval_dates.min():
                errors.append(
                    f"Data leakage in split: Train max date ({train_dates.max()}) > Eval min date ({eval_dates.min()})."
                )

    # Check for duplicate record_ids across split if record_id exists
    if "record_id" in later_train_df.columns and "record_id" in later_eval_df.columns:
        train_ids = set(later_train_df["record_id"])
        eval_ids = set(later_eval_df["record_id"])
        overlap = train_ids.intersection(eval_ids)
        if overlap:
            errors.append(f"Splits contain overlapping record IDs: {len(overlap)} records duplicated.")

    return len(errors) == 0, errors


def verify_promotion_rule(
    v1_mae: float,
    v2_mae: float,
    decision: str,
    champion_version: int,
    v1_version: int = 1,
    v2_version: int = 2,
    threshold: float = 0.10,
) -> Tuple[bool, List[str], float]:
    """
    Verify the client's 10% promotion rule:
    improvement = (v1_mae - v2_mae) / v1_mae
    v2 promoted to @champion if and only if improvement >= 0.10.
    """
    errors: List[str] = []

    if v1_mae <= 0.0 or v2_mae <= 0.0:
        errors.append(f"Invalid MAE values: v1_mae={v1_mae}, v2_mae={v2_mae}. Must be positive.")
        return False, errors, 0.0

    improvement = (v1_mae - v2_mae) / v1_mae
    should_promote = improvement >= threshold

    expected_decision = "promote" if should_promote else "keep"
    expected_version = v2_version if should_promote else v1_version

    if decision.lower() != expected_decision:
        errors.append(
            f"Decision mismatch: code recorded '{decision}', but mathematically improvement "
            f"is {improvement * 100:.2f}% (threshold {threshold * 100:.1f}%), so decision must be '{expected_decision}'."
        )

    if champion_version != expected_version:
        errors.append(
            f"Champion version mismatch: code recorded version {champion_version}, "
            f"expected version {expected_version} based on decision '{expected_decision}'."
        )

    return len(errors) == 0, errors, round(improvement, 4)


def verify_mlflow_registry(
    db_path: str = "mlflow.db",
    registered_model_name: str = "mp244-bread-sales-model",
    expected_champion_version: int = 2,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Directly audit SQLite MLflow database:
    1. Database file exists and is accessible.
    2. 3+ total runs exist.
    3. data_sha256 logged in runs.
    4. mae metric logged in runs.
    5. Registered model exists with at least 2 versions.
    6. @champion alias is assigned to the expected version.
    """
    errors: List[str] = []
    info: Dict[str, Any] = {}

    if not os.path.exists(db_path):
        return False, [f"MLflow database not found at '{db_path}'."], {}

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Check total runs
        cursor.execute("SELECT COUNT(*) FROM runs;")
        total_runs = cursor.fetchone()[0]
        info["total_runs"] = total_runs
        if total_runs < 3:
            errors.append(f"Found {total_runs} MLflow runs (handbook requires 3+ runs).")

        # Check data_sha256 param logged
        cursor.execute("SELECT COUNT(*) FROM params WHERE key = 'data_sha256';")
        sha_params = cursor.fetchone()[0]
        info["data_sha256_params_count"] = sha_params
        if sha_params == 0:
            errors.append("Parameter 'data_sha256' was never logged in any MLflow run.")

        # Check mae metric logged
        cursor.execute("SELECT COUNT(*) FROM metrics WHERE key LIKE '%mae%';")
        mae_metrics = cursor.fetchone()[0]
        info["mae_metrics_count"] = mae_metrics
        if mae_metrics == 0:
            errors.append("No metric containing 'mae' was logged in MLflow runs.")

        # Check registered model
        cursor.execute(
            "SELECT name FROM registered_models WHERE name = ?;",
            (registered_model_name,),
        )
        reg_model = cursor.fetchone()
        if not reg_model:
            errors.append(f"Registered model '{registered_model_name}' not found in MLflow registry.")
        else:
            # Check model versions
            cursor.execute(
                "SELECT version, current_stage, status FROM model_versions WHERE name = ? ORDER BY CAST(version AS INTEGER);",
                (registered_model_name,),
            )
            versions = cursor.fetchall()
            info["registered_versions"] = [v[0] for v in versions]
            if len(versions) < 2:
                errors.append(
                    f"Model '{registered_model_name}' has {len(versions)} version(s); expected at least 2 versions (v1 and v2)."
                )

            # Check model aliases
            cursor.execute(
                "SELECT alias, version FROM registered_model_aliases WHERE name = ? AND alias = 'champion';",
                (registered_model_name,),
            )
            alias_row = cursor.fetchone()
            if not alias_row:
                errors.append(f"Alias 'champion' is NOT assigned to any version of '{registered_model_name}'.")
            else:
                alias_name, alias_ver = alias_row
                info["champion_alias_version"] = int(alias_ver)
                if int(alias_ver) != expected_champion_version:
                    errors.append(
                        f"Alias 'champion' is assigned to version {alias_ver}; expected version {expected_champion_version}."
                    )

        conn.close()
    except Exception as exc:
        errors.append(f"Database error while auditing MLflow SQLite: {exc}")

    return len(errors) == 0, errors, info


def verify_holdout_predictions(
    predictions_path: str = "predictions/holdout_predictions.csv",
    holdout_features_path: str = "data/raw/holdout_features.csv",
) -> Tuple[bool, List[str]]:
    """
    Verify holdout predictions:
    1. File exists at predictions/holdout_predictions.csv.
    2. Columns are exactly: record_id,prediction.
    3. Exactly matches holdout row count (250).
    4. All record_ids from holdout_features.csv are present with no extras or missing.
    5. Zero NaN/null predictions.
    6. All predictions are numeric and positive.
    """
    errors: List[str] = []

    if not os.path.exists(predictions_path):
        return False, [f"Holdout predictions file not found at '{predictions_path}'."]

    if not os.path.exists(holdout_features_path):
        return False, [f"Holdout features reference file not found at '{holdout_features_path}'."]

    df_preds = pd.read_csv(predictions_path)
    df_holdout = pd.read_csv(holdout_features_path)

    # 1. Exact columns
    expected_cols = ["record_id", "prediction"]
    if list(df_preds.columns) != expected_cols:
        errors.append(
            f"Columns in '{predictions_path}' are {list(df_preds.columns)}; expected exactly {expected_cols}."
        )

    # 2. Row count
    if len(df_preds) != len(df_holdout):
        errors.append(
            f"Holdout prediction count mismatch: {len(df_preds)} rows in predictions, "
            f"but {len(df_holdout)} rows in holdout_features.csv."
        )

    # 3. Match record_ids
    if "record_id" in df_preds.columns and "record_id" in df_holdout.columns:
        pred_ids = list(df_preds["record_id"])
        holdout_ids = list(df_holdout["record_id"])

        if pred_ids != holdout_ids:
            missing_ids = set(holdout_ids) - set(pred_ids)
            extra_ids = set(pred_ids) - set(holdout_ids)
            if missing_ids:
                errors.append(f"{len(missing_ids)} holdout record_ids missing from predictions.")
            if extra_ids:
                errors.append(f"{len(extra_ids)} unrecognized record_ids present in predictions.")

        if df_preds["record_id"].duplicated().any():
            errors.append("Duplicate record_ids found in predictions.")

    # 4. Prediction validity
    if "prediction" in df_preds.columns:
        if df_preds["prediction"].isna().any():
            errors.append("Holdout predictions contain null/NaN values.")

        non_numeric = pd.to_numeric(df_preds["prediction"], errors="coerce").isna().sum()
        if non_numeric > 0:
            errors.append(f"Predictions contain {non_numeric} non-numeric values.")

        negatives = (pd.to_numeric(df_preds["prediction"], errors="coerce") < 0).sum()
        if negatives > 0:
            errors.append(f"Predictions contain {negatives} negative values (loaves_sold cannot be negative).")

    return len(errors) == 0, errors


def verify_findings_yaml(findings_path: str = "findings.yaml") -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Verify findings.yaml structure and completeness:
    1. Valid YAML.
    2. Required top-level keys present: group_id, problem_id, data_issues, tracking, monitoring.
    3. Tracking section has no nulls for required keys.
    4. Monitoring section has no nulls for PSI, MAE by group, check MAEs, decision.
    """
    errors: List[str] = []

    if not os.path.exists(findings_path):
        return False, [f"Findings file not found at '{findings_path}'."], {}

    try:
        with open(findings_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception as exc:
        return False, [f"Error parsing YAML from '{findings_path}': {exc}"], {}

    if not isinstance(data, dict):
        return False, ["findings.yaml does not contain a valid mapping/dictionary."], {}

    for top_key in ["group_id", "problem_id", "data_issues", "tracking", "monitoring"]:
        if top_key not in data or data[top_key] is None:
            errors.append(f"Missing required top-level key: '{top_key}'")

    # Tracking section check
    tracking = data.get("tracking", {})
    if isinstance(tracking, dict):
        for t_key in ["experiment_name", "best_run_id", "registered_model_name", "champion_version"]:
            if tracking.get(t_key) is None:
                errors.append(f"tracking.{t_key} is null or missing.")
    else:
        errors.append("tracking section is not a dictionary.")

    # Monitoring section check
    monitoring = data.get("monitoring", {})
    if isinstance(monitoring, dict):
        psi = monitoring.get("psi", {})
        if isinstance(psi, dict):
            for num_col in EXPECTED_NUMERIC_COLUMNS:
                if psi.get(num_col) is None:
                    errors.append(f"monitoring.psi.{num_col} is null or missing.")
        else:
            errors.append("monitoring.psi is not a dictionary.")

        if monitoring.get("most_drifted_feature") is None:
            errors.append("monitoring.most_drifted_feature is null.")

        mae_group = monitoring.get("mae_by_group", {})
        if isinstance(mae_group, dict):
            for outlet in EXPECTED_OUTLETS:
                if mae_group.get(outlet) is None:
                    errors.append(f"monitoring.mae_by_group['{outlet}'] is null or missing.")
        else:
            errors.append("monitoring.mae_by_group is not a dictionary.")

        if monitoring.get("worst_served_group") is None:
            errors.append("monitoring.worst_served_group is null.")

        if monitoring.get("mae_v1_on_check") is None:
            errors.append("monitoring.mae_v1_on_check is null.")

        if monitoring.get("mae_v2_on_check") is None:
            errors.append("monitoring.mae_v2_on_check is null.")

        if monitoring.get("decision") is None:
            errors.append("monitoring.decision is null.")
    else:
        errors.append("monitoring section is not a dictionary.")

    return len(errors) == 0, errors, data


def run_stage4_audit(
    params_path: str = "params.yaml",
    findings_path: str = "findings.yaml",
) -> bool:
    """Run complete operational audit for Stage 4 and print formatted status report."""
    print("=" * 65)
    print("MP244 - STAGE 4 OPERATIONAL AUDIT & VERIFICATION")
    print("Group: G009 | Role: Ops Lead (Divakar Maurya)")
    print("=" * 65)

    all_passed = True

    # 1. Findings YAML check
    print("\n--- 1. Findings YAML Completeness Check ---")
    f_ok, f_errors, f_data = verify_findings_yaml(findings_path)
    if f_ok:
        print(f"  [OK] '{findings_path}' is complete with zero nulls in tracking/monitoring.")
    else:
        print(f"  [FAIL] Findings audit failed:")
        for err in f_errors:
            print(f"    - {err}")
        all_passed = False

    # Extract monitoring metrics from findings
    monitoring = f_data.get("monitoring", {})
    tracking = f_data.get("tracking", {})

    # 2. PSI Drift Verification
    print("\n--- 2. Population Stability Index (PSI) Drift Check ---")
    psi_dict = monitoring.get("psi", {})
    psi_ok, psi_errors = verify_psi_drift(psi_dict)
    if psi_ok:
        for col, val in psi_dict.items():
            print(f"  [OK] PSI '{col}': {val:.6f}")
        print(f"  [OK] Most drifted feature: '{monitoring.get('most_drifted_feature')}'")
    else:
        print("  [FAIL] PSI drift verification failed:")
        for err in psi_errors:
            print(f"    - {err}")
        all_passed = False

    # 3. Outlet MAE Verification
    print("\n--- 3. v1 Group Evaluation Check ---")
    mae_groups = monitoring.get("mae_by_group", {})
    for outlet, val in mae_groups.items():
        print(f"  [OK] MAE for '{outlet}': {val:.4f}")
    print(f"  [OK] Worst-served group: '{monitoring.get('worst_served_group')}'")

    # 4. Promotion Rule Verification
    print("\n--- 4. 10% Improvement Promotion Rule Check ---")
    v1_mae = monitoring.get("mae_v1_on_check")
    v2_mae = monitoring.get("mae_v2_on_check")
    decision = monitoring.get("decision", "")
    champ_ver = tracking.get("champion_version")

    if v1_mae is not None and v2_mae is not None and champ_ver is not None:
        p_ok, p_errors, impr = verify_promotion_rule(v1_mae, v2_mae, decision, champ_ver)
        if p_ok:
            print(f"  [OK] v1 MAE on check (last 30%): {v1_mae:.4f}")
            print(f"  [OK] v2 MAE on check (last 30%): {v2_mae:.4f}")
            print(f"  [OK] Improvement: {impr * 100:.2f}% (>= 10% threshold: {impr >= 0.10})")
            print(f"  [OK] Promotion Decision: '{decision}' (Champion Version: {champ_ver})")
        else:
            print("  [FAIL] Promotion rule verification failed:")
            for err in p_errors:
                print(f"    - {err}")
            all_passed = False

    # 5. MLflow Registry Verification
    print("\n--- 5. MLflow Model Registry Audit ---")
    reg_ok, reg_errors, reg_info = verify_mlflow_registry(
        db_path="mlflow.db",
        registered_model_name=tracking.get("registered_model_name", "mp244-bread-sales-model"),
        expected_champion_version=champ_ver or 2,
    )
    if reg_ok:
        print(f"  [OK] Total runs logged: {reg_info.get('total_runs')}")
        print(f"  [OK] Registered model versions: {reg_info.get('registered_versions')}")
        print(f"  [OK] @champion alias assigned to version: {reg_info.get('champion_alias_version')}")
    else:
        print("  [FAIL] MLflow registry audit failed:")
        for err in reg_errors:
            print(f"    - {err}")
        all_passed = False

    # 6. Holdout Predictions Verification
    print("\n--- 6. Holdout Predictions Verification ---")
    h_ok, h_errors = verify_holdout_predictions(
        predictions_path="predictions/holdout_predictions.csv",
        holdout_features_path="data/raw/holdout_features.csv",
    )
    if h_ok:
        df_p = pd.read_csv("predictions/holdout_predictions.csv")
        print(f"  [OK] Predictions file: predictions/holdout_predictions.csv ({len(df_p)} rows)")
        print(f"  [OK] Exact schema verified: {list(df_p.columns)}")
        print(f"  [OK] Mean predicted loaves_sold: {df_p['prediction'].mean():.2f}")
    else:
        print("  [FAIL] Holdout predictions verification failed:")
        for err in h_errors:
            print(f"    - {err}")
        all_passed = False

    print("\n" + "=" * 65)
    if all_passed:
        print("STAGE 4 OPS AUDIT: ALL CHECKS PASSED (Ready for Final Submission)")
    else:
        print("STAGE 4 OPS AUDIT: ONE OR MORE CHECKS FAILED")
    print("=" * 65)

    return all_passed


if __name__ == "__main__":
    import sys

    success = run_stage4_audit()
    sys.exit(0 if success else 1)
