
"""PSI drift analysis and chronological retraining preparation."""

import numpy as np
import pandas as pd


def calculate_psi(reference, current, bins=10):
    """Calculate PSI using 10 shared reference-based bins."""
    if bins != 10:
        raise ValueError("This project requires exactly 10 bins.")

    reference = pd.Series(reference).dropna().astype(float)
    current = pd.Series(current).dropna().astype(float)

    if reference.empty or current.empty:
        raise ValueError("Both distributions must contain data.")

    minimum = reference.min()
    maximum = reference.max()

    if minimum == maximum:
        minimum -= 0.5
        maximum += 0.5

    edges = np.linspace(minimum, maximum, bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_pct = np.clip(ref_counts / len(reference), 1e-6, None)
    cur_pct = np.clip(cur_counts / len(current), 1e-6, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def analyze_numeric_drift(reference_df, later_df):
    """Calculate PSI for every shared numeric column."""
    reference_numeric = reference_df.select_dtypes(include="number")
    later_numeric = later_df.select_dtypes(include="number")

    columns = [
        col for col in reference_numeric.columns
        if col in later_numeric.columns
    ]

    return {
        col: calculate_psi(reference_numeric[col], later_numeric[col])
        for col in columns
    }


def prepare_retraining_data(cleaned_train, later, date_col="date"):
    """Combine cleaned train with first 70% of date-sorted later data."""
    train = cleaned_train.copy()
    later = later.copy()
    
    train[date_col] = pd.to_datetime(train[date_col])
    later[date_col] = pd.to_datetime(later[date_col])
    later = later.sort_values(
    date_col,
    kind="mergesort"
    ).reset_index(drop=True)

    split_index = int(len(later) * 0.70)

    later_train = later.iloc[:split_index].copy()
    later_evaluation = later.iloc[split_index:].copy()

    retraining_data = pd.concat(
        [train, later_train],
        ignore_index=True,
    )

    return retraining_data, later_evaluation
