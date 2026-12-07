"""
Data loading and standardization utilities for EPFL processed tensile-test CSV files.

This module handles reading the input CSV safely, preserving the unmodified DataFrame,
excluding unexpected export artifacts via an explicit column allowlist, validating
required sensor and optional reference channels separately, and standardizing units
and the tension-positive sign convention without silently dropping data rows.
"""

from pathlib import Path
from typing import Iterable, Tuple, Union

import numpy as np
import pandas as pd


# Required measured UTM sensor channels (actual CSV column names -> standardized names)
REQUIRED_SENSOR_COLUMNS = {
    "Time[s]": "time_s",
    "C_1_Force[kN]": "force_kN",
    "C_1_Angle[mm]": "extensometer_mm",
    "C_1_Déplacement[mm]": "crosshead_mm",
}

# Optional EPFL precomputed columns retained strictly for verification reference
REFERENCE_COLUMNS = {
    "Eng_Stress[MPa]": "ref_eng_stress_MPa",
    "Eng_Strain[]": "ref_eng_strain",
}


def _validate_numeric_finite_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    group_label: str,
) -> None:
    """
    Validate that each specified column contains strictly numeric, finite values
    (no text, booleans, NaN, or +/-inf). Converts validated columns to float
    in place without dropping any rows.
    """
    for col in columns:
        if pd.api.types.is_bool_dtype(df[col]):
            raise ValueError(
                f"Invalid boolean data in {group_label} column '{col}'; "
                "expected numeric values."
            )

        try:
            numeric_series = pd.to_numeric(df[col], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Non-numeric value encountered in {group_label} column '{col}'."
            ) from exc

        invalid_mask = ~np.isfinite(numeric_series.to_numpy())
        invalid_count = int(np.sum(invalid_mask))
        if invalid_count > 0:
            raise ValueError(
                f"Found {invalid_count} NaN or infinite value(s) in {group_label} "
                f"column '{col}'. Invalid experimental rows are not silently dropped."
            )

        df[col] = numeric_series


def load_raw_csv(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load an EPFL processed tensile-test CSV from disk without modifying it.

    Parameters
    ----------
    file_path : str or Path
        Path to the processed CSV file.

    Returns
    -------
    pd.DataFrame
        The unmodified DataFrame as read from disk.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found at: {path.resolve()}")
    if not path.is_file():
        raise ValueError(f"Expected a CSV file path, but got a non-file path: {path.resolve()}")

    try:
        raw_df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Failed to decode CSV file as UTF-8: {path.resolve()}. "
            "Please convert the file to UTF-8 encoding."
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty (no columns or data): {path.resolve()}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Malformed CSV file could not be parsed: {path.resolve()}") from exc

    return raw_df


def clean_tensile_data(
    raw_df: pd.DataFrame,
    invert_signs: bool = True,
) -> pd.DataFrame:
    """
    Clean and standardize measured UTM sensor channels from an unmodified DataFrame.

    Follows the validated notebook logic:
    - Keeps raw_df completely untouched by operating on a copy with a fresh RangeIndex.
    - Excludes unexpected/export-artifact columns (e.g., 'Unnamed: 0', 'Unnamed: 10')
      via an explicit allowlist of required sensor and optional reference columns.
    - Validates required sensor columns and optional reference columns separately
      for numeric, finite values without silently dropping any rows.
    - Converts load from kilonewtons (kN) to Newtons (N).
    - Standardizes sign convention (tension = positive when invert_signs=True).

    Parameters
    ----------
    raw_df : pd.DataFrame
        Unmodified DataFrame loaded from the processed CSV.
    invert_signs : bool, default True
        If True, multiplies force, displacement, and reference stress/strain
        columns by -1 so that tension is positive (matches EPFL UTM export convention).

    Returns
    -------
    pd.DataFrame
        Cleaned and standardized DataFrame ready for mechanics calculations.
    """
    if not isinstance(raw_df, pd.DataFrame):
        raise ValueError("raw_df must be a pandas DataFrame.")
    if raw_df.empty:
        raise ValueError("Input DataFrame is empty; cannot clean tensile-test data.")

    # 1. Work on an independent copy with a guaranteed contiguous 0-based RangeIndex
    df = raw_df.copy().reset_index(drop=True)

    # 2. Verify that all required measured sensor channels exist in the CSV
    missing_required = [
        col for col in REQUIRED_SENSOR_COLUMNS if col not in df.columns
    ]
    if missing_required:
        raise ValueError(
            f"Input CSV is missing required measured sensor columns: {missing_required}"
        )

    # 3. Select and rename only allowlisted columns (automatically excludes export artifacts)
    column_mapping = dict(REQUIRED_SENSOR_COLUMNS)
    available_ref_clean_cols = []
    for raw_ref_col, clean_ref_col in REFERENCE_COLUMNS.items():
        if raw_ref_col in df.columns:
            column_mapping[raw_ref_col] = clean_ref_col
            available_ref_clean_cols.append(clean_ref_col)

    df = df[list(column_mapping.keys())].rename(columns=column_mapping)

    # 4. Validate required sensor columns separately from optional reference columns
    required_clean_cols = list(REQUIRED_SENSOR_COLUMNS.values())
    _validate_numeric_finite_columns(df, required_clean_cols, group_label="required sensor")

    if available_ref_clean_cols:
        _validate_numeric_finite_columns(
            df, available_ref_clean_cols, group_label="optional reference"
        )

    # 5. Standardize sign convention (tension = positive) and convert force kN -> N
    sign = -1.0 if invert_signs else 1.0

    df["force_N"] = sign * df["force_kN"] * 1000.0
    df["extensometer_mm"] = sign * df["extensometer_mm"]
    df["crosshead_mm"] = sign * df["crosshead_mm"]

    if "ref_eng_stress_MPa" in df.columns:
        df["ref_eng_stress_MPa"] = sign * df["ref_eng_stress_MPa"]
    if "ref_eng_strain" in df.columns:
        df["ref_eng_strain"] = sign * df["ref_eng_strain"]

    # 6. Drop intermediate force_kN column now that force_N is standardized
    df = df.drop(columns=["force_kN"])

    return df


def load_and_clean_specimen(
    file_path: Union[str, Path],
    invert_signs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load an EPFL processed tensile-test CSV and return both the unmodified
    original DataFrame and the cleaned working DataFrame.

    Parameters
    ----------
    file_path : str or Path
        Path to the processed CSV file.
    invert_signs : bool, default True
        Whether to invert signs so tension is positive.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (raw_df, cleaned_df)
    """
    raw_df = load_raw_csv(file_path)
    cleaned_df = clean_tensile_data(raw_df, invert_signs=invert_signs)
    return raw_df, cleaned_df


if __name__ == "__main__":
    # Resolve project root cleanly regardless of where the script is executed from
    project_root = Path(__file__).resolve().parent.parent
    sample_csv = project_root / "data" / "processed" / "LP1_Specimen_1_processed_data.csv"

    raw_df, cleaned_df = load_and_clean_specimen(sample_csv)

    print("=== loader.py Validation Output ===")
    print(f"Loaded file:          {sample_csv.name}")
    print(f"Raw DataFrame shape:  {raw_df.shape}")
    print(f"Cleaned shape:        {cleaned_df.shape}")
    print(f"Cleaned columns:      {cleaned_df.columns.tolist()}")

    print("\n--- Data Types ---")
    print(cleaned_df.dtypes)

    print("\n--- Missing Values per Column ---")
    print(cleaned_df.isna().sum())

    print("\n--- Min and Max Values (Sign & Unit Check) ---")
    print(cleaned_df.agg(["min", "max"]).T)

    print("\n--- First 5 Rows ---")
    print(cleaned_df.head())