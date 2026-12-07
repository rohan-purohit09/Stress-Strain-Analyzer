"""
Unit tests for src/loader.py.

Covers:
1. File existence, directory path, empty CSV, and UTF-8 encoding error handling
2. Empty DataFrame and missing required sensor column detection
3. Separate numeric/finite validation for required sensor vs. optional reference columns
4. Index reset on non-contiguous input DataFrames and artifact column exclusion
5. Deterministic sign inversion and kN -> N unit conversion
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from loader import clean_tensile_data, load_raw_csv  # noqa: E402


def _make_valid_raw_df(include_ref: bool = True) -> pd.DataFrame:
    """Create a small valid EPFL-format raw DataFrame for unit testing."""
    data = {
        "Unnamed: 0": [0, 1, 2],
        "Time[s]": [0.0, 0.5, 1.0],
        "C_1_Force[kN]": [0.0, -1.5, -3.0],
        "C_1_Angle[mm]": [0.0, -0.02, -0.04],
        "C_1_Déplacement[mm]": [0.0, -0.05, -0.10],
        "Unnamed: 10": [np.nan, np.nan, np.nan],
    }
    if include_ref:
        data["Eng_Stress[MPa]"] = [0.0, -120.0, -240.0]
        data["Eng_Strain[]"] = [0.0, -0.0025, -0.0050]
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# 1. File & CSV Loading Validation
# ---------------------------------------------------------------------------

def test_load_raw_csv_missing_file_raises_file_not_found(tmp_path):
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_raw_csv(missing_path)


def test_load_raw_csv_directory_path_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="non-file path"):
        load_raw_csv(tmp_path)


def test_load_raw_csv_empty_file_raises_value_error(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_raw_csv(empty_csv)


def test_load_raw_csv_non_utf8_raises_value_error(tmp_path):
    latin1_csv = tmp_path / "latin1.csv"
    latin1_csv.write_bytes(
        b"Time[s],C_1_Force[kN],C_1_Angle[mm],C_1_D\xe9placement[mm]\n"
        b"0.0,-1.0,-0.01,-0.02\n"
    )
    with pytest.raises(ValueError, match="UTF-8"):
        load_raw_csv(latin1_csv)


# ---------------------------------------------------------------------------
# 2. Schema & Empty DataFrame Validation
# ---------------------------------------------------------------------------

def test_clean_tensile_data_rejects_empty_dataframe():
    empty_df = pd.DataFrame(columns=["Time[s]", "C_1_Force[kN]", "C_1_Angle[mm]", "C_1_Déplacement[mm]"])
    with pytest.raises(ValueError, match="empty"):
        clean_tensile_data(empty_df)


def test_clean_tensile_data_rejects_missing_required_columns():
    df = _make_valid_raw_df().drop(columns=["C_1_Force[kN]"])
    with pytest.raises(ValueError, match="missing required measured sensor columns"):
        clean_tensile_data(df)


# ---------------------------------------------------------------------------
# 3. Separate Numeric & Finite Validation (Required vs. Optional Reference)
# ---------------------------------------------------------------------------

def test_clean_tensile_data_rejects_non_numeric_in_required_column():
    df = _make_valid_raw_df()
    df["C_1_Force[kN]"] = ["0.0", "bad_value", "-3.0"]
    with pytest.raises(ValueError, match="required sensor"):
        clean_tensile_data(df)


def test_clean_tensile_data_rejects_non_numeric_in_reference_column():
    df = _make_valid_raw_df(include_ref=True)
    df["Eng_Stress[MPa]"] = ["0.0", "N/A", "-240.0"]
    with pytest.raises(ValueError, match="optional reference"):
        clean_tensile_data(df)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_clean_tensile_data_rejects_nan_or_inf_in_required_column(bad_val):
    df = _make_valid_raw_df()
    df.loc[1, "C_1_Angle[mm]"] = bad_val
    with pytest.raises(ValueError, match="required sensor"):
        clean_tensile_data(df)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf])
def test_clean_tensile_data_rejects_nan_or_inf_in_reference_column(bad_val):
    df = _make_valid_raw_df(include_ref=True)
    df.loc[2, "Eng_Strain[]"] = bad_val
    with pytest.raises(ValueError, match="optional reference"):
        clean_tensile_data(df)


# ---------------------------------------------------------------------------
# 4. Cleaning Reliability, Index Reset & Sign Conversion
# ---------------------------------------------------------------------------

def test_clean_tensile_data_resets_index_and_excludes_artifacts():
    df = _make_valid_raw_df(include_ref=False)
    df.index = [10, 25, 40]

    cleaned = clean_tensile_data(df, invert_signs=True)

    assert list(cleaned.index) == [0, 1, 2]
    assert "Unnamed: 0" not in cleaned.columns
    assert "Unnamed: 10" not in cleaned.columns
    assert "force_kN" not in cleaned.columns
    assert list(cleaned.columns) == ["time_s", "extensometer_mm", "crosshead_mm", "force_N"]


def test_clean_tensile_data_sign_inversion_and_unit_conversion():
    df = _make_valid_raw_df(include_ref=True)

    inverted = clean_tensile_data(df, invert_signs=True)
    assert inverted["force_N"].tolist() == pytest.approx([0.0, 1500.0, 3000.0])
    assert inverted["extensometer_mm"].tolist() == pytest.approx([0.0, 0.02, 0.04])
    assert inverted["ref_eng_stress_MPa"].tolist() == pytest.approx([0.0, 120.0, 240.0])

    not_inverted = clean_tensile_data(df, invert_signs=False)
    assert not_inverted["force_N"].tolist() == pytest.approx([0.0, -1500.0, -3000.0])
    assert not_inverted["extensometer_mm"].tolist() == pytest.approx([0.0, -0.02, -0.04])