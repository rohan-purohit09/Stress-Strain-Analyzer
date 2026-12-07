"""
Integration and regression tests for the Automated Stress-Strain Analyzer pipeline.

Covers:
1. Regression tests on audited S690 QL datasets (12 mm and 20 mm plates)
2. Graceful skipping if real dataset CSV files are not present locally
3. Mixed circular + rectangular comparison and metadata separation (compare.py)
4. End-to-end single-specimen pipeline export (main.py) using isolated tmp_path
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import compare  # noqa: E402
from loader import load_and_clean_specimen  # noqa: E402
from main import run_analysis_pipeline  # noqa: E402
from mechanics import analyze_specimen  # noqa: E402


CSV_12MM = PROJECT_ROOT / "data" / "processed" / "LP1_Specimen_1_processed_data.csv"
CSV_20MM = PROJECT_ROOT / "data" / "processed" / "S690_20mm_LP1_Specimen_1.csv"


def _require_dataset(path: Path) -> Path:
    """Skip test gracefully if a local experimental dataset CSV is unavailable."""
    if not path.exists():
        pytest.skip(f"Dataset file not found: {path}")
    return path


# ---------------------------------------------------------------------------
# 1. Audited S690 QL Regression Tests
# ---------------------------------------------------------------------------

def test_regression_s690ql_12mm_circular():
    csv_path = _require_dataset(CSV_12MM)
    _, cleaned_df = load_and_clean_specimen(csv_path, invert_signs=True)
    results = analyze_specimen(cleaned_df, d0_mm=4.00, L0_mm=8.0, geometry="circular")
    m = results["metrics"]

    assert m["geometry"] == "circular"
    assert m["A0_mm2"] == pytest.approx(12.5664, abs=1e-3)
    assert m["E_GPa"] == pytest.approx(200.62, abs=0.05)
    assert m["r_squared"] > 0.999
    assert m["yield_stress_MPa"] == pytest.approx(774.77, abs=0.1)
    assert m["uts_MPa"] == pytest.approx(836.26, abs=0.1)
    assert m["low_stress_tail_detected"] is False
    assert m["absorbed_energy_MJ_m3"] == pytest.approx(106.56, abs=0.1)


def test_regression_s690ql_20mm_circular():
    csv_path = _require_dataset(CSV_20MM)
    _, cleaned_df = load_and_clean_specimen(csv_path, invert_signs=True)
    results = analyze_specimen(cleaned_df, d0_mm=3.93, L0_mm=8.0, geometry="circular")
    m = results["metrics"]

    assert m["geometry"] == "circular"
    assert m["d0_mm"] == pytest.approx(3.93, abs=1e-6)
    assert m["E_GPa"] == pytest.approx(193.71, abs=0.05)
    assert m["r_squared"] > 0.999
    assert m["yield_stress_MPa"] == pytest.approx(758.87, abs=0.1)
    assert m["uts_MPa"] == pytest.approx(838.73, abs=0.1)
    assert m["low_stress_tail_detected"] is False
    assert m["absorbed_energy_MJ_m3"] == pytest.approx(105.45, abs=0.1)


# ---------------------------------------------------------------------------
# 2. Mixed Geometry Comparison & Metadata Separation Test
# ---------------------------------------------------------------------------

def test_compare_mixed_circular_and_rectangular_metadata(tmp_path):
    csv_path = _require_dataset(CSV_12MM)

    mixed_configs = [
        compare.SPECIMEN_CONFIGS[0],  # S690 QL 12 mm circular (plate_thickness_mm = 12)
        {
            "specimen_id": "RECT_CHECK",
            "label": "Hypothetical Rect (5.0 x 2.5 mm)",
            "grade": "S690 QL",
            "geometry": "rectangular",
            "csv_path": csv_path,
            "width_mm": 5.0,
            "thickness_mm": 2.5,
            "L0_mm": 8.0,
            "invert_signs": True,
            "metadata_note": "Hypothetical software check only",
        },
    ]

    output = compare.run_comparison(
        mixed_configs,
        output_dir=tmp_path,
        comparison_prefix="mixed_test",
        show_plot=False,
    )

    df = output["comparison_df"]
    assert len(df) == 2

    # Circular row: plate thickness preserved, rectangular dims are NaN
    circ_row = df.iloc[0]
    assert circ_row["Geometry"] == "circular"
    assert circ_row["Thickness_mm"] == pytest.approx(12.0)
    assert circ_row["d0_mm"] == pytest.approx(4.00)
    assert pd.isna(circ_row["w0_mm"])
    assert pd.isna(circ_row["t0_mm"])

    # Rectangular row: plate thickness is NaN (not confused with t0_mm), w0/t0 populated
    rect_row = df.iloc[1]
    assert rect_row["Geometry"] == "rectangular"
    assert pd.isna(rect_row["Thickness_mm"])
    assert pd.isna(rect_row["d0_mm"])
    assert rect_row["w0_mm"] == pytest.approx(5.0)
    assert rect_row["t0_mm"] == pytest.approx(2.5)
    assert rect_row["A0_mm2"] == pytest.approx(12.5000, abs=1e-4)

    # Verify exported files exist and are non-empty inside tmp_path
    assert output["summary_csv_path"].exists()
    assert output["summary_csv_path"].stat().st_size > 0
    assert output["overlay_plot_path"].exists()
    assert output["overlay_plot_path"].stat().st_size > 0


# ---------------------------------------------------------------------------
# 3. End-to-End Single-Specimen Pipeline Export Test
# ---------------------------------------------------------------------------

def test_main_pipeline_exports_rectangular_outputs(tmp_path):
    csv_path = _require_dataset(CSV_12MM)

    output = run_analysis_pipeline(
        csv_path=csv_path,
        L0_mm=8.0,
        geometry="rectangular",
        width_mm=5.0,
        thickness_mm=2.5,
        specimen_label="Hypothetical Rect Pipeline Test",
        file_prefix="rect_pipe_test",
        output_dir=tmp_path,
        show_plots=False,
    )

    assert output["summary_csv_path"].exists()
    assert output["summary_csv_path"].stat().st_size > 0
    assert len(output["saved_plots"]) == 3
    for plot_path in output["saved_plots"].values():
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0