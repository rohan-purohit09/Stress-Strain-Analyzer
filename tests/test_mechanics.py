"""
Unit tests for src/mechanics.py.

Covers:
1. Initial cross-sectional area calculations (circular & rectangular)
2. Input validation for non-numeric, NaN, inf, zero, negative, and unsupported values
3. Mathematically derived synthetic ductile stress-strain curve
4. Brittle material edge case (no 0.2% offset yield intersection before UTS)
5. Phase 6 reliability, schema, physical sanity, and index-handling edge cases
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add src/ to import path so tests can run cleanly from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mechanics import (  # noqa: E402
    analyze_elastic_region,
    analyze_post_uts_and_energy,
    analyze_specimen,
    compute_engineering_stress_strain,
    compute_initial_area,
    compute_offset_yield,
    compute_true_stress_strain,
)


# ---------------------------------------------------------------------------
# 1. Geometry & Area Tests
# ---------------------------------------------------------------------------

def test_compute_initial_area_circular():
    area = compute_initial_area(geometry="circular", d0_mm=4.0)
    expected = math.pi * (4.0 ** 2) / 4.0
    assert area == pytest.approx(expected, rel=1e-9)


def test_compute_initial_area_rectangular():
    area = compute_initial_area(geometry="rectangular", width_mm=5.0, thickness_mm=2.5)
    assert area == pytest.approx(12.5, rel=1e-9)


def test_compute_initial_area_case_and_whitespace_insensitive():
    circ = compute_initial_area(geometry="  Circular ", d0_mm=4.0)
    rect = compute_initial_area(geometry=" RECTANGULAR\t", width_mm=5.0, thickness_mm=2.0)
    assert circ == pytest.approx(math.pi * 4.0, rel=1e-9)
    assert rect == pytest.approx(10.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 2. Input Validation Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_d0", [0.0, -3.5, None, float("nan"), float("inf"), True, "4.0"])
def test_compute_initial_area_rejects_invalid_circular_dimensions(bad_d0):
    with pytest.raises(ValueError):
        compute_initial_area(geometry="circular", d0_mm=bad_d0)


@pytest.mark.parametrize(
    "bad_w,bad_t",
    [
        (0.0, 2.5),
        (5.0, -1.0),
        (None, 2.5),
        (5.0, None),
        (float("nan"), 2.5),
        (5.0, float("inf")),
        (True, 2.5),
        ("5.0", 2.5),
    ],
)
def test_compute_initial_area_rejects_invalid_rectangular_dimensions(bad_w, bad_t):
    with pytest.raises(ValueError):
        compute_initial_area(geometry="rectangular", width_mm=bad_w, thickness_mm=bad_t)


@pytest.mark.parametrize("bad_geom", ["triangular", "", 123, None])
def test_compute_initial_area_rejects_unsupported_geometry(bad_geom):
    with pytest.raises(ValueError):
        compute_initial_area(geometry=bad_geom, d0_mm=4.0)


@pytest.mark.parametrize("bad_L0", [0.0, -8.0, None, float("nan"), float("inf"), False])
def test_compute_engineering_stress_strain_rejects_invalid_L0(bad_L0):
    dummy_df = pd.DataFrame(
        {
            "force_N": [0.0, 100.0],
            "extensometer_mm": [0.0, 0.01],
            "crosshead_mm": [0.0, 0.02],
        }
    )
    with pytest.raises(ValueError):
        compute_engineering_stress_strain(dummy_df, d0_mm=4.0, L0_mm=bad_L0)


# ---------------------------------------------------------------------------
# 3. Synthetic Ductile Curve Test (Analytically Derived)
# ---------------------------------------------------------------------------

def _make_synthetic_ductile_df(A0_mm2: float = 10.0, L0_mm: float = 10.0) -> pd.DataFrame:
    """
    Construct a piecewise-linear tensile curve with exact analytical properties:
    - E = 200 GPa (200,000 MPa) on strain [0, 0.002]
    - Hardening slope = 2000 MPa on strain [0.002, 0.052] -> UTS = 500 MPa
    - Post-UTS linear drop to 450 MPa at strain = 0.062
    """
    eps_elastic = np.linspace(0.0, 0.002, 21)
    sig_elastic = 200_000.0 * eps_elastic

    eps_hardening = np.linspace(0.002, 0.052, 51)[1:]
    sig_hardening = 400.0 + 2_000.0 * (eps_hardening - 0.002)

    eps_post = np.linspace(0.052, 0.062, 11)[1:]
    sig_post = 500.0 - 5_000.0 * (eps_post - 0.052)

    strain = np.concatenate([eps_elastic, eps_hardening, eps_post])
    stress = np.concatenate([sig_elastic, sig_hardening, sig_post])

    return pd.DataFrame(
        {
            "force_N": stress * A0_mm2,
            "extensometer_mm": strain * L0_mm,
            "crosshead_mm": strain * L0_mm * 2.0,  # 2x compliance -> E_ch = 100 GPa
        }
    )


def test_analyze_specimen_synthetic_ductile_rectangular():
    df = _make_synthetic_ductile_df(A0_mm2=10.0, L0_mm=10.0)
    results = analyze_specimen(
        df,
        L0_mm=10.0,
        geometry="rectangular",
        width_mm=5.0,
        thickness_mm=2.0,
    )
    m = results["metrics"]

    expected_yield_stress = 40_000.0 / 99.0  # 404.0404... MPa
    expected_yield_strain = 0.002 + (1.0 / 495.0)  # 0.0040202...

    assert m["geometry"] == "rectangular"
    assert m["d0_mm"] is None
    assert m["width_mm"] == pytest.approx(5.0)
    assert m["thickness_mm"] == pytest.approx(2.0)
    assert m["A0_mm2"] == pytest.approx(10.0, rel=1e-9)

    assert m["E_GPa"] == pytest.approx(200.0, rel=1e-6)
    assert m["r_squared"] == pytest.approx(1.0, abs=1e-9)
    assert m["eps_zero"] == pytest.approx(0.0, abs=1e-9)
    assert m["E_ch_GPa"] == pytest.approx(100.0, rel=1e-6)

    assert m["yield_stress_MPa"] == pytest.approx(expected_yield_stress, rel=1e-5)
    assert m["yield_strain"] == pytest.approx(expected_yield_strain, rel=1e-5)

    assert m["uts_MPa"] == pytest.approx(500.0, rel=1e-6)
    assert m["uts_strain"] == pytest.approx(0.052, rel=1e-6)
    assert m["true_stress_uts"] == pytest.approx(526.0, rel=1e-6)
    assert m["true_strain_uts"] == pytest.approx(math.log(1.052), rel=1e-6)

    assert m["low_stress_tail_detected"] is False
    assert m["absorbed_energy_MJ_m3"] == pytest.approx(27.65, rel=1e-5)


# ---------------------------------------------------------------------------
# 4. Brittle Edge Case Test (No 0.2% Offset Yield Before UTS)
# ---------------------------------------------------------------------------

def test_analyze_specimen_brittle_returns_none_yield():
    d0 = 4.0
    L0 = 10.0
    A0 = math.pi * (d0 ** 2) / 4.0

    # Purely linear elastic up to 0.15% strain (< 0.2% offset), then stops
    strain = np.linspace(0.0, 0.0015, 31)
    stress = 200_000.0 * strain  # Max stress = 300 MPa

    df = pd.DataFrame(
        {
            "force_N": stress * A0,
            "extensometer_mm": strain * L0,
            "crosshead_mm": strain * L0 * 1.5,
        }
    )

    results = analyze_specimen(df, d0_mm=d0, L0_mm=L0, geometry="circular")
    m = results["metrics"]

    assert m["E_GPa"] == pytest.approx(200.0, rel=1e-6)
    assert m["uts_MPa"] == pytest.approx(300.0, rel=1e-6)
    assert m["yield_stress_MPa"] is None
    assert m["yield_strain"] is None


# ---------------------------------------------------------------------------
# 5. Phase 6 Reliability & Edge-Case Tests
# ---------------------------------------------------------------------------

def test_compute_engineering_stress_strain_rejects_empty_and_missing_columns():
    empty_df = pd.DataFrame(columns=["force_N", "extensometer_mm", "crosshead_mm"])
    with pytest.raises(ValueError, match="empty"):
        compute_engineering_stress_strain(empty_df, d0_mm=4.0, L0_mm=8.0)

    missing_col_df = pd.DataFrame({"force_N": [0.0, 100.0], "extensometer_mm": [0.0, 0.01]})
    with pytest.raises(ValueError, match="missing required columns"):
        compute_engineering_stress_strain(missing_col_df, d0_mm=4.0, L0_mm=8.0)


def test_analyze_post_uts_and_energy_handles_non_contiguous_index_with_tail_trimming():
    df = pd.DataFrame(
        {
            "eng_stress_MPa": [0.0, 250.0, 500.0, 400.0, 10.0, 5.0],
            "eng_strain_corr": [0.0, 0.00125, 0.050, 0.055, 0.060, 0.062],
        },
        index=[10, 20, 30, 40, 50, 60],
    )

    active_df, metrics = analyze_post_uts_and_energy(
        df,
        uts_idx=30,
        uts_MPa=500.0,
        E_MPa=200_000.0,
        tail_threshold_frac=0.05,
    )

    assert metrics["low_stress_tail_detected"] is True
    assert metrics["end_idx"] == 40
    assert metrics["trimmed_rows"] == 2
    assert list(active_df.index) == [10, 20, 30, 40]


def test_analyze_elastic_region_rejects_non_positive_uts():
    df = pd.DataFrame(
        {
            "eng_stress_MPa": [0.0, -100.0, -200.0],
            "eng_strain": [0.0, -0.0005, -0.0010],
            "crosshead_strain": [0.0, -0.001, -0.002],
        }
    )
    with pytest.raises(ValueError, match="strictly positive"):
        analyze_elastic_region(df)


def test_analyze_elastic_region_rejects_zero_strain_variance():
    df = pd.DataFrame(
        {
            "eng_stress_MPa": [0.0, 100.0, 200.0, 500.0],
            "eng_strain": [0.001, 0.001, 0.001, 0.05],
            "crosshead_strain": [0.0, 0.001, 0.002, 0.05],
        }
    )
    with pytest.raises(ValueError, match="Zero extensometer strain variation"):
        analyze_elastic_region(df)


def test_analyze_elastic_region_rejects_non_positive_modulus():
    df = pd.DataFrame(
        {
            "eng_stress_MPa": [0.0, 100.0, 150.0, 200.0, 500.0],
            "eng_strain": [0.01, 0.009, 0.008, 0.007, 0.05],
            "crosshead_strain": [0.0, 0.001, 0.002, 0.003, 0.05],
        }
    )
    with pytest.raises(ValueError, match="Young's modulus"):
        analyze_elastic_region(df)


@pytest.mark.parametrize("bad_offset", [0.0, -0.002, float("nan"), float("inf"), True])
def test_compute_offset_yield_rejects_invalid_offset(bad_offset):
    df = pd.DataFrame(
        {"eng_stress_MPa": [0.0, 200.0, 500.0], "eng_strain_corr": [0.0, 0.001, 0.05]}
    )
    with pytest.raises(ValueError, match="offset"):
        compute_offset_yield(df, uts_idx=2, E_MPa=200_000.0, offset=bad_offset)


@pytest.mark.parametrize("bad_tail", [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), False])
def test_analyze_post_uts_and_energy_rejects_invalid_tail_threshold(bad_tail):
    df = pd.DataFrame(
        {"eng_stress_MPa": [0.0, 200.0, 500.0], "eng_strain_corr": [0.0, 0.001, 0.05]}
    )
    with pytest.raises(ValueError, match="tail_threshold_frac"):
        analyze_post_uts_and_energy(
            df, uts_idx=2, uts_MPa=500.0, E_MPa=200_000.0, tail_threshold_frac=bad_tail
        )


def test_analyze_post_uts_and_energy_rejects_insufficient_energy_points():
    df = pd.DataFrame(
        {
            "eng_stress_MPa": [100.0, 500.0],
            "eng_strain_corr": [-0.005, 0.01],  # Only 1 point >= 0
        }
    )
    with pytest.raises(ValueError, match="Insufficient data points"):
        analyze_post_uts_and_energy(df, uts_idx=1, uts_MPa=500.0, E_MPa=200_000.0)


def test_compute_true_stress_strain_raises_when_uts_idx_missing():
    df = pd.DataFrame(
        {"eng_stress_MPa": [0.0, 200.0, 500.0], "eng_strain_corr": [0.0, 0.001, 0.05]},
        index=[0, 1, 2],
    )
    with pytest.raises(ValueError, match="uts_idx"):
        compute_true_stress_strain(df, uts_idx=99)


def test_index_functions_reject_duplicate_index_labels():
    df = pd.DataFrame(
        {
            "eng_stress_MPa": [0.0, 100.0, 200.0, 500.0, 10.0],
            "eng_strain": [0.0, 0.0005, 0.001, 0.05, 0.06],
            "eng_strain_corr": [0.0, 0.0005, 0.001, 0.05, 0.06],
            "crosshead_strain": [0.0, 0.001, 0.002, 0.06, 0.07],
        },
        index=[0, 1, 2, 2, 3],  # Duplicate label 2
    )

    with pytest.raises(ValueError, match="unique labels"):
        analyze_elastic_region(df)

    with pytest.raises(ValueError, match="unique labels"):
        compute_offset_yield(df, uts_idx=2, E_MPa=200_000.0)

    with pytest.raises(ValueError, match="unique labels"):
        analyze_post_uts_and_energy(df, uts_idx=2, uts_MPa=500.0, E_MPa=200_000.0)

    with pytest.raises(ValueError, match="unique labels"):
        compute_true_stress_strain(df, uts_idx=2)


def test_unsorted_non_contiguous_index_preserved_across_mechanics_helpers():
    custom_index = [100, 5, 42, 7, 99, 12]
    df = pd.DataFrame(
        {
            "eng_stress_MPa": [0.0, 100.0, 200.0, 500.0, 400.0, 10.0],
            "eng_strain": [0.0, 0.0005, 0.001, 0.05, 0.055, 0.06],
            "crosshead_strain": [0.0, 0.001, 0.002, 0.06, 0.065, 0.07],
        },
        index=custom_index,
    )

    df_el, el_metrics = analyze_elastic_region(df)
    assert el_metrics["uts_idx"] == 7
    assert el_metrics["E_GPa"] == pytest.approx(200.0, rel=1e-6)
    assert el_metrics["r_squared"] == pytest.approx(1.0, abs=1e-9)
    assert el_metrics["eps_zero"] == pytest.approx(0.0, abs=1e-9)
    assert list(df_el.index) == custom_index

    active_df, term_metrics = analyze_post_uts_and_energy(
        df_el,
        uts_idx=el_metrics["uts_idx"],
        uts_MPa=el_metrics["uts_MPa"],
        E_MPa=el_metrics["E_MPa"],
        tail_threshold_frac=0.05,
    )
    assert term_metrics["low_stress_tail_detected"] is True
    assert term_metrics["end_idx"] == 99
    assert term_metrics["trimmed_rows"] == 1
    assert list(active_df.index) == [100, 5, 42, 7, 99]

    uniform_df, true_sig_uts, true_eps_uts = compute_true_stress_strain(
        active_df, uts_idx=el_metrics["uts_idx"]
    )
    assert list(uniform_df.index) == [100, 5, 42, 7]
    assert true_sig_uts == pytest.approx(525.0, rel=1e-6)
    assert true_eps_uts == pytest.approx(math.log(1.05), rel=1e-6)