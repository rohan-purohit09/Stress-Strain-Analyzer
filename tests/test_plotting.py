"""
Unit tests for src/plotting.py validation, figure lifecycle, and PNG export reliability.

Covers:
1. Function-specific DataFrame and metric key validation across all plotting functions
2. Strict type separation: numeric metrics reject booleans, while boolean metrics require bool
3. Graceful handling of brittle specimens (yield_stress_MPa=None, yield_strain=None)
4. Tail-trimmed vs. end-of-record annotation branches and PNG export verification
5. Save target / DPI validation and guaranteed figure cleanup (no leaked open figures)
6. Multi-specimen entry validation and generate_all_plots() results schema validation
"""

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mechanics import analyze_specimen  # noqa: E402
from plotting import (  # noqa: E402
    _finalize_figure,
    generate_all_plots,
    plot_annotated_stress_strain,
    plot_compliance_comparison,
    plot_engineering_vs_true,
    plot_multi_specimen_comparison,
)


def _make_sample_results(brittle: bool = False, with_tail: bool = False) -> dict:
    """Create a realistic analyze_specimen() output dictionary for plotting tests."""
    d0 = 4.0
    L0 = 10.0
    A0 = math.pi * (d0 ** 2) / 4.0

    if brittle:
        strain = np.linspace(0.0, 0.0015, 25)
        stress = 200_000.0 * strain
    else:
        eps_el = np.linspace(0.0, 0.002, 21)
        sig_el = 200_000.0 * eps_el
        eps_pl = np.linspace(0.002, 0.050, 41)[1:]
        sig_pl = 400.0 + 2_000.0 * (eps_pl - 0.002)
        strain = np.concatenate([eps_el, eps_pl])
        stress = np.concatenate([sig_el, sig_pl])
        if with_tail:
            strain = np.append(strain, [0.055, 0.060])
            stress = np.append(stress, [10.0, 5.0])  # < 5% UTS triggers tail cutoff

    cleaned_df = pd.DataFrame(
        {
            "force_N": stress * A0,
            "extensometer_mm": strain * L0,
            "crosshead_mm": strain * L0 * 1.5,
        }
    )
    return analyze_specimen(cleaned_df, d0_mm=d0, L0_mm=L0, geometry="circular")


# ---------------------------------------------------------------------------
# 1. Function-Specific Input & Metric Validation
# ---------------------------------------------------------------------------

def test_plot_compliance_comparison_validates_columns_and_metrics():
    results = _make_sample_results()
    bad_df = results["df"].drop(columns=["crosshead_strain"])
    with pytest.raises(ValueError, match="crosshead_strain"):
        plot_compliance_comparison(bad_df, results["metrics"])

    bad_metrics = {k: v for k, v in results["metrics"].items() if k != "E_ch_GPa"}
    with pytest.raises(ValueError, match="E_ch_GPa"):
        plot_compliance_comparison(results["df"], bad_metrics)

    assert len(plt.get_fignums()) == 0


def test_plot_engineering_vs_true_validates_dataframes_and_metrics():
    results = _make_sample_results()
    empty_uniform = results["uniform_df"].iloc[0:0]
    with pytest.raises(ValueError, match="uniform_df is empty"):
        plot_engineering_vs_true(results["active_df"], empty_uniform, results["metrics"])

    bad_metrics = {k: v for k, v in results["metrics"].items() if k != "true_stress_uts"}
    with pytest.raises(ValueError, match="true_stress_uts"):
        plot_engineering_vs_true(results["active_df"], results["uniform_df"], bad_metrics)

    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("bad_field,bad_val", [("E_MPa", 0.0), ("E_MPa", -500.0), ("uts_MPa", 0.0)])
def test_plot_annotated_stress_strain_rejects_non_positive_E_or_uts(bad_field, bad_val):
    results = _make_sample_results()
    bad_metrics = dict(results["metrics"])
    bad_metrics[bad_field] = bad_val

    with pytest.raises(ValueError, match=bad_field):
        plot_annotated_stress_strain(results["active_df"], bad_metrics)

    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize(
    "numeric_key",
    ["E_GPa", "uts_strain", "offset", "yield_stress_MPa", "absorbed_energy_MJ_m3"],
)
def test_numeric_metrics_reject_boolean_values(numeric_key):
    results = _make_sample_results()
    bad_metrics = dict(results["metrics"])
    bad_metrics[numeric_key] = True

    with pytest.raises(ValueError, match=numeric_key):
        plot_annotated_stress_strain(results["active_df"], bad_metrics)

    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("bad_flag", [1, 0, "True", None])
def test_low_stress_tail_detected_requires_actual_boolean(bad_flag):
    results = _make_sample_results()
    bad_metrics = dict(results["metrics"])
    bad_metrics["low_stress_tail_detected"] = bad_flag

    with pytest.raises(ValueError, match="low_stress_tail_detected"):
        plot_annotated_stress_strain(results["active_df"], bad_metrics)

    assert len(plt.get_fignums()) == 0


# ---------------------------------------------------------------------------
# 2. Brittle Specimen & Tail-Trimmed Rendering + Export
# ---------------------------------------------------------------------------

def test_plot_annotated_and_comparison_handle_brittle_none_yield(tmp_path):
    brittle_results = _make_sample_results(brittle=True)
    assert brittle_results["metrics"]["yield_stress_MPa"] is None

    annotated_path = tmp_path / "brittle_annotated.png"
    plot_annotated_stress_strain(
        brittle_results["active_df"],
        brittle_results["metrics"],
        specimen_label="Brittle Specimen",
        save_path=annotated_path,
        show=False,
    )
    assert annotated_path.exists() and annotated_path.stat().st_size > 0

    comp_path = tmp_path / "brittle_comparison.png"
    plot_multi_specimen_comparison(
        [
            {
                "label": "Brittle Specimen",
                "active_df": brittle_results["active_df"],
                "metrics": brittle_results["metrics"],
            }
        ],
        save_path=comp_path,
        show=False,
    )
    assert comp_path.exists() and comp_path.stat().st_size > 0
    assert len(plt.get_fignums()) == 0


def test_generate_all_plots_exports_all_three_pngs_with_tail_cutoff(tmp_path):
    results = _make_sample_results(brittle=False, with_tail=True)
    assert results["metrics"]["low_stress_tail_detected"] is True

    saved = generate_all_plots(
        results,
        output_dir=tmp_path,
        specimen_label="Ductile Tail Specimen",
        file_prefix="ductile_tail",
        show=False,
    )

    assert set(saved.keys()) == {
        "compliance_comparison",
        "engineering_vs_true",
        "annotated_stress_strain",
    }
    for path in saved.values():
        assert path.exists() and path.stat().st_size > 0
    assert len(plt.get_fignums()) == 0


# ---------------------------------------------------------------------------
# 3. Multi-Specimen Entry Validation & Save/Figure Cleanup Safety
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_entries", [[], None, "not_a_list", [123], [{"label": "OnlyLabel"}]])
def test_plot_multi_specimen_comparison_rejects_invalid_entries(bad_entries):
    with pytest.raises(ValueError):
        plot_multi_specimen_comparison(bad_entries)
    assert len(plt.get_fignums()) == 0


def test_finalize_figure_rejects_directory_save_path_and_invalid_dpi_without_leaking_figures(tmp_path):
    fig1, _ = plt.subplots()
    with pytest.raises(ValueError, match="existing directory"):
        _finalize_figure(fig1, save_path=tmp_path, show=False)
    assert len(plt.get_fignums()) == 0

    fig2, _ = plt.subplots()
    with pytest.raises(ValueError, match="dpi"):
        _finalize_figure(fig2, save_path=tmp_path / "out.png", show=False, dpi=0)
    assert len(plt.get_fignums()) == 0


def test_generate_all_plots_rejects_incomplete_results_dict(tmp_path):
    with pytest.raises(ValueError, match="missing required key"):
        generate_all_plots({"df": pd.DataFrame()}, output_dir=tmp_path)