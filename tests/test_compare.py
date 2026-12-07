"""
Unit tests for src/compare.py configuration validation and terminal summary formatting.

Covers:
1. Rejection of empty or non-dict specimen_configs
2. Rejection of missing required keys (with specimen/index identification), blank/whitespace
   string fields, and duplicate specimen IDs
3. Rejection of conflicting or unsupported geometry fields (circular & rectangular)
4. Geometry-aware terminal display columns (circular-only, rectangular-only, and mixed)
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from compare import _get_terminal_display_columns, run_comparison  # noqa: E402


def _make_base_circular_config() -> dict:
    return {
        "specimen_id": "SPEC_1",
        "label": "Specimen 1",
        "grade": "S690 QL",
        "geometry": "circular",
        "csv_path": "dummy.csv",
        "d0_mm": 4.0,
        "L0_mm": 8.0,
    }


# ---------------------------------------------------------------------------
# 1. Configuration Validation & Empty-List Handling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_configs", [[], None, "not_a_list", [123]])
def test_run_comparison_rejects_empty_or_non_dict_configs(bad_configs, tmp_path):
    with pytest.raises(ValueError):
        run_comparison(bad_configs, output_dir=tmp_path)


@pytest.mark.parametrize("missing_key", ["specimen_id", "label", "grade", "csv_path", "L0_mm"])
def test_run_comparison_rejects_missing_required_config_key(missing_key, tmp_path):
    cfg = _make_base_circular_config()
    del cfg[missing_key]

    with pytest.raises(ValueError) as exc_info:
        run_comparison([cfg], output_dir=tmp_path)

    msg = str(exc_info.value)
    assert missing_key in msg
    if missing_key == "specimen_id":
        assert "index 0" in msg
    else:
        assert "SPEC_1" in msg


@pytest.mark.parametrize("str_key", ["specimen_id", "label", "grade"])
@pytest.mark.parametrize("blank_val", ["", "   ", "\t\n"])
def test_run_comparison_rejects_blank_or_whitespace_string_fields(str_key, blank_val, tmp_path):
    cfg = _make_base_circular_config()
    cfg[str_key] = blank_val

    with pytest.raises(ValueError, match=str_key):
        run_comparison([cfg], output_dir=tmp_path)


def test_run_comparison_rejects_duplicate_specimen_ids(tmp_path):
    cfg1 = _make_base_circular_config()
    cfg2 = _make_base_circular_config()
    with pytest.raises(ValueError, match="Duplicate specimen_id"):
        run_comparison([cfg1, cfg2], output_dir=tmp_path)


def test_run_comparison_rejects_conflicting_and_unsupported_geometry_fields(tmp_path):
    # Circular config with width_mm
    circ_with_width = _make_base_circular_config()
    circ_with_width["width_mm"] = 5.0
    with pytest.raises(ValueError, match="width_mm"):
        run_comparison([circ_with_width], output_dir=tmp_path)

    # Circular config with thickness_mm
    circ_with_thickness = _make_base_circular_config()
    circ_with_thickness["thickness_mm"] = 2.5
    with pytest.raises(ValueError, match="thickness_mm"):
        run_comparison([circ_with_thickness], output_dir=tmp_path)

    # Rectangular config missing width_mm
    rect_missing_w = {
        "specimen_id": "RECT_1",
        "label": "Rect 1",
        "grade": "S690 QL",
        "geometry": "rectangular",
        "csv_path": "dummy.csv",
        "thickness_mm": 2.5,
        "L0_mm": 8.0,
    }
    with pytest.raises(ValueError, match="width_mm"):
        run_comparison([rect_missing_w], output_dir=tmp_path)

    # Rectangular config missing thickness_mm
    rect_missing_t = {
        "specimen_id": "RECT_1",
        "label": "Rect 1",
        "grade": "S690 QL",
        "geometry": "rectangular",
        "csv_path": "dummy.csv",
        "width_mm": 5.0,
        "L0_mm": 8.0,
    }
    with pytest.raises(ValueError, match="thickness_mm"):
        run_comparison([rect_missing_t], output_dir=tmp_path)

    # Rectangular config with d0_mm
    rect_with_d0 = {
        **rect_missing_t,
        "thickness_mm": 2.5,
        "d0_mm": 4.0,
    }
    with pytest.raises(ValueError, match="d0_mm"):
        run_comparison([rect_with_d0], output_dir=tmp_path)

    # Unsupported geometry
    bad_geom = _make_base_circular_config()
    bad_geom["geometry"] = "hexagonal"
    with pytest.raises(ValueError, match="unsupported geometry"):
        run_comparison([bad_geom], output_dir=tmp_path)


# ---------------------------------------------------------------------------
# 2. Terminal Display Column Selection
# ---------------------------------------------------------------------------

def test_terminal_display_columns_adapt_to_specimen_geometries():
    circ_df = pd.DataFrame({"Geometry": ["circular", "circular"]})
    circ_cols = _get_terminal_display_columns(circ_df)
    assert "d0_mm" in circ_cols
    assert "w0_mm" not in circ_cols
    assert "t0_mm" not in circ_cols

    rect_df = pd.DataFrame({"Geometry": ["rectangular"]})
    rect_cols = _get_terminal_display_columns(rect_df)
    assert "d0_mm" not in rect_cols
    assert "w0_mm" in rect_cols
    assert "t0_mm" in rect_cols

    mixed_df = pd.DataFrame({"Geometry": ["circular", "rectangular"]})
    mixed_cols = _get_terminal_display_columns(mixed_df)
    assert "d0_mm" in mixed_cols
    assert "w0_mm" in mixed_cols
    assert "t0_mm" in mixed_cols