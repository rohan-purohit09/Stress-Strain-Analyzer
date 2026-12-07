"""
Unit tests for src/main.py CLI argument parsing and error handling.

Covers:
1. Default circular CLI arguments
2. Valid rectangular CLI arguments
3. Rejection of conflicting or incomplete geometry flags
4. Clean CLI exit (code 1 + stderr message, no raw traceback) on missing CSV or invalid dimensions
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from main import main, parse_args  # noqa: E402


# ---------------------------------------------------------------------------
# 1. CLI Argument Parsing Tests
# ---------------------------------------------------------------------------

def test_parse_args_defaults_to_circular_with_d0_4mm():
    args = parse_args([])
    assert args.geometry == "circular"
    assert args.d0 == pytest.approx(4.00)
    assert args.width is None
    assert args.thickness is None
    assert args.L0 == pytest.approx(8.0)


def test_parse_args_accepts_valid_rectangular_args():
    args = parse_args(["--geometry", "rectangular", "--width", "5.0", "--thickness", "2.5"])
    assert args.geometry == "rectangular"
    assert args.d0 is None
    assert args.width == pytest.approx(5.0)
    assert args.thickness == pytest.approx(2.5)


def test_parse_args_rejects_d0_with_rectangular_geometry(capsys):
    with pytest.raises(SystemExit) as exc_info:
        parse_args(
            ["--geometry", "rectangular", "--d0", "4.0", "--width", "5.0", "--thickness", "2.5"]
        )
    assert exc_info.value.code == 2
    assert "--d0 cannot be used with --geometry rectangular" in capsys.readouterr().err


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--geometry", "rectangular", "--width", "5.0"],
        ["--geometry", "rectangular", "--thickness", "2.5"],
    ],
)
def test_parse_args_rejects_missing_rectangular_dimensions(cli_args, capsys):
    with pytest.raises(SystemExit) as exc_info:
        parse_args(cli_args)
    assert exc_info.value.code == 2
    assert "--width and --thickness are required" in capsys.readouterr().err


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--geometry", "circular", "--width", "5.0"],
        ["--geometry", "circular", "--thickness", "2.5"],
    ],
)
def test_parse_args_rejects_rectangular_dims_with_circular_geometry(cli_args, capsys):
    with pytest.raises(SystemExit) as exc_info:
        parse_args(cli_args)
    assert exc_info.value.code == 2
    assert "--width and --thickness can only be used with --geometry rectangular" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 2. CLI Error-Handling Tests (Clean Exit Without Traceback)
# ---------------------------------------------------------------------------

def test_main_missing_csv_exits_cleanly_without_traceback(tmp_path, capsys):
    missing_csv = tmp_path / "missing_specimen.csv"
    with pytest.raises(SystemExit) as exc_info:
        main(["--csv", str(missing_csv), "--output-dir", str(tmp_path)])

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error:")
    assert "CSV file not found" in captured.err
    assert "Traceback" not in captured.err


def test_main_invalid_dimension_exits_cleanly_without_traceback(tmp_path, capsys):
    # Create a tiny valid EPFL-format CSV so the test does not depend on external datasets
    sample_csv = tmp_path / "mini_specimen.csv"
    pd.DataFrame(
        {
            "Time[s]": [0.0, 0.5, 1.0],
            "C_1_Force[kN]": [0.0, -1.0, -2.0],
            "C_1_Angle[mm]": [0.0, -0.01, -0.02],
            "C_1_Déplacement[mm]": [0.0, -0.02, -0.04],
        }
    ).to_csv(sample_csv, index=False)

    with pytest.raises(SystemExit) as exc_info:
        main(["--csv", str(sample_csv), "--d0", "-4.0", "--output-dir", str(tmp_path)])

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error:")
    assert "d0_mm" in captured.err
    assert "Traceback" not in captured.err