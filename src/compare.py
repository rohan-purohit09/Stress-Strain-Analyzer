"""
Multi-specimen comparison runner for the Automated Stress–Strain Analyzer.

Reuses loader.py, mechanics.py, and plotting.py to compare multiple tensile-test
specimens (circular and/or rectangular) without modifying or overwriting
individual specimen outputs.

Exports:
- outputs/comparison/S690QL_12mm_vs_20mm_summary.csv
- outputs/comparison/S690QL_12mm_vs_20mm_overlay.png
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Union

import pandas as pd

from loader import load_and_clean_specimen
from mechanics import analyze_specimen
from plotting import plot_multi_specimen_comparison


PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMPARISON_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "comparison"

REQUIRED_COMMON_CONFIG_KEYS = ("specimen_id", "label", "grade", "csv_path", "L0_mm")
SUPPORTED_GEOMETRIES = ("circular", "rectangular")

# Explicit specimen metadata configuration (never inferred from calculations)
# - plate_thickness_mm: Optional stock/plate thickness metadata (not used in A0)
# - Circular configs use: geometry='circular', d0_mm, L0_mm
# - Rectangular configs use: geometry='rectangular', width_mm, thickness_mm, L0_mm
SPECIMEN_CONFIGS: List[Dict[str, Any]] = [
    {
        "specimen_id": "LP1_S1_L",
        "label": "S690 QL — 12 mm (d0 = 4.00 mm)",
        "grade": "S690 QL",
        "plate_thickness_mm": 12,
        "geometry": "circular",
        "csv_path": PROJECT_ROOT / "data" / "processed" / "LP1_Specimen_1_processed_data.csv",
        "d0_mm": 4.00,
        "L0_mm": 8.0,
        "invert_signs": True,
        "metadata_note": (
            "Measured d0 = 4.00 mm (matches EPFL nominal); "
            "recording ends prior to fracture"
        ),
    },
    {
        "specimen_id": "LP1_S1_M",
        "label": "S690 QL — 20 mm (d0 = 3.93 mm)",
        "grade": "S690 QL",
        "plate_thickness_mm": 20,
        "geometry": "circular",
        "csv_path": PROJECT_ROOT / "data" / "processed" / "S690_20mm_LP1_Specimen_1.csv",
        "d0_mm": 3.93,
        "L0_mm": 8.0,
        "invert_signs": True,
        "metadata_note": (
            "Measured d0 = 3.93 mm retained (EPFL precomputed CSV used nominal 4.00 mm); "
            "recording ends prior to fracture"
        ),
    },
]


def _validate_specimen_configs(specimen_configs: Sequence[Dict[str, Any]]) -> None:
    """
    Validate that specimen_configs is a non-empty sequence of well-formed
    specimen configuration dictionaries with unique IDs and consistent geometry fields.
    """
    if (
        isinstance(specimen_configs, (str, bytes))
        or not isinstance(specimen_configs, Sequence)
        or len(specimen_configs) == 0
    ):
        raise ValueError("specimen_configs must be a non-empty list/sequence of dictionaries.")

    seen_ids = set()
    for idx, config in enumerate(specimen_configs):
        if not isinstance(config, dict):
            raise ValueError(
                f"Specimen configuration at index {idx} must be a dict, "
                f"got {type(config).__name__}."
            )

        spec_ref = config.get("specimen_id") or f"index {idx}"

        missing_keys = [
            key
            for key in REQUIRED_COMMON_CONFIG_KEYS
            if key not in config or config[key] is None
        ]
        if missing_keys:
            raise ValueError(
                f"Specimen configuration ({spec_ref}) is missing required key(s): {missing_keys}"
            )

        for str_key in ("specimen_id", "label", "grade"):
            val = config[str_key]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"Specimen configuration ({spec_ref}) field '{str_key}' "
                    "must be a non-empty string."
                )

        specimen_id = config["specimen_id"].strip()
        if specimen_id in seen_ids:
            raise ValueError(f"Duplicate specimen_id '{specimen_id}' found in specimen_configs.")
        seen_ids.add(specimen_id)

        raw_geom = config.get("geometry", "circular")
        if not isinstance(raw_geom, str):
            raise ValueError(
                f"Specimen configuration ({specimen_id}) field 'geometry' must be a string."
            )
        geometry = raw_geom.strip().lower()
        if geometry not in SUPPORTED_GEOMETRIES:
            raise ValueError(
                f"Specimen configuration ({specimen_id}) has unsupported geometry "
                f"'{raw_geom}'. Supported options are 'circular' and 'rectangular'."
            )

        if geometry == "circular":
            if config.get("d0_mm") is None:
                raise ValueError(
                    f"Circular specimen ({specimen_id}) must specify 'd0_mm'."
                )
            if config.get("width_mm") is not None or config.get("thickness_mm") is not None:
                raise ValueError(
                    f"Circular specimen ({specimen_id}) cannot specify 'width_mm' or 'thickness_mm'."
                )
        else:
            if config.get("width_mm") is None or config.get("thickness_mm") is None:
                raise ValueError(
                    f"Rectangular specimen ({specimen_id}) must specify both 'width_mm' and 'thickness_mm'."
                )
            if config.get("d0_mm") is not None:
                raise ValueError(
                    f"Rectangular specimen ({specimen_id}) cannot specify 'd0_mm'."
                )


def _get_terminal_display_columns(df: pd.DataFrame) -> List[str]:
    """
    Determine the columns displayed in the terminal comparison summary table
    based on the geometries present in comparison_df.
    """
    geometries = set(df["Geometry"].astype(str).str.strip().str.lower()) if "Geometry" in df.columns else set()
    has_circular = "circular" in geometries
    has_rectangular = "rectangular" in geometries

    dim_cols: List[str] = []
    if has_circular or not has_rectangular:
        dim_cols.append("d0_mm")
    if has_rectangular:
        dim_cols.extend(["w0_mm", "t0_mm"])

    return [
        "Specimen_ID",
        "Grade",
        "Geometry",
        *dim_cols,
        "Youngs_Modulus_GPa",
        "Offset_Yield_0.2pct_MPa",
        "UTS_MPa",
        "Max_Recorded_Strain_pct",
        "Absorbed_Energy_Lower_Bound_MJ_m3",
    ]


def build_comparison_row(
    config: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Build a single structured summary row combining explicit specimen metadata
    with calculated mechanical properties and limitation-aware labels.
    """
    yield_val = (
        round(metrics["yield_stress_MPa"], 2)
        if metrics["yield_stress_MPa"] is not None
        else None
    )
    d0_val = round(metrics["d0_mm"], 2) if metrics["d0_mm"] is not None else None
    w0_val = round(metrics["width_mm"], 2) if metrics["width_mm"] is not None else None
    t0_val = (
        round(metrics["thickness_mm"], 2)
        if metrics["thickness_mm"] is not None
        else None
    )

    return {
        "Specimen_ID": config["specimen_id"],
        "Grade": config["grade"],
        "Thickness_mm": config.get("plate_thickness_mm"),
        "Geometry": metrics["geometry"],
        "d0_mm": d0_val,
        "w0_mm": w0_val,
        "t0_mm": t0_val,
        "L0_mm": round(metrics["L0_mm"], 2),
        "A0_mm2": round(metrics["A0_mm2"], 4),
        "Youngs_Modulus_GPa": round(metrics["E_GPa"], 2),
        "Fit_R2": round(metrics["r_squared"], 5),
        "Crosshead_Apparent_Slope_GPa": round(metrics["E_ch_GPa"], 2),
        "Offset_Yield_0.2pct_MPa": yield_val,
        "UTS_MPa": round(metrics["uts_MPa"], 2),
        "Uniform_Strain_UTS_pct": round(metrics["uts_strain"] * 100.0, 2),
        "True_Stress_UTS_MPa": round(metrics["true_stress_uts"], 2),
        "Low_Stress_Tail_Detected": metrics["low_stress_tail_detected"],
        "Max_Recorded_Strain_pct": round(metrics["end_strain_total"] * 100.0, 2),
        "End_of_Record_Plastic_Strain_pct": round(metrics["pct_plastic_strain_end"], 2),
        "Absorbed_Energy_Lower_Bound_MJ_m3": round(metrics["absorbed_energy_MJ_m3"], 2),
        "Notes": config.get("metadata_note", ""),
    }


def run_comparison(
    specimen_configs: List[Dict[str, Any]],
    output_dir: Union[str, Path] = COMPARISON_OUTPUT_DIR,
    comparison_prefix: str = "S690QL_12mm_vs_20mm",
    plot_title: str = "Engineering Stress–Strain Comparison: S690 QL (12 mm vs 20 mm Plate)",
    show_plot: bool = False,
) -> Dict[str, Any]:
    """
    Run the full load -> analyze -> aggregate -> overlay plot comparison workflow
    for circular and/or rectangular specimens.
    """
    _validate_specimen_configs(specimen_configs)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows: List[Dict[str, Any]] = []
    plot_entries: List[Dict[str, Any]] = []

    for config in specimen_configs:
        _, cleaned_df = load_and_clean_specimen(
            config["csv_path"],
            invert_signs=config.get("invert_signs", True),
        )

        geometry = str(config.get("geometry", "circular")).strip().lower()
        if geometry == "rectangular":
            results = analyze_specimen(
                cleaned_df,
                L0_mm=config["L0_mm"],
                geometry="rectangular",
                width_mm=config.get("width_mm"),
                thickness_mm=config.get("thickness_mm"),
            )
        else:
            results = analyze_specimen(
                cleaned_df,
                d0_mm=config.get("d0_mm"),
                L0_mm=config["L0_mm"],
                geometry=geometry,
            )

        comparison_rows.append(build_comparison_row(config, results["metrics"]))
        plot_entries.append(
            {
                "label": config["label"],
                "active_df": results["active_df"],
                "metrics": results["metrics"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)

    summary_csv_path = out_dir / f"{comparison_prefix}_summary.csv"
    comparison_df.to_csv(summary_csv_path, index=False)

    overlay_plot_path = out_dir / f"{comparison_prefix}_overlay.png"
    plot_multi_specimen_comparison(
        plot_entries,
        title=plot_title,
        save_path=overlay_plot_path,
        show=show_plot,
    )

    return {
        "comparison_df": comparison_df,
        "summary_csv_path": summary_csv_path,
        "overlay_plot_path": overlay_plot_path,
    }


def main() -> None:
    """Run the default multi-specimen comparison and print a concise report."""
    try:
        output = run_comparison(SPECIMEN_CONFIGS)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    df = output["comparison_df"]

    print("=" * 78)
    print("MULTI-SPECIMEN COMPARISON | S690 QL (12 mm vs 20 mm Plate)")
    print("=" * 78)

    display_cols = _get_terminal_display_columns(df)
    print(df[display_cols].to_string(index=False))

    print("\n--- Exported Comparison Files ---")
    print(f"Combined Summary CSV: {output['summary_csv_path']}")
    print(f"Overlaid Curve Plot:  {output['overlay_plot_path']}")
    print("=" * 78)


if __name__ == "__main__":
    main()