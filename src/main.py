"""
Command-line entry point for the Automated Stress–Strain Analyzer.

Connects loader.py, mechanics.py, and plotting.py into a single reusable
pipeline that loads a processed tensile-test CSV, computes mechanical
properties, exports a summary CSV report, and saves high-resolution plots.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from loader import load_and_clean_specimen
from mechanics import analyze_specimen
from plotting import generate_all_plots


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "data" / "processed" / "LP1_Specimen_1_processed_data.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments so the analyzer can run either on the default
    S690 QL specimen or on any new circular/rectangular specimen without editing code.
    """
    parser = argparse.ArgumentParser(
        description="Automated Stress–Strain Analyzer for uniaxial tensile-test CSV files."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help="Path to the processed tensile-test CSV file.",
    )
    parser.add_argument(
        "--geometry",
        type=str,
        choices=["circular", "rectangular"],
        default="circular",
        help="Specimen cross-section geometry: 'circular' or 'rectangular' (default: circular).",
    )
    parser.add_argument(
        "--d0",
        type=float,
        default=None,
        help="Initial reduced specimen diameter in mm for circular geometry (default: 4.00 when circular).",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=None,
        help="Initial gauge width in mm (required when --geometry rectangular).",
    )
    parser.add_argument(
        "--thickness",
        type=float,
        default=None,
        help="Initial gauge thickness in mm (required when --geometry rectangular).",
    )
    parser.add_argument(
        "--L0",
        type=float,
        default=8.0,
        help="Initial extensometer gauge length in mm (required for both geometries; default: 8.0).",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="LP1_S1_L (S690 QL)",
        help="Specimen label used in plot titles and summary box.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="LP1_S1_L",
        help="Filename prefix for exported reports and plots (default: LP1_S1_L).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Base directory for exported reports and plots (default: outputs/).",
    )
    parser.add_argument(
        "--low-frac",
        type=float,
        default=0.15,
        help="Lower UTS fraction for linear elastic fit (default: 0.15).",
    )
    parser.add_argument(
        "--high-frac",
        type=float,
        default=0.45,
        help="Upper UTS fraction for linear elastic fit (default: 0.45).",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=0.002,
        help="Plastic strain offset for yield strength (default: 0.002 = 0.2%%).",
    )
    parser.add_argument(
        "--tail-threshold",
        type=float,
        default=0.05,
        help="Post-UTS low-stress tail trimming fraction of UTS (default: 0.05).",
    )
    parser.add_argument(
        "--no-invert",
        action="store_true",
        help="Disable sign inversion if input CSV already records tension as positive.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display interactive Matplotlib windows in addition to saving PNGs.",
    )

    args = parser.parse_args(argv)

    # Validate geometry-specific CLI arguments early
    if args.geometry == "rectangular":
        if args.d0 is not None:
            parser.error(
                "--d0 cannot be used with --geometry rectangular. "
                "Provide --width and --thickness instead."
            )
        if args.width is None or args.thickness is None:
            parser.error(
                "--width and --thickness are required when --geometry rectangular is selected."
            )
    else:
        if args.width is not None or args.thickness is not None:
            parser.error(
                "--width and --thickness can only be used with --geometry rectangular."
            )
        if args.d0 is None:
            args.d0 = 4.00

    return args


def run_analysis_pipeline(
    csv_path: Union[str, Path],
    d0_mm: Optional[float] = None,
    L0_mm: float = 8.0,
    specimen_label: str = "Specimen",
    file_prefix: str = "specimen",
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    low_frac: float = 0.15,
    high_frac: float = 0.45,
    offset: float = 0.002,
    tail_threshold_frac: float = 0.05,
    invert_signs: bool = True,
    show_plots: bool = False,
    geometry: str = "circular",
    width_mm: Optional[float] = None,
    thickness_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Execute the complete load -> analyze -> export report -> plot pipeline.
    """
    # 1. Load and standardize sensor data
    raw_df, cleaned_df = load_and_clean_specimen(csv_path, invert_signs=invert_signs)

    # 2. Run core mechanical property calculations
    results = analyze_specimen(
        cleaned_df,
        d0_mm=d0_mm,
        L0_mm=L0_mm,
        low_frac=low_frac,
        high_frac=high_frac,
        offset=offset,
        tail_threshold_frac=tail_threshold_frac,
        geometry=geometry,
        width_mm=width_mm,
        thickness_mm=thickness_mm,
    )

    # 3. Export structured summary table to CSV
    base_out = Path(output_dir)
    reports_dir = base_out / "reports"
    plots_dir = base_out / "plots"
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_csv_path = reports_dir / f"{file_prefix}_summary.csv"
    results["summary_df"].to_csv(summary_csv_path, index=False)

    # 4. Generate and save all 3 engineering plots
    saved_plots = generate_all_plots(
        results,
        output_dir=plots_dir,
        specimen_label=specimen_label,
        file_prefix=file_prefix,
        show=show_plots,
    )

    return {
        "raw_shape": raw_df.shape,
        "cleaned_shape": cleaned_df.shape,
        "results": results,
        "summary_csv_path": summary_csv_path,
        "saved_plots": saved_plots,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point."""
    args = parse_args(argv)

    d0_arg = args.d0 if args.geometry == "circular" else None
    width_arg = args.width if args.geometry == "rectangular" else None
    thickness_arg = args.thickness if args.geometry == "rectangular" else None

    try:
        pipeline_output = run_analysis_pipeline(
            csv_path=args.csv,
            d0_mm=d0_arg,
            L0_mm=args.L0,
            specimen_label=args.label,
            file_prefix=args.prefix,
            output_dir=args.output_dir,
            low_frac=args.low_frac,
            high_frac=args.high_frac,
            offset=args.offset,
            tail_threshold_frac=args.tail_threshold,
            invert_signs=not args.no_invert,
            show_plots=args.show_plots,
            geometry=args.geometry,
            width_mm=width_arg,
            thickness_mm=thickness_arg,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    results = pipeline_output["results"]
    metrics = results["metrics"]
    summary_csv_path = pipeline_output["summary_csv_path"]
    saved_plots = pipeline_output["saved_plots"]

    if metrics["geometry"] == "rectangular":
        geom_summary = (
            f"rectangular | w0 = {metrics['width_mm']:.2f} mm, "
            f"t0 = {metrics['thickness_mm']:.2f} mm, "
            f"L0 = {metrics['L0_mm']:.2f} mm (A0 = {metrics['A0_mm2']:.4f} mm^2)"
        )
    else:
        geom_summary = (
            f"circular | d0 = {metrics['d0_mm']:.2f} mm, "
            f"L0 = {metrics['L0_mm']:.2f} mm (A0 = {metrics['A0_mm2']:.4f} mm^2)"
        )

    print("=" * 72)
    print(f"AUTOMATED STRESS–STRAIN ANALYZER | {args.label}")
    print("=" * 72)
    print(f"Input CSV:         {args.csv}")
    print(f"Geometry:          {geom_summary}")
    print(f"Rows processed:    {pipeline_output['cleaned_shape'][0]}")
    print(
        f"Post-UTS check:    low_stress_tail_detected = {metrics['low_stress_tail_detected']} "
        f"(max step drop = {metrics['max_post_uts_step_drop_MPa']:.2f} MPa, "
        f"{metrics['max_step_drop_pct_uts']:.2f}% UTS)"
    )

    print("\n--- Mechanical Properties Summary ---")
    print(results["summary_df"].to_string(index=False))

    print("\n--- Exported Files ---")
    print(f"Summary CSV:       {summary_csv_path}")
    for plot_name, plot_path in saved_plots.items():
        print(f"Plot ({plot_name}): {plot_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()