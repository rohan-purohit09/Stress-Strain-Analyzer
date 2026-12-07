"""
Visualization and plot export utilities for the Automated Stress–Strain Analyzer.

Generates publication-ready engineering plots from the validated outputs of
mechanics.analyze_specimen():
1. Extensometer vs. Crosshead comparison (machine compliance visualization)
2. Engineering vs. True Stress–Strain (strictly up to UTS / onset of necking)
3. Annotated Engineering Stress–Strain curve with limitation-aware summary box
4. Multi-specimen overlaid Engineering Stress–Strain comparison
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def _validate_plot_df(
    df: Any,
    required_columns: Iterable[str],
    df_name: str,
) -> None:
    """
    Validate that a plotting input is a non-empty pandas DataFrame containing
    all columns required by the specific plotting function.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{df_name} must be a pandas DataFrame.")
    if df.empty:
        raise ValueError(f"{df_name} is empty; cannot generate plot.")

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"{df_name} is missing required column(s) for plotting: {missing_cols}"
        )


def _validate_finite_scalar(value: Any, name: str, positive: bool = False) -> float:
    """
    Validate that a required numeric metric is a finite real number (excluding booleans)
    and optionally strictly positive (> 0).
    """
    if (
        value is None
        or isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise ValueError(f"Metric '{name}' must be a finite numeric value.")

    val_float = float(value)
    if not np.isfinite(val_float):
        raise ValueError(f"Metric '{name}' must be finite (got {value!r}).")
    if positive and val_float <= 0.0:
        raise ValueError(f"Metric '{name}' must be strictly positive (got {val_float}).")

    return val_float


def _validate_metrics_dict(
    metrics: Any,
    required_keys: Iterable[str],
    positive_keys: Iterable[str] = (),
    nullable_keys: Iterable[str] = (),
    bool_keys: Iterable[str] = (),
) -> None:
    """
    Validate that metrics is a dictionary containing all keys required by the
    specific plot, enforcing strict type separation between numeric keys,
    explicitly designated boolean keys, and nullable keys.
    """
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a dictionary.")

    required_list = list(required_keys)
    missing_keys = [key for key in required_list if key not in metrics]
    if missing_keys:
        raise ValueError(
            f"metrics is missing required key(s) for plotting: {missing_keys}"
        )

    positive_set = set(positive_keys)
    nullable_set = set(nullable_keys)
    bool_set = set(bool_keys)

    for key in required_list:
        val = metrics[key]
        if key in nullable_set and val is None:
            continue
        if key in bool_set:
            if not isinstance(val, (bool, np.bool_)):
                raise ValueError(
                    f"Metric '{key}' must be a boolean value (got {type(val).__name__})."
                )
            continue
        _validate_finite_scalar(val, key, positive=(key in positive_set))


def _validate_save_target(
    save_path: Optional[Union[str, Path]],
    dpi: int,
) -> Optional[Path]:
    """
    Validate output DPI and save_path before creating or saving a Matplotlib figure.
    """
    if isinstance(dpi, (bool, np.bool_)) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError(f"dpi must be a positive integer (got {dpi!r}).")

    if save_path is None:
        return None

    if isinstance(save_path, str) and not save_path.strip():
        raise ValueError("save_path cannot be an empty string.")

    out_path = Path(save_path)
    if out_path.exists() and out_path.is_dir():
        raise ValueError(
            f"save_path must point to a file, not an existing directory: {out_path}"
        )
    return out_path


def _apply_standard_axes_style(
    ax: plt.Axes,
    title: str,
    xlabel: str,
    ylabel: str,
    title_fontsize: float = 12,
    legend_loc: Optional[str] = "lower right",
) -> None:
    """
    Apply consistent title, axis labels, grid, and optional legend styling.
    """
    ax.set_title(title, fontsize=title_fontsize, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    if legend_loc is not None:
        ax.legend(loc=legend_loc)


def _finalize_figure(
    fig: plt.Figure,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    dpi: int = 300,
) -> plt.Figure:
    """
    Save figure to disk (if save_path is provided), optionally display it,
    and always close it when not shown (or on failure) to prevent memory leaks.
    """
    try:
        out_path = _validate_save_target(save_path, dpi=dpi)
        fig.tight_layout()

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
    except Exception:
        plt.close(fig)
        raise
    else:
        if not show:
            plt.close(fig)

    return fig


def plot_compliance_comparison(
    df: pd.DataFrame,
    metrics: Dict[str, Any],
    specimen_label: str = "Specimen",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot Engineering Stress vs. Strain comparing Extensometer and Crosshead
    measurements to highlight machine/grip compliance effects.
    """
    _validate_plot_df(df, ("eng_strain", "crosshead_strain", "eng_stress_MPa"), "df")
    _validate_metrics_dict(metrics, ("E_GPa", "E_ch_GPa"))
    _validate_save_target(save_path, dpi=300)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    try:
        ax.plot(
            df["eng_strain"],
            df["eng_stress_MPa"],
            label=f"Extensometer Strain (E = {metrics['E_GPa']:.2f} GPa)",
            linewidth=2.0,
        )
        ax.plot(
            df["crosshead_strain"],
            df["eng_stress_MPa"],
            label=f"Crosshead Strain (Apparent Slope = {metrics['E_ch_GPa']:.2f} GPa)",
            linestyle="--",
            alpha=0.85,
        )

        _apply_standard_axes_style(
            ax,
            title=f"Extensometer vs. Crosshead Stress–Strain: {specimen_label}",
            xlabel="Engineering Strain (mm/mm)",
            ylabel="Engineering Stress (MPa)",
            title_fontsize=12,
            legend_loc="lower right",
        )
    except Exception:
        plt.close(fig)
        raise

    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_engineering_vs_true(
    active_df: pd.DataFrame,
    uniform_df: pd.DataFrame,
    metrics: Dict[str, Any],
    specimen_label: str = "Specimen",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot the full active Engineering Stress–Strain curve alongside the True
    Stress–True Strain curve (truncated strictly at UTS / onset of necking).
    """
    _validate_plot_df(active_df, ("eng_strain_corr", "eng_stress_MPa"), "active_df")
    _validate_plot_df(uniform_df, ("true_strain", "true_stress_MPa"), "uniform_df")
    _validate_metrics_dict(
        metrics,
        ("uts_MPa", "uts_strain", "true_stress_uts", "true_strain_uts"),
    )
    _validate_save_target(save_path, dpi=300)

    uts_MPa = metrics["uts_MPa"]
    uts_strain = metrics["uts_strain"]
    true_stress_uts = metrics["true_stress_uts"]
    true_strain_uts = metrics["true_strain_uts"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    try:
        ax.plot(
            active_df["eng_strain_corr"],
            active_df["eng_stress_MPa"],
            label="Engineering Stress–Strain (Full Active Curve)",
            linewidth=2.0,
        )
        ax.plot(
            uniform_df["true_strain"],
            uniform_df["true_stress_MPa"],
            label="True Stress–Strain (Valid up to UTS / Onset of Necking)",
            color="crimson",
            linestyle="--",
            linewidth=2.0,
        )

        ax.scatter(
            [uts_strain],
            [uts_MPa],
            color="navy",
            s=55,
            zorder=5,
            label=f"Engineering UTS ({uts_MPa:.1f} MPa)",
        )
        ax.scatter(
            [true_strain_uts],
            [true_stress_uts],
            color="crimson",
            s=55,
            zorder=5,
            label=f"True Stress at UTS ({true_stress_uts:.1f} MPa)",
        )

        _apply_standard_axes_style(
            ax,
            title=f"Engineering vs. True Stress–Strain Curve: {specimen_label}",
            xlabel="Strain (mm/mm)",
            ylabel="Stress (MPa)",
            title_fontsize=12,
            legend_loc="lower right",
        )
    except Exception:
        plt.close(fig)
        raise

    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_annotated_stress_strain(
    active_df: pd.DataFrame,
    metrics: Dict[str, Any],
    specimen_label: str = "Specimen",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Generate the annotated Engineering Stress–Strain curve showing the 0.2%
    offset line, Yield Point, UTS, terminal point, and a limitation-aware summary box.
    """
    _validate_plot_df(active_df, ("eng_strain_corr", "eng_stress_MPa"), "active_df")
    _validate_metrics_dict(
        metrics,
        (
            "E_MPa",
            "E_GPa",
            "uts_MPa",
            "uts_strain",
            "offset",
            "yield_stress_MPa",
            "yield_strain",
            "end_strain_total",
            "end_stress_MPa",
            "pct_plastic_strain_end",
            "absorbed_energy_MJ_m3",
            "low_stress_tail_detected",
        ),
        positive_keys=("E_MPa", "uts_MPa"),
        nullable_keys=("yield_stress_MPa", "yield_strain"),
        bool_keys=("low_stress_tail_detected",),
    )
    _validate_save_target(save_path, dpi=300)

    E_MPa = metrics["E_MPa"]
    E_GPa = metrics["E_GPa"]
    uts_MPa = metrics["uts_MPa"]
    uts_strain = metrics["uts_strain"]
    offset = metrics["offset"]
    yield_stress_MPa = metrics["yield_stress_MPa"]
    yield_strain = metrics["yield_strain"]
    end_strain_total = metrics["end_strain_total"]
    end_stress_MPa = metrics["end_stress_MPa"]
    pct_plastic_strain_end = metrics["pct_plastic_strain_end"]
    absorbed_energy_MJ_m3 = metrics["absorbed_energy_MJ_m3"]

    # Limitation-aware labels matching the audited notebook
    if metrics["low_stress_tail_detected"]:
        terminal_annot_title = "Active Cutoff"
        box_plastic_line = f"Active Cutoff Plastic Strain: {pct_plastic_strain_end:.2f}%"
        box_energy_line = f"Absorbed Energy: {absorbed_energy_MJ_m3:.2f} MJ/m³"
    else:
        terminal_annot_title = "End of Record"
        box_plastic_line = f"End-of-Record Plastic Strain: {pct_plastic_strain_end:.2f}%"
        box_energy_line = f"Absorbed Energy (Lower-Bound): {absorbed_energy_MJ_m3:.2f} MJ/m³"

    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        # Main engineering stress–strain curve
        ax.plot(
            active_df["eng_strain_corr"],
            active_df["eng_stress_MPa"],
            color="#1f77b4",
            linewidth=2.2,
            label="Engineering Stress–Strain Curve",
        )

        # 0.2% offset line (clipped cleanly at 1.05 * UTS)
        max_offset_y = uts_MPa * 1.05
        max_offset_x = offset + (max_offset_y / E_MPa)
        offset_x_vals = np.linspace(offset, max_offset_x, 100)
        offset_y_vals = E_MPa * (offset_x_vals - offset)
        ax.plot(
            offset_x_vals,
            offset_y_vals,
            color="crimson",
            linestyle="--",
            linewidth=1.6,
            label=f"{offset * 100:.1f}% Offset Line",
        )

        # Proportional annotation offsets so labels scale cleanly across different specimens
        strain_span = max(end_strain_total, 0.01)

        if yield_stress_MPa is not None and yield_strain is not None:
            ax.scatter([yield_strain], [yield_stress_MPa], color="green", s=70, zorder=5)
            ax.annotate(
                f"{offset * 100:.1f}% Offset Yield\n{yield_stress_MPa:.1f} MPa",
                xy=(yield_strain, yield_stress_MPa),
                xytext=(yield_strain + 0.11 * strain_span, yield_stress_MPa - 0.17 * uts_MPa),
                arrowprops=dict(arrowstyle="->", color="green", lw=1.4),
                fontsize=9.5,
                fontweight="bold",
                color="darkgreen",
            )
            yield_box_line = f"{offset * 100:.1f}% Offset Yield: {yield_stress_MPa:.1f} MPa"
        else:
            yield_box_line = f"{offset * 100:.1f}% Offset Yield: N/A"

        ax.scatter([uts_strain], [uts_MPa], color="navy", s=70, zorder=5)
        ax.annotate(
            f"UTS\n{uts_MPa:.1f} MPa",
            xy=(uts_strain, uts_MPa),
            xytext=(uts_strain + 0.09 * strain_span, uts_MPa + 0.04 * uts_MPa),
            arrowprops=dict(arrowstyle="->", color="navy", lw=1.4),
            fontsize=9.5,
            fontweight="bold",
            color="navy",
        )

        ax.scatter([end_strain_total], [end_stress_MPa], color="darkorange", s=70, zorder=5)
        ax.annotate(
            f"{terminal_annot_title}\n({end_strain_total * 100:.2f}%, {end_stress_MPa:.1f} MPa)",
            xy=(end_strain_total, end_stress_MPa),
            xytext=(end_strain_total - 0.29 * strain_span, end_stress_MPa - 0.20 * uts_MPa),
            arrowprops=dict(arrowstyle="->", color="darkorange", lw=1.4),
            fontsize=9.5,
            fontweight="bold",
            color="saddlebrown",
        )

        # Summary info box in lower-right open region
        info_text = (
            f"Specimen: {specimen_label}\n"
            f"E (Extensometer): {E_GPa:.2f} GPa\n"
            f"{yield_box_line}\n"
            f"UTS: {uts_MPa:.1f} MPa\n"
            f"{box_plastic_line}\n"
            f"{box_energy_line}"
        )
        ax.text(
            0.97,
            0.05,
            info_text,
            transform=ax.transAxes,
            fontsize=9.5,
            verticalalignment="bottom",
            horizontalalignment="right",
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor="whitesmoke",
                edgecolor="gray",
                alpha=0.9,
            ),
        )

        ax.set_ylim(-0.025 * uts_MPa, uts_MPa * 1.15)
        _apply_standard_axes_style(
            ax,
            title=f"Annotated Engineering Stress–Strain Curve: {specimen_label}",
            xlabel="Toe-Compensated Engineering Strain (mm/mm)",
            ylabel="Engineering Stress (MPa)",
            title_fontsize=12.5,
            legend_loc="center right",
        )
    except Exception:
        plt.close(fig)
        raise

    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_multi_specimen_comparison(
    specimen_entries: List[Dict[str, Any]],
    title: str = "Multi-Specimen Engineering Stress–Strain Comparison",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Overlay toe-compensated Engineering Stress–Strain curves for multiple
    specimens on a single figure with consistent key-point markers.

    Parameters
    ----------
    specimen_entries : list[dict]
        Each dictionary must contain:
        - 'label': Display name for the specimen
        - 'active_df': Active DataFrame with 'eng_strain_corr' and 'eng_stress_MPa'
        - 'metrics': Metrics dictionary returned by mechanics.analyze_specimen()
    title : str
        Figure title.
    save_path : str or Path, optional
        Output PNG file path.
    show : bool, default False
        Whether to display an interactive window.
    """
    if (
        isinstance(specimen_entries, (str, bytes))
        or not isinstance(specimen_entries, Sequence)
        or len(specimen_entries) == 0
    ):
        raise ValueError("specimen_entries cannot be empty.")

    _validate_save_target(save_path, dpi=300)

    max_uts = 0.0
    for idx, entry in enumerate(specimen_entries):
        if not isinstance(entry, dict):
            raise ValueError(
                f"specimen_entries[{idx}] must be a dictionary, got {type(entry).__name__}."
            )
        missing_entry_keys = [
            key for key in ("label", "active_df", "metrics") if key not in entry
        ]
        if missing_entry_keys:
            raise ValueError(
                f"specimen_entries[{idx}] is missing required key(s): {missing_entry_keys}"
            )
        if not isinstance(entry["label"], str) or not entry["label"].strip():
            raise ValueError(
                f"specimen_entries[{idx}]['label'] must be a non-empty string."
            )

        _validate_plot_df(
            entry["active_df"],
            ("eng_strain_corr", "eng_stress_MPa"),
            f"specimen_entries[{idx}]['active_df']",
        )
        _validate_metrics_dict(
            entry["metrics"],
            (
                "E_GPa",
                "uts_MPa",
                "uts_strain",
                "yield_stress_MPa",
                "yield_strain",
                "end_strain_total",
                "end_stress_MPa",
                "low_stress_tail_detected",
            ),
            positive_keys=("uts_MPa",),
            nullable_keys=("yield_stress_MPa", "yield_strain"),
            bool_keys=("low_stress_tail_detected",),
        )
        max_uts = max(max_uts, float(entry["metrics"]["uts_MPa"]))

    if not np.isfinite(max_uts) or max_uts <= 0.0:
        raise ValueError("Maximum UTS across specimen_entries must be strictly positive.")

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    linestyles = ["-", "--", "-.", ":"]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    try:
        any_unfractured = False
        curve_handles = []

        for idx, entry in enumerate(specimen_entries):
            label = entry["label"]
            active_df = entry["active_df"]
            m = entry["metrics"]

            color = colors[idx % len(colors)]
            ls = linestyles[idx % len(linestyles)]

            if not m["low_stress_tail_detected"]:
                any_unfractured = True

            yield_str = (
                f"{m['yield_stress_MPa']:.1f} MPa"
                if m["yield_stress_MPa"] is not None
                else "N/A"
            )
            legend_label = (
                f"{label}  |  E = {m['E_GPa']:.2f} GPa, "
                f"σy = {yield_str}, UTS = {m['uts_MPa']:.1f} MPa"
            )

            # Plot toe-compensated engineering stress–strain curve
            (line,) = ax.plot(
                active_df["eng_strain_corr"],
                active_df["eng_stress_MPa"],
                color=color,
                linestyle=ls,
                linewidth=2.2,
                alpha=0.92,
                label=legend_label,
            )
            curve_handles.append(line)

            # Key point markers: circle = 0.2% offset yield, triangle = UTS, square = terminal point
            if m["yield_stress_MPa"] is not None and m["yield_strain"] is not None:
                ax.scatter(
                    [m["yield_strain"]],
                    [m["yield_stress_MPa"]],
                    color=color,
                    edgecolor="black",
                    linewidth=0.7,
                    marker="o",
                    s=65,
                    zorder=5,
                )

            ax.scatter(
                [m["uts_strain"]],
                [m["uts_MPa"]],
                color=color,
                edgecolor="black",
                linewidth=0.7,
                marker="^",
                s=75,
                zorder=5,
            )

            ax.scatter(
                [m["end_strain_total"]],
                [m["end_stress_MPa"]],
                color=color,
                edgecolor="black",
                linewidth=0.7,
                marker="s",
                s=65,
                zorder=5,
            )

        # Separate marker legend so key points remain clear without overlapping text arrows
        terminal_legend_text = (
            "End of Record (fracture not captured)"
            if any_unfractured
            else "Active Cutoff (<5% UTS tail)"
        )
        marker_handles = [
            Line2D(
                [0], [0], marker="o", color="none", markerfacecolor="white",
                markeredgecolor="black", markersize=7.5, label="0.2% Offset Yield",
            ),
            Line2D(
                [0], [0], marker="^", color="none", markerfacecolor="white",
                markeredgecolor="black", markersize=8.0, label="Ultimate Tensile Strength (UTS)",
            ),
            Line2D(
                [0], [0], marker="s", color="none", markerfacecolor="white",
                markeredgecolor="black", markersize=7.5, label=terminal_legend_text,
            ),
        ]

        ax.set_ylim(-0.025 * max_uts, max_uts * 1.15)
        _apply_standard_axes_style(
            ax,
            title=title,
            xlabel="Toe-Compensated Engineering Strain (mm/mm)",
            ylabel="Engineering Stress (MPa)",
            title_fontsize=12.5,
            legend_loc=None,
        )

        # Place curve legend in lower-right and marker key just above it
        curve_legend = ax.legend(
            handles=curve_handles,
            loc="lower right",
            fontsize=9.0,
            framealpha=0.92,
            title="Specimens",
            title_fontsize=9.5,
        )
        ax.add_artist(curve_legend)
        ax.legend(
            handles=marker_handles,
            loc="center right",
            fontsize=8.8,
            framealpha=0.92,
            title="Key Point Markers",
            title_fontsize=9.2,
        )

        if any_unfractured:
            fig.text(
                0.5,
                -0.02,
                "Note: Curves plotted against toe-compensated strain. Recordings stop prior to fracture; "
                "terminal points and absorbed energies represent end-of-record lower bounds.",
                ha="center",
                fontsize=8.5,
                style="italic",
                color="dimgray",
            )
    except Exception:
        plt.close(fig)
        raise

    return _finalize_figure(fig, save_path=save_path, show=show)


def generate_all_plots(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    specimen_label: str = "Specimen",
    file_prefix: str = "specimen",
    show: bool = False,
) -> Dict[str, Path]:
    """
    Generate and export all 3 standard engineering plots for an analyzed specimen.

    Returns a dictionary mapping plot names to their saved PNG file paths.
    """
    if not isinstance(results, dict):
        raise ValueError("results must be a dictionary returned by analyze_specimen().")

    required_result_keys = ("df", "active_df", "uniform_df", "metrics")
    missing_keys = [key for key in required_result_keys if key not in results]
    if missing_keys:
        raise ValueError(
            f"results dictionary is missing required key(s): {missing_keys}"
        )

    out_dir = Path(output_dir)
    if out_dir.exists() and out_dir.is_file():
        raise ValueError(
            f"output_dir must be a directory path, not an existing file: {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = {
        "compliance_comparison": out_dir / f"{file_prefix}_compliance_comparison.png",
        "engineering_vs_true": out_dir / f"{file_prefix}_engineering_vs_true.png",
        "annotated_stress_strain": out_dir / f"{file_prefix}_annotated_stress_strain.png",
    }

    plot_compliance_comparison(
        results["df"],
        results["metrics"],
        specimen_label=specimen_label,
        save_path=saved_paths["compliance_comparison"],
        show=show,
    )
    plot_engineering_vs_true(
        results["active_df"],
        results["uniform_df"],
        results["metrics"],
        specimen_label=specimen_label,
        save_path=saved_paths["engineering_vs_true"],
        show=show,
    )
    plot_annotated_stress_strain(
        results["active_df"],
        results["metrics"],
        specimen_label=specimen_label,
        save_path=saved_paths["annotated_stress_strain"],
        show=show,
    )

    return saved_paths


if __name__ == "__main__":
    from loader import load_and_clean_specimen
    from mechanics import analyze_specimen

    project_root = Path(__file__).resolve().parent.parent
    sample_csv = project_root / "data" / "processed" / "LP1_Specimen_1_processed_data.csv"
    plots_dir = project_root / "outputs" / "plots"

    _, cleaned_df = load_and_clean_specimen(sample_csv)
    results = analyze_specimen(cleaned_df, d0_mm=4.00, L0_mm=8.0)

    saved = generate_all_plots(
        results,
        output_dir=plots_dir,
        specimen_label="LP1_S1_L (S690 QL)",
        file_prefix="LP1_S1_L",
        show=False,
    )

    print("=== plotting.py Validation Output ===")
    for name, path in saved.items():
        exists = path.exists()
        size_kb = path.stat().st_size / 1024.0 if exists else 0.0
        print(f"{name:25s} -> {path.relative_to(project_root)} ({size_kb:.1f} KB)")