"""
Core mechanical property calculations for uniaxial monotonic tensile-test data.

This module implements the audited Materials Engineering workflow from
notebooks/exploration.ipynb using measured UTM sensor channels only:
- Initial cross-sectional area for circular and rectangular coupons
- Engineering stress and strain (extensometer & crosshead)
- Linear elastic modulus (E), linearity R^2, toe compensation, and crosshead slope
- 0.2% offset yield strength with linear interpolation and brittle safeguard
- UTS, post-UTS low-stress tail heuristic, step-drop diagnostic, and absorbed energy
- True stress and true strain strictly up to the onset of necking (UTS)
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd


REQUIRED_CLEANED_COLUMNS = ("force_N", "extensometer_mm", "crosshead_mm")
SUPPORTED_GEOMETRIES = ("circular", "rectangular")


def _validate_positive_finite(value: Any, name: str) -> float:
    """
    Validate that a numeric input is a real number (excluding booleans),
    finite (not NaN or inf), and strictly positive (> 0).
    """
    if (
        value is None
        or isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise ValueError(f"{name} must be a real numeric value.")

    val_float = float(value)
    if not np.isfinite(val_float) or val_float <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")

    return val_float


def _validate_unit_interval(value: Any, name: str) -> float:
    """
    Validate that a fractional parameter is a real numeric value (excluding booleans),
    finite, and strictly inside (0, 1).
    """
    if (
        value is None
        or isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise ValueError(f"{name} must be a real numeric value.")

    val_float = float(value)
    if not np.isfinite(val_float) or not (0.0 < val_float < 1.0):
        raise ValueError(f"{name} must be finite and satisfy 0 < {name} < 1.")

    return val_float


def _normalize_geometry(geometry: Any) -> str:
    """
    Validate and normalize the specimen cross-section geometry string.
    """
    if not isinstance(geometry, str):
        raise ValueError("geometry must be a string ('circular' or 'rectangular').")

    geom = geometry.strip().lower()
    if geom not in SUPPORTED_GEOMETRIES:
        raise ValueError(
            f"Unsupported geometry '{geometry}'. "
            "Supported options are 'circular' and 'rectangular'."
        )
    return geom


def _get_unique_index_pos(df: pd.DataFrame, label: Any, name: str) -> int:
    """
    Resolve an index label to a single integer position after verifying
    that the DataFrame index contains unique labels.
    """
    if not df.index.is_unique:
        raise ValueError(
            "DataFrame index must contain unique labels for unambiguous "
            "positional indexing."
        )
    if label not in df.index:
        raise ValueError(f"{name} ({label!r}) not found in DataFrame index.")

    pos = df.index.get_loc(label)
    if not isinstance(pos, (int, np.integer)):
        raise ValueError(
            f"{name} ({label!r}) did not resolve to a single row position."
        )
    return int(pos)


def compute_initial_area(
    geometry: str = "circular",
    d0_mm: Optional[float] = None,
    width_mm: Optional[float] = None,
    thickness_mm: Optional[float] = None,
) -> float:
    """
    Compute initial cross-sectional area A0 (mm^2) for a tensile specimen.

    Supported geometries:
    - 'circular':    A0 = pi * (d0_mm ** 2) / 4
    - 'rectangular': A0 = width_mm * thickness_mm
    """
    geom = _normalize_geometry(geometry)

    if geom == "circular":
        d0_val = _validate_positive_finite(d0_mm, "d0_mm")
        return float(np.pi * (d0_val ** 2) / 4.0)

    w0_val = _validate_positive_finite(width_mm, "width_mm")
    t0_val = _validate_positive_finite(thickness_mm, "thickness_mm")
    return float(w0_val * t0_val)


def compute_engineering_stress_strain(
    cleaned_df: pd.DataFrame,
    d0_mm: Optional[float] = None,
    L0_mm: Optional[float] = None,
    geometry: str = "circular",
    width_mm: Optional[float] = None,
    thickness_mm: Optional[float] = None,
) -> Tuple[pd.DataFrame, float, Dict[str, Optional[float]]]:
    """
    Compute engineering stress (MPa) and engineering strain (mm/mm) from
    standardized force and displacement channels.

    Parameters
    ----------
    cleaned_df : pd.DataFrame
        Cleaned DataFrame returned by loader.clean_tensile_data().
    d0_mm : float, optional
        Initial reduced gauge diameter for a circular coupon (mm).
    L0_mm : float
        Initial extensometer gauge length (mm).
    geometry : str, default 'circular'
        Cross-section shape: 'circular' or 'rectangular'.
    width_mm : float, optional
        Initial gauge width for a rectangular coupon (mm).
    thickness_mm : float, optional
        Initial gauge thickness for a rectangular coupon (mm).

    Returns
    -------
    tuple[pd.DataFrame, float, dict]
        (df_with_stress_strain, A0_mm2, ref_verification_diffs)
    """
    if not isinstance(cleaned_df, pd.DataFrame):
        raise ValueError("cleaned_df must be a pandas DataFrame.")
    if cleaned_df.empty:
        raise ValueError("cleaned_df is empty; cannot compute engineering stress and strain.")

    missing_cols = [col for col in REQUIRED_CLEANED_COLUMNS if col not in cleaned_df.columns]
    if missing_cols:
        raise ValueError(
            f"cleaned_df is missing required columns: {missing_cols}"
        )

    L0_val = _validate_positive_finite(L0_mm, "L0_mm")

    df = cleaned_df.copy().reset_index(drop=True)

    # Original cross-sectional area (mm^2) based on specimen geometry
    A0_mm2 = compute_initial_area(
        geometry=geometry,
        d0_mm=d0_mm,
        width_mm=width_mm,
        thickness_mm=thickness_mm,
    )

    # N / mm^2 = MPa; mm / mm = dimensionless strain
    df["eng_stress_MPa"] = df["force_N"] / A0_mm2
    df["eng_strain"] = df["extensometer_mm"] / L0_val
    df["crosshead_strain"] = df["crosshead_mm"] / L0_val

    # Optional verification against precomputed reference columns (if present)
    ref_check: Dict[str, Optional[float]] = {
        "max_stress_diff_MPa": None,
        "max_strain_diff": None,
    }
    if "ref_eng_stress_MPa" in df.columns:
        ref_check["max_stress_diff_MPa"] = float(
            np.max(np.abs(df["eng_stress_MPa"] - df["ref_eng_stress_MPa"]))
        )
    if "ref_eng_strain" in df.columns:
        ref_check["max_strain_diff"] = float(
            np.max(np.abs(df["eng_strain"] - df["ref_eng_strain"]))
        )

    return df, A0_mm2, ref_check


def analyze_elastic_region(
    df: pd.DataFrame,
    low_frac: float = 0.15,
    high_frac: float = 0.45,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fit Hooke's law in the pre-UTS linear elastic window, apply toe compensation,
    and compute the apparent crosshead elastic slope for compliance comparison.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing eng_stress_MPa, eng_strain, and crosshead_strain.
    low_frac : float, default 0.15
        Lower bound of elastic fitting window as a fraction of UTS.
    high_frac : float, default 0.45
        Upper bound of elastic fitting window as a fraction of UTS.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        (df_with_eng_strain_corr, elastic_metrics)
    """
    low_val = _validate_unit_interval(low_frac, "low_frac")
    high_val = _validate_unit_interval(high_frac, "high_frac")
    if low_val >= high_val:
        raise ValueError("Elastic window fractions must satisfy 0 < low_frac < high_frac < 1.")

    df = df.copy()

    # Locate UTS index so elastic fitting is strictly restricted to pre-UTS data
    uts_idx = df["eng_stress_MPa"].idxmax()
    uts_pos = _get_unique_index_pos(df, uts_idx, "uts_idx")
    uts_MPa = float(df["eng_stress_MPa"].iloc[uts_pos])

    if not np.isfinite(uts_MPa) or uts_MPa <= 0.0:
        raise ValueError(
            f"Peak engineering stress (UTS = {uts_MPa}) must be finite and strictly positive. "
            "Check the sign convention (invert_signs / --no-invert)."
        )

    pre_uts_df = df.iloc[: uts_pos + 1]
    elastic_mask = (
        (pre_uts_df["eng_stress_MPa"] >= low_val * uts_MPa)
        & (pre_uts_df["eng_stress_MPa"] <= high_val * uts_MPa)
    )

    x_elastic = pre_uts_df.loc[elastic_mask, "eng_strain"].values
    y_elastic = pre_uts_df.loc[elastic_mask, "eng_stress_MPa"].values

    if len(x_elastic) < 2:
        raise ValueError(
            f"Not enough data points ({len(x_elastic)}) in the elastic window "
            f"({low_val*100:.0f}%–{high_val*100:.0f}% UTS) for linear regression."
        )
    if float(np.ptp(x_elastic)) == 0.0:
        raise ValueError(
            "Zero extensometer strain variation in the elastic fitting window; "
            "cannot fit Young's modulus."
        )

    # Linear regression: stress = E * strain + intercept
    E_MPa, intercept_MPa = np.polyfit(x_elastic, y_elastic, 1)
    E_MPa = float(E_MPa)
    intercept_MPa = float(intercept_MPa)

    if not np.isfinite(E_MPa) or E_MPa <= 0.0:
        raise ValueError(
            f"Computed Young's modulus (E = {E_MPa:.2f} MPa) must be finite and strictly positive."
        )

    E_GPa = E_MPa / 1000.0

    # Goodness-of-fit R^2
    y_pred = E_MPa * x_elastic + intercept_MPa
    ss_res = float(np.sum((y_elastic - y_pred) ** 2))
    ss_tot = float(np.sum((y_elastic - np.mean(y_elastic)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Non-destructive toe compensation: shift strain so elastic fit passes through (0, 0)
    eps_zero = -intercept_MPa / E_MPa
    df["eng_strain_corr"] = df["eng_strain"] - eps_zero

    # Apparent elastic slope from crosshead strain over the same stress window
    x_ch_elastic = pre_uts_df.loc[elastic_mask, "crosshead_strain"].values
    if float(np.ptp(x_ch_elastic)) == 0.0:
        raise ValueError(
            "Zero crosshead strain variation in the elastic fitting window; "
            "cannot compute apparent crosshead slope."
        )
    E_ch_MPa, _ = np.polyfit(x_ch_elastic, y_elastic, 1)
    E_ch_GPa = float(E_ch_MPa) / 1000.0

    elastic_metrics = {
        "uts_idx": uts_idx,
        "uts_MPa": uts_MPa,
        "low_frac": low_val,
        "high_frac": high_val,
        "elastic_points_count": int(elastic_mask.sum()),
        "E_MPa": E_MPa,
        "E_GPa": E_GPa,
        "intercept_MPa": intercept_MPa,
        "r_squared": float(r_squared),
        "eps_zero": float(eps_zero),
        "E_ch_GPa": E_ch_GPa,
    }
    return df, elastic_metrics


def compute_offset_yield(
    df: pd.DataFrame,
    uts_idx: Any,
    E_MPa: float,
    offset: float = 0.002,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute the offset yield strength using toe-compensated pre-UTS strain
    and linear interpolation between bracketing points.

    Returns (None, None) safely if no intersection occurs before UTS.
    """
    offset_val = _validate_positive_finite(offset, "offset")
    E_val = _validate_positive_finite(E_MPa, "E_MPa")

    uts_pos = _get_unique_index_pos(df, uts_idx, "uts_idx")
    pre_uts_df = df.iloc[: uts_pos + 1]
    eps_pre = pre_uts_df["eng_strain_corr"].values
    sig_pre = pre_uts_df["eng_stress_MPa"].values

    offset_stress = E_val * (eps_pre - offset_val)
    diff = sig_pre - offset_stress

    # Detect where experimental stress crosses below the offset line (>= 0 to < 0)
    crossings = np.where((diff[:-1] >= 0) & (diff[1:] < 0))[0]
    if len(crossings) == 0:
        return None, None

    k = crossings[0]
    t = diff[k] / (diff[k] - diff[k + 1])
    yield_strain = float(eps_pre[k] + t * (eps_pre[k + 1] - eps_pre[k]))
    yield_stress_MPa = float(sig_pre[k] + t * (sig_pre[k + 1] - sig_pre[k]))

    return yield_stress_MPa, yield_strain


def analyze_post_uts_and_energy(
    df: pd.DataFrame,
    uts_idx: Any,
    uts_MPa: float,
    E_MPa: float,
    tail_threshold_frac: float = 0.05,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evaluate uniform strain at UTS, apply the post-UTS low-stress tail heuristic,
    compute the maximum consecutive post-UTS stress drop, and calculate plastic
    strain and absorbed strain energy up to the end of the active record.

    Note: The low-stress tail heuristic trims trailing low-load data for area
    integration; it does NOT independently confirm physical fracture.
    """
    tail_frac = _validate_unit_interval(tail_threshold_frac, "tail_threshold_frac")
    uts_val = _validate_positive_finite(uts_MPa, "uts_MPa")
    E_val = _validate_positive_finite(E_MPa, "E_MPa")

    uts_pos = _get_unique_index_pos(df, uts_idx, "uts_idx")
    uts_strain = float(df["eng_strain_corr"].iloc[uts_pos])

    tail_threshold_MPa = tail_frac * uts_val
    post_uts_df = df.iloc[uts_pos:]
    post_uts_stress = post_uts_df["eng_stress_MPa"].to_numpy()

    below_rel_positions = np.flatnonzero(post_uts_stress < tail_threshold_MPa)

    if len(below_rel_positions) > 0:
        low_stress_tail_detected = True
        first_below_pos = uts_pos + int(below_rel_positions[0])
        end_pos = max(0, first_below_pos - 1)
        end_idx = df.index[end_pos]
        trimmed_rows = int(len(df) - 1 - end_pos)
    else:
        low_stress_tail_detected = False
        end_pos = len(df) - 1
        end_idx = df.index[end_pos]
        trimmed_rows = 0

    # Diagnostic: maximum consecutive single-step stress drop after UTS
    if len(post_uts_stress) > 1:
        max_post_uts_step_drop_MPa = max(0.0, float(np.max(-np.diff(post_uts_stress))))
    else:
        max_post_uts_step_drop_MPa = 0.0
    max_step_drop_pct_uts = (max_post_uts_step_drop_MPa / uts_val) * 100.0

    # Non-destructive positional slice preserving original index labels
    active_df = df.iloc[: end_pos + 1].copy()

    end_strain_total = float(active_df["eng_strain_corr"].iloc[-1])
    end_stress_MPa = float(active_df["eng_stress_MPa"].iloc[-1])
    end_stress_pct_uts = (end_stress_MPa / uts_val) * 100.0

    elastic_recovery_strain = end_stress_MPa / E_val
    plastic_strain_end = end_strain_total - elastic_recovery_strain
    pct_plastic_strain_end = plastic_strain_end * 100.0

    # Trapezoidal integration from eps_corr >= 0 to end_idx (MPa * mm/mm = MJ/m^3)
    valid_area_df = active_df[active_df["eng_strain_corr"] >= 0]
    if len(valid_area_df) < 2:
        raise ValueError(
            f"Insufficient data points ({len(valid_area_df)}) with non-negative "
            "toe-compensated strain for absorbed energy integration (minimum 2 required)."
        )

    absorbed_energy_MJ_m3 = float(
        np.trapezoid(
            valid_area_df["eng_stress_MPa"].values,
            valid_area_df["eng_strain_corr"].values,
        )
    )

    terminal_metrics = {
        "uts_strain": uts_strain,
        "tail_threshold_frac": tail_frac,
        "low_stress_tail_detected": low_stress_tail_detected,
        "end_idx": end_idx,
        "trimmed_rows": trimmed_rows,
        "max_post_uts_step_drop_MPa": max_post_uts_step_drop_MPa,
        "max_step_drop_pct_uts": float(max_step_drop_pct_uts),
        "end_strain_total": end_strain_total,
        "end_stress_MPa": end_stress_MPa,
        "end_stress_pct_uts": float(end_stress_pct_uts),
        "elastic_recovery_strain": float(elastic_recovery_strain),
        "plastic_strain_end": float(plastic_strain_end),
        "pct_plastic_strain_end": float(pct_plastic_strain_end),
        "absorbed_energy_MJ_m3": absorbed_energy_MJ_m3,
    }
    return active_df, terminal_metrics


def compute_true_stress_strain(
    active_df: pd.DataFrame,
    uts_idx: Any,
) -> Tuple[pd.DataFrame, float, float]:
    """
    Convert toe-compensated engineering stress–strain to true stress (MPa) and
    true strain (mm/mm) strictly up to UTS (onset of necking).
    """
    uts_pos = _get_unique_index_pos(active_df, uts_idx, "uts_idx")

    uniform_df = active_df.iloc[: uts_pos + 1].copy()
    uniform_df = uniform_df[uniform_df["eng_strain_corr"] >= 0]

    if uniform_df.empty or uts_idx not in uniform_df.index:
        raise ValueError(
            "UTS point is missing after filtering for non-negative toe-compensated strain; "
            "cannot compute true stress-strain at UTS."
        )

    uniform_df["true_stress_MPa"] = uniform_df["eng_stress_MPa"] * (
        1.0 + uniform_df["eng_strain_corr"]
    )
    uniform_df["true_strain"] = np.log(1.0 + uniform_df["eng_strain_corr"])

    uts_uniform_pos = _get_unique_index_pos(uniform_df, uts_idx, "uts_idx")
    true_stress_uts = float(uniform_df["true_stress_MPa"].iloc[uts_uniform_pos])
    true_strain_uts = float(uniform_df["true_strain"].iloc[uts_uniform_pos])

    return uniform_df, true_stress_uts, true_strain_uts


def build_summary_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    """
    Compile calculated mechanical properties into a structured, limitation-aware
    Pandas DataFrame matching the audited notebook summary.
    """
    low_frac = metrics["low_frac"]
    high_frac = metrics["high_frac"]
    L0_mm = metrics["L0_mm"]
    yield_stress = metrics["yield_stress_MPa"]

    if metrics["low_stress_tail_detected"]:
        tail_pct = metrics["tail_threshold_frac"] * 100.0
        terminal_strain_label = "Max Active Strain (Pre-Tail Cutoff)"
        terminal_strain_note = (
            f"Loaded stress = {metrics['end_stress_MPa']:.2f} MPa "
            f"({metrics['end_stress_pct_uts']:.1f}% UTS; <{tail_pct:.0f}% tail trimmed)"
        )
        plastic_strain_label = "Plastic Strain at Active Cutoff"
        plastic_strain_note = (
            "After elastic recovery (threshold heuristic; fracture not independently confirmed)"
        )
        energy_label = "Absorbed Energy up to Active Cutoff"
        energy_note = f"Trapezoidal integration up to <{tail_pct:.0f}% UTS tail cutoff"
    else:
        terminal_strain_label = "Max Recorded Strain (End of Record)"
        terminal_strain_note = (
            f"Loaded stress = {metrics['end_stress_MPa']:.2f} MPa "
            f"({metrics['end_stress_pct_uts']:.1f}% UTS; fracture not captured)"
        )
        plastic_strain_label = "Plastic Strain at End of Record"
        plastic_strain_note = "After elastic recovery (not confirmed fracture %EL)"
        energy_label = "Absorbed Energy up to End of Record"
        energy_note = "Lower-bound toughness (trapezoidal integration)"

    summary_rows = [
        (
            "Young's Modulus (E, Extensometer)",
            f"{metrics['E_GPa']:.2f}",
            "GPa",
            f"Linear fit {low_frac*100:.0f}%–{high_frac*100:.0f}% UTS (R^2 = {metrics['r_squared']:.5f})",
        ),
        (
            "Apparent Elastic Slope (Crosshead)",
            f"{metrics['E_ch_GPa']:.2f}",
            "GPa",
            f"Apparent stiffness (machine/grip compliance + L0 = {L0_mm:g} mm)",
        ),
        (
            "0.2% Offset Yield Strength (sigma_y)",
            f"{yield_stress:.2f}" if yield_stress is not None else "N/A",
            "MPa",
            "0.2% offset intersection (pre-UTS)" if yield_stress is not None else "No intersection before UTS",
        ),
        (
            "Ultimate Tensile Strength (UTS)",
            f"{metrics['uts_MPa']:.2f}",
            "MPa",
            f"Uniform strain = {metrics['uts_strain'] * 100:.2f}%",
        ),
        (
            "True Stress at UTS (sigma_T,UTS)",
            f"{metrics['true_stress_uts']:.2f}",
            "MPa",
            f"True strain = {metrics['true_strain_uts']:.4f} (valid up to UTS)",
        ),
        (
            terminal_strain_label,
            f"{metrics['end_strain_total'] * 100:.2f}",
            "%",
            terminal_strain_note,
        ),
        (
            plastic_strain_label,
            f"{metrics['pct_plastic_strain_end']:.2f}",
            "%",
            plastic_strain_note,
        ),
        (
            energy_label,
            f"{metrics['absorbed_energy_MJ_m3']:.2f}",
            "MJ/m^3",
            energy_note,
        ),
    ]

    return pd.DataFrame(summary_rows, columns=["Property", "Value", "Unit", "Notes"])


def analyze_specimen(
    cleaned_df: pd.DataFrame,
    d0_mm: Optional[float] = None,
    L0_mm: Optional[float] = None,
    low_frac: float = 0.15,
    high_frac: float = 0.45,
    offset: float = 0.002,
    tail_threshold_frac: float = 0.05,
    geometry: str = "circular",
    width_mm: Optional[float] = None,
    thickness_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run the complete mechanical analysis pipeline on a cleaned tensile-test DataFrame.

    Supports both circular (d0_mm) and rectangular (width_mm, thickness_mm) coupons.
    Defaults to geometry='circular' for full backward compatibility.

    Returns a dictionary containing:
    - 'df': Full DataFrame with stress, strain, and toe-compensated strain
    - 'active_df': DataFrame sliced up to end_idx
    - 'uniform_df': Pre-UTS DataFrame with true stress and true strain
    - 'metrics': Dictionary of all scalar engineering properties and diagnostics
    - 'summary_df': Formatted Pandas summary table
    """
    geom = _normalize_geometry(geometry)

    df, A0_mm2, ref_check = compute_engineering_stress_strain(
        cleaned_df,
        d0_mm=d0_mm,
        L0_mm=L0_mm,
        geometry=geom,
        width_mm=width_mm,
        thickness_mm=thickness_mm,
    )
    df, elastic_metrics = analyze_elastic_region(df, low_frac=low_frac, high_frac=high_frac)

    yield_stress_MPa, yield_strain = compute_offset_yield(
        df,
        uts_idx=elastic_metrics["uts_idx"],
        E_MPa=elastic_metrics["E_MPa"],
        offset=offset,
    )

    active_df, terminal_metrics = analyze_post_uts_and_energy(
        df,
        uts_idx=elastic_metrics["uts_idx"],
        uts_MPa=elastic_metrics["uts_MPa"],
        E_MPa=elastic_metrics["E_MPa"],
        tail_threshold_frac=tail_threshold_frac,
    )

    uniform_df, true_stress_uts, true_strain_uts = compute_true_stress_strain(
        active_df,
        uts_idx=elastic_metrics["uts_idx"],
    )

    metrics: Dict[str, Any] = {
        "geometry": geom,
        "d0_mm": float(d0_mm) if (geom == "circular" and d0_mm is not None) else None,
        "width_mm": float(width_mm) if (geom == "rectangular" and width_mm is not None) else None,
        "thickness_mm": float(thickness_mm) if (geom == "rectangular" and thickness_mm is not None) else None,
        "L0_mm": float(L0_mm),
        "A0_mm2": A0_mm2,
        **ref_check,
        **elastic_metrics,
        "offset": float(offset),
        "yield_stress_MPa": yield_stress_MPa,
        "yield_strain": yield_strain,
        **terminal_metrics,
        "true_stress_uts": true_stress_uts,
        "true_strain_uts": true_strain_uts,
    }

    summary_df = build_summary_table(metrics)

    return {
        "df": df,
        "active_df": active_df,
        "uniform_df": uniform_df,
        "metrics": metrics,
        "summary_df": summary_df,
    }


if __name__ == "__main__":
    from pathlib import Path
    from loader import load_and_clean_specimen

    project_root = Path(__file__).resolve().parent.parent
    sample_csv = project_root / "data" / "processed" / "LP1_Specimen_1_processed_data.csv"

    _, cleaned_df = load_and_clean_specimen(sample_csv)

    # 1. Experimental circular specimen validation (backward compatibility check)
    results = analyze_specimen(cleaned_df, d0_mm=4.00, L0_mm=8.0)
    m = results["metrics"]

    print("=== mechanics.py Validation Output (Experimental Circular Specimen) ===")
    print(f"Geometry:                     {m['geometry']} (d0 = {m['d0_mm']:.2f} mm)")
    print(f"A0:                           {m['A0_mm2']:.4f} mm^2")
    print(f"Young's Modulus (E):          {m['E_GPa']:.2f} GPa (R^2 = {m['r_squared']:.6f})")
    print(f"0.2% Offset Yield:            {m['yield_stress_MPa']:.2f} MPa")
    print(f"UTS:                          {m['uts_MPa']:.2f} MPa")
    print(f"Absorbed energy:              {m['absorbed_energy_MJ_m3']:.2f} MJ/m^3")

    # 2. Hypothetical software sanity check for rectangular area & stress scaling
    # (Reuses circular S690 QL force-displacement data; NOT an actual rectangular specimen)
    rect_results = analyze_specimen(
        cleaned_df,
        L0_mm=8.0,
        geometry="rectangular",
        width_mm=5.0,
        thickness_mm=2.5,
    )
    rm = rect_results["metrics"]
    expected_scale = m["A0_mm2"] / rm["A0_mm2"]
    observed_scale = rm["uts_MPa"] / m["uts_MPa"]

    print("\n=== Hypothetical Software Sanity Check (Rectangular Code Path Only) ===")
    print("Note: Not an experimental rectangular specimen; reuses S690 QL force data")
    print("      with hypothetical 5.00 x 2.50 mm dimensions to verify A0 scaling.")
    print(f"Geometry:                     {rm['geometry']} ({rm['width_mm']:.2f} x {rm['thickness_mm']:.2f} mm)")
    print(f"Computed A0 (w0 * t0):        {rm['A0_mm2']:.4f} mm^2 (expected: 12.5000 mm^2)")
    print(f"Expected area scaling factor: {expected_scale:.6f}")
    print(f"Observed peak stress scaling: {observed_scale:.6f}")