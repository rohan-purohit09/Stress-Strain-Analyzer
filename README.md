# Stress-Strain-Analyzer

Automated Stress–Strain Analyzer for uniaxial monotonic tensile-test data.

A modular, command-line Python project that loads processed tensile-test CSV files, validates inputs, computes mechanical properties for circular and rectangular specimens, runs multi-specimen comparisons, exports structured CSV reports, and generates publication-ready 300 DPI engineering plots.

The analysis workflow is validated against the reference Jupyter notebook in `notebooks/exploration.ipynb`, modularized under `src/`, and verified by an automated `pytest` suite (123 passing tests).

---

## Key Features

- **Data loading & standardization** — Reads EPFL processed tensile-test CSVs, removes verified CSV export artifacts (`Unnamed: 0`, `Unnamed: 10`), standardizes sensor column names, converts force from kN to N, and applies a tension-positive sign convention while preserving the raw DataFrame unmodified.
- **Circular & rectangular geometry support** — Computes initial cross-sectional area (\(A_0\)) for both circular coupons (`d0_mm`) and rectangular coupons (`width_mm`, `thickness_mm`), with strict geometry and dimension validation.
- **Engineering stress–strain & elastic analysis** — Computes engineering stress (MPa) and strain (mm/mm), fits Young's Modulus (\(E\)) in a configurable pre-UTS elastic window (default: 15%–45% of UTS), reports \(R^2\), applies non-destructive toe compensation, and computes the apparent crosshead elastic slope for machine-compliance comparison.
- **0.2% offset yield strength & UTS** — Uses linear interpolation between bracketing points with a brittle-material safeguard (returns `None` / `N/A` when no intersection occurs before UTS) and detects peak engineering stress (UTS) and uniform strain.
- **Post-UTS diagnostics & absorbed energy** — Applies a configurable low-stress tail heuristic, records maximum consecutive post-UTS stress drop, calculates plastic strain after elastic recovery, and integrates absorbed energy (\(\text{MJ/m}^3\)) via `np.trapezoid()`.
- **True stress & true strain** — Computed strictly up to UTS (onset of necking).
- **Multi-specimen comparison** — Compares multiple circular and/or rectangular specimens via `src/compare.py`, exporting a combined summary CSV and an overlaid engineering stress–strain comparison plot.
- **Input validation & clean CLI error handling** — Validates file paths, CSV schemas, index uniqueness, geometry flags, and physical parameters, exiting cleanly with descriptive `stderr` messages instead of raw tracebacks.
- **Plot export** — Generates 300 DPI PNG plots for compliance comparison, engineering vs. true stress–strain, annotated stress–strain with a limitation-aware summary box, and multi-specimen overlays.

---

## Project Folder Structure

```text
Stress-Strain-Analyzer/
├── data/
│   ├── processed/
│   │   ├── LP1_Specimen_1_processed_data.csv
│   │   └── S690_20mm_LP1_Specimen_1.csv
│   └── raw/                                            # Local raw archives (git-ignored; via Zenodo DOI)
│       ├── Overall_Summary_2022-08-30_v1-0-0.csv
│       ├── Unreduced_Data-1_v1-0-0.zip
│       └── S690QL/
│           ├── 25mm/
│           ├── Base metal/
│           ├── Heat affected zone/
│           ├── S690_12mm/
│           └── S690_20mm/
├── notebooks/
│   └── exploration.ipynb
├── outputs/
│   ├── comparison/
│   │   ├── S690QL_12mm_vs_20mm_overlay.png
│   │   └── S690QL_12mm_vs_20mm_summary.csv
│   ├── plots/
│   │   ├── LP1_S1_L_annotated_stress_strain.png
│   │   ├── LP1_S1_L_compliance_comparison.png
│   │   ├── LP1_S1_L_engineering_vs_true.png
│   │   ├── S690_20mm_LP1_annotated_stress_strain.png
│   │   ├── S690_20mm_LP1_compliance_comparison.png
│   │   └── S690_20mm_LP1_engineering_vs_true.png
│   └── reports/
│       ├── LP1_S1_L_summary.csv
│       └── S690_20mm_LP1_summary.csv
├── src/
│   ├── compare.py
│   ├── loader.py
│   ├── main.py
│   ├── mechanics.py
│   └── plotting.py
├── tests/
│   ├── test_compare.py
│   ├── test_loader.py
│   ├── test_main.py
│   ├── test_mechanics.py
│   ├── test_pipeline.py
│   └── test_plotting.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Technologies & Dependencies

- **Python 3**
- **NumPy (`>=2.0`)** — numerical operations, linear regression, and trapezoidal integration (`np.trapezoid`)
- **pandas** — DataFrame handling and CSV I/O
- **matplotlib** — 300 DPI engineering plot generation and export
- **pytest** — automated unit and regression test suite

Dependencies are defined in `requirements.txt`:

```text
numpy>=2.0
pandas
matplotlib
pytest
```

---

## Installation

1. Clone this repository and navigate to the project root:

   ```bash
   git clone <repository-url>
   cd Stress-Strain-Analyzer
   ```

2. Create and activate a Python virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # macOS/Linux
   # .venv\Scripts\activate       # Windows
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

Run all commands from the repository root (`Stress-Strain-Analyzer/`).

### 1. Default Single-Specimen Analysis (12 mm S690 QL, Circular)

```bash
python src/main.py
```

Analyzes `data/processed/LP1_Specimen_1_processed_data.csv` with `geometry=circular`, `d0=4.00 mm`, and `L0=8.0 mm`, exporting a summary CSV to `outputs/reports/LP1_S1_L_summary.csv` and three plots to `outputs/plots/`.

### 2. Single-Specimen Analysis (20 mm S690 QL, Circular)

```bash
python src/main.py \
  --csv data/processed/S690_20mm_LP1_Specimen_1.csv \
  --d0 3.93 \
  --L0 8.0 \
  --label "LP1_S1_M (S690 QL, 20 mm)" \
  --prefix S690_20mm_LP1
```

### 3. Single-Specimen Analysis (Rectangular Geometry)

Replace the example CSV path and dimensions with the values for the rectangular specimen being analyzed:

```bash
python src/main.py \
  --csv path/to/rectangular_specimen.csv \
  --geometry rectangular \
  --width 5.0 \
  --thickness 2.5 \
  --L0 8.0 \
  --label "Rectangular Specimen" \
  --prefix rect_specimen
```

### 4. Multi-Specimen Comparison (12 mm vs. 20 mm S690 QL)

```bash
python src/compare.py
```

Runs the configured comparison batch in `src/compare.py`, prints a geometry-aware summary table to the terminal, and exports the combined summary CSV and overlaid curve plot to `outputs/comparison/`.

---

## CLI Arguments (`src/main.py`)

| Argument | Description | Default |
|---|---|---|
| `--csv` | Path to the processed tensile-test CSV file | `data/processed/LP1_Specimen_1_processed_data.csv` |
| `--geometry` | Specimen cross-section geometry (`circular` or `rectangular`) | `circular` |
| `--d0` | Initial reduced diameter in mm (circular only; rejected with rectangular geometry) | `4.00` (when circular) |
| `--width` | Initial gauge width in mm (required with rectangular geometry; rejected with circular geometry) | `None` |
| `--thickness` | Initial gauge thickness in mm (required with rectangular geometry; rejected with circular geometry) | `None` |
| `--L0` | Initial extensometer gauge length in mm (required for both geometries) | `8.0` |
| `--label` | Specimen label used in plot titles and summary box | `LP1_S1_L (S690 QL)` |
| `--prefix` | Filename prefix for exported reports and plots | `LP1_S1_L` |
| `--output-dir` | Base output directory containing `reports/` and `plots/` subdirectories | `outputs/` |
| `--low-frac` | Lower UTS fraction for linear elastic fit | `0.15` |
| `--high-frac` | Upper UTS fraction for linear elastic fit | `0.45` |
| `--offset` | Plastic strain offset for yield strength | `0.002` (0.2%) |
| `--tail-threshold` | Post-UTS low-stress tail trimming fraction of UTS | `0.05` |
| `--no-invert` | Disable sign inversion if input CSV already records tension as positive | `False` |
| `--show-plots` | Display interactive Matplotlib windows in addition to saving PNGs | `False` |

---

## Input Data Requirements

The loader expects an **EPFL processed tensile-test CSV** containing the following measured sensor channels:

| Raw Column | Standardized Name | Description |
|---|---|---|
| `Time[s]` | `time_s` | Time in seconds |
| `C_1_Force[kN]` | `force_kN` → `force_N` | Force in kN (converted to N) |
| `C_1_Angle[mm]` | `extensometer_mm` | Extensometer displacement in mm |
| `C_1_Déplacement[mm]` | `crosshead_mm` | Crosshead displacement in mm |

Optional reference columns (retained for verification only):

- `Eng_Stress[MPa]` → `ref_eng_stress_MPa`
- `Eng_Strain[]` → `ref_eng_strain`

CSV export artifact columns (`Unnamed: 0`, `Unnamed: 10`) are automatically dropped if present.

---

## Output Files and Plots

### Single-Specimen Summary Report (`outputs/reports/<prefix>_summary.csv`)

Structured table with columns `Property`, `Value`, `Unit`, and `Notes`, reporting Young's Modulus (extensometer), apparent crosshead elastic slope, 0.2% offset yield strength, UTS, true stress at UTS, terminal strain, plastic strain, and absorbed energy (\(\text{MJ}/m^3\)) with limitation-aware notes.

### Single-Specimen Plots (`outputs/plots/`)

1. `<prefix>_compliance_comparison.png` — Extensometer vs. crosshead engineering stress–strain comparison.
2. `<prefix>_engineering_vs_true.png` — Active engineering stress–strain curve alongside true stress–true strain (strictly up to UTS).
3. `<prefix>_annotated_stress_strain.png` — Annotated engineering stress–strain curve with 0.2% offset line, yield point, UTS, terminal point, and summary box.

### Multi-Specimen Comparison (`outputs/comparison/`)

1. `S690QL_12mm_vs_20mm_summary.csv` — Combined property and geometry metadata table for all compared specimens.
2. `S690QL_12mm_vs_20mm_overlay.png` — Overlaid toe-compensated engineering stress–strain curves with key-point markers.

---

## Running the Test Suite

Run the full automated unit and regression test suite from the repository root:

```bash
python -m pytest -v
```

The test suite covers `loader.py`, `mechanics.py`, `main.py`, `compare.py`, `plotting.py`, and end-to-end S690 QL regression checks across `tests/` (123 tests).

---

## Known Limitations

- **No Python packaging metadata** — There is no `pyproject.toml`, `setup.py`, or `setup.cfg`; modules are executed directly from the repository root.
- **EPFL sensor column schema** — `src/loader.py` expects the EPFL UTM column naming convention (`C_1_Force[kN]`, `C_1_Angle[mm]`, `C_1_Déplacement[mm]`). Datasets from other machines require column renaming before ingestion.
- **Unprocessed raw specimens** — Two processed S690 QL specimens (12 mm and 20 mm) are included under `data/processed/`. Raw archives (`data/raw/`, ~237 MB) are excluded from version control via `.gitignore` and can be downloaded directly from the Zenodo record (`DOI: 10.5281/zenodo.6965147`).
- **Rectangular geometry verification** — Rectangular cross-section calculations and CLI/comparison paths are verified via analytical synthetic tests and software scaling checks rather than an independent experimental rectangular coupon dataset.
- **Post-UTS tail heuristic does not confirm fracture** — The `< 5%` UTS tail cutoff trims trailing low-load data for integration and does not independently confirm physical specimen fracture; unfractured records represent lower-bound absorbed energy and terminal strain.
- **True stress–strain validity** — True stress and true strain are computed strictly up to UTS (onset of necking); post-necking localization is not modeled.

---

## Dataset Attribution & Licensing

### Software License (MIT)

All original source code (`src/`), automated tests (`tests/`), analysis notebook (`notebooks/exploration.ipynb`), and documentation in this repository are licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

### Experimental Dataset Attribution (CC BY 4.0)

The processed tensile-test specimen datasets in `data/processed/` (`LP1_Specimen_1_processed_data.csv` and `S690_20mm_LP1_Specimen_1.csv`) are derived from the open-access EPFL RESSLab structural metallic materials coupon database hosted on Zenodo:

- **Dataset Title:** *Database of Uniaxial Cyclic and Tensile Coupon Tests for Structural Metallic Materials* (Version 1.0.0)
- **Creators:** Alexander R. Hartloper, Selimcan Ozden, Albano de Castro e Sousa, and Dimitrios G. Lignos (EPFL RESSLab)
- **Dataset DOI:** [`10.5281/zenodo.6965147`](https://doi.org/10.5281/zenodo.6965147)
- **Official Zenodo Record:** <https://zenodo.org/records/6965147>
- **Dataset License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

#### Recommended Dataset Citations

1. **Database:** Hartloper, A. R., Ozden, S., de Castro e Sousa, A., & Lignos, D. G. (2022). *Database of Uniaxial Cyclic and Tensile Coupon Tests for Structural Metallic Materials* (Version 1.0.0) [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.6965147>
2. **Companion Data Paper:** Hartloper, A. R., Ozden, S., de Castro e Sousa, A., & Lignos, D. G. (2023). *Uniaxial Cyclic and Tensile Tests on Structural Metallic Materials*. *Journal of Structural Engineering*, 149(5), 04723001. <https://doi.org/10.1061/JSENDH.STENG-12037>

> **License Scope:** The MIT License applies strictly to the original software, tests, notebook, and documentation authored in this repository. All third-party experimental data in `data/processed/` remains governed by the **CC BY 4.0** license terms.
