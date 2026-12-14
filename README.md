# FanSi Benders cut coefficient analysis

Python tools used in the specialization project *Analysis of Benders Cut Coefficient Stabilization in the Power Market Simulator FanSi* (Thomas Torseth, TET4510, NTNU, autumn 2026).

The tools read the Benders cuts that FanSi stores in `SOVNWaterValue.h5` and analyse how the cut coefficient of each module develops through the iterations in each scenario fan problem (SFP). Two analyses are used in the report:

- **Variation in the final iterations** (`benders_cut_explorer.py`): how much each coefficient still varies at the end, and whether it is classified as stable or still varying.
- **Stabilization position** (`cut_stabilization_explorer.py`): how early in the solution process each coefficient settles.

The methods are described in Chapter 3 of the report. No FanSi software, simulation data or results are included in this repository.

## Contents

| File | Purpose |
|---|---|
| `benders_cut_explorer.py` | Streamlit app for the first analysis: coefficient plots, stability classification, rankings, statistics and reservoir characteristics |
| `cut_stabilization_explorer.py` | Streamlit app for the second analysis: stabilization positions, stabilization scores and category averages |
| `generate_module_properties.py` | Makes the module CSV with degree of regulation, category and area from `model.h5` |
| `report_numbers.py` | Prints the numbers in the report that combine the results of the two analyses (totals, shares and medians) |
| `extract_h5.py` | Terminal tool for browsing and plotting HDF5 datasets |
| `h5_plot_explorer.py` | Streamlit app for general plots of HDF5 datasets |
| `inspect_h5.py`, `plot_html.py`, `wv_analysis.py` | Helper modules used by `extract_h5.py` |
| `requirements.txt` | Python packages |

The last four rows are helper tools that were used to explore the FanSi output. They are not needed to reproduce the results in the report.

## Installation

Python 3.12 or newer is needed. The tools were developed and run on Python 3.14 on Windows. A clean install has also been tested on Python 3.13 on Linux.

Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Exporting figures as PDF, SVG or PNG uses Kaleido, which also needs Chrome or Chromium. If no browser is installed, run `plotly_get_chrome`. Interactive plots work without it.

## Input files

Create a folder `h5_files/` next to the scripts and place the FanSi files there:

| File | Used by | Content |
|---|---|---|
| `SOVNWaterValue.h5` | Both cut tools | Stored Benders cuts (`/Cut/CutValues`, `/Cut/CutDim`) and module information (`/Info/Module`) |
| `model.h5` | `generate_module_properties.py` | Degree of regulation and area for each module (`/hydro_data/<area>/Module_data`) |

Other paths can be typed into the apps. Files are read from the machine that runs Python.

## Reproducing the results in the report

The report uses one FanSi simulation with 50 scenarios and 52 weeks (2600 SFPs). The settings are listed in Table 3.2.1 of the report. Only the SFPs with at least 20 calculated cuts are used in both analyses (357 SFPs).

**1. Make the module CSV**

```bash
python generate_module_properties.py --model "h5_files/model.h5" --cuts "h5_files/SOVNWaterValue.h5" --output "outputs/module_properties.csv"
```

Modules with a reservoir capacity below 0.2 Mm³ are left out, as in FanSi (RESMINLIMIT). Categories are 1 for R ≤ 0.2, 2 for 0.2 < R ≤ 1 and 3 for R > 1. An existing CSV is never overwritten, so choose a new name if you run it again.

**2. Variation in the final iterations (5 % tolerance)**

```bash
python -m streamlit run benders_cut_explorer.py
```

- In the sidebar, enter the cut file and `outputs/module_properties.csv` under *Optional module file (CSV)*.
- In the results list, choose *All categories*, analysis tolerance *0.05*, stability status *All* and minimum valid cut count *20*.
- Click *Download all filtered matches as CSV*. This file is the input to step 4.

**3. Stabilization position (0.1 % tolerance)**

```bash
python -m streamlit run cut_stabilization_explorer.py --server.port 8509
```

- In the sidebar, enter the cut file and the module CSV.
- Set *Minimum valid cut count* to **20** (the default is 0) and *Tolerance (%)* to **0.10**.
- The results are saved to a new folder under `outputs/cut_stabilization_explorer/`. This folder is the input to step 4.

**4. Combined numbers**

```bash
python report_numbers.py <CSV from step 2> <output folder from step 3>
```

The script only counts, takes shares and takes medians of the classifications from the two tools. It prints the sample size, the five modules with the highest share of still-varying cases, the combined split of the two tolerances and the category averages used in Chapter 4.

## Notes

- Each stored cut corresponds to one Benders iteration in a scenario and week. The first cut is left out of the analyses, because it is calculated before the master problem has any information about the future cost.
- FanSi stores the constant as −β and the coefficients as −π. The coefficients are in kEUR/Mm³.
- That a coefficient is classified as stable does not say anything about whether the algorithm has converged. Convergence is checked by FanSi on the objective value.
- A full analysis of all SFPs can take a few minutes and needs some memory.

## Data

`.gitignore` excludes HDF5 files, CSV files and generated results, so that FanSi data and research results are not published by mistake. Check the staged files before pushing.
