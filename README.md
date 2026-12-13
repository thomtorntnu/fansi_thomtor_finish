# FanSi Benders cut exploration tools

Python tools for exploring FanSi HDF5 outputs and studying stabilization of individual Benders cut coefficients. No FanSi software, simulation data, or example results are distributed with this repository. Users must supply their own compatible files.

## Installation

Install 64-bit Python first, then download and extract this repository (or clone it). Open a terminal in the repository folder.

The pinned dependencies require **Python 3.12 or newer**, based on their installed package metadata. Launch checks were performed on **Python 3.14.3 on Windows**; other Python versions and operating systems have not been tested. This is a direct-dependency requirements file, not a complete lockfile of transitive dependencies.

Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

If PowerShell does not allow activation, use `.\.venv\Scripts\python.exe` instead of `python` in the commands below; activation is optional.

macOS/Linux (use an installed Python version meeting the requirement):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PDF/SVG/PNG exports from Plotly require **Kaleido** (included in requirements) and **Chrome or Chromium**. If no supported browser is installed, run `plotly_get_chrome` in the activated environment. An existing browser can be specified through `BROWSER_PATH`. Interactive plots and HTML exports do not require Kaleido or Chrome; Matplotlib PNG exports from the terminal extractor do not require them either. Arial is requested for report figures; font substitution on other machines can change their appearance.

## Tools and commands

Run these commands from the repository folder, using the environment above. Streamlit opens a local browser application; stop it with Ctrl+C.

| Tool | Purpose | Command |
|---|---|---|
| `benders_cut_explorer.py` | Coefficient sequences, module comparisons, instability rankings, statistical plots and reservoir characteristics | `python -m streamlit run benders_cut_explorer.py` |
| `cut_stabilization_explorer.py` | Stabilization positions and relative stabilization scores, with scatterplots and generated result tables | `python -m streamlit run cut_stabilization_explorer.py` |
| `extract_h5.py` | Terminal-based dataset browsing, slicing and PNG/HTML plots, including optional WVValue analysis | `python extract_h5.py` |
| `h5_plot_explorer.py` | Browser-based generic HDF5 plots: lines, multiple lines, scenario ensembles and heatmaps, with report exports | `python -m streamlit run h5_plot_explorer.py` |

For simultaneous apps, give each a different port, e.g. append `--server.port 8509` to a Streamlit command.

The extractor also accepts a file directly:

```bash
python extract_h5.py "h5_files/detsimres.h5"
python extract_h5.py "h5_files/SOVNWaterValue.h5" --wv-analysis
python extract_h5.py --help
```

## Inputs

Create `h5_files/` beside the scripts and place your own files there, or provide their paths in the application. **Files are read from the machine running Python**, not uploaded from the browser. No particular filename is compulsory when a path is supplied.

| Tool | Required input | Optional input |
|---|---|---|
| Both cut explorers | A compatible cut HDF5 file, normally `SOVNWaterValue.h5` | Module-properties CSV; `/Cut/CutDim` in the HDF5 file for cross-checking valid cuts |
| `extract_h5.py` | An HDF5 file containing a supported numeric dataset | No additional data file; WVValue mode needs a nonempty four-dimensional real numeric dataset and explicit axis assignment |
| `h5_plot_explorer.py` | An HDF5 file containing a supported nonempty real numeric dataset or scalar numeric compound field | In-file mapping/description metadata for verified physical module labels |

**Cut explorers:** enter the HDF5 path and optional CSV path in the sidebar. Relative file paths resolve beside the scripts. They default to `SOVNWaterValue.h5` beside the script if present, otherwise `h5_files/SOVNWaterValue.h5`. Neither current application requires `detsimres.h5`, `model.h5`, `SAMRES.h5`, or precomputed analysis CSVs.

The supported cut schema is:

- Exactly one of `/Cut/CutValues` and `/Cut/Cutvalues`, with axes `[cut, constant/module entry, scenario, week]`. Entry 0 is the constant; module entries follow.
- Exactly one of `/Info/Module` and `/info/Module`, with fields `ModuleNumber`, `ModuleName`, `MaxReservoir`. IDs must be unique and the row count must match the number of coefficient entries minus one. The programs use info row `i` for coefficient entry `i+1`; check that your exporter uses this convention.
- Optional `/Cut/CutDim`, expected shape `(1, scenarios, weeks)`. Valid cuts are selected by excluding entirely zero rows, including the constant, and cross-checked against this dataset when available.

Dimensions are read from the file; fixed counts of modules, scenarios and cuts are not required. Other HDF5 schemas are not automatically inferred.

**Module CSV:** supply your own UTF-8 CSV with unique `module_id` values matching physical IDs in the cut file. `reg_level` and `area` are optional columns for both cut tools; the Benders explorer additionally accepts `max_flow` and `category` (1, 2 or 3). If present, `module_index` must match the HDF5 row order. Reservoir capacity comes from `MaxReservoir` in HDF5, not this CSV. Without `reg_level`, stabilization tables still work but regulation-based scatter points cannot be drawn. Missing properties are not inferred. No project-specific category CSV is required or distributed.

**Generic tools:** `extract_h5.py` lists files directly inside `h5_files/` or accepts a typed path; it does not recursively list subfolders. `h5_plot_explorer.py` recursively lists `.h5`/`.hdf5` files beneath its editable **HDF5 folder**. Use an absolute folder path for clarity. Select the dataset and axes explicitly. `SAMRES.h5`, `detsimres.h5`, and water-value files are examples, not simultaneous requirements. Linked HDF5 datasets also require their referenced storage files.

### Generate the module-properties CSV

```bash
python generate_module_properties.py --model "h5_files/model.h5" --cuts "h5_files/SOVNWaterValue.h5" --output "outputs/module_properties.csv"
```

Enter `outputs/module_properties.csv` in **Optional module file (CSV)** in either cut explorer. No additional dependencies are needed. Run from the repository root; generator paths are relative to the terminal working directory.

The generator reads `res_id`, `res_name`, `reg_level`, and optional `max_flow` from `/hydro_data/<area>/Module_data`. The enclosing group supplies `area`. It joins by physical ID to the cut file's `Info/Module`, checks names and the coefficient-table module count, and preserves the cut identity order. Duplicate IDs, missing model matches and name conflicts stop generation. Extra model modules are omitted with a message. Modules with `MaxReservoir < 0.2` in the cut identity table are excluded; capacity exactly 0.2 is included. Invalid or missing capacities stop generation. The threshold uses stored values without unit conversion. This capacity filter does not test whether coefficients are zero; the explorers retain their existing coefficient filters.

CSV columns: `module_id,module_name,area,reg_level,category,max_flow`. Categories are 1 for `reg_level <= 0.2`, 2 for `0.2 < reg_level <= 1`, and 3 for `reg_level > 1`, without rounding stored values. NaN regulation produces blank regulation/category cells with a warning; negative or infinite values are rejected. Names use CP1252 decoding by default, as in the explorers; use `--encoding` for another known source encoding. Units are not inferred or converted. The explorers continue obtaining capacity from the cut file.

HDF5 inputs are read-only. Existing CSVs are never overwritten: use a new output name when regenerating. Generated CSVs remain excluded from GitHub. Matching IDs and names does not establish identical simulation assumptions.

## Outputs and limitations

- The cut tools generate new analysis CSVs and method/run metadata under `outputs/` by default. Their output folder is configurable and must be writable. Existing analysis CSVs are not required as inputs.
- The extractor saves PNG/HTML plots under `outputs/extracted/` by default; use `--output-dir` to change this. The HDF5 plot app downloads report PDF/PNG and selection/settings JSON through the browser.
- Each stored cut slot corresponds to one Benders iteration per scenario and week. Stabilization does not prove optimization convergence.
- The stored constant is −β and the stored coefficient is −π. Coefficients are in kEUR/Mm³ because the objective is in kEUR and the water balance is in Mm³. Check the axis meanings and module ordering for your export. Some cut-tool capacity labels use Mm³ and decoded names use CP1252; these are implementation conventions, not automatic metadata verification. The generic tools do not establish physical meanings from axis lengths alone.
- The HDF5 plot explorer limits a selection to 1,000,000 values and reports non-finite data. It does not silently subsample. Full cut analyses can use substantial memory and take time on large files.
- Report export requires the browser dependency above. On managed Windows installations, DLL/application-control policies may block compiled packages; this is an environment issue, not a missing input file.

## Files to include in GitHub

Keep these files together at the repository root:

```text
README.md
requirements.txt
.gitignore
benders_cut_explorer.py
cut_stabilization_explorer.py
extract_h5.py
h5_plot_explorer.py
inspect_h5.py
plot_html.py
wv_analysis.py
generate_module_properties.py
```

The three Streamlit apps have no local Python dependencies. `extract_h5.py` imports `inspect_h5.py` and `plot_html.py`, and loads `wv_analysis.py` for WVValue analysis; that helper also imports the first two. Include all three helpers for full functionality. No other project scripts are required. Include a license only after choosing appropriate reuse terms; add tests only if their fixtures are synthetic and independent of private data.

The requirements list covers the seven direct packages: h5py, NumPy, pandas (dynamically imported by the cut tools), Streamlit, Plotly, Matplotlib and Kaleido. pip installs transitive dependencies such as PyArrow; no separate PyArrow pin is needed here.

Use a clean repository containing this file list. The supplied `.gitignore` excludes data/results and common local artifacts, but cannot recognize every private filename or remove already tracked files. Review staged files before publishing; do not publish HDF5 data, module-property tables or generated research results unintentionally.

## Verification and remaining portability issues

On 11 December 2026, the seven Python files were copied into an isolated temporary folder **without any HDF5 files, existing outputs or project configuration**. Using the installed Python 3.14.3 environment:

- All three Streamlit apps executed through Streamlit AppTest without uncaught exceptions. The cut apps displayed an expected missing-input message; the generic plot app displayed its empty-folder message.
- `extract_h5.py --help` and its no-data interactive startup/quit path returned successfully.
- Import inspection included nested and dynamic imports. No hardcoded personal absolute input paths were found. Defaults are derived from the script location; run from the repository root or use absolute custom paths.
- Source hashes confirmed that all seven Python files were unchanged.

This verifies relocation and no-data startup, **not a fresh dependency installation**. The tests reused installed packages. A clean pip install, other platforms/Python versions, full analyses and static exports were not retested in this packaging check. Users need compatible simulation data to exercise the analyses; no simulation data was copied or included.

No code changes are necessary for this documented startup workflow. Optional future improvements, requiring separate approval, are a friendlier initial file picker for the cut apps and consistent handling of all relative folder/output paths. The current code is retained unchanged.
