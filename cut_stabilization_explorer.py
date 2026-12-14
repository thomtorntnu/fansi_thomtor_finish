"""Standalone FanSi cut stabilization explorer.

Run: python -m streamlit run cut_stabilization_explorer.py --server.port 8509
Requires streamlit, plotly, h5py, numpy and pandas; no other project scripts.
Choose a CutValues/Info/Module HDF5 file and optionally a module_id/reg_level CSV.
Analysis and exports are generated from raw data at the selected tolerance.
Each stored cut slot corresponds to a Benders iteration. Inputs are read-only.
"""

import importlib
import json
import sys
import warnings
import hashlib
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import plotly.graph_objects as go
import streamlit as st


def load_pandas():
    try:
        importlib.import_module("pyarrow.compute")
    except ImportError as error:
        # pandas handles an absent pyarrow, but not a partially working install
        # where pyarrow imports successfully and pyarrow.compute fails later.
        if "pyarrow" in sys.modules:
            for name in list(sys.modules):
                if name == "pyarrow" or name.startswith("pyarrow."):
                    del sys.modules[name]
            sys.modules["pyarrow"] = None
            warnings.warn(f"Optional PyArrow unavailable; using NumPy-backed pandas: {error}",
                          RuntimeWarning, stacklevel=2)
    return importlib.import_module("pandas")


pd = load_pandas()

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE if (BASE / "SOVNWaterValue.h5").is_file() else BASE / "h5_files"
CUT_PATHS = ("/Cut/CutValues", "/Cut/Cutvalues")
CONFIG = {"scrollZoom": True, "displaylogo": False}
ANALYSIS_VERSION = "standalone-stabilization-1"
IDENTITY = ["module_id", "module_index", "module_name", "reg_level", "area", "capacity"]


def require_columns(table, columns, source):
    missing = set(columns) - set(table)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")


def validate_ids(table, key, source, expected_count):
    """Keep this app standalone while retaining the existing ID validation."""
    ids = pd.to_numeric(table[key], errors="raise")
    if (len(ids) != expected_count or not np.isfinite(ids).all()
            or (ids != np.floor(ids)).any() or ids.duplicated().any()):
        raise ValueError(f"{source}: expected {expected_count} unique, finite integers in {key}")
    table[key] = ids.astype(int)


def cut_dimensions(dataset):
    """Axes remain [cut slot, constant/module entry, scenario, week]."""
    if (dataset.ndim != 4 or any(size < 1 for size in dataset.shape)
            or dataset.shape[1] < 2 or dataset.dtype.kind not in "fiu"):
        raise ValueError("Expected real-valued CutValues with shape (cut slots, modules + 1, scenarios, weeks)")
    return dataset.shape


def decode(value):
    return value.decode("cp1252").strip() if isinstance(value, bytes) else str(value).strip()


def input_file(raw):
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = BASE / path
    stat = path.stat()
    return str(path.resolve()), (stat.st_mtime_ns, stat.st_size)


def find_dataset(handle, candidates):
    found = [p for p in candidates if p in handle and isinstance(handle[p], h5py.Dataset)]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one dataset among {candidates}; found {found}")
    return found[0]


@st.cache_data(show_spinner=False)
def read_info(path, stamp):
    with h5py.File(path, "r") as handle:
        cut_path = find_dataset(handle, CUT_PATHS)
        dataset = handle[cut_path]
        shape = cut_dimensions(dataset)
        info_path = find_dataset(handle, ("/Info/Module", "/info/Module"))
        info = pd.DataFrame(handle[info_path][:])
    require_columns(info, ["ModuleName", "ModuleNumber", "MaxReservoir"], info_path)
    validate_ids(info, "ModuleNumber", info_path, expected_count=shape[1] - 1)
    info = info.rename(columns={"ModuleNumber": "module_id", "ModuleName": "name", "MaxReservoir": "capacity"})
    info["name"] = info.name.map(decode)
    info["capacity"] = pd.to_numeric(info.capacity, errors="raise")
    if not np.isfinite(info.capacity).all() or info.capacity.lt(0).any():
        raise ValueError("MaxReservoir must contain finite, non-negative reservoir capacities.")
    info["module_index"] = np.arange(len(info))  # Preserve exported order, never sort IDs.
    info.attrs["cut_shape"] = shape
    return info, cut_path, info_path


def filter_cuts(raw):
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] < 2 or raw.shape[0] < 1:
        raise ValueError("Expected cut rows with one constant and at least one module coefficient")
    if not np.isfinite(raw).all():
        raise ValueError("Selected cut rows contain NaN or infinite values; analysis stopped for this selection")
    mask = np.any(raw != 0, axis=1)
    return raw[mask], np.flatnonzero(mask) + 1, mask


def show_table(table):
    # Read-only HTML avoids PyArrow, blocked by Application Control on this PC.
    # pandas escapes cell contents; Streamlit sanitizes the HTML.
    st.html(table.to_html(index=False, border=0))


@dataclass(frozen=True)
class StabilitySettings:
    atol: float = 1e-6
    rtol: float = 1e-6
    floor_fraction: float = .001


def stability_metrics(values, cut_ids, module_scale, floor, tolerances=(0.01, 0.05, 0.10),
                      tail_fraction=0.25, minimum=5, settings=StabilitySettings()):
    """Find earliest qualifying contiguous suffix, using a robust fixed end level.

    The suffix must include at least max(minimum, ceil(tail_fraction*N)) points.
    A jump INTO the stabilization point is not a change inside that suffix.
    Missing slots are never bridged, and slot 1 enters no numerical metric.
    """
    values, cut_ids = np.asarray(values, dtype=float), np.asarray(cut_ids, dtype=int)
    if (values.ndim != 1 or values.shape != cut_ids.shape or not np.isfinite(values).all()
            or (cut_ids < 1).any() or (np.diff(cut_ids) <= 0).any()):
        raise ValueError("Expected finite coefficients and strictly increasing, unique cut numbers")
    if minimum < 5 or not 0 < tail_fraction <= 1:
        raise ValueError("The final window requires at least five observations and a fraction in (0,1]")
    if not tolerances or not np.isfinite(tolerances).all() or min(tolerances) <= 0:
        raise ValueError("Relative tolerances must be positive and finite")
    selected = cut_ids >= 2
    y, ids = values[selected], cut_ids[selected]
    n = len(y)
    required = max(minimum, int(np.ceil(tail_fraction * n)))
    tail = y[-required:]
    tail_ids = ids[-required:]
    denominator = max(float(np.median(np.abs(y))) if n else 0.0, module_scale, floor)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("The normalization scale must be finite and positive")
    noise = settings.atol + settings.rtol * denominator
    reference = float(np.median(tail)) if len(tail) else np.nan
    tail_adjacent = np.diff(tail_ids) == 1
    changes = np.abs(np.diff(tail))[tail_adjacent]
    enough = n >= required and bool(tail_adjacent.all())
    reason = "" if enough else "too_few_observations" if n < required else "gap_in_end_window"
    max_change = float(changes.max()) if len(changes) else np.nan
    mean_change = float(changes.mean()) if len(changes) else np.nan
    spread = float(np.ptp(tail)) if len(tail) else np.nan
    max_deviation = float(np.max(np.abs(tail - reference))) if len(tail) else np.nan
    residual = max(max_change, max_deviation) / denominator if len(changes) else np.nan
    common = {
        "valid_cuts": len(values), "analyzed_cuts": n,
        "analyzed_cut_ids": json.dumps(ids.tolist()), "last_cut_id": int(cut_ids[-1]) if len(cut_ids) else np.nan,
        "end_window_required": required, "end_window_observations": len(tail),
        "end_window_cut_ids": json.dumps(tail_ids.tolist()), "end_adjacent_changes": len(changes),
        "end_reference_median": reference, "normalization_denominator": denominator,
        "module_baseline": module_scale, "numerical_tolerance": noise,
        "end_max_abs_change": max_change, "end_mean_abs_change": mean_change, "end_range": spread,
        "end_max_reference_deviation": max_deviation,
        "end_relative_max_change": max_change / denominator,
        "end_relative_mean_change": mean_change / denominator, "end_relative_range": spread / denominator,
        "end_relative_reference_deviation": max_deviation / denominator,
        "end_residual_score": residual,
        "initial_relative_distance": float(abs(y[0] - reference) / denominator) if n else np.nan,
        "end_mean_relative_distance": float(np.abs(tail - reference).mean() / denominator) if n else np.nan,
        "insufficient_reason": reason,
    }
    if n:
        # Suffix maxima avoid repeatedly scanning every candidate ending segment.
        suffix_distance = np.maximum.accumulate(np.abs(y - reference)[::-1])[::-1]
        suffix_step = np.r_[np.maximum.accumulate(np.abs(np.diff(y))[::-1])[::-1], 0.0]
        suffix_contiguous = np.r_[np.logical_and.accumulate((np.diff(ids) == 1)[::-1])[::-1], True]
        length = n - np.arange(n)
    records = []
    for relative_tolerance in tolerances:
        limit = max(noise, relative_tolerance * denominator)
        candidates = (np.flatnonzero((suffix_distance <= limit) & (suffix_step <= limit)
                                    & suffix_contiguous & (length >= required)) if enough else [])
        status = "insufficient_data" if not enough else "stable" if len(candidates) else "still_varying"
        point, position, fraction, remaining = np.nan, np.nan, np.nan, np.nan
        speed = status
        if status == "stable":
            start = int(candidates[0])
            point = int(ids[start])
            position = int(np.searchsorted(cut_ids, point) + 1)
            fraction = position / len(cut_ids)
            remaining = n - start
            speed = "early_stable" if fraction <= 1 / 3 else "gradual_stabilization" if fraction <= 2 / 3 else "late_stabilization"
        records.append({**common, "relative_tolerance": float(relative_tolerance), "absolute_tolerance": limit,
                        "status": status, "stabilization_cut_id": point,
                        "observed_cuts_used": position, "fraction_cuts_used": fraction,
                        "stable_suffix_observations": remaining, "speed_class": speed})
    return records


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@st.cache_data(show_spinner=False, max_entries=2)
def analyze_hdf5(cut_file, stamp, tolerance, revision=0):
    """Same criterion as the previous analysis, reading at most one module at a time.

    stamp includes the content hash, so changing even a same-size file invalidates
    cached results. revision lets the user explicitly force a fresh calculation.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be finite and positive")
    settings = StabilitySettings()
    info, cut_path, info_path = read_info(cut_file, stamp)
    shape = info.attrs["cut_shape"]
    slots, entries, scenarios, weeks = shape
    valid = np.zeros((slots, scenarios, weeks), dtype=bool)
    with h5py.File(cut_file, "r") as handle:
        dataset = handle[cut_path]
        for scenario in range(scenarios):
            for week in range(weeks):
                _, _, valid[:, scenario, week] = filter_cuts(dataset[:, :, scenario, week])
        mismatch = 0
        if "/Cut/CutDim" in handle:
            dimension = handle["/Cut/CutDim"]
            if dimension.shape != (1, scenarios, weeks):
                raise ValueError("CutDim must have shape (1, scenarios, weeks) matching CutValues.")
            counts = dimension[0]
            bad = ~np.isfinite(counts) | (counts < 0) | (counts > slots) | (counts != np.floor(counts))
            mismatch = int(np.count_nonzero(bad | np.any(
                valid != (np.arange(slots)[:, None, None] < counts), axis=0)))
        relevant = np.zeros(entries - 1, dtype=bool)
        scales = np.zeros(entries - 1)
        for module in range(entries - 1):
            values = np.asarray(dataset[:, module+1, :, :], dtype=float)
            relevant[module] = np.any(values[valid] != 0)
            nonzero = np.abs(values[1:][valid[1:]])
            nonzero = nonzero[nonzero > 0]
            scales[module] = float(np.median(nonzero)) if len(nonzero) else 0.
        positive = scales[scales > 0]
        floor = max(100*settings.atol, settings.floor_fraction * float(np.median(positive))
                    if len(positive) else 0., np.finfo(float).eps)
        records = []
        for module in np.flatnonzero(relevant):
            values = np.asarray(dataset[:, module+1, :, :], dtype=float)
            identity = info.iloc[module]
            for scenario in range(scenarios):
                for week in range(weeks):
                    ids = np.flatnonzero(valid[:, scenario, week]) + 1
                    metrics = stability_metrics(values[ids-1, scenario, week], ids,
                        scales[module], floor, (tolerance,), .25, 5, settings)
                    for result in metrics:
                        records.append(dict(module_index=int(module), module_id=int(identity.module_id),
                            module_name=identity['name'], scenario=scenario+1, week=week+1,
                            all_cut_slots_used=len(ids) == slots, **result))
    if file_sha256(cut_file) != stamp[2]:
        raise ValueError("The HDF5 file changed during analysis. Wait for the simulation to finish and try again.")
    table = pd.DataFrame(records)
    if table.empty:
        table = pd.DataFrame(columns=["module_id", "module_index", "module_name", "scenario", "week", "status"])
    else:
        # Keep the same three ranks as the original batch analysis.
        table = table.sort_values(["scenario", "week", "module_index", "relative_tolerance"]).reset_index(drop=True)
        for column in ("rank_end_variation", "rank_latest_stable", "rank_earliest_stable"):
            table[column] = pd.Series(pd.NA, index=table.index, dtype="Int64")
        for _, group in table.groupby("relative_tolerance"):
            assessed = group.loc[group.status.ne("insufficient_data")]
            stable = group.loc[group.status.eq("stable")]
            orders = {
                "rank_end_variation": assessed.sort_values(["end_residual_score", "end_relative_range", "end_max_abs_change"], ascending=False, kind="stable"),
                "rank_latest_stable": stable.sort_values(["fraction_cuts_used", "observed_cuts_used"], ascending=False, kind="stable"),
                "rank_earliest_stable": stable.sort_values(["fraction_cuts_used", "observed_cuts_used"], kind="stable"),
            }
            for column, ordered in orders.items():
                table.loc[ordered.index, column] = np.arange(1, len(ordered)+1)
    metadata = dict(analysis_version=ANALYSIS_VERSION, source_file=cut_file,
        source_sha256=stamp[2], source_stamp_mtime_ns_size=list(stamp[:2]),
        shape=list(shape), axes=["cut_slot", "constant_then_modules", "scenario", "week"],
        cut_dataset=cut_path, info_dataset=info_path, rows=len(table),
        module_mapping="Info row i -> coefficient entry i+1; metadata order preserved",
        numerical_atol=settings.atol, numerical_rtol=settings.rtol,
        normalization_floor=floor, settings=asdict(settings), tolerances=[tolerance],
        tail_fraction=.25, minimum_observations=5, analyzed_modules=int(relevant.sum()),
        excluded_module_ids=info.loc[~relevant, "module_id"].astype(int).tolist(),
        cutdim_mismatch_scenario_weeks=mismatch,
        generated_utc=datetime.now(timezone.utc).isoformat())
    return table, metadata


def validate_complete_analysis(table, scenarios, weeks):
    """Require the complete population so every scenario/week remains available."""
    for column in ("stabilization_cut_id", "last_cut_id"):
        if column not in table:
            raise ValueError(f"The analysis is missing {column}. Check the calculation results.")
        table[column] = pd.to_numeric(table[column], errors="raise")
    keys = ["module_id", "relative_tolerance", "scenario", "week"]
    if table.empty or table.duplicated(keys).any():
        raise ValueError("The analysis is empty or contains duplicate module/scenario/week/tolerance rows.")
    if not table.scenario.between(1, scenarios).all() or not table.week.between(1, weeks).all():
        raise ValueError("Scenario/week is outside the HDF5 dimensions.")
    count = table.groupby(["module_id", "relative_tolerance"]).size()
    if (not count.eq(scenarios * weeks).all()
            or len(count) != table.module_id.nunique() * table.relative_tolerance.nunique()):
        raise ValueError("The table is filtered or incomplete. A complete analysis is required; "
                         "all scenarios, weeks and statuses must be included.")
    stable = table.status.eq("stable")
    ids = table.stabilization_cut_id
    last = table.last_cut_id
    empty = table.valid_cuts.eq(0)
    if (not last[empty].isna().all() or not np.isfinite(last[~empty]).all()
            or (last[~empty] < 1).any() or (last[~empty] != np.floor(last[~empty])).any()
            or not np.isfinite(ids[stable]).all() or (ids[stable] < 2).any()
            or (ids[stable] > last[stable]).any() or (ids[stable] != np.floor(ids[stable])).any()
            or ids[~stable].notna().any()):
        raise ValueError("Invalid stabilization position or last cut slot in the analysis.")
    return table


def read_module_attributes(path, info):
    """Optional ID-matched properties, never inferred from coefficient positions."""
    if not path:
        return pd.DataFrame(columns=["module_id", "reg_level", "area"])
    table = pd.read_csv(path, encoding="utf-8-sig")
    require_columns(table, ["module_id"], str(path))
    validate_ids(table, "module_id", str(path), len(table))
    if not set(table.module_id).issubset(set(info.module_id)):
        raise ValueError("The module file contains IDs that are not present in the selected HDF5 file.")
    identity = info.set_index("module_id")
    if "module_index" in table and not table.module_index.eq(table.module_id.map(identity.module_index)).all():
        raise ValueError("The module file module_index does not match the physical ID in HDF5.")
    table["reg_level"] = pd.to_numeric(table.reg_level, errors="raise") if "reg_level" in table else np.nan
    if np.isinf(table.reg_level).any() or table.reg_level.lt(0).any():
        raise ValueError("Degree of regulation must be non-negative and finite, or blank if unknown.")
    if "area" not in table:
        table["area"] = np.nan
    return table[["module_id", "reg_level", "area"]]


METHODS = """# Relative stabilization of FanSi cut coefficients

CutValues: [cut slot, constant/module, scenario, week]. Info/Module row i uses
coefficient entry i+1. Entry 0 is the constant. This export schema is required;
all dimension sizes are read from the file. Reservoir capacity is MaxReservoir,
displayed in Mm³ under the FanSi convention used here. Other units are not
converted automatically. Module properties are joined by physical module_id.

Only entirely zero cut rows are removed. CutDim is checked against this filter.
NaN/inf in CutValues stops the analysis. Modules with exactly zero coefficients
in every valid cut throughout the file are excluded and listed in metadata.
The raw constant is -beta and the raw coefficient is -pi. Coefficients are
in kEUR/Mm³ (objective in kEUR, water balance in Mm³).

Cut slot 1 is excluded from stability metrics, but included in the count of
valid cuts and the check for modules with only zero coefficients.
Module baseline: median(abs(non-zero coefficients)) from valid slots >=2 across
all scenarios/weeks. Floor: max(100*1e-6, 0.001*median(positive baselines), epsilon).
S = max(median(abs(sequence excluding cut 1)), module baseline, floor).
Allowed deviation = max(selected relative tolerance*S, 1e-6 + 1e-6*S).
The tolerance is not FanSi MAXDIFF; its value is recorded in run_metadata.json.

The final window requires max(5, ceil(0.25*N)) observations, where N excludes cut 1.
The reference is the final-window median. The stabilization position is the start
of the earliest contiguous ending of at least this length, where all deviations
from the reference and all adjacent changes are within the allowed deviation.
The jump into the ending is excluded. Gaps in stored cut slots are not bridged.
A short or non-contiguous final window gives insufficient_data. Otherwise the
status is stable or still_varying. An empty scenario/week sequence gives insufficient_data.

Score per module/scenario/week:
- stable: 100*k/K, where k is the stabilization position among valid cuts and K
  is the total number of valid cuts. Both counts include cut 1 when present.
- still_varying: 100 (a descriptive score, not an observed stabilization time).
- insufficient_data: excluded from the mean and counted separately.
The module score is the arithmetic mean over all assessable scenario/week cases,
with equal weight per case. No scenario probabilities are used. The proportion
still varying uses the same denominator. No assessable cases gives NaN, not zero.
Example: 20, 80 and 100 give a score of 66.67 and a still-varying proportion of 33.33%.

Ranking of combinations:
1. At least 5 stable modules and P90-P10 of stabilization positions >=5; descending
   order by this gap, then full range. Quantiles use linear interpolation.
2. At least 5 stable and 3 still-varying modules; gap from median stabilization
   position to last valid cut slot >=5; descending order by gap, then varying count.
Ties are broken by scenario and week. Different sequence lengths can affect ranks.
The last observation of a still-varying module is never treated as actual stabilization.

The reservoir filter includes both bounds and filters precomputed module scores.
It does not change scores or the cases included in the mean. The mean-score plot
uses continuous Viridis colors with log10(1 + capacity in Mm³), including zero
volumes. Color limits use the full module population and stay fixed when filtering.
The colorbar and hover show original capacities in Mm³; scores are not transformed.
Missing degree of regulation remains unknown: tables and scores are calculated,
but the module cannot appear in a scatterplot with degree of regulation on the y-axis.

FanSi stores one cut per Benders iteration for each scenario and week.
Stabilization does not prove optimization convergence.
A score of 100 does not mean that a module will never stabilize.
category_relative_scores.csv averages modules equally within regulation groups (R ≤ 0.2, 0.2 < R ≤ 1, R > 1). Missing R is excluded.
Stable position is each module's mean 100*k/K over stable cases only. Modules without stable cases contribute no position.
Exports cover the full dataset at the selected tolerance; the reservoir filter and
selected scenario/week only affect the display. Previous results are not overwritten.
"""


@st.cache_data(show_spinner=False, max_entries=2)
def generate_analysis(cut_path, stamp, tolerance, module_path, module_hash, output_root, revision=0, minimum=0):
    table, meta = analyze_hdf5(cut_path, stamp, tolerance, revision)
    if not table.empty:
        # Validate the full population before intentionally excluding SFPs.
        validate_complete_analysis(table, meta["shape"][2], meta["shape"][3])
        table = table.loc[table.valid_cuts.ge(minimum)]
    info, _, _ = read_info(cut_path, stamp)
    attributes = read_module_attributes(module_path, info)
    if module_path and file_sha256(module_path) != module_hash:
        raise ValueError("The module file changed while being read. Please try again.")
    table = table.merge(attributes, on="module_id", how="left", validate="many_to_one")
    table["capacity"] = table.module_id.map(info.set_index("module_id").capacity)
    summary = combination_summary(table)
    scores = relative_module_scores(table)
    folder = Path(output_root) / (Path(cut_path).stem + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    folder.mkdir(parents=True, exist_ok=False)
    exports = {
        "coefficient_stability_all.csv": table,
        "module_relative_scores.csv": scores,
        "scenario_week_summary.csv": summary,
        "ranked_stabilization_spread.csv": rank_combinations(summary),
        "ranked_stable_vs_still_varying.csv": rank_combinations(summary, mixed=True),
        "category_relative_scores.csv": category_relative_scores(table, scores),
    }
    meta = {**meta, "module_file": module_path or None, "module_file_sha256": module_hash,
            "minimum_valid_cuts": minimum, "rows": len(table),
            "program_sha256": file_sha256(__file__), "exports": list(exports),
            "score": "Mean of 100*k/K for stable and 100 for still_varying; insufficient excluded",
            "index_convention": "scenario/week/cut slots and valid-cut positions 1-based; module_index 0-based"}
    for filename, frame in exports.items():
        frame.to_csv(folder / filename, index=False, encoding="utf-8-sig")
    (folder / "METHODS.md").write_text(analysis_methods(minimum), encoding="utf-8")
    (folder / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return table, summary, scores, meta, str(folder)


def analysis_methods(minimum):
    if not minimum:
        return METHODS
    return METHODS.replace("Exports cover the full dataset at the selected tolerance",
        f"Exports include SFPs with at least {minimum} valid cuts (including cut 1 if valid). "
        "Normalization uses all SFPs")


def select_scope(table, scenario, week):
    selected = table.loc[table.scenario.eq(scenario) & table.week.eq(week)]
    return selected.drop_duplicates(["module_id", "scenario", "week"])


def case_points(table, tolerance, scenario, week):
    """One unaggregated row per module; keep every stability status."""
    selected = table.loc[table.relative_tolerance.eq(tolerance)
                         & table.scenario.eq(scenario) & table.week.eq(week)].copy()
    if selected.empty or selected.module_id.duplicated().any():
        raise ValueError("Expected one row per module for the selected scenario and week.")
    return selected.sort_values("module_id").reset_index(drop=True)


def combination_summary(calculated):
    """Compare modules within each case; never impute stabilization for varying modules."""
    if calculated.empty:
        return pd.DataFrame(columns=["scenario", "week", "n_stable", "n_still_varying",
            "p90_p10_gap", "full_stable_range", "endpoint_minus_stable_median"])
    records = []
    for (scenario, week), group in calculated.groupby(["scenario", "week"]):
        stable = group.loc[group.status.eq("stable")].sort_values(
            ["stabilization_cut_id", "module_id"])
        varying = group.status.eq("still_varying").sum()
        positions = stable.stabilization_cut_id
        p10, median, p90 = positions.quantile([.1, .5, .9]).tolist()
        last = group.last_cut_id.max()
        def module_label(row):
            return f"{row.module_name} ({int(row.module_id)})"
        records.append(dict(scenario=int(scenario), week=int(week),
            valid_cuts=int(group.valid_cuts.max()), last_cut_id=int(last) if pd.notna(last) else np.nan,
            n_stable=len(stable), n_still_varying=int(varying),
            n_insufficient=int(group.status.eq("insufficient_data").sum()),
            earliest_stable_cut=positions.min(), latest_stable_cut=positions.max(),
            p90_p10_gap=p90-p10, full_stable_range=positions.max()-positions.min(),
            endpoint_minus_stable_median=last-median if varying and len(stable) else np.nan,
            earliest_module=module_label(stable.iloc[0]) if len(stable) else "",
            latest_module=module_label(stable.iloc[-1]) if len(stable) else ""))
    return pd.DataFrame(records)


def rank_combinations(summary, mixed=False):
    """Require enough modules and a gap of at least five stored cut slots."""
    eligible = summary.n_stable.ge(5)
    if mixed:
        score = "endpoint_minus_stable_median"
        eligible &= summary.n_still_varying.ge(3) & summary[score].ge(5)
        secondary = "n_still_varying"
    else:
        score = "p90_p10_gap"
        eligible &= summary[score].ge(5)
        secondary = "full_stable_range"
    return summary.loc[eligible].sort_values(
        [score, secondary, "scenario", "week"], ascending=[False, False, True, True]).reset_index(drop=True)


def relative_module_scores(calculated):
    """Equal-weight case scores; unresolved=100, insufficient data excluded."""
    if calculated.empty:
        return pd.DataFrame(columns=IDENTITY + ["mean_relative_score", "varying_percent", "included_cases",
            "stable_cases", "varying_cases", "insufficient_cases"])
    cases = calculated.copy()
    stable = cases.status.eq("stable")
    varying = cases.status.eq("still_varying")
    cases["relative_score"] = np.nan
    # The existing metric counts positions among valid cuts, including gaps in storage.
    cases.loc[stable, "relative_score"] = (
        100 * cases.loc[stable, "observed_cuts_used"] / cases.loc[stable, "valid_cuts"])
    cases.loc[varying, "relative_score"] = 100.
    records = []
    for _, group in cases.groupby("module_id", sort=True):
        included = int(group.relative_score.notna().sum())
        n_varying = int(group.status.eq("still_varying").sum())
        records.append({**group.iloc[0][IDENTITY].to_dict(),
            "mean_relative_score": group.relative_score.mean(),
            "varying_percent": 100 * n_varying / included if included else np.nan,
            "included_cases": included,
            "stable_cases": int(group.status.eq("stable").sum()),
            "varying_cases": n_varying,
            "insufficient_cases": int(group.status.eq("insufficient_data").sum())})
    return pd.DataFrame(records)


def category_relative_scores(table, scores):
    """Average each metric across modules with a known degree of regulation."""
    columns = ["category", "module_count", "mean_relative_score", "mean_stable_position", "varying_percent"]
    if scores.empty or "reg_level" not in scores or scores.reg_level.isna().all():
        return pd.DataFrame(columns=columns)

    modules = scores.dropna(subset=["reg_level"]).copy()
    modules["category"] = np.select(
        [modules.reg_level.le(0.2), modules.reg_level.le(1)], [1, 2], default=3)
    stable = table.loc[table.status.eq("stable")]
    positions = 100 * stable.observed_cuts_used / stable.valid_cuts
    # Average within each module first so modules with more stable cases get no extra weight.
    modules["mean_stable_position"] = modules.module_id.map(positions.groupby(stable.module_id).mean())
    return modules.groupby("category", as_index=False).agg(
        module_count=("module_id", "size"),
        mean_relative_score=("mean_relative_score", "mean"),
        mean_stable_position=("mean_stable_position", "mean"),
        varying_percent=("varying_percent", "mean"))


def filter_capacity(scores, limits):
    """Filter already computed scores; both volume limits are inclusive."""
    return scores.loc[scores.capacity.between(*limits, inclusive="both")].copy()


def capacity_range_picker(scores, context):
    upper = max(1., float(np.ceil(scores.capacity.max())))
    key = "relative_capacity_range"
    if key not in st.session_state or st.session_state.get("relative_capacity_context") != context:
        st.session_state["relative_capacity_context"] = context
        st.session_state[key] = (0., upper)

    def reset():
        st.session_state[key] = (0., upper)

    slider_column, reset_column = st.columns([5, 1], vertical_alignment="bottom")
    with reset_column:
        st.button("Show all", key="relative_capacity_reset", on_click=reset, width="stretch")
    with slider_column:
        return st.slider("Reservoir capacity (Mm³)", min_value=0., max_value=upper,
            step=.1, format="%.1f", key=key,
            help="Select the lower and upper bounds. Both bounds are included. Scores are not recalculated.")


def relative_score_figure(scores, tolerance_pct, capacity_range=None, capacity_max=None):
    visible = scores.loc[scores.mean_relative_score.notna() & scores.reg_level.notna()]
    # Use the full population's maximum, even when the displayed rows are filtered.
    maximum = scores.capacity.max() if capacity_max is None else capacity_max
    maximum = max(1., float(maximum)) if pd.notna(maximum) else 1.
    # log10(1 + volume) includes zero-capacity reservoirs without clipping values.
    ticks = [0.] + [10.**power for power in range(int(np.floor(np.log10(maximum))) + 1)]
    if maximum / ticks[-1] > 1.5:
        ticks.append(maximum)
    figure = go.Figure(go.Scatter(
        x=visible.mean_relative_score.tolist(), y=visible.reg_level.tolist(), mode="markers",
        showlegend=False,
        marker=dict(size=13, color=np.log10(1 + visible.capacity).tolist(),
                    coloraxis="coloraxis", opacity=.9, line=dict(color="#333", width=.9)),
        customdata=visible[["module_name", "module_id", "capacity", "varying_percent",
                          "included_cases", "stable_cases", "varying_cases", "insufficient_cases"]].to_numpy().tolist(),
        hovertemplate="%{customdata[0]} (ID %{customdata[1]})"
                  "<br>Mean score: %{x:.1f} %<br>Degree of regulation: %{y:.4g}"
                  "<br>Reservoir capacity: %{customdata[2]:.6g} Mm³"
                  "<br>No observed stabilization: %{customdata[3]:.1f} %"
                  "<br>Included cases: %{customdata[4]}"
                  "<br>Stable: %{customdata[5]} · still varying: %{customdata[6]}"
                  "<br>Excluded (insufficient data): %{customdata[7]}<extra></extra>"))
    figure.update_layout(coloraxis=dict(colorscale="Viridis", cmin=0,
        cmax=float(np.log10(1 + maximum)),
        colorbar=dict(title=dict(text="Reservoir capacity (Mm³)", side="top"),
                      orientation="h", x=.5, xanchor="center", y=-.18, yanchor="top",
                      len=.8, thickness=14, tickvals=np.log10(1 + np.array(ticks)).tolist(),
                      ticktext=[f"{value:g}" for value in ticks])))
    # Match the reservoir-characteristic figures without importing another app.
    figure.update_layout(template="plotly_white", width=1000, height=650, autosize=False,
        title=None, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=16, color="#222"),
        margin=dict(l=90, r=35, t=25, b=125))
    axis_style = dict(title_font=dict(size=20), tickfont=dict(size=16), title_standoff=12,
        gridcolor="#E6E6E6", gridwidth=1, showgrid=True, zeroline=False, automargin=True,
        ticks="outside", tickcolor="#777", linecolor="#999", showline=True)
    figure.update_xaxes(**axis_style)
    figure.update_yaxes(**axis_style)
    figure.update_xaxes(gridcolor="#F0F0F0")
    # Small margins keep markers at 0 and 100 fully visible; ticks remain 0–100%.
    figure.update_xaxes(title_text="Mean relative stabilization score (%)",
                        range=[-2, 102], tickvals=list(range(0, 101, 5)), ticksuffix=" %")
    low = min(0., float(visible.reg_level.min())) if len(visible) else 0.
    high = max(0., float(visible.reg_level.max())) if len(visible) else 1.
    span = high-low if high > low else 1.
    # Keep ticks suited to the visible data range, adding the category boundaries.
    target_step = span / 5
    magnitude = 10 ** np.floor(np.log10(target_step))
    step = next(multiplier * magnitude for multiplier in (1, 2, 2.5, 5, 10)
                if multiplier * magnitude >= target_step)
    y_ticks = np.unique(np.r_[np.arange(0, high+.08*span+step*.001, step), .2, 1.])
    figure.update_yaxes(title_text="Degree of regulation", range=[low-.025*span, high+.08*span],
        tickmode="array", tickvals=y_ticks.tolist(),
        ticktext=["1.0" if value == 1. else f"{value:g}" for value in y_ticks])
    for boundary in (.2, 1.):
        # Draw above the grid: y=1 coincides with a gridline.
        figure.add_hline(y=boundary, line_color="#777", line_width=1.5, line_dash="dash", layer="above")
    return figure


@dataclass(frozen=True)
class ReportSettings:
    width: int = 1000
    height: int = 500
    font_size: int = 16
    marker_size: float = 6.
    x_range: tuple | None = None
    y_range: tuple | None = None


def format_report_figure(figure, settings):
    """Format a copy, retaining scores, colour mapping, ticks and boundary lines."""
    result = go.Figure(figure)
    for trace in result.data:
        trace.update(marker=dict(size=settings.marker_size))
    # Match Benders Report Mode margins, reserving a compact bottom band for the colourbar.
    bottom = 120 + max(0, settings.font_size-16)*3
    plot_height = max(80, settings.height-20-bottom)
    result.update_layout(width=settings.width, height=settings.height, autosize=False, title=None,
        paper_bgcolor="white", plot_bgcolor="white", dragmode=False,
        font=dict(family="Arial, sans-serif", size=settings.font_size, color="#222"),
        margin=dict(l=100, r=25, t=20, b=bottom),
        coloraxis_colorbar=dict(orientation="h", x=.5, xanchor="center",
            y=-(65+max(0, settings.font_size-16)*2)/plot_height, yanchor="top",
            len=.8, thickness=14, outlinewidth=0,
            tickfont=dict(size=settings.font_size), title=dict(font=dict(size=settings.font_size))))
    axis = dict(title_font=dict(size=settings.font_size+4), tickfont=dict(size=settings.font_size),
                title_standoff=12, fixedrange=True)
    result.update_xaxes(**axis)
    result.update_yaxes(**axis)
    if settings.x_range is not None:
        result.update_xaxes(range=settings.x_range, autorange=False)
    if settings.y_range is not None:
        result.update_yaxes(range=settings.y_range, autorange=False)
    return result


@st.cache_data(show_spinner=False, max_entries=12)
def export_report_figure(figure_json, file_format):
    """Export exactly the preview: vector PDF/SVG or PNG at threefold resolution."""
    import plotly.io as pio
    figure = pio.from_json(figure_json)
    return figure.to_image(format=file_format, width=figure.layout.width, height=figure.layout.height,
                           scale=3 if file_format == "png" else 1)


def show_report_downloads(figure, filename):
    with st.expander("Export report figure"):
        figure_json = figure.to_json()
        signature = hashlib.sha256((filename+figure_json).encode()).hexdigest()
        key = "stabilization_report_exports"
        if st.session_state.get(key, {}).get("signature") != signature:
            st.session_state[key] = {"signature": signature, "files": {}}
        if st.button("Prepare PDF, SVG and PNG", key="prepare_stabilization_report"):
            try:
                with st.spinner("Rendering report files with Kaleido..."):
                    files = {ext: export_report_figure(figure_json, ext) for ext in ("pdf", "svg", "png")}
                st.session_state[key]["files"] = files
            except Exception as error:
                st.error(f"Static export failed: {error}")
                st.write("Install Kaleido in the environment running this app. Chrome or Chromium is also required.")
                st.code("python -m pip install kaleido\nplotly_get_chrome", language="shell")
                st.write("If Chrome is installed but not detected, set BROWSER_PATH to its executable. "
                         "The analysis remains available without static export.")
        files = st.session_state[key]["files"]
        for column, ext, mime in zip(st.columns(3), ("pdf", "svg", "png"),
                                    ("application/pdf", "image/svg+xml", "image/png")):
            column.download_button(f"Download {ext.upper()}", files.get(ext, b""),
                file_name=f"{filename}.{ext}", mime=mime, disabled=ext not in files,
                key=f"download_stabilization_{ext}")


def show_relative_figure(figure, filename):
    report = st.toggle("Report Mode", value=False, key="stabilization_report_mode")
    if not report:
        st.plotly_chart(figure, config=CONFIG, theme=None, width="stretch", key="relative_stabilization_scatter")
        return
    with st.expander("Report figure settings"):
        a, b = st.columns(2)
        width = a.number_input("Figure width (px)", 600, 2400, 1000, 50, key="stabilization_report_width")
        height = b.number_input("Figure height (px)", 350, 1800, 500, 50, key="stabilization_report_height")
        font = a.number_input("Font size (px)", 10, 32, 16, key="stabilization_report_font",
                              help="Ticks and colourbar; axis titles use four extra pixels.")
        marker = b.number_input("Marker size (px)", 0., 14., 6., 1., key="stabilization_report_marker")
        x_range = y_range = None
        if st.checkbox("Set axis ranges", key="stabilization_report_ranges"):
            x_low = a.number_input("X minimum (%)", value=float(figure.layout.xaxis.range[0]), key="report_x_low")
            x_high = b.number_input("X maximum (%)", value=float(figure.layout.xaxis.range[1]), key="report_x_high")
            y_low = a.number_input("Y minimum", value=float(figure.layout.yaxis.range[0]), key="report_y_low")
            y_high = b.number_input("Y maximum", value=float(figure.layout.yaxis.range[1]), key="report_y_high")
            if x_low >= x_high or y_low >= y_high:
                st.error("Each axis minimum must be smaller than its maximum.")
                return
            x_range, y_range = (x_low, x_high), (y_low, y_high)
        st.caption("Display settings only. Adjust ranges here so the preview and exports match.")
    settings = ReportSettings(width, height, font, marker, x_range, y_range)
    formatted = format_report_figure(figure, settings)
    st.plotly_chart(formatted, theme=None, width=width, height=height,
                   config={"displayModeBar": False, "responsive": False, "scrollZoom": False},
                   key="relative_stabilization_scatter")
    show_report_downloads(formatted, filename)


def show_relative_overview(scores, context, tolerance):
    st.write("One point per module, with equal weight for each scenario/week combination. "
             "A low score generally indicates early stabilization; a high score indicates late or no observed stabilization.")
    st.caption("Stable cases: 100 × stabilization position among valid cuts / number of valid cuts. "
               "Still-varying cases receive a score of 100%. Cases with insufficient data are excluded from "
               "the mean. All included scenario/week combinations contribute, regardless of the selection in the other tab.")
    limits = capacity_range_picker(scores, context)
    total = len(scores)
    capacity_max = scores.capacity.max()
    scores = filter_capacity(scores, limits)
    st.caption(f"{len(scores)} of {total} modules within {limits[0]:g}–{limits[1]:g} Mm³. "
               "Colors use log10(1 + capacity) to distinguish smaller reservoirs, including zero volumes. The scale stays fixed when filtering.")
    if scores.empty:
        st.info("No modules in this capacity range. Widen the range or click Show all.")
        return
    missing = scores.loc[scores.mean_relative_score.isna() | scores.reg_level.isna(), "module_name"]
    if len(missing):
        st.info("Shown only in the table (no assessable cases or missing degree of regulation): " + ", ".join(missing))
    source_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in Path(context[0]).stem)
    filename = f"{source_name}_relative_stabilization_tol{100*tolerance:g}_capacity{limits[0]:g}-{limits[1]:g}"
    show_relative_figure(relative_score_figure(scores, 100*tolerance, limits, capacity_max=capacity_max), filename)
    st.caption("A score of 100% represents no observed stabilization; it does not prove that the module will never "
               "stabilize. Hover shows the proportion of still-varying cases to distinguish these from late stabilization.")
    with st.expander("Module overview data"):
        show_table(scores.sort_values("mean_relative_score")[["module_name", "module_id", "reg_level", "capacity",
            "mean_relative_score", "varying_percent", "included_cases", "stable_cases", "varying_cases", "insufficient_cases"]]
            .rename(columns={"module_name": "Module", "module_id": "ID", "reg_level": "Degree of regulation",
                "capacity": "Reservoir capacity (Mm³)", "mean_relative_score": "Mean score (%)",
                "varying_percent": "Still varying (%)", "included_cases": "Included cases",
                "stable_cases": "Stable", "varying_cases": "Still varying", "insufficient_cases": "Insufficient data"}))


def select_ranked_combination(ranked, key):
    rows = st.session_state[key]["selection"]["rows"]
    if rows:
        row = ranked.iloc[rows[0]]
        st.session_state["stability_scenario"] = int(row.scenario)
        st.session_state["stability_week"] = int(row.week)


def combination_picker(summary, context_key):
    with st.expander("Find scenarios and weeks with clear differences", expanded=True):
        mode = st.selectbox("Rank by", ["Spread in observed stabilization",
            "Stable versus still-varying modules"], key="stability_ranking_mode")
        mixed = mode == "Stable versus still-varying modules"
        ranked = rank_combinations(summary, mixed)
        if mixed:
            score = "endpoint_minus_stable_median"
            st.caption("At least 5 stable and 3 still-varying modules. Ranked by the gap from "
                       "the median stabilization position to the last valid cut slot (at least 5 slots). "
                       "The last cut slot is not a stabilization position for still-varying modules.")
        else:
            score = "p90_p10_gap"
            st.caption("At least 5 stable modules. Ranked by P90 − P10 of stabilization positions "
                       "among these modules (at least 5 slots). Still-varying modules are counted separately.")
        st.caption(f"{len(ranked)} matches out of {len(summary)} scenario/week combinations. "
                   "Select a row to show its plot below. Longer cut sequences can produce larger gaps. "
                   "No averaging across scenarios or weeks.")
        if ranked.empty:
            st.info("No combinations meet the criteria at the selected tolerance. Use the sliders below.")
            return
        columns = ["scenario", "week", "valid_cuts", "n_stable", "n_still_varying", "n_insufficient",
                   score, "earliest_stable_cut", "latest_stable_cut", "earliest_module", "latest_module"]
        display = ranked[columns].rename(columns={"scenario": "Scenario", "week": "Week",
            "valid_cuts": "Valid cuts", "n_stable": "Stable", "n_still_varying": "Still varying",
            "n_insufficient": "Insufficient data", score: "Gap (cut slots)",
            "earliest_stable_cut": "Earliest stabilization", "latest_stable_cut": "Latest stabilization",
            "earliest_module": "Earliest module (ID)", "latest_module": "Latest module (ID)"})
        key = f"stability_combinations_{context_key}_{mixed}"
        try:
            st.dataframe(display, hide_index=True, width="stretch", height=350, key=key,
                selection_mode="single-row", on_select=lambda: select_ranked_combination(ranked, key))
        except ImportError:
            # Some managed Windows installations block the PyArrow DLL.
            show_table(display)
            def select_fallback():
                index = st.session_state[key + "_fallback"]
                if index is not None:
                    row = ranked.iloc[index]
                    st.session_state["stability_scenario"] = int(row.scenario)
                    st.session_state["stability_week"] = int(row.week)
            st.selectbox("Show combination", list(range(len(ranked))), index=None,
                format_func=lambda i: f"Scenario {int(ranked.iloc[i].scenario)} · week {int(ranked.iloc[i].week)}",
                key=key + "_fallback", on_change=select_fallback)


def scatter_figure(points, title):
    """Mark still-varying modules at their observed endpoint, not as stabilized."""
    figure = go.Figure()
    known = points.loc[points.reg_level.notna()]
    observed = known.loc[known.status.eq("stable")]
    hover = ["module_name", "module_id", "valid_cuts", "last_cut_id", "capacity"]
    figure.add_trace(go.Scatter(x=observed.stabilization_cut_id.tolist(), y=observed.reg_level.tolist(),
        mode="markers", name="Observed stabilization", showlegend=True,
        customdata=observed[hover].to_numpy().tolist(),
        marker=dict(size=12, color=observed.capacity.tolist(), coloraxis="coloraxis", opacity=.85,
                    line=dict(color="#333", width=.9)),
        hovertemplate="%{customdata[0]} (ID %{customdata[1]})<br>Degree of regulation: %{y:.4g}"
                      "<br>Observed stabilization from cut slot %{x}"
                      "<br>Valid cuts: %{customdata[2]} · last cut slot: %{customdata[3]}"
                      "<br>Reservoir capacity: %{customdata[4]:.6g} Mm³<extra></extra>"))
    varying = known.loc[known.status.eq("still_varying")]
    figure.add_trace(go.Scatter(x=varying.last_cut_id.tolist(), y=varying.reg_level.tolist(),
        mode="markers", name="Still varying", showlegend=True,
        marker=dict(size=11, color=varying.capacity.tolist(), coloraxis="coloraxis", symbol="x"),
        customdata=varying[hover].to_numpy().tolist(),
        hovertemplate="%{customdata[0]} (ID %{customdata[1]})<br>Degree of regulation: %{y:.4g}"
                      "<br>Still varying"
                      "<br>Valid cuts: %{customdata[2]} · last cut slot: %{customdata[3]}"
                      "<br>Reservoir capacity: %{customdata[4]:.6g} Mm³"
                      "<br>Shown at last observed cut slot: %{x}"
                      "<br>This is not a stabilization position<extra></extra>"))
    xlabel = "Cut slot"
    # Scale to both observed stabilizations and still-varying endpoints.
    endpoints = known.loc[known.status.eq("still_varying"), "last_cut_id"]
    visible_x = observed.stabilization_cut_id.dropna().tolist() + endpoints.dropna().tolist()
    rightmost = max(visible_x, default=2.0)
    padding = max(1.0, 0.08 * (rightmost - 1))
    figure.update_xaxes(title_text=xlabel, title_standoff=14,
                       range=[1, rightmost + padding], autorange=False)
    # Give markers near zero a little room without a large negative axis region.
    visible_y = pd.concat([observed.reg_level, varying.reg_level])
    low = min(0., float(visible_y.min())) if len(visible_y) else 0.
    high = max(0., float(visible_y.max())) if len(visible_y) else 1.
    span = high - low if high > low else 1.
    figure.update_yaxes(title_text="Degree of regulation", title_standoff=14,
                       range=[low - .025 * span, high + .08 * span], autorange=False)
    figure.update_layout(title=dict(text=title, x=0, xref="paper", y=.98,
                                    yanchor="top", font=dict(size=18)),
                         template="plotly_white", height=650, hovermode="closest",
                         font=dict(size=14, color="#263238"),
                         legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom",
                                     font=dict(size=13)),
                         coloraxis=dict(colorscale="Viridis", cmin=0, cmax=max(1., float(points.capacity.max())),
                             colorbar=dict(title=dict(text="Reservoir capacity (Mm³)", side="top"), orientation="h",
                                           x=.5, xanchor="center", y=-.22, yanchor="top",
                                           len=.65, thickness=14, tickfont=dict(size=12))),
                         margin=dict(l=75, r=30, t=100, b=155))
    axis_font = dict(tickfont=dict(size=13, color="#263238"),
                     title_font=dict(size=15, color="#263238"))
    figure.update_xaxes(**axis_font)
    figure.update_yaxes(**axis_font)
    return figure


def dimension_slider(label, size, key):
    if st.session_state.get(key, 1) > size:
        st.session_state[key] = 1
    if size == 1:
        st.caption(f"{label}: 1")
        return 1
    return st.slider(label, 1, size, key=key)


def main():
    st.set_page_config(page_title="FanSi · Stabilization", layout="wide")
    st.title("How early do cut coefficients stabilize?")
    st.caption("Explore individual combinations or relative stabilization by module. "
               "FanSi stores one cut per Benders iteration for each scenario and week.")
    with st.sidebar.expander("Files and export", expanded=True):
        cut = st.text_input("Cut file", str(DATA_DIR / "SOVNWaterValue.h5"))
        module_file = st.text_input("Optional module file (CSV)", "",
            help="Columns: module_id and reg_level. An existing module_categories_reg_level.csv can be used.")
        output_root = st.text_input("Output folder", str(BASE / "outputs/cut_stabilization_explorer"))
        if st.button("Regenerate analysis", key="regenerate_stabilization"):
            st.session_state["stabilization_revision"] = st.session_state.get("stabilization_revision", 0) + 1
    minimum = st.sidebar.number_input("Minimum valid cut count", min_value=0, value=0, step=1)
    tolerance_pct = st.number_input("Tolerance (%)", min_value=.01, max_value=100.,
        value=.1, step=.01, format="%.2f", key="stability_tolerance_pct",
        help="0.10 means 0.1% of the normalization scale S. Lower values require a flatter ending.")
    tolerance = tolerance_pct / 100
    try:
        source, basic_stamp = input_file(cut)
        stamp = (*basic_stamp, file_sha256(source))
        module_path = input_file(module_file)[0] if module_file.strip() else ""
        module_hash = file_sha256(module_path) if module_path else None
        revision = (st.session_state.get("stabilization_revision", 0), file_sha256(__file__))
        with st.spinner("Calculating stability and scores from HDF5. The first calculation may take a while …"):
            table, summary, scores, meta, output = generate_analysis(source, stamp, tolerance,
                module_path, module_hash, str((BASE / Path(output_root).expanduser()).resolve()), revision, minimum=minimum)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Unable to calculate the analysis: {error}")
        return
    with st.expander("Information and output files"):
        st.write(f"Results saved to {output}")
        st.write("No other project Python files or precomputed CSV are required. A new HDF5 file, changed file contents "
                 "or a changed tolerance trigger a new analysis. Module properties are joined by physical module_id. "
                 "Without reg_level, results remain available in the tables but points have no y-coordinate.")
        st.write("The FanSi format must provide CutValues with axes [cut slot, constant/module, scenario, week] and "
                 "Info/Module with ModuleNumber, ModuleName and MaxReservoir. Coefficient entry i+1 belongs to Info row i. "
                 "Dimensions are read from the file; other export schemas are not inferred.")
        st.markdown(analysis_methods(minimum))
    if meta["cutdim_mismatch_scenario_weeks"]:
        st.warning(f"CutDim differs from valid cut rows in {meta['cutdim_mismatch_scenario_weeks']} "
                   "scenario/week combinations. The all-zero-row filter is used.")
    st.caption(f"{len(summary):,} SFPs (unique scenario/week pairs) · {len(table):,} cases included.")
    if table.empty:
        if minimum and meta["analyzed_modules"]:
            st.info("No SFPs meet the minimum valid cut count. Empty result files have been saved.")
            return
        st.info("No modules have non-zero coefficients in valid cuts. Empty result files have been saved.")
        return
    _, entries, scenarios, weeks = meta["shape"]
    st.caption(f"{table.module_id.nunique()} analyzed modules · {scenarios} scenarios · {weeks} weeks. "
               f"{entries - 1 - table.module_id.nunique()} modules with only zero coefficients are excluded.")
    if table.reg_level.isna().all():
        st.info("Add a module file with module_id and reg_level to display scatter points. "
                "Calculations, rankings and tables work without the module file.")
    context = (source, stamp, module_hash)
    cases_tab, overview_tab = st.tabs(["Scenario and week", "Relative stabilization by module"])
    with cases_tab:
        show_case_analysis(table, summary, context, meta, scenarios, weeks, tolerance_pct)
    with overview_tab:
        show_relative_overview(scores, context, tolerance)
        categories = category_relative_scores(table, scores)
        if not categories.empty:
            st.subheader("Category averages")
            st.caption("All modules with known regulation, regardless of the capacity filter. Each module has equal weight.")
            show_table(categories.round(2).rename(columns={
                "category": "Category", "module_count": "Modules", "mean_relative_score": "Mean score (%)",
                "mean_stable_position": "Mean position, stable only (%)", "varying_percent": "Still varying (%)"}))


def show_case_analysis(table, summary, context, meta, scenarios, weeks, tolerance_pct):
    tolerance = tolerance_pct / 100
    combination_picker(summary, str((context, tolerance, meta["minimum_valid_cuts"])))
    left, middle = st.columns(2)
    with left:
        scenario = dimension_slider("Scenario", scenarios, "stability_scenario")
    with middle:
        week = dimension_slider("Week", weeks, "stability_week")
    scope = f"Scenario {scenario} · week {week}"
    if not ((summary.scenario == scenario) & (summary.week == week)).any():
        st.info(f"{scope} is below the minimum valid cut count. Select another scenario or week.")
        return
    points = case_points(table, tolerance, scenario, week)
    st.caption(f"Re-evaluated from raw coefficients at {tolerance_pct:g}%. "
               "Previous CSV results are unchanged. The threshold is max(tolerance × S, numerical tolerance).")
    st.info("Each point represents one module in the selected scenario and week. Cases are not averaged. "
            "Color indicates reservoir capacity in Mm³ "
            "from Info/Module, using the same scale for all point groups. Hover shows capacity and stability status. "
            "Crosses indicate continued variation without observed stabilization and are placed at the last valid "
            "cut slot. Circles indicate observed stabilization. Cases with insufficient data appear only in the tables.")
    counts = points.status.value_counts()
    st.caption(f"Observed stabilization: {counts.get('stable', 0)} · Still varying: "
               f"{counts.get('still_varying', 0)} · Insufficient data: {counts.get('insufficient_data', 0)}")
    missing = points.loc[points.reg_level.isna(), "module_name"].tolist()
    if missing:
        st.warning("Missing degree of regulation; shown only in the table: " + ", ".join(missing))
    st.plotly_chart(scatter_figure(points, f"{scope} · tolerance {100*tolerance:g} %"),
                    config=CONFIG, width="stretch", key="stabilization_scatter")
    st.caption("Allowed absolute deviation from the final median and maximum allowed adjacent change (raw coefficient units). "
               "The actual range can be up to twice the median-deviation threshold.")
    show_table(points[["module_name", "module_id", "absolute_tolerance"]].rename(
        columns={"module_name": "Module", "module_id": "ID", "absolute_tolerance": "Allowed deviation (±)"}))
    with st.expander("Plot data", expanded=False):
        details = points[["module_name", "module_id", "reg_level", "capacity", "status",
                          "stabilization_cut_id", "last_cut_id", "valid_cuts", "absolute_tolerance"]].copy()
        details["status"] = details.status.map({"stable": "Observed stabilization",
            "still_varying": "Still varying", "insufficient_data": "Insufficient data"})
        show_table(details.rename(columns={"module_name": "Module", "module_id": "ID", "reg_level": "Degree of regulation",
            "capacity": "Reservoir capacity (Mm³)", "status": "Status", "stabilization_cut_id": "Stabilization position",
            "last_cut_id": "Last valid cut slot", "valid_cuts": "Valid cuts", "absolute_tolerance": "Allowed deviation (±)"}))
    with st.expander("How stabilization is calculated"):
        st.write("Status and stabilization position are calculated from raw data at the selected tolerance, using the existing "
                 "method, module baseline and numerical floor. "
                 "The stabilization position is the start of the earliest contiguous ending where all "
                 "coefficients lie within the threshold of the final median and all adjacent changes are within "
                 "the same threshold. Cut 1 is excluded. The analysis tolerance is not FanSi MAXDIFF.")
        st.write(f"The ending must contain at least max({meta['minimum_observations']}, "
                 f"ceil({meta['tail_fraction']} × number of analyzed cuts)) observations. "
                 "A single final point is therefore not sufficient.")
        st.write("All selected modules are retained regardless of stability status. Sequence lengths vary: no observed "
                 "stabilization before the export ended does not mean that the module will never stabilize. "
                 "Stable coefficients also do not establish optimization convergence.")
        st.caption("The method below uses the tolerance selected above. "
                   "Results are calculated from the selected HDF5 file.")
        st.markdown(analysis_methods(meta["minimum_valid_cuts"]))


if __name__ == "__main__":
    main()
