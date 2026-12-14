"""Explore stored FanSi coefficients, module comparisons and instability results.

Run: python -m streamlit run benders_cut_explorer.py --server.port 8505
Supervisor-confirmed export convention: raw constant = -beta, raw coefficients = -pi.

Standalone: install streamlit, plotly, h5py, numpy and pandas. Choose a FanSi
HDF5 file containing CutValues and Info/Module in the supported schema. All
stability results, CSV and metadata are generated directly from that file.
An optional module CSV can supply module_id, reg_level, area and max_flow.
"""

from pathlib import Path
import importlib
import json
import sys
import warnings
import hashlib
import re
import colorsys
import io
import zipfile
from dataclasses import dataclass, asdict, replace
from datetime import datetime, timezone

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
        raise ValueError(f"Expected one unambiguous dataset among {candidates}; found {found}")
    return found[0]


def check_index(index, size, name):
    if not isinstance(index, (int, np.integer)) or not 0 <= index < size:
        raise ValueError(f"Invalid {name}: {index}; expected index 0–{size - 1}")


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


@st.cache_data(show_spinner=False, max_entries=64)
def read_cuts(path, stamp, scenario, week):
    notes = []
    with h5py.File(path, "r") as handle:
        dataset = handle[find_dataset(handle, CUT_PATHS)]
        slots, entries, scenarios, weeks = cut_dimensions(dataset)
        check_index(scenario, scenarios, "scenario")
        check_index(week, weeks, "week")
        cuts, numbers, mask = filter_cuts(dataset[:, :, scenario, week])
        if "/Cut/CutDim" in handle:
            d = handle["/Cut/CutDim"]
            if d.shape != (1, scenarios, weeks):
                notes.append("CutDim has an unexpected shape; all-zero row filtering is used without a CutDim cross-check.")
            else:
                count = d[0, scenario, week]
                if not np.isfinite(count) or count != int(count) or not 0 <= count <= slots:
                    notes.append("CutDim contains an invalid count; all-zero row filtering is used.")
                elif not np.array_equal(mask, np.arange(slots) < count):
                    notes.append(f"MISMATCH: CutDim={int(count)}, while all-zero row filtering retains cut slots {numbers.tolist()}. "
                                 "The analysis uses all-zero row filtering; resolve this mismatch before mathematical interpretation.")
    return cuts, numbers, notes


def coefficient_statistics(cuts, modules):
    rows = []
    for module in modules:
        values = cuts[:, module + 1]
        rows.append({"module_index": module, "Antall kutt": len(values),
                     "Standardavvik (ddof=0)": float(np.std(values)) if len(values) else np.nan,
                     "Variasjonsbredde": float(np.ptp(values)) if len(values) else np.nan})
    return pd.DataFrame(rows)


def label(info, module):
    row = info.iloc[module]
    return f"{row['name']} (ID {row.module_id})"


def show_table(table):
    # Read-only HTML avoids PyArrow, blocked by Application Control on this PC.
    # pandas escapes cell contents; Streamlit sanitizes the HTML.
    display = table.rename(columns={"Antall kutt": "Number of cuts",
        "Standardavvik (ddof=0)": "Standard deviation (ddof=0)", "Variasjonsbredde": "Range"})
    st.html(display.to_html(index=False, border=0))


def coefficient_plot(cuts, numbers, info, modules, unit):
    figure = go.Figure()
    value_label = ("Normalized cut coefficient value"
                   if unit == "raw coefficient / CSV scale (dimensionless)"
                   else "Cut coefficient value")
    for module in modules:
        figure.add_trace(go.Scatter(x=numbers.tolist(), y=cuts[:, module + 1].tolist(), mode="lines+markers",
            meta={"module_index": int(module)},
            name=label(info, module), customdata=[repr(float(v)) for v in cuts[:, module + 1]],
            hovertemplate=f"Iteration %{{x}}<br>{value_label}: %{{customdata}}<extra>%{{fullData.name}}</extra>"))
    figure.update_layout(template="plotly_white", xaxis={"title": "Iteration number", "dtick": 1},
                         yaxis_title=value_label, legend={"orientation": "h", "y": -0.2}, height=450)
    return figure


@dataclass(frozen=True)
class ReportSettings:
    width: int = 1000
    height: int = 500
    font_size: int = 16
    line_width: float = 2.5
    marker_size: float = 6.
    show_first: bool = True
    show_analysis: bool = False
    show_legend: bool = True


def report_controls():
    if not st.sidebar.toggle("Report Mode", value=False, key="report_mode"):
        return None
    with st.sidebar.expander("Report figure settings", expanded=True):
        width = st.number_input("Figure width (px)", 600, 2400, 1000, 50, key="report_width")
        height = st.number_input("Figure height (px)", 350, 1800, 500, 50, key="report_height")
        font = st.number_input("Font size (px)", 10, 32, 16, key="report_font",
                               help="Ticks and legend; axis titles use four extra pixels.")
        line = st.number_input("Line width (px)", .5, 6., 2.5, .5, key="report_line")
        marker = st.number_input("Marker size (px)", 0., 14., 6., 1., key="report_marker")
        first = st.checkbox("Show first cut", True, key="report_first")
        analysis = st.checkbox("Show final window, median and tolerance limits", False,
            key="report_analysis", help="Analysis overlays in the ranked-case plot. Analysis itself is unchanged.")
        legend = st.checkbox("Show legend", True, key="report_legend")
        st.caption("Display settings only. Exports use the same figure as the preview.")
    return ReportSettings(width, height, font, line, marker, first, analysis, legend)


def apply_report_typography(figure, font_size, grid=True):
    """Common publication typography for sequence and statistical figures."""
    figure.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                         font=dict(family="Arial, sans-serif", size=font_size, color="#222"))
    axis = dict(title_font=dict(size=font_size+4), tickfont=dict(size=font_size),
                title_standoff=12, gridcolor="#E6E6E6", gridwidth=1, showgrid=grid,
                zeroline=False, automargin=True, ticks="outside", tickcolor="#777",
                linecolor="#999", showline=True)
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)


def format_report_figure(figure, settings):
    """Format a copy; never modify source arrays, statistics or the interactive figure."""
    result = go.Figure(figure)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
              "#56B4E9", "#332288", "#882255", "#44AA99", "#666666"]
    identities = [trace.meta.get("module_index", i) if isinstance(trace.meta, dict) else i
                  for i, trace in enumerate(result.data)]
    # Assign colours within this figure: every single-module plot starts with blue.
    # Sorting keeps the colours unchanged when the same selection is reordered.
    ranks = {identity: rank for rank, identity in enumerate(sorted(set(identities)))}
    for extra in range(max(0, len(ranks) - len(colors))):
        rgb = colorsys.hls_to_rgb((extra * .61803398875) % 1, .42, .7)
        colors.append("#" + "".join(f"{round(channel * 255):02x}" for channel in rgb))
    for trace, identity in zip(result.data, identities):
        color = colors[ranks[identity]]
        trace.update(line=dict(width=settings.line_width, color=color, dash="solid"),
                     marker=dict(size=settings.marker_size, color=color),
                     showlegend=settings.show_legend)
        if not settings.show_first:
            # Hide stored iteration 1 only; retain gaps and all original iteration numbers.
            keep = np.asarray(trace.x) != 1
            for field in ("x", "y", "customdata"):
                values = getattr(trace, field, None)
                if values is not None:
                    setattr(trace, field, np.asarray(values)[keep].tolist())
    if not settings.show_analysis:
        result.layout.shapes = ()
        result.layout.annotations = ()
    else:
        for annotation in result.layout.annotations:
            annotation.update(text="Final-window median", font=dict(size=settings.font_size, color="#333"),
                              x=1, xanchor="right", xshift=-6)
    # Reserve enough space for wrapped legend rows, including module names and IDs.
    longest = max((len(trace.name or "") for trace in result.data), default=0)
    entry_width = min(settings.width - 125, max(210, longest * settings.font_size * .58 + 60))
    columns = max(1, int((settings.width - 125) // entry_width))
    rows = int(np.ceil(len(result.data) / columns)) if settings.show_legend else 0
    bottom = 70 + rows * (settings.font_size + 10)
    result.update_layout(template="plotly_white", width=settings.width, height=settings.height,
        autosize=False, title=None, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=settings.font_size, color="#222"),
        margin=dict(l=100, r=25, t=20, b=bottom), showlegend=settings.show_legend, dragmode=False,
        legend=dict(orientation="h", x=0, xanchor="left", y=-65 / max(80, settings.height-20-bottom),
                    yanchor="top", font=dict(size=settings.font_size), entrywidth=entry_width,
                    entrywidthmode="pixels", bgcolor="white", borderwidth=0,
                    itemclick=False, itemdoubleclick=False))
    xs = [float(x) for trace in result.data for x in trace.x]
    span = max(xs)-min(xs) if xs else 1
    target = max(1., span / max(2, settings.width // 100))
    magnitude = 10 ** np.floor(np.log10(target))
    step = next(value*magnitude for value in (1, 2, 5, 10) if value*magnitude >= target)
    last = int(max(xs, default=1))
    s = max(1, int(step))
    ticks = sorted({1, *range(s, last + 1, s)})
    result.update_xaxes(title_text="Iteration", tickmode="array",
                        tickvals=ticks, tickformat="d",
                        range=[0.5, last + 0.5],
                        autorange=False, fixedrange=True)
    normalized = "Normalized" in (figure.layout.yaxis.title.text or "")
    result.update_yaxes(title_text="Normalized cut coefficient" if normalized else "Cut coefficient (kEUR/Mm³)", fixedrange=True)
    if settings.show_analysis and result.layout.shapes:
        # Plotly can place a tolerance line exactly on the plot boundary. Include
        # reference lines in the visible range with padding, without changing data.
        ys = [float(y) for trace in result.data for y in trace.y if np.isfinite(y)]
        ys += [float(y) for shape in result.layout.shapes if shape.yref == "y"
               for y in (shape.y0, shape.y1) if y is not None and np.isfinite(y)]
        if ys:
            low, high = min(ys), max(ys)
            padding = .06 * max(high-low, abs(high)*.01, 1e-6)
            result.update_yaxes(range=[low-padding, high+padding], autorange=False)
    apply_report_typography(result, settings.font_size)
    return result


def report_filename(info, modules, scenario, week, kind):
    identifiers = "_".join(f"{info.iloc[m]['name']}-ID{int(info.iloc[m].module_id)}" for m in modules)
    identifiers = re.sub(r"[^\w-]+", "_", identifiers).strip("_")
    if len(identifiers) > 130:
        identifiers = identifiers[:110] + "_" + hashlib.sha256(identifiers.encode()).hexdigest()[:10]
    return f"{kind}_{identifiers}_scenario{scenario}_week{week}"


@st.cache_data(show_spinner=False, max_entries=12)
def export_report_figure(figure_json, file_format):
    """Export exactly the formatted preview, with a threefold raster resolution."""
    import plotly.io as pio
    figure = pio.from_json(figure_json)
    return figure.to_image(format=file_format, width=figure.layout.width, height=figure.layout.height,
                           scale=3 if file_format == "png" else 1)


def show_coefficient_figure(figure, key, report=None, filename="cut_coefficients"):
    if report is None:
        st.plotly_chart(figure, config=CONFIG, key=key)
        return
    formatted = format_report_figure(figure, report)
    st.plotly_chart(formatted, theme=None, width=report.width, height=report.height,
                    config={"displayModeBar": False, "responsive": False, "scrollZoom": False}, key=key)
    if formatted.layout.margin.b > report.height * .45:
        st.info("For a clearer report figure, increase height, select fewer modules or hide the legend.")
    show_report_downloads(formatted, key, filename)


def show_report_downloads(formatted, key, filename):
    """Shared lazy PDF/SVG/PNG downloads, invalidated by any change to the figure."""
    with st.expander("Export report figure"):
        # A changed selection or setting invalidates prepared downloads immediately.
        figure_json = formatted.to_json()
        signature = hashlib.sha256((filename + figure_json).encode()).hexdigest()
        state_key = f"report_exports_{key}"
        if st.session_state.get(state_key, {}).get("signature") != signature:
            st.session_state[state_key] = {"signature": signature, "files": {}}
        if st.button("Prepare PDF, SVG and PNG", key=f"prepare_{key}"):
            try:
                with st.spinner("Rendering report files with Kaleido..."):
                    files = {ext: export_report_figure(figure_json, ext) for ext in ("pdf", "svg", "png")}
                st.session_state[state_key]["files"] = files
            except Exception as error:
                # Missing browser, blocked DLLs and Kaleido failures must not stop analysis.
                st.error(f"Static export failed: {error}")
                st.write("Install Kaleido in the Python environment running this app. "
                         "Kaleido also needs Chrome or Chromium.")
                st.code("python -m pip install kaleido\nplotly_get_chrome", language="shell")
                st.write("If Chrome is already installed but not detected, set BROWSER_PATH to its executable. "
                         "You can continue using the explorer without static exports.")
        files = st.session_state[state_key]["files"]
        for column, ext, mime in zip(st.columns(3), ("pdf", "svg", "png"),
                                    ("application/pdf", "image/svg+xml", "image/png")):
            column.download_button(f"Download {ext.upper()}", files.get(ext, b""),
                file_name=f"{filename}.{ext}", mime=mime, disabled=ext not in files,
                key=f"download_{key}_{ext}")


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
        raise ValueError("Expected finite coefficients and increasing, unique cut numbers")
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
        raise ValueError("Normalization scale must be finite and positive")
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


ANALYSIS_VERSION = "standalone-stability-1"
TOLERANCES = (.01, .05, .10)
STABILITY_METHODS = """# Stability analysis of stored FanSi cuts

CutValues axes are [cut slot, constant/module, scenario, week]. Info/Module row i
maps to coefficient entry i+1. This export schema is required; dimension sizes
are read from the file. Each cut slot corresponds to one Benders iteration per scenario and week.
The stored constant is -beta and the stored coefficient is -pi.
Coefficients are in kEUR/Mm³ (objective in kEUR, water balance in Mm³).
Stabilization does not prove optimization convergence.

Only entirely empty cut rows (all entries exactly zero) are removed. CutDim is
used for cross-checking, not to remove individual zero coefficients. NaN/inf
stops the analysis. Modules that are zero in every valid cut throughout the file
are excluded and listed in metadata. Cut 1 is included in this exclusion check.

Stability metrics exclude cut slot 1. The module baseline is the median absolute
nonzero coefficient in valid cut slots >=2, across scenarios/weeks.
The floor is max(100*1e-6, 0.001*median(positive module baselines), machine epsilon).
S = max(median(abs(sequence excluding cut 1)), module baseline, floor).
Numerical tolerance = 1e-6 + 1e-6*S. Absolute limit = max(tolerance*S, numerical tolerance).
Analysis tolerances are 1, 5 and 10 percent; they are not FanSi MAXDIFF.

The final window has max(5, ceil(0.25*N)) observations, where N is the number of
valid cuts excluding cut slot 1. The reference is the final-window median.
The stabilization position starts the earliest contiguous suffix of at least
this length in which all deviations from the reference and all adjacent changes
are within the absolute limit. The jump into this suffix is not included.
Gaps in storage are not bridged. A short or noncontiguous final window gives
insufficient_data. Otherwise, status is stable or still_varying.

end_relative_range = final-window range/S.
end_relative_max_change = largest absolute adjacent change in the final window/S.
end_residual_score = max(largest adjacent change, largest deviation from final median)/S.
Insufficient data returns NaN, not zero. No observed stabilization does not prove
that the optimization will never converge.

The CSV is generated directly from the selected HDF5 file. Metadata records the
source hash (SHA256), dimensions, settings and excluded modules. Previous analyses
are not overwritten. Optional module properties are joined by physical module_id
only and do not affect stability calculations. Without a module file, category,
degree of regulation and river system are unknown.
Categories from reg_level: 1 for R<=0.2, 2 for 0.2<R<=1, 3 for R>1.
"""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@st.cache_data(show_spinner=False, max_entries=2)
def analyze_hdf5(cut_file, stamp, revision=0):
    """Same criterion as the previous analysis, reading at most one module at a time.

    stamp includes the content hash, so changing even a same-size file invalidates
    cached results. revision lets the user explicitly force a fresh calculation.
    """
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
                        scales[module], floor, TOLERANCES, .25, 5, settings)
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
        normalization_floor=floor, settings=asdict(settings), tolerances=list(TOLERANCES),
        tail_fraction=.25, minimum_observations=5, analyzed_modules=int(relevant.sum()),
        excluded_module_ids=info.loc[~relevant, "module_id"].astype(int).tolist(),
        cutdim_mismatch_scenario_weeks=mismatch,
        generated_utc=datetime.now(timezone.utc).isoformat())
    return table, metadata


@st.cache_data(show_spinner=False, max_entries=2)
def generate_stability_exports(cut_file, stamp, output_root, revision=0):
    table, metadata = analyze_hdf5(cut_file, stamp, revision)
    folder = Path(output_root) / (Path(cut_file).stem + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    folder.mkdir(parents=True, exist_ok=False)
    table.to_csv(folder / "coefficient_stability_all.csv", index=False, encoding="utf-8-sig")
    (folder / "METHODS.md").write_text(STABILITY_METHODS, encoding="utf-8")
    (folder / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return table, metadata, str(folder)


def read_module_attributes(path, info):
    """Optional user-supplied CSV; never assume this project's rivers or module IDs."""
    columns = ["module_id", "reg_level", "area", "category", "max_flow"]
    if not path:
        return pd.DataFrame(columns=columns)
    source = (BASE / Path(path).expanduser()).resolve()
    table = pd.read_csv(source, encoding="utf-8-sig")
    require_columns(table, ["module_id"], str(source))
    validate_ids(table, "module_id", str(source), len(table))
    if not set(table.module_id).issubset(set(info.module_id)):
        raise ValueError("The module file contains IDs absent from the selected HDF5 file.")
    if "module_index" in table:
        expected = table.module_id.map(info.set_index("module_id").module_index)
        if not table.module_index.eq(expected).all():
            raise ValueError("The module file module_index does not match the ID mapping in HDF5.")
    for column in ("reg_level", "max_flow", "category"):
        table[column] = pd.to_numeric(table[column], errors="raise") if column in table else np.nan
        if np.isinf(table[column]).any():
            raise ValueError(f"Infinite value in {column} in the module file.")
    if not table.category.dropna().isin([1, 2, 3]).all():
        raise ValueError("Category must be 1, 2 or 3 (or empty).")
    missing = table.category.isna() & table.reg_level.notna()
    table.loc[missing, "category"] = np.select(
        [table.loc[missing, "reg_level"].le(.2), table.loc[missing, "reg_level"].le(1)], [1, 2], default=3)
    if "area" not in table:
        table["area"] = np.nan
    return table[columns]


CATEGORY_LABELS = {0: "All categories", 1: "Category 1: R ≤ 0.2",
                   2: "Category 2: 0.2 < R ≤ 1", 3: "Category 3: R > 1"}
RANKINGS = {
    "Highest end_residual_score": ["end_residual_score"],
    "Highest end_relative_range": ["end_relative_range"],
    "Highest end_relative_max_change": ["end_relative_max_change"],
    "Most valid cuts": ["valid_cuts"],
    "Latest stabilization": ["fraction_cuts_used", "observed_cuts_used"],
}
DISPLAY_COLUMNS = ["module_name", "module_id", "area", "reg_level", "category", "scenario", "week",
                   "valid_cuts", "status", "end_residual_score", "end_relative_range", "end_relative_max_change"]
def filter_results(table, tolerance=.05, status="still_varying", minimum=20, category=0,
                   area=None, module=None, scenario=None, week=None, ranking="Highest end_residual_score"):
    mask = table.relative_tolerance.eq(tolerance) & table.valid_cuts.ge(minimum)
    for column, value in [("status", status), ("category", category or None), ("area", area),
                          ("module_id", module), ("scenario", scenario), ("week", week)]:
        if value is not None:
            mask &= table[column].eq(value)
    selected = table.loc[mask]
    if ranking == "Latest stabilization":
        selected = selected.loc[selected.status.eq("stable")]
    columns = RANKINGS[ranking]
    return selected.sort_values([*columns, "module_id", "scenario", "week"],
                                ascending=[False] * len(columns) + [True] * 3,
                                kind="stable", na_position="last").reset_index(drop=True)


def cut_ids(value):
    values = json.loads(value)
    if not isinstance(values, list) or any(type(v) is not int or v < 2 for v in values):
        raise ValueError("Invalid cut slots in CSV; expected increasing integers starting at cut 2.")
    if any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("Cut slots in CSV must be unique and increasing.")
    return values


def validate_case(row, cuts, numbers):
    """Check exported slot lists against the displayed raw slice, not a new criterion."""
    if int(row.valid_cuts) != len(numbers) or cut_ids(row.analyzed_cut_ids) != numbers[numbers >= 2].tolist():
        raise ValueError("CSV and HDF5 have different valid cuts for this case. Select analysis from the same simulation.")
    tail = cut_ids(row.end_window_cut_ids)
    analyzed = numbers[numbers >= 2].tolist()
    if len(tail) != int(row.end_window_observations) or (tail and tail != analyzed[-len(tail):]):
        raise ValueError("The CSV final window does not match the last observed cut slots.")
    if tail:
        actual = np.median(cuts[np.isin(numbers, tail), int(row.module_index) + 1])
        if not np.isclose(actual, row.end_reference_median, rtol=1e-10, atol=1e-10):
            raise ValueError("The CSV final median does not match the raw HDF5 values.")
    return tail


def instability_plot(row, cuts, numbers, info, unit, show_analysis=True):
    tail = validate_case(row, cuts, numbers)
    figure = coefficient_plot(cuts, numbers, info, [int(row.module_index)], unit)
    if tail and show_analysis:
        # Shade each contiguous group; gaps must not look like observed cuts.
        groups = np.split(np.asarray(tail), np.flatnonzero(np.diff(tail) != 1) + 1)
        for group in groups:
            figure.add_vrect(x0=int(group[0]) - .4, x1=int(group[-1]) + .4,
                             fillcolor="orange", opacity=.15, line_width=0, layer="below")
        median, limit = float(row.end_reference_median), float(row.absolute_tolerance)
        figure.add_hline(y=median, line_color="darkorange", annotation_text="Final-window median (CSV)")
        for bound in [median - limit, median + limit]:
            figure.add_hline(y=bound, line_dash="dot", line_color="gray")
    figure.update_layout(title=f"{row.module_name} (ID {int(row.module_id)}) · Scenario {int(row.scenario)}, week {int(row.week)}")
    return figure


def comparison_rows(table, tolerance, scenario, week, category):
    mask = table.relative_tolerance.eq(tolerance) & table.scenario.eq(scenario) & table.week.eq(week)
    if category:
        mask &= table.category.eq(category)
    return table.loc[mask].sort_values("module_id")


def comparison_plot(rows, cuts, numbers, info, unit, normalized=False):
    plotted = cuts.copy()
    for row in rows.itertuples(index=False):
        validate_case(row, cuts, numbers)
        if normalized:
            plotted[:, int(row.module_index) + 1] /= float(row.normalization_denominator)
    return coefficient_plot(plotted, numbers, info, rows.module_index.astype(int).tolist(),
                            "raw coefficient / CSV scale (dimensionless)" if normalized else unit)


def show_ranked_table(display):
    """Use the full page width, with readable numbers and horizontal overflow."""
    labels = {"module_name": "Module name", "module_id": "Module ID", "area": "River system",
              "reg_level": "Degree of regulation", "category": "Category", "scenario": "Scenario",
              "week": "Week", "valid_cuts": "Valid cuts", "status": "Status"}
    table_html = display.rename(columns=labels).to_html(
        index=False, border=0, escape=True, na_rep="—", float_format=lambda value: f"{value:.4g}")
    st.html("""
        <style>
        .instability-ranking { width:100%; overflow-x:auto; }
        .instability-ranking table {
            width:100%; min-width:1200px; border-collapse:collapse;
            font-family:inherit; font-size:0.95rem;
        }
        .instability-ranking th, .instability-ranking td {
            padding:12px 14px; border-bottom:1px solid rgba(128,128,128,.22);
            text-align:right; vertical-align:middle;
        }
        .instability-ranking th {
            white-space:normal; overflow-wrap:anywhere; max-width:150px;
            background:rgba(128,128,128,.12); font-weight:600;
        }
        .instability-ranking td { white-space:nowrap; font-variant-numeric:tabular-nums; }
        .instability-ranking tr:nth-child(even) td { background:rgba(128,128,128,.05); }
        .instability-ranking tbody tr:hover td { background:rgba(128,128,128,.13); }
        .instability-ranking th:nth-child(2), .instability-ranking td:nth-child(2),
        .instability-ranking th:nth-child(4), .instability-ranking td:nth-child(4),
        .instability-ranking th:nth-child(10), .instability-ranking td:nth-child(10) { text-align:left; }
        </style>
        <div class="instability-ranking">""" + table_html + "</div>", width="stretch")


def render_instability(cut_file, cut_stamp, info, unit, information=None, attributes=None, report=None):
    if information is None:
        information = st.popover("About stability analysis", icon="ℹ️")
    with st.expander("Analysis and export"):
        output_root = st.text_input("Output folder", str(BASE / "outputs/benders_cut_explorer"))
        if st.button("Regenerate stability analysis", key="regenerate_stability"):
            st.session_state["analysis_revision"] = st.session_state.get("analysis_revision", 0) + 1
    try:
        with st.spinner("Calculating stability from the selected HDF5 file and saving CSV. This may take a moment ..."):
            table, metadata, output = generate_stability_exports(cut_file, cut_stamp,
                str((BASE / Path(output_root).expanduser()).resolve()), st.session_state.get("analysis_revision", 0))
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Cannot calculate or save the stability analysis: {error}")
        return
    if metadata["cutdim_mismatch_scenario_weeks"]:
        st.warning(f"CutDim differs from valid cut rows in {metadata['cutdim_mismatch_scenario_weeks']} "
                   "scenario/week combinations. All-zero row filtering is used.")
    with information:
        st.write(f"Results saved to: {output}")
        st.write(f"{metadata['analyzed_modules']} modules analyzed; "
                 f"{len(metadata['excluded_module_ids'])} modules with only zero coefficients excluded.")
    if table.empty:
        st.info("No modules with nonzero coefficients in valid cuts. Empty CSV and metadata have been saved.")
        return
    if attributes is None:
        attributes = read_module_attributes("", info)
    table = table.merge(attributes, on="module_id", how="left", validate="many_to_one")
    methods = STABILITY_METHODS
    with information:
        st.markdown("### Stability analysis")
        st.write("Status and final windows are calculated from the selected HDF5 file and saved as CSV. still_varying does not prove failure of optimization convergence; "
                 "the last few points may be flat. Each cut slot corresponds to a Benders iteration.")
        st.write("Select a ranked case below the table to open its plot. Numbers are displayed with four significant digits; "
                 "the CSV download retains full precision.")
        st.write("When analysis overlays are enabled, orange regions show observed cut slots in the CSV final window. "
                 "Dotted lines show the final median ± absolute_tolerance from CSV. Cut 1 is displayed.")
        st.write("Category comparison shows all analyzed modules in the selected category, regardless of status and "
                 "the minimum cut count in the results list. Optional normalization is raw coefficient / the sequence's "
                 "normalization_denominator from CSV; no centering or sign change.")
        if methods:
            st.markdown("### Analysis methods")
            st.markdown(methods)
    first, second, third = st.columns(3)
    category = first.selectbox("Degree-of-regulation category", list(CATEGORY_LABELS), format_func=CATEGORY_LABELS.get)
    tolerance = second.selectbox("Analysis tolerance (not MAXDIFF)", [.01, .05, .10], index=1,
                                 format_func=lambda value: f"{100 * value:g} %")
    status = third.selectbox("Stability status", ["still_varying", "stable", "insufficient_data", "All"])
    minimum = first.number_input("Minimum valid cut count", min_value=0, value=20, step=1)
    rankings = list(RANKINGS) if status == "stable" else list(RANKINGS)[:-1]
    ranking = second.selectbox("Rank by", rankings)
    count = third.selectbox("Displayed rows", [20, 50, 100])
    with st.expander("Optional filters"):
        area = st.selectbox("River system", [None, *sorted(table.area.dropna().unique())], format_func=lambda v: v or "All")
        names = table.drop_duplicates("module_id").set_index("module_id").module_name
        module = st.selectbox("Filter module", [None, *sorted(names.index)],
                              format_func=lambda v: "All" if v is None else f"{names[v]} (ID {v})")
        scenario = st.selectbox("Filter scenario", [None, *range(1, info.attrs['cut_shape'][2] + 1)],
                                format_func=lambda v: "All" if v is None else str(v))
        week = st.selectbox("Filter week", [None, *range(1, info.attrs['cut_shape'][3] + 1)],
                            format_func=lambda v: "All" if v is None else str(v))
    selected = filter_results(table, tolerance, None if status == "All" else status, minimum,
                              category, area, module, scenario, week, ranking)
    unique_modules = st.toggle("Show each module at most once", value=False, key="instability_unique_modules",
                               help="Keeps the highest-ranked match per module ID after applying all filters.")
    combination_count = len(selected)
    if unique_modules:
        selected = selected.drop_duplicates("module_id", keep="first").reset_index(drop=True)
        st.write(f"**{len(selected):,} modules** from {combination_count:,} matches · "
                 f"showing the top {min(count, len(selected))}, with one case per module.")
    else:
        st.write(f"**{len(selected):,} matches** · showing the top {min(count, len(selected))}.")
    st.download_button("Download all filtered matches as CSV", selected.to_csv(index=False).encode("utf-8-sig"),
                       "filtered_cut_instability.csv", "text/csv", key="instability_download")
    row = None
    if selected.empty:
        st.info("No matches. Try another category/status or a lower minimum cut count.")
    else:
        top = selected.head(count)
        display = top[DISPLAY_COLUMNS].copy()
        display["category"] = display.category.map(lambda value: str(int(value)) if pd.notna(value) else "Missing")
        display.insert(0, "Rank", np.arange(1, len(display) + 1))
        show_ranked_table(display)
        # The option is the stable case identity, not a stale positional row number
        # after a filter/rank change. The formatted label includes its current rank.
        identities = [(int(r.module_id), int(r.scenario), int(r.week)) for r in top.itertuples()]
        labels = {identity: f"{i + 1}. {top.iloc[i].module_name} · ID {identity[0]} · scenario {identity[1]} · week {identity[2]}"
                  for i, identity in enumerate(identities)}
        chosen = st.selectbox("Open ranked case", identities, format_func=labels.get)
        row = top.iloc[identities.index(chosen)]
        category_text = str(int(row.category)) if pd.notna(row.category) else "missing"
        with information:
            st.markdown("### Selected ranked case")
            st.write(f"**{row.module_name} · scenario {int(row.scenario)}, week {int(row.week)}** · "
                     f"R={row.reg_level:g}, category {category_text} · {int(row.valid_cuts)} cuts · {row.status} · "
                     f"end_relative_range={row.end_relative_range:.4g}")
        show_analysis = (report.show_analysis if report is not None else
                         st.toggle("Show median, tolerance limits and final window", value=True,
                                   key="instability_show_analysis"))
        try:
            cuts, numbers, warnings = read_cuts(cut_file, cut_stamp, int(row.scenario) - 1, int(row.week) - 1)
            for warning in warnings:
                st.warning(warning)
            show_coefficient_figure(instability_plot(row, cuts, numbers, info, unit, show_analysis=show_analysis),
                "instability_case", report, report_filename(info, [int(row.module_index)],
                    int(row.scenario), int(row.week), "ranked_cut_coefficients"))
        except (OSError, ValueError, KeyError, TypeError) as error:
            st.warning(f"Cannot display selected case: {error}")
    st.subheader("Compare a category for the same scenario and week")
    # Start at the ranked case; users can override scenario/week without retyping IDs.
    cs, cw, cc = st.columns(3)
    compare_s = cs.selectbox("Scenario for category comparison", range(1, info.attrs['cut_shape'][2] + 1),
                             index=int(row.scenario) - 1 if row is not None else 0)
    compare_w = cw.selectbox("Week for category comparison", range(1, info.attrs['cut_shape'][3] + 1),
                             index=int(row.week) - 1 if row is not None else 0)
    compare_c = cc.selectbox("Category for comparison", list(CATEGORY_LABELS), index=category, format_func=CATEGORY_LABELS.get)
    normalized = st.checkbox("Normalize comparison curves using normalization_denominator from CSV")
    rows = comparison_rows(table, tolerance, compare_s, compare_w, compare_c)
    if rows.empty:
        st.info("No analyzed modules in this comparison selection.")
    else:
        try:
            cuts, numbers, warnings = read_cuts(cut_file, cut_stamp, compare_s - 1, compare_w - 1)
            for warning in warnings:
                st.warning(warning)
            show_coefficient_figure(comparison_plot(rows, cuts, numbers, info, unit, normalized),
                "instability_comparison", report, report_filename(info, rows.module_index.astype(int).tolist(),
                    compare_s, compare_w, "normalized_comparison" if normalized else "category_comparison"))
        except (OSError, ValueError, KeyError, TypeError) as error:
            st.warning(f"Cannot display category comparison: {error}")


STAT_POPULATIONS = {"all_assessable": "All assessable cases", "still_varying": "Still-varying cases only"}
STAT_METRICS = {"end_residual_score": "Residual score",
                "end_relative_max_change": "Maximum relative step change",
                "end_relative_reference_deviation": "Maximum relative median deviation"}
STAT_MAGNITUDES = {"residual_median": "Median residual score", "residual_p90": "P90 residual score",
                   "residual_max": "Maximum residual score", "step_median": "Median maximum relative step change",
                   "step_p90": "P90 maximum relative step change", "step_max": "Maximum relative step change"}
STAT_COLORS = {1: "#0072B2", 2: "#D55E00", 3: "#009E73", -1: "#777777"}
STAT_CASE_KEY = ["module_id", "scenario", "week"]
STAT_COUNTS = ["distinct_modules", "assessable_cases", "stable_cases", "still_varying_cases",
               "still_varying_percent", "insufficient_cases", "metric_cases", "residual_valid_values", "step_valid_values"]
STAT_METHODS = """Descriptive statistical overview
A case is a unique physical module ID / scenario / week at one analysis tolerance.
The minimum valid-cut filter uses valid_cuts, including stored cut 1 if valid.
The underlying stability metrics still exclude cut 1 and are never recalculated here.
Globally zero modules excluded by the existing analyzer remain excluded.
Percent still varying = 100 * still_varying / (stable + still_varying).
Insufficient-data cases are counted separately and excluded from this denominator.
A zero denominator returns NaN, not zero. Distinct modules counts all filtered cases,
including insufficient cases. All-assessable and still-varying-only metric summaries
are separate populations; frequency counts always use the full assessable denominator.
Median and P90 use finite observations and linear quantile interpolation. Valid metric
counts are exported. No scenario weighting or probability model is introduced.
Missing module characteristics are unknown; capacity comes from Info/Module and
other characteristics from the optional module CSV, joined on physical module_id.
Existing category assignments are retained, including an Unknown group.
Boxplots use Q1/Q3 at 25/75 percent (linear interpolation), median, and whiskers at
the most extreme observed values within 1.5 IQR of Q1/Q3. Values beyond are outliers.
Hiding outlier markers does not change quartiles, whiskers, axis range or tables.
All box statistics use the original finite values, including zeros, regardless of
axis selection. Logarithmic axes are used only for strictly positive distributions.
If any zeros occur, the complete figure stays linear with an explicit explanation
and zero counts; no observations are dropped and no pseudocount is added.
NaN metric values are counted as missing, not zero.
CSV scores always remain dimensionless ratios; still_varying_percent is in percent.
Percentage display multiplies score values by 100 in display copies only.
Sensitivity uses the intersection of cases assessable at all three tolerances;
all other filters are identical. Missing or insufficient cases are reported separately.
Results are descriptive. Cases are not assumed statistically independent for
inference. No binding cuts, causal relationships, inaccurate water values or global
Benders convergence failures are identified by this analysis.
"""


@dataclass(frozen=True)
class StatisticalFilters:
    minimum: int = 20
    tolerance: float = .05
    category: int = 0  # 0: all; -1: unknown
    modules: tuple = ()  # Empty selections mean all.
    scenarios: tuple = ()
    weeks: tuple = ()


def category_number(value):
    return int(value) if pd.notna(value) else -1


def category_name(value):
    return f"Category {int(value)}" if pd.notna(value) else "Unknown"


def prepare_statistical_data(table, info, attributes):
    """Join metadata once by physical ID; keep the original three tolerance rows."""
    if table.empty:
        return pd.DataFrame(columns=[*STAT_CASE_KEY, "relative_tolerance", "module_index", "module_name",
            "valid_cuts", "status", "category", "capacity", "area", "reg_level", "max_flow", *STAT_METRICS])
    if table.duplicated([*STAT_CASE_KEY, "relative_tolerance"]).any():
        raise ValueError("Duplicate module/scenario/week/tolerance cases in the complete analysis.")
    if not table.status.isin(["stable", "still_varying", "insufficient_data"]).all():
        raise ValueError("Unknown stability status in the complete analysis.")
    return (table.merge(info[["module_id", "capacity"]], on="module_id", how="left", validate="many_to_one")
            .merge(attributes, on="module_id", how="left", validate="many_to_one"))


def select_statistical_cases(data, filters, all_tolerances=False):
    mask = data.valid_cuts.ge(filters.minimum)
    if not all_tolerances:
        mask &= data.relative_tolerance.eq(filters.tolerance)
    if filters.category:
        mask &= data.category.isna() if filters.category == -1 else data.category.eq(filters.category)
    for column, values in (("module_id", filters.modules), ("scenario", filters.scenarios), ("week", filters.weeks)):
        if values:
            mask &= data[column].isin(values)
    return data.loc[mask].copy()


def statistical_population(cases, population):
    if population not in STAT_POPULATIONS:
        raise ValueError("Unknown statistical population")
    statuses = ["stable", "still_varying"] if population == "all_assessable" else ["still_varying"]
    return cases.loc[cases.status.isin(statuses)].copy()


def summarize_statistical_cases(cases, group_by, population):
    """Counts use all filtered cases; descriptive metrics use the named population."""
    if cases.duplicated(STAT_CASE_KEY).any():
        raise ValueError("Select one tolerance before aggregating cases.")
    identity = ["category", "category_label"] if group_by == "category" else [
        "module_id", "module_name", "area", "category", "category_label", "capacity", "reg_level", "max_flow"]
    records = []
    for _, group in cases.groupby(group_by, dropna=False, sort=True):
        stable = int(group.status.eq("stable").sum())
        varying = int(group.status.eq("still_varying").sum())
        selected = statistical_population(group, population)
        row = {key: group.iloc[0][key] for key in identity if key != "category_label"}
        row.update(category_label=category_name(group.iloc[0].category), metric_population=population,
            distinct_modules=group.module_id.nunique(), assessable_cases=stable+varying,
            stable_cases=stable, still_varying_cases=varying,
            still_varying_percent=100*varying/(stable+varying) if stable+varying else np.nan,
            insufficient_cases=int(group.status.eq("insufficient_data").sum()), metric_cases=len(selected))
        for column, prefix in (("end_residual_score", "residual"), ("end_relative_max_change", "step")):
            values = selected[column].dropna()
            if not np.isfinite(values).all() or values.lt(0).any():
                raise ValueError(f"Invalid nonnegative variation metric: {column}")
            row.update({f"{prefix}_valid_values": len(values), f"{prefix}_median": values.median(),
                        f"{prefix}_p90": values.quantile(.9), f"{prefix}_max": values.max()})
        records.append(row)
    return pd.DataFrame(records, columns=[*identity, "metric_population", *STAT_COUNTS, *STAT_MAGNITUDES])


def tolerance_sensitivity(all_tolerances):
    """Compare classifications of exactly the same cases at 1%, 5% and 10%."""
    data = all_tolerances.loc[all_tolerances.relative_tolerance.isin(TOLERANCES)].copy()
    if data.duplicated([*STAT_CASE_KEY, "relative_tolerance"]).any():
        raise ValueError("Duplicate cases in tolerance comparison")
    grouped = data.groupby(STAT_CASE_KEY)
    coverage = grouped.relative_tolerance.nunique()
    assessable = data.assign(assessable=data.status.isin(["stable", "still_varying"]))
    all_assessable = assessable.groupby(STAT_CASE_KEY).assessable.all()
    keys = coverage.index[(coverage == len(TOLERANCES)) & all_assessable]
    common = data.loc[pd.MultiIndex.from_frame(data[STAT_CASE_KEY]).isin(keys)]
    records = []
    # Keep categories with zero assessable cases visible as NaN, never as 0%.
    categories = sorted(data.category.dropna().unique().tolist())
    if data.category.isna().any():
        categories.append(np.nan)
    for tolerance in TOLERANCES:
        for category in categories:
            mask = common.category.isna() if pd.isna(category) else common.category.eq(category)
            group = common.loc[mask & common.relative_tolerance.eq(tolerance)]
            stable, varying = int(group.status.eq("stable").sum()), int(group.status.eq("still_varying").sum())
            records.append(dict(relative_tolerance=tolerance, category=category, category_label=category_name(category),
                assessable_cases=stable+varying, stable_cases=stable, still_varying_cases=varying,
                still_varying_percent=100*varying/(stable+varying) if stable+varying else np.nan))
    return pd.DataFrame(records, columns=["relative_tolerance", "category", "category_label", "assessable_cases",
        "stable_cases", "still_varying_cases", "still_varying_percent"]), {
            "candidate_cases": len(coverage), "common_assessable_cases": len(keys),
            "excluded_cases": len(coverage)-len(keys),
            "cases_missing_tolerances": int((coverage < len(TOLERANCES)).sum()),
            "cases_with_insufficient_data": int(data.loc[data.status.eq("insufficient_data"), STAT_CASE_KEY].drop_duplicates().shape[0])}


def rank_statistical_modules(summary, metric):
    if metric not in ["still_varying_percent", *STAT_MAGNITUDES]:
        raise ValueError("Unknown module ranking metric")
    return summary.sort_values([metric, "assessable_cases", "module_id"], ascending=[False, False, True],
                               na_position="last", kind="stable").reset_index(drop=True)


def rank_statistical_cases(cases, population, metric):
    if metric not in STAT_METRICS:
        raise ValueError("Unknown case ranking metric")
    columns = ["module_name", "module_id", "scenario", "week", "valid_cuts", "category", "capacity",
               "reg_level", *STAT_METRICS, "status", "relative_tolerance"]
    return statistical_population(cases, population).sort_values(
        [metric, *STAT_CASE_KEY], ascending=[False, True, True, True], na_position="last", kind="stable")[columns].reset_index(drop=True)


@dataclass(frozen=True)
class StatisticalFigureSettings:
    report: bool = False
    width: int = 1000
    height: int = 0  # Automatic height per figure type.
    font_size: int = 16
    legend: bool = True
    grid: bool = True
    outliers: bool = True
    counts: bool = False
    percentage: bool = False
    logarithmic: bool = False


def style_statistical_figure(figure, settings, kind="category", module_count=0):
    height = settings.height or (max(500, 180 + 32*module_count) if kind == "module" else 600)
    left = 290 if kind == "module" else 105
    figure.update_layout(template="plotly_white", width=settings.width, height=height,
        autosize=False, margin=dict(l=left, r=65, t=25 if settings.report else 65, b=125),
        showlegend=settings.legend, bargap=.3, bargroupgap=.1, boxgap=.4,
        legend=dict(orientation="h", y=-.23, x=0, xanchor="left", yanchor="top",
                    font=dict(size=settings.font_size), itemclick=False, itemdoubleclick=False),
        dragmode=False if settings.report else "zoom")
    if settings.report:
        figure.update_layout(title=None)
    apply_report_typography(figure, settings.font_size, settings.grid)
    figure.update_xaxes(fixedrange=settings.report)
    figure.update_yaxes(fixedrange=settings.report)
    # Gridlines only on the numeric axis of bar/box plots.
    if kind == "module":
        figure.update_yaxes(showgrid=False)
    else:
        figure.update_xaxes(showgrid=False)
    return figure


def category_frequency_figure(summary, settings):
    figure = go.Figure(go.Bar(x=summary.category_label.tolist(), y=summary.still_varying_percent.tolist(),
        marker_color=[STAT_COLORS[category_number(v)] for v in summary.category], showlegend=False,
        customdata=summary[["still_varying_cases", "assessable_cases", "insufficient_cases"]].to_numpy().tolist(),
        text=[f"{int(row.still_varying_cases):,} / {int(row.assessable_cases):,}" if row.assessable_cases else "No assessable cases"
              for row in summary.itertuples()] if settings.counts else None,
        textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>Still varying: %{y:.3g}%<br>Still varying / assessable: %{customdata[0]} / %{customdata[1]}"
                      "<br>Insufficient: %{customdata[2]}<extra></extra>"))
    figure.update_layout(title="Frequency of continued variation", yaxis_title="Still-varying cases (%)",
                         xaxis_title="Reservoir category")
    maximum = summary.still_varying_percent.max()
    figure.update_yaxes(range=[0, max(1., float(maximum)*(1.25 if settings.counts else 1.1))
                              if pd.notna(maximum) else 1.])
    return style_statistical_figure(figure, settings)


def variation_box_figure(cases, population, metric, settings):
    """Explicit linear quartiles and 1.5-IQR whiskers; no sampling or extreme clipping."""
    selected = statistical_population(cases, population)
    figure, summaries, limits = go.Figure(), [], []
    factor = 100 if settings.percentage else 1
    zero_count = int(selected[metric].eq(0).sum())
    # A true log axis cannot show zero. Keep the entire distribution and use a
    # declared linear fallback instead of changing the statistical population.
    use_log = settings.logarithmic and zero_count == 0 and selected[metric].notna().any()
    tick_labels = []
    for position, (category, group) in enumerate(selected.groupby("category", dropna=False, sort=True)):
        values = group[metric].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid values in {metric}")
        zeros = int((values == 0).sum())
        name = category_name(category)
        count_label = f"{name}<br>n = {len(values):,}"
        if settings.logarithmic and zero_count:
            count_label += f"; zeros = {zeros:,}"
        tick_labels.append(count_label)
        record = dict(category=category, category_label=name, metric=metric, metric_population=population,
            cases=len(group), valid_values=len(values), missing_values=len(group)-len(values), zero_values=zeros,
            plotted_values=len(values), box_population="all_finite",
            q1=np.nan, median=np.nan, q3=np.nan, lower_whisker=np.nan, upper_whisker=np.nan,
            minimum=np.nan, maximum=np.nan, outlier_count=0)
        if len(values):
            q1, median, q3 = np.quantile(values, [.25, .5, .75], method="linear")
            iqr = q3-q1
            low = values[values >= q1-1.5*iqr].min()
            high = values[values <= q3+1.5*iqr].max()
            outliers = values[(values < low) | (values > high)]
            record.update(q1=q1, median=median, q3=q3, lower_whisker=low, upper_whisker=high,
                          minimum=values.min(), maximum=values.max(), outlier_count=len(outliers))
            color = STAT_COLORS[category_number(category)]
            figure.add_trace(go.Box(x=[position], q1=[q1*factor], median=[median*factor], q3=[q3*factor],
                lowerfence=[low*factor], upperfence=[high*factor], name=name, boxpoints=False,
                width=.5, line=dict(color=color, width=2), fillcolor=color, opacity=.65, showlegend=False))
            # Plotly uses the box outline colour for its median. Overlay an opaque
            # black line of the same width, drawn last so points cannot obscure it.
            if settings.outliers and len(outliers):
                figure.add_trace(go.Scatter(x=[position]*len(outliers), y=(outliers*factor).tolist(),
                    mode="markers", marker=dict(size=6, color=color, opacity=.9,
                                                line=dict(color=color, width=.5)), showlegend=False,
                    name=f"{name} outliers", hovertemplate="%{y:.5g}<extra>%{fullData.name}</extra>"))
            figure.add_trace(go.Scatter(x=[position-.25, position+.25], y=[median*factor]*2,
                mode="lines", line=dict(color="black", width=3.5), showlegend=False,
                cliponaxis=False, name=f"{name} median",
                hovertemplate="Median: %{y:.5g}<extra>%{fullData.name}</extra>"))
            limits.extend([values.min()*factor, values.max()*factor])
        else:
            figure.add_trace(go.Scatter(x=[position], y=[None], showlegend=False, mode="markers"))
        summaries.append(record)
    label_text = STAT_METRICS[metric] + (" (%)" if settings.percentage else " (ratio)")
    if metric == "end_residual_score" and not settings.percentage:
        label_text = "Residual score, r"
    figure.update_layout(title=f"{STAT_METRICS[metric]} · {STAT_POPULATIONS[population]}",
                         xaxis_title="Reservoir category", yaxis_title=label_text,
                         meta=dict(requested_scale="log" if settings.logarithmic else "linear",
                                   actual_scale="log" if use_log else "linear", zero_values=zero_count))
    figure.update_xaxes(type="linear", tickmode="array", tickvals=list(range(len(tick_labels))),
                        ticktext=tick_labels, range=[-.5, max(.5, len(tick_labels)-.5)])
    figure.update_yaxes(type="log" if use_log else "linear", range=[0, 1])
    if limits:
        low, high = min(limits), max(limits)
        if use_log:
            low, high = np.log10(low), np.log10(high)
        padding = max((high-low)*.08, .1 if use_log else max(abs(high)*.05, .001))
        figure.update_yaxes(range=[low-padding if use_log else 0, high+padding],
                            exponentformat="power" if use_log else "B")
    if use_log and metric == "end_residual_score" and not settings.percentage:
        figure.update_yaxes(
            tickmode="array", tickvals=[.05, .1, .2, .5, 1, 2, 4],
            ticktext=["0.05", "0.1", "0.2", "0.5", "1", "2", "4"],
            minor=dict(ticks="", showgrid=False), minorloglabels="none",
        )
    return style_statistical_figure(figure, settings, "box"), pd.DataFrame(summaries)


def module_statistic_figure(summary, metric, top_n, settings):
    ranked = rank_statistical_modules(summary, metric).dropna(subset=[metric]).head(top_n)
    figure = go.Figure()
    labels = [f"{r.module_name} (ID {int(r.module_id)})" for r in ranked.itertuples()]
    factor = 100 if settings.percentage and metric != "still_varying_percent" else 1
    for category, group in ranked.groupby("category", dropna=False, sort=True):
        figure.add_trace(go.Bar(x=(group[metric]*factor).tolist(),
            y=[f"{r.module_name} (ID {int(r.module_id)})" for r in group.itertuples()], orientation="h",
            name=category_name(category), marker_color=STAT_COLORS[category_number(category)],
            customdata=group[["still_varying_cases", "assessable_cases", "metric_cases"]].to_numpy().tolist(),
            text=[f"n={int(r.assessable_cases if metric == 'still_varying_percent' else r.metric_cases):,}"
                  for r in group.itertuples()] if settings.counts else None,
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y}<br>Value: %{x:.5g}<br>Still varying / assessable: %{customdata[0]} / %{customdata[1]}"
                          "<br>Metric population: %{customdata[2]}<extra>%{fullData.name}</extra>"))
    frequency = metric == "still_varying_percent"
    axis = "Still-varying cases (%)" if frequency else STAT_MAGNITUDES[metric] + (" (%)" if settings.percentage else " (ratio)")
    figure.update_layout(title="Frequency of continued variation" if frequency else STAT_MAGNITUDES[metric],
        xaxis_title=axis, yaxis_title=None, yaxis=dict(categoryorder="array", categoryarray=labels, autorange="reversed"))
    maximum = float((ranked[metric]*factor).max()) if len(ranked) else 0
    figure.update_xaxes(range=[0, max(maximum * (1.25 if settings.counts else 1.08), 1e-6)])
    return style_statistical_figure(figure, settings, "module", len(ranked))


def sensitivity_figure(summary, settings):
    figure = go.Figure()
    for tolerance, color in zip(TOLERANCES, ["#0072B2", "#D55E00", "#009E73"]):
        group = summary.loc[summary.relative_tolerance.eq(tolerance)]
        figure.add_trace(go.Bar(name=f"{100*tolerance:g}% tolerance", x=group.category_label.tolist(),
            y=group.still_varying_percent.tolist(), marker_color=color,
            customdata=group[["still_varying_cases", "assessable_cases"]].to_numpy().tolist(),
            text=[f"{int(r.still_varying_cases):,}/{int(r.assessable_cases):,}" for r in group.itertuples()]
                 if settings.counts else None, textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>Still varying: %{y:.3g}%<br>Cases: %{customdata[0]} / %{customdata[1]}<extra>%{fullData.name}</extra>"))
    figure.update_layout(title="Sensitivity to analytical tolerance", barmode="group",
                         xaxis_title="Reservoir category", yaxis_title="Still-varying cases (%)")
    maximum = summary.still_varying_percent.max()
    figure.update_yaxes(range=[0, max(1., float(maximum)*(1.3 if settings.counts else 1.1))
                              if pd.notna(maximum) else 1.])
    return style_statistical_figure(figure, settings)


def statistical_zip(tables, metadata):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, table in tables.items():
            archive.writestr(name + ".csv", table.to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("analysis_settings.json", json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False))
        archive.writestr("METHODS.txt", STAT_METHODS + "\n" + STABILITY_METHODS)
    return buffer.getvalue()


def statistical_table(table, key, filename, percentage=False):
    """Round the displayed copy only. Downloaded scores remain full-precision ratios."""
    display = table.copy()
    metric_columns = [column for column in [*STAT_METRICS, *STAT_MAGNITUDES] if column in display]
    if percentage:
        display[metric_columns] = display[metric_columns]*100
    labels = {**STAT_METRICS, **STAT_MAGNITUDES}
    display = display.rename(columns={column: labels.get(column, column.replace("_", " ").title()) +
        ((" (%)" if percentage else " (ratio)") if column in metric_columns else "") for column in display})
    st.html('<div style="overflow:auto;max-height:450px">' + display.to_html(index=False, border=0,
        escape=True, na_rep="—", float_format=lambda v: f"{v:.4g}") + '</div>')
    st.download_button("Download table as CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       filename + ".csv", "text/csv", key=key)


def show_statistical_figure(figure, key, filename, settings):
    st.plotly_chart(figure, theme=None, width=settings.width if settings.report else "stretch",
        height=figure.layout.height, config={"displayModeBar": False, "responsive": False} if settings.report else CONFIG, key=key)
    show_report_downloads(figure, key, filename)


def statistical_figure_controls():
    report = st.toggle("Statistical Report Mode", key="stats_report_mode")
    with st.expander("Statistical figure settings"):
        a, b, c = st.columns(3)
        width = a.number_input("Statistical figure width (px)", 600, 2400, 1000, 50, key="stats_width")
        height = b.number_input("Height (px; 0 = automatic)", 0, 2400, 0, 50, key="stats_height")
        font = c.number_input("Statistical font size (px)", 10, 32, 16, key="stats_font")
        legend = a.checkbox("Show statistical legends", True, key="stats_legend")
        grid = b.checkbox("Show gridlines", True, key="stats_grid")
        counts = c.checkbox("Annotate case counts", False, key="stats_counts",
            help="Category bars: still-varying / assessable. Module frequency bars: n assessable; magnitude bars: n in the selected metric population.")
        outliers = a.checkbox("Show outlier markers", True, key="stats_outliers",
                              help="Hiding markers does not remove observations or rescale the axis.")
        percentage = b.checkbox("Display variation scores as percentages", False, key="stats_percentage")
        logarithmic = c.checkbox("Logarithmic boxplot y-axis", False, key="stats_log",
            help="Available for strictly positive values. Distributions containing zeros stay linear so all observations and box statistics are retained.")
    return StatisticalFigureSettings(report, width, height, font, legend, grid, outliers, counts, percentage, logarithmic)


def reservoir_characteristic_figure(summary, attribute, settings):
    """Plot existing module percentages; log axes never transform the analysis data."""
    labels = {"capacity": "Reservoir capacity (Mm³)", "reg_level": "Degree of regulation"}
    xlabel = labels[attribute]
    valid_x = np.isfinite(summary[attribute]) & summary[attribute].gt(0)
    valid_y = np.isfinite(summary.still_varying_percent)
    visible = summary.loc[valid_x & valid_y]
    omitted = summary.loc[~(valid_x & valid_y), ["module_id", "module_name"]].copy()
    omitted["reason"] = [
        "; ".join(reason for condition, reason in (
            (not valid_x.loc[i], f"{xlabel} is missing, non-finite or non-positive"),
            (not valid_y.loc[i], "No assessable cases")) if condition)
        for i in omitted.index
    ]
    figure = go.Figure()
    for category, group in visible.groupby("category", dropna=False, sort=True):
        figure.add_trace(go.Scatter(
            x=group[attribute].tolist(), y=group.still_varying_percent.tolist(), mode="markers",
            name=category_name(category),
            marker=dict(size=13, color=STAT_COLORS[category_number(category)], opacity=.9,
                        line=dict(color="#333", width=.9)),
            customdata=group[["module_name", "module_id", "capacity", "reg_level",
                              "still_varying_cases", "assessable_cases", "insufficient_cases"]].to_numpy().tolist(),
            hovertemplate="%{customdata[0]} (ID %{customdata[1]})"
                "<br>Reservoir capacity: %{customdata[2]:.6g} Mm³"
                "<br>Degree of regulation: %{customdata[3]:.4g}"
                "<br>Still-varying cases: %{y:.2f}%"
                "<br>Still varying / assessable: %{customdata[4]} / %{customdata[5]}"
                "<br>Insufficient-data cases: %{customdata[6]}<extra></extra>",
        ))
    figure.update_layout(xaxis_title=xlabel, yaxis_title="Still-varying cases (%)")
    # Match the outlined markers and generous height of the stabilization scatter.
    style_statistical_figure(figure, replace(settings, height=settings.height or 650), "scatter")
    figure.update_layout(title=None,
        legend=dict(orientation="v", x=.98, y=.98, xanchor="right", yanchor="top",
                    borderwidth=0, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=90, r=35, t=25, b=125))
    figure.update_xaxes(type="log", showgrid=settings.grid, gridcolor="#F0F0F0",
                        minor=dict(showgrid=False), minorloglabels="none")
    # Use the full summary for both ranges, even if missing x-values differ.
    maximum = summary.loc[valid_y, "still_varying_percent"].max()
    upper = min(100., max(1., float(maximum)*1.15)) if pd.notna(maximum) else 1.
    figure.update_yaxes(type="linear", range=[-.025*upper, 1.025*upper], rangemode="normal")
    return figure, omitted


def render_reservoir_characteristics(overview):
    st.subheader("Reservoir Characteristics")
    st.caption("Uses the filters, tolerance and figure settings from Statistical Overview. "
               "Each point is one module; hover to see its name, ID and case counts.")
    if overview is None:
        st.info("Module statistics are unavailable. Check Statistical Overview for details.")
        return
    summary, settings, prefix = overview
    with st.expander("Info"):
        st.write("Still-varying percentage = 100 × still-varying cases / assessable cases, "
                 "using the existing module statistics. Insufficient-data cases are excluded from this denominator. "
                 "Both plots use logarithmic x-axes and the same y-axis range. Non-positive or missing "
                 "attributes cannot be plotted on a log axis; these modules remain in the statistics. "
                 "Degree of regulation and categories come from the optional module CSV.")
    if summary.empty:
        st.info("No modules match the Statistical Overview filters.")
        return
    for attribute in ("capacity", "reg_level"):
        figure, omitted = reservoir_characteristic_figure(summary, attribute, settings)
        if len(omitted):
            with st.expander(f"Modules not shown for {figure.layout.xaxis.title.text}: {len(omitted)}"):
                show_table(omitted)
        if not figure.data:
            st.info(f"No modules with positive {figure.layout.xaxis.title.text.lower()} and assessable cases. "
                    "Check the optional module CSV and the overview filters.")
            continue
        show_statistical_figure(figure, "stats_reservoir_"+attribute, prefix+"_reservoir_"+attribute, settings)


def render_statistical_overview(cut_file, stamp, info, attributes, unit, module_source=None):
    st.subheader("Statistical Overview")
    with st.expander("Definitions and interpretation"):
        st.text(STAT_METHODS)
    try:
        complete, source_meta = analyze_hdf5(cut_file, stamp, st.session_state.get("analysis_revision", 0))
        data = prepare_statistical_data(complete, info, attributes)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Cannot prepare statistical overview: {error}")
        return
    a, b, c = st.columns(3)
    minimum = a.number_input("Overview minimum valid cuts", min_value=0, value=20, step=1, key="stats_minimum")
    tolerance = b.selectbox("Overview analysis tolerance", TOLERANCES, index=1,
                            format_func=lambda v: f"{100*v:g}%", key="stats_tolerance")
    categories = {**CATEGORY_LABELS, -1: "Unknown category"}
    category = c.selectbox("Overview reservoir category", list(categories), format_func=categories.get, key="stats_category")
    names = info.set_index("module_id")['name'].to_dict()
    modules = a.multiselect("Overview modules", sorted(data.module_id.unique()),
        format_func=lambda v: f"{names[v]} (ID {v})", placeholder="All modules", key="stats_modules",
        help="Leave empty to include all analyzed modules.")
    scenarios = b.multiselect("Overview scenarios", range(1, info.attrs['cut_shape'][2]+1),
        placeholder="All scenarios", help="Empty selection means all scenarios.", key="stats_scenarios")
    weeks = c.multiselect("Overview weeks", range(1, info.attrs['cut_shape'][3]+1),
        placeholder="All weeks", help="Empty selection means all weeks.", key="stats_weeks")
    filters = StatisticalFilters(minimum, tolerance, category, tuple(map(int, modules)),
                                 tuple(map(int, scenarios)), tuple(map(int, weeks)))
    cases = select_statistical_cases(data, filters)
    minimum_excluded = len(select_statistical_cases(data, replace(filters, minimum=0))) - len(cases)
    all_tolerances = select_statistical_cases(data, filters, all_tolerances=True)
    population = st.selectbox("Population for variation statistics", list(STAT_POPULATIONS),
                              format_func=STAT_POPULATIONS.get, key="stats_population")
    settings = statistical_figure_controls()
    assessed = statistical_population(cases, "all_assessable")
    st.write(f"**{len(assessed):,} assessable cases**: {int(assessed.status.eq('stable').sum()):,} stable and "
             f"{int(assessed.status.eq('still_varying').sum()):,} still varying. "
             f"**{int(cases.status.eq('insufficient_data').sum()):,} insufficient-data cases excluded** from percentages.")
    st.caption(f"Tolerance {100*tolerance:g}% · minimum {minimum} valid cuts · {categories[category]} · "
        f"{cases.module_id.nunique()} modules, {cases.scenario.nunique()} scenarios, {cases.week.nunique()} weeks represented. "
        f"{minimum_excluded:,} cases excluded by the minimum-cut filter. "
        "One case = module–scenario–week. These filters also apply to Reservoir Characteristics; "
        "they are independent of the coefficient and instability tabs.")
    if data.category.isna().any():
        st.info("Missing reservoir attributes remain unknown. Add the optional module CSV to supply categories, "
                "degree of regulation, area and maximum discharge.")
    st.caption(f"Variation statistics: {STAT_POPULATIONS[population]}. Frequency percentages always use all assessable cases. "
               "CSV scores are ratios; percentage display changes only tables and figures.")
    category_tables = {p: summarize_statistical_cases(cases, "category", p) for p in STAT_POPULATIONS}
    module_tables = {p: summarize_statistical_cases(cases, "module_id", p) for p in STAT_POPULATIONS}
    sensitivity, sensitivity_meta = tolerance_sensitivity(all_tolerances)
    filter_token = hashlib.sha256(json.dumps(asdict(filters), sort_keys=True).encode()).hexdigest()[:8]
    prefix = f"statistics_tol{100*tolerance:g}_min{minimum}_{population}_{filter_token}"
    st.markdown("#### Reservoir categories")
    statistical_table(category_tables[population], "stats_category_csv", prefix+"_categories", settings.percentage)
    if len(cases):
        show_statistical_figure(category_frequency_figure(category_tables["all_assessable"], settings),
            "stats_category_plot", prefix+"_frequency", settings)
    else:
        st.info("No cases match these filters. Lower the minimum valid cuts or broaden the selection.")
    st.markdown("#### Distribution of remaining variation")
    box_tables = []
    for metric in ("end_residual_score", "end_relative_max_change"):
        if len(statistical_population(cases, population)):
            figure, box_table = variation_box_figure(cases, population, metric, settings)
            if settings.logarithmic and figure.layout.meta["zero_values"]:
                st.warning(f"{STAT_METRICS[metric]} contains {figure.layout.meta['zero_values']:,} zero values. "
                           "This figure remains linear because zero cannot be displayed on a logarithmic axis. "
                           "All observations, quartiles, medians, whiskers and outliers are retained; no values are replaced.")
            box_tables.append(box_table)
            show_statistical_figure(figure, "stats_box_"+metric, prefix+"_"+metric+"_box", settings)
    st.markdown("#### Module statistics and rankings")
    magnitude = st.selectbox("Magnitude ranking metric", list(STAT_MAGNITUDES), format_func=STAT_MAGNITUDES.get,
                             index=1, key="stats_magnitude")
    top_modules = st.number_input("Modules shown in charts", min_value=1, max_value=max(1, len(info)),
                                  value=min(10, max(1, len(info))), step=1, key="stats_top_modules")
    ranking = st.selectbox("Module table ranking", ["still_varying_percent", *STAT_MAGNITUDES],
        format_func=lambda v: "Frequency: still-varying percentage" if v == "still_varying_percent" else "Magnitude: "+STAT_MAGNITUDES[v],
        key="stats_module_ranking")
    module_summary = module_tables[population]
    statistical_table(rank_statistical_modules(module_summary, ranking), "stats_modules_csv", prefix+"_modules", settings.percentage)
    if len(assessed):
        show_statistical_figure(module_statistic_figure(module_summary, "still_varying_percent", top_modules, settings),
            "stats_module_frequency", prefix+"_module_frequency", settings)
        show_statistical_figure(module_statistic_figure(module_summary, magnitude, top_modules, settings),
            "stats_module_magnitude", prefix+"_modules_"+magnitude, settings)
    st.markdown("#### Individual cases with large remaining variation")
    metric = st.selectbox("Individual-case ranking metric", list(STAT_METRICS), format_func=STAT_METRICS.get, key="stats_case_metric")
    top_cases = st.number_input("Top cases shown", min_value=1, max_value=1000, value=20, step=1, key="stats_top_cases")
    ranked = rank_statistical_cases(cases, population, metric)
    statistical_table(ranked.head(top_cases), "stats_cases_csv", prefix+"_top_cases_"+metric, settings.percentage)
    with st.expander("Open an individual coefficient sequence"):
        if len(ranked):
            choices = [(int(r.module_id), int(r.scenario), int(r.week)) for r in ranked.head(top_cases).itertuples()]
            selected = st.selectbox("Overview case to plot", choices, key="stats_case_choice",
                format_func=lambda v: f"{names[v[0]]} (ID {v[0]}) · scenario {v[1]}, week {v[2]}")
            row = cases.loc[cases.module_id.eq(selected[0]) & cases.scenario.eq(selected[1]) & cases.week.eq(selected[2])].iloc[0]
            cuts, numbers, notes = read_cuts(cut_file, stamp, selected[1]-1, selected[2]-1)
            for note in notes:
                st.warning(note)
            overlays = st.checkbox("Show overview case analysis overlays", False, key="stats_case_overlays")
            sequence_report = ReportSettings(width=settings.width, height=settings.height or 500,
                font_size=settings.font_size, show_analysis=overlays, show_legend=settings.legend) if settings.report else None
            show_coefficient_figure(instability_plot(row, cuts, numbers, info, unit, overlays), "stats_case_sequence",
                sequence_report, report_filename(info, [int(row.module_index)], selected[1], selected[2], "statistical_case"))
        else:
            st.info("No assessable cases in this population.")
    st.markdown("#### Sensitivity to analysis tolerance")
    st.caption(f"Same {sensitivity_meta['common_assessable_cases']:,} assessable cases at every tolerance; "
               f"{sensitivity_meta['excluded_cases']:,} cases excluded from the common population. "
               "The main tolerance selection does not restrict this comparison. These tolerances are not FanSi MAXDIFF.")
    statistical_table(sensitivity, "stats_sensitivity_csv", prefix+"_sensitivity")
    if len(sensitivity):
        show_statistical_figure(sensitivity_figure(sensitivity, settings), "stats_sensitivity_plot", prefix+"_sensitivity", settings)
    tables = {"category_statistics": pd.concat(category_tables.values(), ignore_index=True),
              "module_statistics": pd.concat(module_tables.values(), ignore_index=True),
              "ranked_individual_cases": ranked, "tolerance_sensitivity": sensitivity,
              "module_metadata": data[["module_id", "module_name", "module_index", "capacity", "area", "category", "reg_level", "max_flow"]].drop_duplicates(),
              "boxplot_statistics": pd.concat(box_tables, ignore_index=True) if box_tables else pd.DataFrame()}
    metadata = dict(statistical_overview_version=1, generated_utc=datetime.now(timezone.utc).isoformat(),
        source_analysis=source_meta, script_sha256=file_sha256(__file__), filters=asdict(filters),
        variation_population=population, figure_settings=asdict(settings), module_ranking=ranking,
        magnitude_chart_metric=magnitude, modules_displayed=top_modules, case_ranking_metric=metric,
        cases_displayed=top_cases, ranked_cases_export="Full selected population; UI individual-case table uses Top N",
        filtered_cases=len(cases), assessable_cases=len(assessed), insufficient_cases=int(cases.status.eq('insufficient_data').sum()),
        minimum_cut_excluded_cases=minimum_excluded,
        sensitivity=sensitivity_meta, module_source=module_source,
        score_units="dimensionless ratios in CSV; still_varying_percent is percent",
        categories={"1": "R <= 0.2", "2": "0.2 < R <= 1", "3": "R > 1", "unknown": "Missing category"},
        category_policy="Existing supplied categories retained; inferred from reg_level only by the existing module loader",
        quantile_method="linear", zero_log_policy="Full original data on both scales; explicit linear fallback if zeros occur",
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, streamlit=st.__version__))
    st.download_button("Download statistical results and settings (ZIP)", statistical_zip(tables, metadata),
                       prefix+".zip", "application/zip", key="stats_zip")
    return module_tables["all_assessable"], settings, prefix


def main():

    st.set_page_config(page_title="FanSi – Benders Cut Explorer", layout="wide")
    heading, help_column = st.columns([5, 1], vertical_alignment="center")
    heading.title("FanSi · Benders Cut Explorer")
    with help_column:
        information = st.popover("Info", icon="ℹ️", width="stretch")
    with information:
        st.markdown("### About cut analysis")
        st.write("Cut coefficients shows one module. Compare modules shows up to six modules "
                 "with a shared scenario, week and y-axis scale. Explore instability finds ranked cases from stability analysis.")
        st.write("The constant is in entry 0; module coefficients follow the validated module order. "
                 "Supervisor-confirmed signs: raw constant = −β, raw coefficient = −π. "
                 "Cut coefficients are in kEUR/Mm³. The unit label does not change the data.")
        st.write("FanSi stores one cut per Benders iteration for each scenario and week. "
                 "Stabilization does not prove optimization convergence. Standard deviation uses ddof=0. "
                 "Only rows where the constant and all module coefficients are zero are removed.")
        st.write("Capacity alone does not identify short-term reservoirs. The module view and module comparison "
                 "use raw coefficients without normalization or sign changes.")
        st.markdown("### Required files")
        st.write("One Python file and a FanSi HDF5 file with CutValues and Info/Module are sufficient. "
                 "Stability analysis runs automatically from the selected file. CSV, run_metadata.json and METHODS.md "
                 "are saved in a new output folder. Selecting or modifying the source file triggers a new analysis. "
                 "The Regenerate button forces recalculation; filtering reuses the calculation.")
        st.write("An optional module CSV can supply degree of regulation, river system and discharge capacity. "
                 "Columns: module_id (required), reg_level, area, max_flow and optionally category. "
                 "The join uses physical IDs. Analysis works without this file, but categories are unknown. "
                 "No project-specific river systems, module counts or previous analyses are assumed.")
    with st.sidebar.expander("Files and unit labels"):
        cut_file = st.text_input("Cut file", str(DATA_DIR / "SOVNWaterValue.h5"))
        coefficient_unit = st.text_input("Coefficient unit", "kEUR/Mm³")
        module_file = st.text_input("Optional module file (CSV)", "")
    report = report_controls()
    try:
        path, stamp = input_file(cut_file)
        stamp = (*stamp, file_sha256(path))
        info, cut_path, info_path = read_info(path, stamp)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Cannot read cut file: {error}")
        return
    module_source = None
    try:
        attributes = read_module_attributes(module_file, info)
        if module_file.strip():
            module_path, _ = input_file(module_file)
            module_source = dict(path=module_path, sha256=file_sha256(module_path))
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.warning(f"Cannot use module file: {error}. Analysis continues without these properties.")
        attributes = read_module_attributes("", info)
    slots, entries, scenarios, weeks = info.attrs["cut_shape"]
    module = st.sidebar.selectbox("Module", list(range(len(info))), format_func=lambda i: label(info, i))
    scenario = st.sidebar.selectbox("Scenario", list(range(1, scenarios + 1))) - 1
    week = (st.sidebar.slider("Week", 1, weeks, 1) if weeks > 1 else st.sidebar.selectbox("Week", [1])) - 1
    with information:
        st.markdown("### Selected data")
        st.write(f"{slots} cut slots · {len(info)} modules · {scenarios} scenarios · {weeks} weeks.")
        st.write(f"Datasets: {cut_path} · {info_path}. Module index {module} → coefficient entry {module + 1}. "
                 f"Scenario index {scenario}, week index {week}. Maximum capacity: {info.iloc[module].capacity:g}.")
    try:
        cuts, numbers, notes = read_cuts(path, stamp, scenario, week)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(str(error))
        return
    for note in notes:
        st.warning(note)
    st.write(f"**{len(cuts)} valid cuts**")
    if not len(cuts):
        st.info("No valid cuts for the selected scenario and week.")
        instability_tab, statistics_tab, reservoir_tab = st.tabs(
            ["Explore instability", "Statistical Overview", "Reservoir Characteristics"])
        with instability_tab:
            render_instability(path, stamp, info, coefficient_unit, information=information, attributes=attributes, report=report)
        with statistics_tab:
            overview = render_statistical_overview(path, stamp, info, attributes, coefficient_unit, module_source)
        with reservoir_tab:
            render_reservoir_characteristics(overview)
        return
    coefficient_tab, compare_tab, instability_tab, statistics_tab, reservoir_tab = st.tabs(
        ["Cut coefficients", "Compare modules", "Explore instability", "Statistical Overview", "Reservoir Characteristics"])
    with coefficient_tab:
        show_coefficient_figure(coefficient_plot(cuts, numbers, info, [module], coefficient_unit),
            "coefficients", report, report_filename(info, [module], scenario+1, week+1, "cut_coefficients"))
        show_table(coefficient_statistics(cuts, [module]))
        show_table(pd.DataFrame({"Iteration number": numbers, "Constant (raw)": cuts[:, 0],
                                "Module coefficient (raw)": cuts[:, module + 1]}))
    with compare_tab:
        modules = st.multiselect("Modules to compare (up to six)", list(range(len(info))), default=[module],
                                 format_func=lambda i: label(info, i), max_selections=6)
        if modules:
            show_coefficient_figure(coefficient_plot(cuts, numbers, info, modules, coefficient_unit),
                "comparison", report, report_filename(info, modules, scenario+1, week+1, "module_comparison"))
            stats = coefficient_statistics(cuts, modules).merge(info, on="module_index", validate="one_to_one")
            columns = ["module_index", "module_id", "name", "capacity", "Antall kutt",
                       "Standardavvik (ddof=0)", "Variasjonsbredde"]
            if not attributes.empty:
                stats = stats.merge(attributes, on="module_id", how="left", validate="one_to_one")
                columns += ["reg_level", "max_flow"]
            show_table(stats[columns])
    with instability_tab:
        render_instability(path, stamp, info, coefficient_unit, information=information, attributes=attributes, report=report)
    with statistics_tab:
        overview = render_statistical_overview(path, stamp, info, attributes, coefficient_unit, module_source)
    with reservoir_tab:
        render_reservoir_characteristics(overview)


if __name__ == "__main__":
    main()
