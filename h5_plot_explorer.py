"""Standalone FanSi HDF5 plot browser: streamlit run h5_plot_explorer.py.

Uses h5py, NumPy, Plotly and Streamlit; optional Kaleido/Chrome for PDF/PNG.
Selection/range/slice logic is adapted from extract_h5.py. Report formatting
and lazy exports follow benders_cut_explorer.py and cut_stabilization_explorer.py.
Those applications are deliberately not imported: this file can be distributed alone.
Inputs are read-only. No sign changes, interpolation, smoothing or subsampling.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import colorsys
import hashlib
import json
import math
from pathlib import Path
import re

import h5py
import numpy as np
import plotly.graph_objects as go
import streamlit as st


BASE = Path(__file__).resolve().parent
MAX_VALUES = 1_000_000  # Explicit selection limit, never a subsampling instruction.
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
          "#56B4E9", "#332288", "#882255", "#44AA99", "#666666")
PLOT_TYPES = ("Single line", "Multiple lines", "Scenario ensemble", "Heatmap")


def decode(value):
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8").rstrip("\x00")
        except UnicodeDecodeError:
            return value.decode("latin1").rstrip("\x00")
    return str(value)


def json_value(value):
    """Strict JSON, including explicit strings for non-finite attribute values."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, bytes):
        return decode(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def attribute_text(value):
    return " ".join(decode(v).strip() for v in np.asarray(value).reshape(-1)
                    if decode(v).strip())


def read_attributes(obj):
    result = {}
    for key in obj.attrs:
        try:
            result[key] = json_value(obj.attrs[key])
        except (OSError, ValueError, RuntimeError) as error:
            result[key] = {"read_error": str(error)}
    return result


def dataset_metadata(dataset, path):
    ancestors, unit, unit_source = {}, "", None
    obj = dataset
    while True:
        ancestors[obj.name] = read_attributes(obj)
        if not unit and "Unit" in obj.attrs:
            unit, unit_source = attribute_text(obj.attrs["Unit"]), obj.name
        if obj.name == "/":
            break
        obj = obj.parent
    return dict(dataset_path=path, storage_file=str(Path(dataset.file.filename).resolve()),
        shape=dataset.shape, ndim=dataset.ndim, dtype=str(dataset.dtype),
        axis_labels=[dim.label for dim in dataset.dims], attributes=ancestors,
        stored_unit=unit, unit_source=unit_source)


def numeric_fields(dtype):
    """Only real numeric scalars; complex/nested/array fields need explicit analysis."""
    if not dtype.names:
        return [None] if dtype.kind in "biuf" and not dtype.subdtype else []
    return [name for name in dtype.names if dtype.fields[name][0].kind in "biuf"
            and not dtype.fields[name][0].subdtype and not dtype.fields[name][0].names]


def parse_range(text, size):
    """Same zero-based start:stop[:step] convention as extract_h5.py."""
    if text.strip().lower() in {"", "all"}:
        return range(size)
    parts = text.split(":")
    if len(parts) == 1:
        index = int(text)
        if not 0 <= index < size:
            raise ValueError(f"Index must be between 0 and {size-1}.")
        return range(index, index+1)
    if len(parts) not in (2, 3):
        raise ValueError("Use all, one index, or start:stop[:step].")
    start = int(parts[0]) if parts[0] else 0
    stop = int(parts[1]) if parts[1] else size
    step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
    if not (0 <= start < stop <= size and step > 0):
        raise ValueError(f"Require 0 <= start < stop <= {size} and step > 0.")
    return range(start, stop, step)


@dataclass(frozen=True)
class TableSelection:
    x_axis: int | None
    y_axis: int | None
    x_indices: range
    y_indices: range
    fixed: dict
    field: str | None = None


def validate_selection(dataset, selection):
    if dataset.shape is None or dataset.size == 0:
        raise ValueError("The selected dataset is empty or has a null dataspace.")
    if selection.field not in numeric_fields(dataset.dtype):
        raise ValueError("Select a real numeric dataset or a scalar numeric compound field.")
    axes = [a for a in (selection.x_axis, selection.y_axis) if a is not None]
    if dataset.ndim == 0:
        if axes or selection.fixed:
            raise ValueError("Scalar datasets have no selectable axes.")
        return
    if selection.x_axis is None or len(set(axes)) != len(axes):
        raise ValueError("Choose a horizontal axis and distinct varying axes.")
    if any(a not in range(dataset.ndim) for a in axes):
        raise ValueError("Selected axis is outside the dataset dimensions.")
    if set(selection.fixed) != set(range(dataset.ndim))-set(axes):
        raise ValueError("Every remaining dimension must have exactly one fixed index.")
    for axis, indices in ((selection.x_axis, selection.x_indices), (selection.y_axis, selection.y_indices)):
        if axis is not None and (not len(indices) or indices.step <= 0 or indices.start < 0
                                 or indices.stop > dataset.shape[axis]):
            raise ValueError(f"Invalid selection for axis {axis}.")
    for axis, index in selection.fixed.items():
        if not 0 <= index < dataset.shape[axis]:
            raise ValueError(f"Fixed index for axis {axis} is out of bounds.")
    count = len(selection.x_indices)*(len(selection.y_indices) if selection.y_axis is not None else 1)
    if count > MAX_VALUES:
        raise ValueError(f"Selection contains {count:,} values; limit is {MAX_VALUES:,}. "
                         "Choose smaller ranges. No data will be subsampled automatically.")


def read_selection(dataset, selection):
    """Read only the selected hyperslab, orienting matrices as [Y rows, X columns]."""
    validate_selection(dataset, selection)
    reader = dataset.fields(selection.field) if selection.field else dataset
    if dataset.ndim == 0:
        return np.asarray(reader[()]).reshape(1)
    indices = [selection.fixed.get(axis, 0) for axis in range(dataset.ndim)]
    indices[selection.x_axis] = slice(selection.x_indices.start, selection.x_indices.stop, selection.x_indices.step)
    if selection.y_axis is not None:
        r = selection.y_indices
        indices[selection.y_axis] = slice(r.start, r.stop, r.step)
    values = np.asarray(reader[tuple(indices)])
    if selection.y_axis is not None and selection.x_axis < selection.y_axis:
        values = values.T
    return values


def verified_weekly_modules(dataset):
    """Recognize the documented FanSi weekly hydro-module schema, not axis lengths.

    Generic datasets still work if these checks fail. Their axis interpretation
    remains the user's choice, and no physical module names are assigned.
    """
    group = dataset.parent.parent
    if group.name != "/hydro_module_results" or dataset.name.rsplit("/", 1)[-1] != "val":
        return None, "No verified FanSi hydro-module mapping for this dataset."
    try:
        if dataset.ndim != 3:
            raise ValueError("Weekly result schema requires three dimensions.")
        dims = [attribute_text(dataset.attrs[f"Dim{i}:"]).casefold() for i in (1, 2, 3)]
        if not all(token in label for token, label in zip(
                ("steg i tidsserie", "resultat", "simulerte aar"), dims)):
            raise ValueError("Dataset dimension descriptions do not match the weekly result schema.")
        handle = dataset.file
        declarations = handle["/result_description/time_series_info"]
        for i, token in ((1, "time-step"), (2, "time_series"), (3, "historical records")):
            if token not in attribute_text(declarations.attrs[f"Dimension {i}, FORTRAN-style"]):
                raise ValueError("Missing explicit FORTRAN-style dimension-order evidence.")
        mapping_path = "/"+attribute_text(group.attrs["id_mapping"]).lstrip("/")
        timing_path = "/"+attribute_text(group.attrs["time_series_info"]).lstrip("/")
        mapping, timing = handle[mapping_path][:], handle[timing_path][:]
        description_path = "/result_description/ModulData"
        description = handle[description_path][:]
        rows = [r for r in timing if decode(r["name_of_result"]) == dataset.parent.name.rsplit("/", 1)[-1]]
        if len(rows) != 1 or int(rows[0]["time_series_type"]) != 123:
            raise ValueError("No unique weekly time-series declaration (type 123).")
        count = dataset.shape[1]
        if int(rows[0]["numb_of_time_series"]) != count or len(mapping) != count or len(description) != count:
            raise ValueError("Module counts in metadata and the result axis disagree.")
        for key in ("res_id", "map_id", "hydro_module_id"):
            if len(np.unique(mapping[key])) != count:
                raise ValueError(f"Mapping contains duplicate {key} values.")
        if set(mapping["res_id"]) != set(range(1, count+1)) or not np.array_equal(mapping["res_id"], mapping["map_id"]):
            raise ValueError("res_id/map_id must agree and cover positions 1..N.")
        if len(np.unique(description["ModulNr"])) != count or set(description["ModulNr"]) != set(mapping["hydro_module_id"]):
            raise ValueError("Physical module IDs do not match ModulData uniquely.")
        names = {int(r["ModulNr"]): decode(r["Modulnavn"]) for r in description}
        modules = {int(r["res_id"])-1: {"module_id": int(r["hydro_module_id"]),
                   "name": names[int(r["hydro_module_id"])]} for r in mapping}
        return dict(axes={0: "Scenario", 1: "Module", 2: "Week"}, modules=modules,
            mapping_path=mapping_path, description_path=description_path, timing_path=timing_path,
            evidence="Explicit FORTRAN-style dimension declarations reversed to Python axes; "
                     "weekly type 123; unique res_id/map_id positions joined to ModulNr by physical ID.",
            time_series_type=123, timestep=int(rows[0]["timestep"]),
            type_of_collection=int(rows[0]["type_of_collection"])), None
    except (KeyError, ValueError, TypeError, OSError) as error:
        return None, f"FanSi mapping not verified: {error}"


@st.cache_data(show_spinner=False, max_entries=8)
def load_slice(path, stamp, dataset_path, selection):
    with h5py.File(path, "r") as handle:
        dataset = handle[dataset_path]
        return read_selection(dataset, selection)


def data_quality(values):
    return dict(values=int(values.size), nan=int(np.isnan(values).sum()),
                positive_infinity=int(np.isposinf(values).sum()), negative_infinity=int(np.isneginf(values).sum()))


def ensemble_mean(values):
    """Equal-weight arithmetic mean. NaNs propagate; no scenario is silently dropped."""
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(values, axis=0, dtype=np.float64)
    if np.isinf(mean).any():
        raise ValueError("Arithmetic mean overflowed. Plotting stopped; original values are unchanged.")
    return mean


@dataclass(frozen=True)
class PlotSettings:
    plot_type: str = "Single line"
    x_label: str = "Array position"
    y_label: str = "Dataset value"
    unit: str = ""
    value_label: str = "Dataset value"  # Heatmap colourbar, not its row-coordinate axis.
    one_based_x: bool = False
    one_based_y: bool = False
    legend: bool = True
    curve_prefix: str = "Curve"
    legend_labels: tuple = ()
    show_mean: bool = True
    mean_label: str = "Mean"
    ensemble_label: str = "Scenarios"
    width: int = 1000
    height: int = 500
    font_size: int = 16
    line_width: float = 2.5
    opacity: float = 1.
    colors: tuple = COLORS
    scenario_color: str = "#999999"
    scenario_opacity: float = .15
    scenario_width: float = .75
    x_scale: str = "linear"
    y_scale: str = "linear"
    x_limits: tuple | None = None
    y_limits: tuple | None = None
    mean_width: float = 4.


def palette(count):
    result = list(COLORS)
    for extra in range(max(0, count-len(COLORS))):
        rgb = colorsys.hls_to_rgb((extra*.61803398875) % 1, .42, .7)
        result.append("#"+"".join(f"{round(c*255):02x}" for c in rgb))
    return tuple(result)


def validate_log(values, scale, name):
    finite = np.asarray(values)[np.isfinite(values)]
    if scale == "log" and np.any(finite <= 0):
        raise ValueError(f"{name} contains zero or negative values, which a log axis cannot display. "
                         "Use a linear axis or explicitly change the selection/display coordinates. No values were replaced.")


def build_figure(values, selection, settings, report=False):
    """Full-resolution traces, with identical values in interactive and report views."""
    quality = data_quality(values)
    if quality["positive_infinity"] or quality["negative_infinity"]:
        raise ValueError(f"Selection contains +inf={quality['positive_infinity']} and -inf={quality['negative_infinity']}. "
                         "Plotting stopped; values have not been excluded or replaced.")
    x = np.asarray(list(selection.x_indices)) + int(settings.one_based_x)
    y = np.asarray(list(selection.y_indices)) + int(settings.one_based_y)
    multi = settings.plot_type != "Single line"
    if multi and (selection.y_axis is None or values.ndim != 2):
        raise ValueError("This plot type requires two distinct varying axes.")
    if not multi and values.ndim != 1:
        raise ValueError("Single line requires one varying axis.")
    validate_log(x, settings.x_scale, "X")
    validate_log(y if settings.plot_type == "Heatmap" else values, settings.y_scale, "Y")
    for limits, scale, name in ((settings.x_limits, settings.x_scale, "X"), (settings.y_limits, settings.y_scale, "Y")):
        if limits is not None:
            if not all(math.isfinite(v) for v in limits) or limits[0] >= limits[1]:
                raise ValueError(f"{name} limits must be finite and increasing.")
            validate_log(limits, scale, name+" limits")
    figure = go.Figure()
    value_title = settings.value_label if settings.plot_type == "Heatmap" else settings.y_label
    value_title += f" ({settings.unit})" if settings.unit.strip() else ""
    if settings.plot_type == "Heatmap":
        figure.add_trace(go.Heatmap(x=x.tolist(), y=y.tolist(), z=values.tolist(), colorscale="Viridis",
            zsmooth=False, hoverongaps=False, colorbar=dict(title=dict(text=value_title, side="right"), thickness=14)))
    elif settings.plot_type == "Scenario ensemble":
        for i, row in enumerate(values):
            figure.add_trace(go.Scatter(x=x.tolist(), y=row.tolist(), mode="lines", connectgaps=False,
                line=dict(color=settings.scenario_color, width=settings.scenario_width, shape="linear"),
                opacity=settings.scenario_opacity, name=settings.ensemble_label, legendgroup="ensemble",
                showlegend=settings.legend and i == 0, hoverinfo="skip"))
        if settings.show_mean:
            mean = ensemble_mean(values)
            validate_log(mean, settings.y_scale, "Mean")
            figure.add_trace(go.Scatter(x=x.tolist(), y=mean.tolist(), mode="lines", connectgaps=False,
                line=dict(color=settings.colors[0], width=settings.mean_width, shape="linear"),
                opacity=settings.opacity, zorder=1, name=settings.mean_label, showlegend=settings.legend))
    else:
        rows = values if multi else values[np.newaxis, :]
        if settings.legend_labels and len(settings.legend_labels) != len(rows):
            raise ValueError("Provide exactly one legend label per selected curve, or leave the labels empty.")
        for i, row in enumerate(rows):
            name = settings.legend_labels[i] if settings.legend_labels else (
                f"{settings.curve_prefix} {y[i]}" if multi else settings.curve_prefix)
            figure.add_trace(go.Scatter(x=x.tolist(), y=row.tolist(),
                mode="lines" if len(x) > 1 else "markers", connectgaps=False, name=name,
                line=dict(color=settings.colors[i % len(settings.colors)], width=settings.line_width, shape="linear"),
                marker=dict(size=6), opacity=settings.opacity, showlegend=settings.legend))
    return format_figure(figure, settings, report)


def format_figure(figure, settings, report):
    """Report constants mirror the existing Benders report formatter."""
    names = [t.name or "" for t in figure.data if t.showlegend]
    entry_width = min(settings.width-125, max(210, max(map(len, names), default=0)*settings.font_size*.58+60))
    columns = max(1, int((settings.width-125)//entry_width))
    rows = math.ceil(len(names)/columns) if settings.legend else 0
    bottom = 70+rows*(settings.font_size+10)
    figure.update_layout(template="plotly_white", width=settings.width, height=settings.height,
        autosize=False, title=None, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=settings.font_size, color="#222"),
        margin=dict(l=100, r=100 if settings.plot_type == "Heatmap" else 25, t=20, b=bottom),
        showlegend=settings.legend, dragmode=False if report else "zoom",
        legend=dict(orientation="h", x=0, xanchor="left", y=-65/max(80, settings.height-20-bottom),
            yanchor="top", font=dict(size=settings.font_size), entrywidth=entry_width, entrywidthmode="pixels",
            bgcolor="white", borderwidth=0, itemclick=False if report else "toggle",
            itemdoubleclick=False if report else "toggleothers"))
    common = dict(title_font=dict(size=settings.font_size+4), tickfont=dict(size=settings.font_size),
        title_standoff=12, gridcolor="#E6E6E6", gridwidth=1, showgrid=True, zeroline=False,
        automargin=True, ticks="outside", tickcolor="#777", linecolor="#999", showline=True, fixedrange=report)
    figure.update_xaxes(**common, title_text=settings.x_label, type=settings.x_scale)
    y_title = settings.y_label + (f" ({settings.unit})" if settings.unit and settings.plot_type != "Heatmap" else "")
    figure.update_yaxes(**common, title_text=y_title, type=settings.y_scale)
    # Coordinates are integer array positions (optionally displayed +1), not dates.
    xs = [float(x) for trace in figure.data for x in trace.x]
    span = max(xs)-min(xs) if xs else 1
    if settings.x_scale == "linear":
        target = max(1., span/max(2, settings.width//100))
        magnitude = 10**np.floor(np.log10(target))
        step = next(m*magnitude for m in (1, 2, 5, 10) if m*magnitude >= target)
        figure.update_xaxes(dtick=max(1, int(step)), tick0=0, tickformat="d")
    for axis, limits, scale in (("x", settings.x_limits, settings.x_scale), ("y", settings.y_limits, settings.y_scale)):
        if limits is not None:
            figure.layout[axis+"axis"].update(range=list(np.log10(limits)) if scale == "log" else limits, autorange=False)
    return figure


def selection_metadata(selection):
    return dict(x_axis=selection.x_axis, second_axis=selection.y_axis,
        x_range=[selection.x_indices.start, selection.x_indices.stop, selection.x_indices.step],
        second_range=[selection.y_indices.start, selection.y_indices.stop, selection.y_indices.step],
        fixed_indices=selection.fixed, field=selection.field,
        indexing="All selections zero-based; range stop is exclusive. Display offsets are in plot_settings.")


def make_metadata(path, stamp, dataset_meta, selection, settings, values, interpretation):
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), source_file=str(path),
        source_size=stamp[1], source_mtime_ns=stamp[0], dataset=dataset_meta,
        selection=selection_metadata(selection), plot_settings=asdict(settings),
        verified_interpretation=interpretation, data_quality=data_quality(values),
        selected_data_sha256=hashlib.sha256(values.tobytes(order="C")).hexdigest(),
        selected_data_dtype=str(values.dtype), selected_data_shape=values.shape,
        transformations="No sign/unit conversion, smoothing, interpolation or automatic subsampling.",
        report_export=dict(pdf="vector", png_scale=3, matches_report_preview=True),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(h5py=h5py.__version__, numpy=np.__version__, streamlit=st.__version__))
    stored_unit = dataset_meta.get("stored_unit", "")
    result["unit_label_origin"] = ("stored Unit attribute" if stored_unit and not selection.field
        and settings.unit == stored_unit.replace("Mm3", "Mm³") else "user-supplied or unspecified")
    if interpretation and 1 in selection.fixed:
        result["selected_module"] = {"array_index": selection.fixed[1],
                                     **interpretation["modules"][selection.fixed[1]]}
    if settings.plot_type == "Scenario ensemble":
        result["ensemble"] = dict(selected_scenarios=len(selection.y_indices),
            mean="Equal-weight arithmetic mean across all selected rows at each X position, accumulated in float64; NaNs propagate.",
            valid_counts=np.isfinite(values).sum(axis=0).tolist(), mean_line_displayed=settings.show_mean)
    return json_value(result)


@st.cache_data(show_spinner=False, max_entries=12)
def export_report_figure(figure_json, file_format):
    import plotly.io as pio
    figure = pio.from_json(figure_json)
    return figure.to_image(format=file_format, width=figure.layout.width, height=figure.layout.height,
                           scale=3 if file_format == "png" else 1)


def show_downloads(figure, metadata, filename):
    figure_json = figure.to_json()
    signature = hashlib.sha256((filename+figure_json+metadata["selected_data_sha256"]).encode()).hexdigest()
    key = "h5_report_exports"
    if st.session_state.get(key, {}).get("signature") != signature:
        st.session_state[key] = dict(signature=signature, files={})
    if st.button("Prepare PDF and PNG", key="prepare_exports"):
        try:
            with st.spinner("Rendering report files with Kaleido..."):
                files = {ext: export_report_figure(figure_json, ext) for ext in ("pdf", "png")}
            st.session_state[key]["files"] = files
        except Exception as error:
            st.error(f"Static export failed: {error}")
            st.write("Install Kaleido in the Python environment running this app. Chrome or Chromium is also required.")
            st.code("python -m pip install kaleido\nplotly_get_chrome", language="shell")
            st.write("If an installed browser is not detected, set BROWSER_PATH to its executable. "
                     "Browsing and JSON export remain available.")
    files = st.session_state[key]["files"]
    a, b, c = st.columns(3)
    for column, ext, mime in ((a, "pdf", "application/pdf"), (b, "png", "image/png")):
        column.download_button("Download "+ext.upper(), files.get(ext, b""), filename+"."+ext, mime,
                               disabled=ext not in files, key="download_"+ext)
    c.download_button("Download selection JSON", json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False),
                      filename+".json", "application/json", key="download_json")


def browse_dataset(handle, context):
    """Navigate groups without reading dataset payloads, as in extract_h5.py."""
    if st.session_state.get("browse_context") != context:
        st.session_state["browse_context"] = context
        st.session_state["browse_group"] = "/"
    exact = st.text_input("Dataset path (optional)", key="exact_"+context,
                          help="Paste an exact absolute HDF5 dataset path to skip folder browsing.")
    if exact:
        obj = handle[exact]
        if not isinstance(obj, h5py.Dataset):
            raise ValueError("The entered path is a group, not a dataset.")
        return exact if exact.startswith("/") else "/"+exact
    current = st.session_state["browse_group"]
    st.write(f"Folder: `{current}`")
    if current != "/" and st.button("Up one folder"):
        st.session_state["browse_group"] = current.rpartition("/")[0] or "/"
        st.rerun()
    groups, datasets = [], []
    for name in handle[current]:
        path = current.rstrip("/")+"/"+name
        try:
            obj = handle[path]
            if isinstance(obj, h5py.Group):
                groups.append(path)
            elif isinstance(obj, h5py.Dataset):
                datasets.append(path)
        except (KeyError, OSError, RuntimeError) as error:
            st.warning(f"Cannot access {path}: {error}")
    if groups:
        folder = st.selectbox("Group", groups, format_func=lambda p: p.rsplit("/", 1)[-1], key="group_"+context+current)
        if st.button("Open group"):
            st.session_state["browse_group"] = folder
            st.rerun()
    if not datasets:
        st.info("Open a group to select a dataset, or enter its full path above.")
        return None
    # Widget formatting must remain valid after the read-only HDF5 handle closes.
    labels = {p: f"{p.rsplit('/', 1)[-1]} — {handle[p].shape}, {handle[p].dtype}" for p in datasets}
    return st.selectbox("Dataset", datasets, format_func=labels.get, key="dataset_"+context+current)


def choose_selection(dataset, fields, interpretation, key):
    field = st.selectbox("Numeric field", fields, key=key+"field") if dataset.dtype.names else None
    types = PLOT_TYPES if dataset.ndim >= 2 else PLOT_TYPES[:1]
    plot_type = st.selectbox("Plot type", types, key=key+"type")
    if dataset.ndim == 0:
        return TableSelection(None, None, range(1), range(1), {}, field), plot_type
    meanings = interpretation["axes"] if interpretation else {}
    axis_labels = {}
    for axis, length in enumerate(dataset.shape):
        meaning = meanings.get(axis) or dataset.dims[axis].label
        axis_labels[axis] = f"Axis {axis} · length {length}"+(f" · {meaning}" if meaning else "")
    axis_label = axis_labels.get
    a, b = st.columns(2)
    x = a.selectbox("Horizontal axis", range(dataset.ndim), index=dataset.ndim-1, format_func=axis_label, key=key+"x")
    y = None
    if plot_type != "Single line":
        y = b.selectbox("Second varying axis (curves / heatmap rows)", [i for i in range(dataset.ndim) if i != x],
                         format_func=axis_label, key=key+f"y_{x}")
    xr = parse_range(a.text_input("X index range", "all", key=key+f"xr_{x}"), dataset.shape[x])
    yr = parse_range(b.text_input("Second-axis index range", "all", key=key+f"yr_{y}"), dataset.shape[y]) if y is not None else range(1)
    fixed = {}
    for axis, length in enumerate(dataset.shape):
        if axis in (x, y):
            continue
        if interpretation and axis == 1:
            modules = interpretation["modules"]
            fixed[axis] = st.selectbox("Fixed module (verified ID mapping)", range(length), key=key+"module",
                format_func=lambda i: f"{modules[i]['name']} · ID {modules[i]['module_id']} · array index {i}")
        else:
            fixed[axis] = st.number_input(f"Fixed index — {axis_label(axis)}", 0, length-1, 0, key=key+f"fixed_{axis}")
    st.caption("Selections are zero-based. Use all, one index, or start:stop:step (stop excluded). "
               "Array positions are not physical module IDs. Range steps are explicit selections, not automatic sampling.")
    return TableSelection(x, y, xr, yr, fixed, field), plot_type


def plot_controls(selection, plot_type, meta, interpretation, key):
    axes = interpretation["axes"] if interpretation else {}
    def label(axis):
        if axes.get(axis) == "Module":
            return "Module array position"
        return axes.get(axis) or (meta["axis_labels"][axis] if axis is not None else "") or "Array position"
    name = selection.field or meta["dataset_path"].rstrip("/").split("/")[-2 if meta["dataset_path"].endswith("/val") else -1]
    value_name = name.replace("_", " ").capitalize()
    unit = meta["stored_unit"].replace("Mm3", "Mm³") if not selection.field else ""
    n = len(selection.y_indices) if selection.y_axis is not None else 1
    with st.expander("Plot labels and report settings", expanded=True):
        a, b = st.columns(2)
        x_label = a.text_input("X-axis label", label(selection.x_axis), key=key+f"xlabel_{selection.x_axis}")
        y_label = b.text_input("Y-axis label", label(selection.y_axis) if plot_type == "Heatmap" else value_name,
                               key=key+f"ylabel_{plot_type}_{selection.y_axis}_{selection.field}")
        value_label = a.text_input("Colourbar label", value_name, key=key+"zlabel") if plot_type == "Heatmap" else value_name
        unit = b.text_input("Value unit (label only)", unit, key=key+f"unit_{selection.field}",
                           help="No unit conversion is performed. Blank means unspecified; a custom entry is user-supplied.")
        x_one = a.checkbox("One-based X display", axes.get(selection.x_axis) in ("Week", "Scenario"), key=key+f"xone_{selection.x_axis}")
        y_one = b.checkbox("One-based second-axis display", axes.get(selection.y_axis) in ("Week", "Scenario"), key=key+f"yone_{selection.y_axis}")
        legend = a.checkbox("Show legend", True, key=key+"legend")
        prefix = b.text_input("Curve label", "Curve", key=key+"prefix")
        custom = st.text_area("Legend labels (one per curve; optional)", key=key+f"labels_{n}") if plot_type in ("Single line", "Multiple lines") else ""
        show_mean, mean_label, ensemble_label = True, "Mean", "Scenarios"
        if plot_type == "Scenario ensemble":
            show_mean = a.checkbox("Show arithmetic mean", True, key=key+"mean")
            ensemble_label = a.text_input("Scenario-group legend label", "Scenarios", key=key+"ensemblelabel")
            mean_label = b.text_input("Mean legend label", "Mean", key=key+"meanlabel")
        width = a.number_input("Figure width (px)", 600, 2400, 1000, 50, key="plot_width")
        height = b.number_input("Figure height (px)", 350, 1800, 500, 50, key="plot_height")
        font = a.number_input("Font size (px)", 10, 32, 16, key="plot_font")
        line, mean_width = 2.5, 4.
        if plot_type == "Scenario ensemble":
            mean_width = b.number_input("Mean line width (px)", .5, 8., 4., .5, key="ensemble_mean_width")
            opacity = a.slider("Mean line opacity", 0., 1., 1., .05, key="ensemble_mean_opacity")
        else:
            line = b.number_input("Line width (px)", .5, 6., 2.5, .5, key="plot_line")
            opacity = a.slider("Line opacity", 0., 1., 1., .05, key="plot_opacity")
        blue = b.color_picker("Line / mean colour", COLORS[0], key="plot_blue")
        colors = (blue,)+palette(n)[1:]
        if plot_type == "Multiple lines":
            custom_colors = st.text_input("Curve colours (optional comma-separated #RRGGBB values)", key=key+"colors")
            if custom_colors.strip():
                colors = tuple(c.strip() for c in custom_colors.split(","))
                if len(colors) != n or any(not re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in colors):
                    raise ValueError("Supply one #RRGGBB colour per selected curve.")
        gray, alpha, thin = "#999999", .15, .75
        if plot_type == "Scenario ensemble":
            gray = a.color_picker("Scenario line colour", gray, key="ensemble_gray")
            alpha = b.slider("Scenario line opacity", 0., 1., alpha, .05, key="ensemble_alpha_v2")
            thin = a.number_input("Scenario line width (px)", .25, 3., thin, .25, key="ensemble_width_v2")
        xs = a.selectbox("X scale", ("linear", "log"), key=key+"xscale")
        ys = b.selectbox("Y scale", ("linear", "log"), key=key+"yscale")
        limits = []
        for column, axis in ((a, "X"), (b, "Y")):
            text = column.text_input(axis+" limits (optional min,max)", key=key+axis+"limits")
            parts = tuple(float(v.strip()) for v in text.split(",")) if text.strip() else None
            if parts is not None and len(parts) != 2:
                raise ValueError("Axis limits must be two numbers separated by a comma.")
            limits.append(parts)
    return PlotSettings(plot_type, x_label, y_label, unit, value_label, x_one, y_one, legend, prefix,
        tuple(custom.splitlines()) if custom.strip() else (), show_mean, mean_label, ensemble_label,
        width, height, font, line, opacity, colors, gray, alpha, thin, xs, ys, *limits, mean_width=mean_width)


def main():
    st.set_page_config(page_title="FanSi · HDF5 Plot Explorer", layout="wide")
    st.title("HDF5 Plot Explorer")
    with st.sidebar:
        folder = Path(st.text_input("HDF5 folder", str(BASE/"h5_files"))).expanduser()
        files = sorted((p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in (".h5", ".hdf5")),
                       key=lambda p: (p.parent != folder, str(p))) if folder.is_dir() else []
        if not files:
            st.info("No HDF5 files found. Select a folder containing .h5 files.")
            return
        path = st.selectbox("HDF5 file", files, format_func=lambda p: str(p.relative_to(folder)), key="h5_file").resolve()
        report = st.toggle("Report Mode", False, key="report_mode")
    try:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        context = hashlib.sha256(str((path, stamp)).encode()).hexdigest()[:12]
        with h5py.File(path, "r") as handle:
            dataset_path = browse_dataset(handle, context)
            if dataset_path is None:
                return
            dataset = handle[dataset_path]
            meta = dataset_metadata(dataset, dataset_path)
            st.write(f"Shape: **{dataset.shape}** · dimensions: **{dataset.ndim}** · dtype: **{dataset.dtype}**")
            with st.expander("Dataset attributes and stored axis labels"):
                st.json(meta)
            fields = numeric_fields(dataset.dtype)
            if not fields or dataset.shape is None or dataset.size == 0:
                st.info("Choose a non-empty real numeric dataset or a compound dataset with scalar numeric fields.")
                return
            interpretation, note = verified_weekly_modules(dataset)
            if interpretation:
                st.caption("Verified weekly FanSi results: axis 0 = scenario, axis 1 = module, axis 2 = week. "
                           "Module names below are joined by physical ID using the file's mapping.")
            else:
                st.caption(note+" Axis meanings must be chosen explicitly; dimension lengths do not establish their meaning.")
            key = context+dataset_path
            selection, plot_type = choose_selection(dataset, fields, interpretation, key)
            validate_selection(dataset, selection)
        settings = plot_controls(selection, plot_type, meta, interpretation, key)
        storage_stat = Path(meta["storage_file"]).stat()
        read_stamp = (*stamp, storage_stat.st_mtime_ns, storage_stat.st_size)
        values = load_slice(str(path), read_stamp, dataset_path, selection)
        quality = data_quality(values)
        st.caption(f"Selected {values.size:,} values; all selected points are plotted. "
                   f"NaN: {quality['nan']:,} · +inf: {quality['positive_infinity']:,} · -inf: {quality['negative_infinity']:,}.")
        if quality["nan"]:
            st.warning("NaNs appear as gaps. Ensemble means are undefined at any position containing a NaN; "
                       "scenarios are not silently excluded. Valid counts are recorded in the JSON.")
        if not meta["stored_unit"]:
            st.caption("No stored Unit attribute was found. Any entered unit is user-supplied.")
        if plot_type == "Scenario ensemble":
            st.caption("One curve per selected second-axis position. Equal-weight arithmetic mean at each X position; "
                       "no smoothing or interpolation. Confirm that the chosen second axis represents scenarios.")
        exploration = build_figure(values, selection, settings)
        formatted = build_figure(values, selection, settings, report=True)
        if report:
            explore_tab, report_tab = st.tabs(["Explore", "Report preview"])
            with explore_tab:
                st.plotly_chart(exploration, theme=None, config={"scrollZoom": True, "displaylogo": False},
                                width="stretch", key="explore_plot")
            with report_tab:
                st.plotly_chart(formatted, theme=None, width=settings.width, height=settings.height,
                    config={"displayModeBar": False, "responsive": False}, key="report_plot")
                st.caption("Downloads use this report preview. Set axis limits above; interactive zoom does not change exports.")
                if formatted.layout.margin.b > settings.height*.45:
                    st.info("Increase figure height or hide the legend to give the data more room.")
                metadata = make_metadata(path, stamp, meta, selection, settings, values, interpretation)
                token = hashlib.sha256(json.dumps(selection_metadata(selection), sort_keys=True).encode()).hexdigest()[:8]
                name = dataset_path.split("/")[-2] if dataset_path.endswith("/val") else dataset_path.split("/")[-1]
                filename = re.sub(r"[^\w-]+", "_", f"{path.stem}_{name}_{plot_type}_{token}")
                show_downloads(formatted, metadata, filename)
        else:
            st.plotly_chart(exploration, theme=None, width="stretch", key="explore_plot",
                            config={"scrollZoom": True, "displaylogo": False})
            st.caption("Enable Report Mode for the fixed report preview and PDF, PNG and selection JSON downloads.")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        st.error(f"Cannot plot this selection: {error}")


if __name__ == "__main__":
    main()
