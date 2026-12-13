"""WVValue analysis helpers used by extract_h5.py; no axis meaning is inferred.

Array indices and stored selections are zero-based. Analysis plots use
week/scenario display numbers (index + 1). Diagnostics use raw axis indices.
"""

from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
import re

import numpy as np

from inspect_h5 import read_attributes
from plot_html import write_interactive_html


@dataclass(frozen=True)
class WVAxes:
    scenario: int
    module: int
    week: int
    load_period: int


def validate_wv_dataset(dataset):
    if dataset.ndim != 4 or dataset.shape is None or any(n == 0 for n in dataset.shape):
        raise ValueError("WVValue analysis requires a nonempty, four-dimensional dataset.")
    if dataset.dtype.kind not in "biuf":
        raise ValueError("WVValue analysis requires real numeric values.")


def validate_wv_axes(shape, axes):
    if len(shape) != 4 or set(asdict(axes).values()) != set(range(4)):
        raise ValueError("Scenario, module, week and load-period axes must be unique axes 0..3.")
    if any(n <= 0 for n in shape):
        raise ValueError("All four WVValue dimensions must be nonempty.")
    return expected_size_warnings(shape, axes.week, axes.load_period)


def expected_size_warnings(shape, week_axis, load_axis):
    messages = []
    for role, axis, expected in [("week", week_axis, 52), ("load-period", load_axis, 56)]:
        if shape[axis] != expected:
            messages.append(f"Assigned {role} axis {axis} has length {shape[axis]}; "
                            f"expected {expected} for current FanSi data. Using the actual length.")
    return messages


def prompt_int(ask, label, choices, default=None):
    """Use a range for large index menus, avoiding a long list of choices."""
    while True:
        suffix = f" [Enter={default}]" if default is not None else ""
        bounds = f" (0..{choices.stop - 1})" if isinstance(choices, range) and choices.start == 0 else ""
        text = ask(label + bounds + suffix + ": ")
        try:
            value = default if not text and default is not None else int(text)
            if value in choices:
                return value
        except ValueError:
            pass
        print(f"Choose an allowed index/option from {choices}.")


def prompt_yes(ask, label, default=False):
    while True:
        text = ask(label + (" [Y/n]: " if default else " [y/N]: ")).lower()
        if not text:
            return default
        if text in {"y", "yes", "n", "no"}:
            return text in {"y", "yes"}
        print("Enter y or n.")


def choose_wv_axis_mapping(dataset, ask):
    print("\nDefine all axes. Defaults are tentative; scenario/module axes may need swapping.")
    print(f"Shape: {dataset.shape}; Python axis numbers start at 0.")
    mapping = {}
    for role, suggested in zip(("scenario", "module", "week", "load_period"), range(4)):
        choices = [axis for axis in range(4) if axis not in mapping.values()]
        default = suggested if suggested in choices else None
        mapping[role] = prompt_int(ask, f"{role.replace('_', '-').capitalize()} axis {choices}", choices, default)
    axes = WVAxes(**mapping)
    messages = validate_wv_axes(dataset.shape, axes)
    print(f"User-selected interpretation (not independently verified): {mapping}")
    for message in messages:
        print("WARNING: " + message)
    return axes, messages


def reject_infinity(values):
    if np.isinf(values).any():
        raise ValueError("WVValue analysis stopped: positive or negative infinity was encountered "
                         "in the selected data or a calculated result. No values were replaced.")


def read_wv_module_slice(dataset, axes, module_index, load_mode, load_period=None):
    """Return [scenario, week] values and counts of valid load-period values.

    Fix the module in the HDF5 selection BEFORE reading. Integer indexing
    removes dimensions, so find remaining original axes before transposing.
    A fixed period reads a 2D slice; mean/median read only one module's 3D slice.
    """
    validate_wv_dataset(dataset)
    validate_wv_axes(dataset.shape, axes)
    if not 0 <= module_index < dataset.shape[axes.module]:
        raise ValueError("Module array index is out of range.")
    if load_mode not in {"fixed", "mean", "median"}:
        raise ValueError("Load-period mode must be fixed, mean or median.")
    selection = [slice(None)] * 4
    selection[axes.module] = module_index
    desired_axes = [axes.scenario, axes.week]
    if load_mode == "fixed":
        if load_period is None or not 0 <= load_period < dataset.shape[axes.load_period]:
            raise ValueError("A valid zero-based load-period index is required.")
        selection[axes.load_period] = load_period
    else:
        desired_axes.append(axes.load_period)
    remaining_axes = [axis for axis in range(4) if isinstance(selection[axis], slice)]
    data = np.asarray(dataset[tuple(selection)], dtype=np.float64)
    data = data.transpose([remaining_axes.index(axis) for axis in desired_axes])
    reject_infinity(data)
    if load_mode == "fixed":
        return data, (~np.isnan(data)).astype(int)
    counts = np.count_nonzero(~np.isnan(data), axis=-1)
    values = np.full(counts.shape, np.nan)
    valid = counts > 0
    # Exclude all-missing rows before reduction, avoiding all-NaN warnings.
    reduce = np.nanmean if load_mode == "mean" else np.nanmedian
    values[valid] = reduce(data[valid], axis=-1)
    reject_infinity(values)
    return values, counts


def calculate_wv_weekly_summary(values, load_counts):
    """Summarize each week across scenarios, AFTER load-period aggregation."""
    reject_infinity(values)
    names = ["mean", "median", "minimum", "maximum", "standard_deviation",
             "p10", "p25", "p75", "p90"]
    rows = []
    for week_index in range(values.shape[1]):
        column = values[:, week_index]
        valid = column[~np.isnan(column)]
        row = {"week": week_index + 1, "valid_scenario_count": int(valid.size),
               "missing_scenario_count": int(column.size - valid.size),
               "valid_load_value_count": int(load_counts[:, week_index].sum())}
        row.update({name: float("nan") for name in names})
        if valid.size:
            stats = [valid.mean(), np.median(valid), valid.min(), valid.max(),
                     valid.std(ddof=0), *np.percentile(valid, [10, 25, 75, 90], method="linear")]
            reject_infinity(np.asarray(stats))
            row.update(zip(names, map(float, stats)))
        rows.append(row)
    return rows


def read_wv_axis_diagnostic(dataset, week_axis, load_axis, week_index, load_index, fixed_indices):
    """Read two independent 1D traces without any scenario/module mapping."""
    validate_wv_dataset(dataset)
    if week_axis not in range(4) or load_axis not in range(4) or week_axis == load_axis:
        raise ValueError("Diagnostic week and load-period axes must be distinct axes 0..3.")
    varying_axes = [axis for axis in range(4) if axis not in (week_axis, load_axis)]
    if set(fixed_indices) != set(varying_axes):
        raise ValueError("Provide a held index for each diagnostic axis.")
    base = {week_axis: week_index, load_axis: load_index, **fixed_indices}
    if any(not 0 <= index < dataset.shape[axis] for axis, index in base.items()):
        raise ValueError("A diagnostic index is out of range.")
    traces = {}
    for axis in varying_axes:
        selection = [base[a] for a in range(4)]
        selection[axis] = slice(None)
        values = np.asarray(dataset[tuple(selection)], dtype=np.float64)
        reject_infinity(values)
        traces[axis] = values
    return traces


def explicit_wv_unit(dataset):
    """Accept only an unambiguous explicit Unit/Units attribute; never infer units."""
    obj = dataset
    while True:
        for name in obj.attrs:
            if name.strip().lower() in {"unit", "units"}:
                texts = []
                for value in np.asarray(obj.attrs[name]).reshape(-1):
                    if isinstance(value, bytes):
                        value = value.decode("utf-8", errors="backslashreplace")
                    if isinstance(value, str) and value.strip():
                        texts.append(value.strip())
                if len(set(texts)) == 1:
                    return texts[0], {"object_path": obj.name, "attribute": name}
                # An ambiguous local unit must not be overridden by an ancestor.
                return None, None
        if obj.name == "/":
            return None, None
        obj = obj.parent


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def finish_plot(fig, path):
    try:
        fig.savefig(path, dpi=160)
    finally:
        pyplot().close(fig)


def display_ticks(length):
    """Integer display numbers including the first and last week/scenario."""
    return np.unique(np.linspace(1, length, min(length, 8), dtype=int))


def plot_wv_heatmap(values, path, label, title):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    scenarios, weeks = values.shape
    mesh = ax.imshow(np.ma.masked_invalid(values), origin="lower", aspect="auto",
                     interpolation="nearest", extent=(0.5, weeks + 0.5, 0.5, scenarios + 0.5))
    fig.colorbar(mesh, ax=ax, label=label)
    ax.set(xlabel="Week (index + 1)", ylabel="Scenario (index + 1)", title=title)
    ax.set_xticks(display_ticks(weeks))
    ax.set_yticks(display_ticks(scenarios))
    if np.isnan(values).all():
        ax.text(0.5, 0.5, "No valid observations", transform=ax.transAxes, ha="center")
    finish_plot(fig, path)


def plot_wv_surface(values, path, label, title):
    plt = pyplot()
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    x, y = np.meshgrid(np.arange(1, values.shape[1] + 1), np.arange(1, values.shape[0] + 1))
    if np.isnan(values).all():
        ax.text2D(0.25, 0.5, "No valid observations", transform=ax.transAxes)
    elif min(values.shape) == 1:
        ax.scatter(x.ravel(), y.ravel(), values.ravel(), c=values.ravel(), cmap="viridis")
    else:
        mesh = ax.plot_surface(x, y, values, cmap="viridis", rstride=1, cstride=1,
                               linewidth=0, antialiased=True)
        fig.colorbar(mesh, ax=ax, label=label, shrink=0.6, pad=0.12)
    ax.set(xlabel="Week (index + 1)", ylabel="Scenario (index + 1)", zlabel=label, title=title)
    ax.set_xticks(display_ticks(values.shape[1]))
    ax.set_yticks(display_ticks(values.shape[0]))
    fig.text(0.05, 0.01, "Surface connects discrete scenarios for visualization; no intermediate scenarios are inferred.", fontsize=8)
    finish_plot(fig, path)


def plot_wv_surface_html(values, path, label, title):
    """Save a standalone, offline Plotly view of the same scenario/week matrix.

    Import Plotly only for this optional output. Missing values remain gaps;
    neither the data nor the axis interpretation is changed for visualization.
    """
    import plotly.graph_objects as go

    weeks = np.arange(1, values.shape[1] + 1)
    scenarios = np.arange(1, values.shape[0] + 1)
    hover = ("Week: %{x}<br>Scenario: %{y}<br>" + escape(label) + ": %{z}<extra></extra>")
    fig = go.Figure()
    if np.isnan(values).all():
        fig.add_annotation(text="No valid observations", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
    elif min(values.shape) == 1:
        # A surface needs at least two coordinates per direction; show points
        # for singleton dimensions, matching the static Matplotlib view.
        x, y = np.meshgrid(weeks, scenarios)
        valid = ~np.isnan(values)
        fig.add_trace(go.Scatter3d(x=x[valid].tolist(), y=y[valid].tolist(), z=values[valid].tolist(),
                                  mode="markers", hovertemplate=hover,
                                  marker={"color": values[valid].tolist(), "colorscale": "Viridis",
                                          "size": 5, "showscale": True, "colorbar": {"title": label}}))
    else:
        fig.add_trace(go.Surface(x=weeks.tolist(), y=scenarios.tolist(), z=values.tolist(),
                                 colorscale="Viridis", colorbar={"title": label},
                                 connectgaps=False, hovertemplate=hover))
    fig.update_layout(
        title={"text": escape(title)}, template="plotly_white", autosize=True,
        margin={"l": 25, "r": 25, "t": 70, "b": 90},
        scene={"xaxis": {"title": "Week", "tickvals": display_ticks(len(weeks)).tolist()},
               "yaxis": {"title": "Scenario", "tickvals": display_ticks(len(scenarios)).tolist()},
               "zaxis": {"title": label}, "dragmode": "orbit", "aspectmode": "auto"},
    )
    fig.add_annotation(
        text="Drag to rotate · Scroll to zoom · Hover to inspect values"
             "<br>Surface connects discrete scenarios for visualization; no intermediate scenarios are inferred.",
        x=0, y=-0.08, xref="paper", yref="paper", xanchor="left", showarrow=False, font={"size": 11},
    )
    # Embedding Plotly.js makes the HTML usable offline without Python or a CDN.
    write_interactive_html(fig, path)
    return fig


def plot_wv_weekly_summary(rows, path, label, title, show_iqr=True):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    weeks = [row["week"] for row in rows]
    column = lambda name: [row[name] for row in rows]
    ax.fill_between(weeks, column("p10"), column("p90"), alpha=0.2, label="10th–90th percentile")
    if show_iqr:
        ax.fill_between(weeks, column("p25"), column("p75"), alpha=0.35, label="25th–75th percentile")
    ax.plot(weeks, column("median"), color="black", label="Median")
    ax.set(xlabel="Week (index + 1)", ylabel=label, title=title)
    ax.set_xticks(display_ticks(len(rows)))
    ax.grid(alpha=0.2)
    ax.legend()
    if all(row["valid_scenario_count"] == 0 for row in rows):
        ax.text(0.5, 0.5, "No valid observations", transform=ax.transAxes, ha="center")
    finish_plot(fig, path)


def plot_wv_axis_diagnostic(values, axis, path, label):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.plot(np.arange(values.size), values, marker=".")
    ax.set(xlabel=f"Axis {axis} index (zero-based)", ylabel=label, title=f"Axis {axis} variation")
    ax.grid(alpha=0.2)
    finish_plot(fig, path)


def wv_source_metadata(dataset, dataset_path, source_path):
    ancestors = {}
    obj = dataset.parent
    while True:
        ancestors[obj.name] = read_attributes(obj)
        if obj.name == "/":
            break
        obj = obj.parent
    unit, unit_source = explicit_wv_unit(dataset)
    return {
        "source_file": str(Path(source_path).resolve()), "dataset_path": dataset_path,
        "source_shape": list(dataset.shape), "source_dtype": str(dataset.dtype),
        "attributes": read_attributes(dataset), "ancestor_attributes": ancestors,
        "axis_labels": [dataset.dims[a].label for a in range(4)],
        "unit": unit, "unit_source": unit_source, "sign_transformation": "none",
        "index_conventions": {"input_index_base": 0, "filename_index_base": 0,
                              "stored_selection_index_base": 0,
                              "week_display_number": "week_index + 1",
                              "scenario_display_number": "scenario_index + 1",
                              "module_label": "module array index (zero-based), not a physical module number",
                              "diagnostic_axis_index_base": 0},
        "missing_value_policy": "Exclude NaNs; all-missing statistics are NaN with valid count 0",
        "infinity_policy": "Stop analysis if an infinity is encountered in selected data or calculated results",
    }


def wv_output_base(output_dir, source_path, dataset_path, description):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe = lambda text: re.sub(r"[^\w.-]+", "_", text).strip("._")[:24] or "dataset"
    stem = f"{safe(dataset_path.split('/')[-1])}_{description}"
    candidate, number = stem, 2
    # All artifacts in one analysis share a stem; any existing artifact reserves it.
    while (any((output_dir / (candidate + extension)).exists() for extension in (".png", ".html", ".json"))
           or any(output_dir.glob(candidate + "_*"))):
        candidate = f"{stem}_{number}"
        number += 1
    return output_dir / candidate


def report_wv_outputs(base, metadata, outputs):
    """Report PNG/HTML paths and return details without writing a sidecar file."""
    metadata["outputs"] = outputs
    for output in outputs:
        print(f"Saved {output['type']}: {base.parent / output['plot_file']}" +
              (f"; {base.parent / output['html_file']}" if output.get("html_file") else ""))
    return metadata


def export_wv_module(dataset, dataset_path, source_path, output_dir, axes,
                     module_index, load_mode, load_period=None, surface=False, show_iqr=True):
    values, counts = read_wv_module_slice(dataset, axes, module_index, load_mode, load_period)
    summary = calculate_wv_weekly_summary(values, counts)
    metadata = wv_source_metadata(dataset, dataset_path, source_path)
    warnings = validate_wv_axes(dataset.shape, axes)
    mapping = asdict(axes)
    metadata.update({
        "analysis": "wv_module", **{role + "_axis": axis for role, axis in mapping.items()},
        "axis_mapping_source": "explicit configuration; not independently verified",
        "validation_warnings": warnings, "module_index": module_index,
        "load_period_mode": load_mode, "fixed_load_period": load_period if load_mode == "fixed" else None,
        "aggregation_method": "none" if load_mode == "fixed" else load_mode,
        "scenario_weights": "equal", "load_period_weights": "equal",
        "standard_deviation_ddof": 0, "percentile_method": "linear",
        "aggregation_order": "load periods first, then scenarios for each week",
        "fixed_indices": {str(axes.module): module_index},
        "matrix_axis_order": ["scenario", "week"], "matrix_shape": list(values.shape),
        "plot_subsampled": False, "show_25_75_band": show_iqr,
        "valid_scenario_week_count": int(np.count_nonzero(~np.isnan(values))),
        "missing_scenario_week_count": int(np.count_nonzero(np.isnan(values))),
    })
    if load_mode == "fixed":
        metadata["fixed_indices"][str(axes.load_period)] = load_period
    # Include the assigned axes: the two equal-sized axes may have been swapped.
    period = str(load_period) if load_mode == "fixed" else load_mode
    description = (f"x{axes.week}-weeks_s{axes.scenario}-all_"
                   f"m{axes.module}-{module_index}_p{axes.load_period}-{period}")
    base = wv_output_base(output_dir, source_path, dataset_path, description)
    path = lambda suffix: Path(str(base) + suffix)
    label = "WVValue" + (f" [{metadata['unit']}]" if metadata["unit"] else "")
    title = f"WVValue — module index {module_index}"
    plot_wv_heatmap(values, path("_heatmap.png"), label, title)
    outputs = [{"type": "heatmap", "plot_file": path("_heatmap.png").name}]
    plot_wv_weekly_summary(summary, path("_weekly-summary.png"), label, title, show_iqr)
    outputs.append({"type": "weekly_summary", "plot_file": path("_weekly-summary.png").name})
    if surface:
        plot_wv_surface(values, path("_surface.png"), label, title)
        surface_output = {"type": "surface",
                          "plot_file": path("_surface.png").name, "html_file": None,
                          "data_source": "Same scenario/week matrix as the heatmap"}
        try:
            plot_wv_surface_html(values, path("_surface.html"), label, title)
        except ImportError:
            message = "Interactive HTML skipped: install Plotly in this Python environment with python -m pip install plotly."
            print(message)
            surface_output["html_error"] = message
        else:
            surface_output.update({"html_file": path("_surface.html").name,
                                   "interactive_library": "plotly", "html_self_contained": True})
            print(f"Open in a browser to rotate and zoom: {path('_surface.html')}")
        outputs.append(surface_output)
    return report_wv_outputs(base, metadata, outputs)


def export_wv_diagnostic(dataset, dataset_path, source_path, output_dir,
                         week_axis, load_axis, week_index, load_index, fixed_indices):
    # Read/check BOTH traces before saving anything; a later infinity stops the entire diagnostic.
    traces = read_wv_axis_diagnostic(dataset, week_axis, load_axis, week_index, load_index, fixed_indices)
    metadata = wv_source_metadata(dataset, dataset_path, source_path)
    metadata.update({"analysis": "wv_axis_diagnostic", "scenario_axis": None, "module_axis": None,
                     "module_index": None, "week_axis": week_axis, "load_period_axis": load_axis,
                     "week_index": week_index, "load_period_mode": "fixed", "fixed_load_period": load_index,
                     "aggregation_method": "none", "axis_mapping_source": "No scenario/module interpretation assigned",
                     "validation_warnings": expected_size_warnings(dataset.shape, week_axis, load_axis)})
    label = "WVValue" + (f" [{metadata['unit']}]" if metadata["unit"] else "")
    outputs = []
    for axis, values in traces.items():
        held = {week_axis: week_index, load_axis: load_index,
                **{a: i for a, i in fixed_indices.items() if a != axis}}
        description = f"x{axis}-all_" + "_".join(f"a{a}-{i}" for a, i in sorted(held.items())) + "_diagnostic"
        base = wv_output_base(output_dir, source_path, dataset_path, description)
        png_path = Path(str(base) + ".png")
        plot_wv_axis_diagnostic(values, axis, png_path, label)
        outputs.append({"type": "diagnostic", "varying_axis": axis, "fixed_indices": held,
                        "valid_value_count": int(np.count_nonzero(~np.isnan(values))),
                        "missing_value_count": int(np.count_nonzero(np.isnan(values))),
                        "plot_file": png_path.name})
    return report_wv_outputs(base, metadata, outputs)


def run_wv_analysis(dataset, dataset_path, source_path, output_dir, ask):
    validate_wv_dataset(dataset)
    print("\n1. Module analysis: heatmap, weekly statistics and optional 3D surface")
    print("2. Axis diagnostics: raw axis variations without scenario/module assignments")
    choice = prompt_int(ask, "WVValue analysis", [1, 2])
    if choice == 2:
        print("Define only week/load axes. All other axes keep their raw array-axis labels.")
        week_axis = prompt_int(ask, "Week axis", range(4), 2)
        remaining = [a for a in range(4) if a != week_axis]
        load_axis = prompt_int(ask, "Load-period axis", remaining, 3 if 3 in remaining else None)
        for message in expected_size_warnings(dataset.shape, week_axis, load_axis):
            print("WARNING: " + message)
        week_index = prompt_int(ask, "Week index (zero-based)", range(dataset.shape[week_axis]))
        load_index = prompt_int(ask, "Load-period index (zero-based)", range(dataset.shape[load_axis]))
        fixed = {}
        for axis in range(4):
            if axis not in (week_axis, load_axis):
                fixed[axis] = prompt_int(ask, f"Hold axis {axis} at this index when varying the other axis",
                                         range(dataset.shape[axis]))
        return export_wv_diagnostic(dataset, dataset_path, source_path, output_dir,
                                    week_axis, load_axis, week_index, load_index, fixed)
    axes, _ = choose_wv_axis_mapping(dataset, ask)
    module_index = prompt_int(ask, "Module array index (zero-based, not a module number)",
                              range(dataset.shape[axes.module]))
    print("1. Fixed load period\n2. Mean across load periods\n3. Median across load periods")
    mode = {1: "fixed", 2: "mean", 3: "median"}[prompt_int(ask, "Load-period handling", [1, 2, 3])]
    period = prompt_int(ask, "Load-period index (zero-based)", range(dataset.shape[axes.load_period])) if mode == "fixed" else None
    surface = prompt_yes(ask, "Also save a 3D surface (PNG + interactive HTML)?")
    show_iqr = prompt_yes(ask, "Include the 25th–75th percentile band in the weekly summary?", True)
    print("Analysis uses equal weights and population standard deviation (ddof=0). "
          "NaNs are excluded with counts; infinities stop analysis. Values retain their sign.")
    return export_wv_module(dataset, dataset_path, source_path, output_dir, axes,
                            module_index, mode, period, surface, show_iqr)
