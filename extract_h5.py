"""Interactively browse HDF5 files and save PNG/HTML plots of selected data.

Run: python extract_h5.py [SAMRES.h5] [--output-dir outputs/extracted]
Without a filename, choose a file from h5_files/. X is the horizontal axis.
Y is the vertical dimension for a heatmap, or
dataset values for a series. All other dimensions take one zero-based index.
Dependencies: h5py, numpy, matplotlib. See EXTRACT_H5.md for an example.
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys

import h5py
import numpy as np

from inspect_h5 import BASE, read_attributes, resolve_input
from plot_html import write_interactive_html


class Cancelled(Exception):
    """The user entered q or closed the interactive input."""


def ask(prompt):
    answer = input(prompt).strip()
    if answer.casefold() == "q":
        raise Cancelled
    return answer


def choose_number(prompt, choices):
    choices = list(choices)
    while True:
        try:
            answer = int(ask(prompt))
            if answer in choices:
                return answer
        except ValueError:
            pass
        print("Enter one of: " + ", ".join(map(str, choices)))


def choose_file():
    files = sorted(path for path in (BASE / "h5_files").glob("*")
                   if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"})
    print("\nChoose an HDF5 file (or enter its path):")
    for number, path in enumerate(files, 1):
        print(f"  {number}. {path.name}")
    while True:
        answer = ask("File number or path: ")
        if answer.isdigit() and 1 <= int(answer) <= len(files):
            return files[int(answer) - 1]
        try:
            return resolve_input(answer.strip('"'))
        except OSError as exc:
            print(exc)


def browse_dataset(handle):
    """Browse one group at a time without reading dataset values."""
    current_path = "/"
    while True:
        group = handle[current_path]
        print(f"\nFolder: {current_path}")
        choices = []
        for name in group:
            path = current_path.rstrip("/") + "/" + name
            try:
                obj = handle[path]
                if isinstance(obj, h5py.Group):
                    detail = "folder"
                elif isinstance(obj, h5py.Dataset):
                    detail = f"dataset, shape={obj.shape}, dtype={obj.dtype}"
                else:
                    continue
                choices.append(path)
                print(f"  {len(choices)}. {name}  [{detail}]")
            except (KeyError, OSError, RuntimeError, ValueError) as exc:
                print(f"  {name}: inaccessible ({exc})")
        print("Enter a number, an exact /dataset/path, b to go back, or q to quit.")
        answer = ask("Choose: ")
        if answer.casefold() == "b":
            current_path = current_path.rpartition("/")[0] or "/"
            continue
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            path = choices[int(answer) - 1]
        elif answer.startswith("/"):
            path = answer
        else:
            print("Choose a listed number or an absolute HDF5 path.")
            continue
        try:
            obj = handle[path]
            if isinstance(obj, h5py.Group):
                current_path = path.rstrip("/") or "/"
            elif isinstance(obj, h5py.Dataset):
                if obj.size is None or obj.size == 0:
                    print("This dataset is empty/null; choose one with values.")
                else:
                    return obj, path
            else:
                print("This path is not a folder or dataset.")
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            print(f"Cannot open {path!r}: {exc}")


def describe_dimensions(dataset):
    print(f"\nDataset: {dataset.name}\nShape: {dataset.shape}; dtype: {dataset.dtype}")
    for axis, length in enumerate(dataset.shape):
        label = dataset.dims[axis].label
        print(f"  Axis {axis}: length {length}, indices 0..{length - 1}"
              + (f", stored axis label={label!r}" if label else ""))
    print("\nStored attributes (dataset and ancestor folders):")
    obj = dataset
    while True:
        for name, value in read_attributes(obj).items():
            print(f"  {obj.name} @{name!r} = {value}")
        if obj.name == "/":
            break
        obj = obj.parent
    print("\nAxis numbers follow the shape shown above, starting at 0.")
    print("Attributes such as Dim1/Dim2 can use a different order; they are not "
          "automatically assigned to Python axes.")
    print("Indices are array positions, not module IDs, scenario IDs or calendar years.")


def parse_range(text, size):
    """Accept all, one index, or start:stop[:step]; stop is exclusive."""
    if text.strip().lower() in {"", "all"}:
        return range(size)
    parts = text.split(":")
    if len(parts) == 1:
        index = int(text)
        if not 0 <= index < size:
            raise ValueError(f"Index must be between 0 and {size - 1}.")
        return range(index, index + 1)
    if len(parts) not in {2, 3}:
        raise ValueError("Use start:stop[:step].")
    start = int(parts[0]) if parts[0] else 0
    stop = int(parts[1]) if parts[1] else size
    step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
    if not (0 <= start < stop <= size and step > 0):
        raise ValueError(f"Require 0 <= start < stop <= {size}, and a positive step.")
    return range(start, stop, step)


def choose_range(axis, size):
    while True:
        answer = ask(f"Axis {axis} range [Enter=all, or start:stop:step; stop excluded]: ")
        try:
            return parse_range(answer, size)
        except ValueError as exc:
            print(f"Invalid range: {exc}")


@dataclass
class TableSelection:
    x_axis: int | None
    y_axis: int | None
    x_indices: range
    y_indices: range
    fixed: dict
    field: str | None = None
    plot_kind: str = "auto"
    curve_label: str | None = None


def choose_selection(dataset, allow_wv=False):
    field = None
    if dataset.dtype.names:
        fields = list(dataset.dtype.names)
        print("\nThis is a compound table. Choose the field to extract:")
        for number, name in enumerate(fields, 1):
            print(f"  {number}. {name} ({dataset.dtype.fields[name][0]})")
        field = fields[choose_number("Field number: ", range(1, len(fields) + 1)) - 1]
        dtype = dataset.dtype.fields[field][0]
        if dtype.names or dtype.subdtype:
            raise ValueError("Nested records/array-valued fields are not supported; choose a scalar field.")
    if dataset.ndim == 0:
        return TableSelection(None, None, range(1), range(1), {}, field)
    layout = 1
    if dataset.ndim >= 2:
        print("\n1. Series: one varying axis and a line plot")
        print("2. Matrix: two varying axes and a heatmap")
        print("3. Compare lines: one curve per module/scenario/index in a single plot")
        if allow_wv:
            print("4. WVValue analysis: module statistics, heatmap/surface or axis diagnostics")
        layout = choose_number("Layout: ", [1, 2, 3, 4] if allow_wv else [1, 2, 3])
        if layout == 4:
            return "wv"
    x = choose_number("X axis number: ", range(dataset.ndim))
    y = None
    if layout in (2, 3):
        prompt = "Curve axis (one line per item): " if layout == 3 else "Y axis number (rows): "
        y = choose_number(prompt, [a for a in range(dataset.ndim) if a != x])
    x_indices = choose_range(x, dataset.shape[x])
    y_indices = choose_range(y, dataset.shape[y]) if y is not None else range(1)
    fixed = {}
    for axis, size in enumerate(dataset.shape):
        if axis not in (x, y):
            # Validate directly instead of printing potentially millions of choices.
            while True:
                answer = ask(f"Fix axis {axis} to one index (0..{size - 1}): ")
                try:
                    index = int(answer)
                    if 0 <= index < size:
                        fixed[axis] = index
                        break
                except ValueError:
                    pass
                print(f"Enter an integer from 0 to {size - 1}.")
    curve_label = None
    if layout == 3:
        curve_label = ask(f"Curve label [Enter=Axis {y}; e.g. Module or Scenario]: ") or f"Axis {y}"
    return TableSelection(x, y, x_indices, y_indices, fixed, field,
                          "lines" if layout == 3 else "auto", curve_label)


def as_slice(indices):
    return slice(indices.start, indices.stop, indices.step)


def read_selection(dataset, selection, x_indices=None, y_indices=None):
    """Read just the specified slice and orient a matrix as [Y rows, X columns]."""
    reader = dataset.fields(selection.field) if selection.field else dataset
    if selection.x_axis is None:
        return np.asarray(reader[()])
    indices = [selection.fixed.get(axis, 0) for axis in range(dataset.ndim)]
    indices[selection.x_axis] = as_slice(x_indices if x_indices is not None else selection.x_indices)
    if selection.y_axis is not None:
        indices[selection.y_axis] = as_slice(y_indices if y_indices is not None else selection.y_indices)
    values = np.asarray(reader[tuple(indices)])
    if selection.y_axis is not None and selection.x_axis < selection.y_axis:
        values = values.T
    return values


def sample_indices(indices, limit):
    return indices[::max(1, math.ceil(len(indices) / limit))]


def save_comparison_plot(dataset, selection, path, source_name):
    """Plot every selected curve, reading one sliced series at a time.

    Only X points may be subsampled (at most 2000 per curve). Curves are never
    dropped. HTML supports hiding individual lines.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    try:
        import plotly.graph_objects as go
    except ImportError:
        go = None
    interactive = go.Figure() if go is not None else None
    xs = sample_indices(selection.x_indices, 2000)
    sampled = len(xs) != len(selection.x_indices)
    curve_label = selection.curve_label or f"Axis {selection.y_axis}"
    curve_prefix = re.sub(r"\bindex\b", "", curve_label, flags=re.IGNORECASE).strip()
    curve_prefix = {"scenarios": "Scenario", "modules": "Module"}.get(curve_prefix.casefold(), curve_prefix)
    value_label = selection.field or "Dataset value"
    title = f"{source_name}: {dataset.name} — {len(selection.y_indices)} curves"
    if sampled:
        title += "\nX points subsampled (no averaging)"
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    cmap = plt.get_cmap("turbo")
    norm = Normalize(selection.y_indices[0], max(selection.y_indices[-1], selection.y_indices[0] + 1))
    try:
        for index in selection.y_indices:
            values = read_selection(dataset, selection, xs, range(index, index + 1)).reshape(-1)
            label = f"{curve_prefix} {index}"
            color = cmap(norm(index))
            ax.plot(list(xs), values, label=label, color=color, linewidth=1, alpha=0.85)
            if interactive is not None:
                rgb = "rgb(" + ",".join(str(round(channel * 255)) for channel in color[:3]) + ")"
                interactive.add_trace(go.Scattergl(
                    x=list(xs), y=values.tolist(), mode="lines", name=label,
                    line={"color": rgb, "width": 1.5}, connectgaps=False,
                ))
        ax.set(xlabel=f"Axis {selection.x_axis} index", ylabel=value_label, title=title)
        ax.grid(alpha=0.2)
        if len(selection.y_indices) <= 12:
            ax.legend(fontsize=8)
        else:
            fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                         label=f"{curve_prefix} (all curves shown)")
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
    result = {"saved": True, "kind": "lines", "subsampled": sampled,
              "x_range": [xs.start, xs.stop, xs.step],
              "curve_range": [selection.y_indices.start, selection.y_indices.stop, selection.y_indices.step],
              "curve_axis": selection.y_axis, "curve_label": curve_label,
              "curve_count": len(selection.y_indices), "all_selected_curves_plotted": True,
              "html_file": None}
    if interactive is None:
        result["html_error"] = "Interactive comparison skipped: install Plotly with python -m pip install plotly."
    else:
        from html import escape
        interactive.update_layout(
            title={"text": escape(title).replace("\n", "<br>")}, template="plotly_white",
            xaxis_title=f"Axis {selection.x_axis} index", yaxis_title=value_label,
            legend={"title": {"text": "Click to hide; double-click to isolate"}},
            margin={"b": 65},
        )
        html_path = Path(path).with_suffix(".html")
        write_interactive_html(interactive, html_path)
        result.update({"html_file": html_path.name, "html_self_contained": True,
                       "interactive_library": "plotly"})
    return result


def save_plot(dataset, selection, path, source_name):
    """Bound plots to 2000 series points or a 200 x 200 matrix."""
    dtype = dataset.dtype.fields[selection.field][0] if selection.field else dataset.dtype
    if selection.x_axis is None or dtype.kind not in "biuf":
        return {"saved": False, "reason": "Plots require a real numeric series or matrix."}
    if selection.plot_kind == "lines":
        return save_comparison_plot(dataset, selection, path, source_name)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = sample_indices(selection.x_indices, 200 if selection.y_axis is not None else 2000)
    ys = sample_indices(selection.y_indices, 200)
    values = read_selection(dataset, selection, xs, ys)
    sampled = len(xs) != len(selection.x_indices) or len(ys) != len(selection.y_indices)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    try:
        if selection.y_axis is None:
            ax.plot(list(xs), values, linewidth=1)
            ax.set_ylabel(selection.field or "Dataset value")
            ax.grid(alpha=0.25)
        else:
            # Coordinates are original array indices, including any stride.
            # Explicit cell edges also give a visible cell for singleton axes.
            extent = (xs[0] - xs.step / 2, xs[-1] + xs.step / 2,
                      ys[0] - ys.step / 2, ys[-1] + ys.step / 2)
            mesh = ax.imshow(values, origin="lower", aspect="auto",
                             interpolation="nearest", extent=extent)
            fig.colorbar(mesh, ax=ax, label=selection.field or "Dataset value")
            ax.set_ylabel(f"Axis {selection.y_axis} index")
        ax.set_xlabel(f"Axis {selection.x_axis} index")
        title = f"{source_name}: {dataset.name}"
        if selection.field:
            title += f" [{selection.field}]"
        if sampled:
            title += "\nPlot subsampled (no averaging)"
        ax.set_title(title, fontsize=9)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
    return {"saved": True, "subsampled": sampled,
            "x_range": [xs.start, xs.stop, xs.step],
            "y_range": [ys.start, ys.stop, ys.step] if selection.y_axis is not None else None}


def selection_layout(selection):
    if selection.x_axis is None:
        return "scalar"
    if selection.plot_kind == "lines":
        return "lines"
    return "series" if selection.y_axis is None else "matrix"


def selection_filename(dataset_path, selection, source_path, shape):
    """Name the dataset, displayed axes/ranges and every fixed array index."""
    def safe(text, limit):
        return re.sub(r"[^\w.-]+", "_", text).strip("._")[:limit] or "dataset"

    def range_name(indices, axis):
        if indices == range(shape[axis]):
            return "all"
        if len(indices) == 1:
            return str(indices[0])
        # State actual first/last selected indices, with an inclusive endpoint.
        name = f"{indices[0]}to{indices[-1]}"
        return name + (f"-step{indices.step}" if indices.step != 1 else "")

    parts = dataset_path.strip("/").split("/")
    dataset_name = parts[-2] if len(parts) > 1 and parts[-1].lower() == "val" else parts[-1]
    tokens = [safe(dataset_name, 40)]
    if selection.field is not None:
        tokens.append(safe(selection.field, 20))
    if selection.x_axis is not None:
        tokens.append(f"x{selection.x_axis}-{range_name(selection.x_indices, selection.x_axis)}")
    if selection.y_axis is not None:
        role = "curves" if selection.plot_kind == "lines" else "y"
        tokens.append(f"{role}{selection.y_axis}-{range_name(selection.y_indices, selection.y_axis)}")
    tokens.extend(f"a{axis}-{index}" for axis, index in sorted(selection.fixed.items()))
    tokens.append(selection_layout(selection))
    return "_".join(tokens)


def available_export_stem(output_dir, stem):
    """Keep each PNG/HTML set together and preserve existing exports."""
    candidate = stem
    number = 2
    extensions = (".csv", ".png", ".json", ".html", ".csv.partial")
    while any((output_dir / (candidate + extension)).exists() for extension in extensions):
        candidate = f"{stem}_{number}"
        number += 1
    return candidate


def export_selection(dataset, dataset_path, selection, source_path, output_dir):
    """Save only PNG/HTML plots and return selection details in memory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = selection_filename(dataset_path, selection, source_path, dataset.shape)
    stem = available_export_stem(output_dir, stem)
    png_path = output_dir / (stem + ".png")
    try:
        plot = save_plot(dataset, selection, png_path, Path(source_path).name)
    except (ImportError, OSError, ValueError, RuntimeError, TypeError) as exc:
        plot = {"saved": False, "reason": str(exc)}
    print(f"Saved plot: {png_path}" if plot["saved"] else f"Plot skipped: {plot['reason']}")
    if plot.get("html_file"):
        print(f"Open in a browser to compare curves: {output_dir / plot['html_file']}")
    elif plot.get("html_error"):
        print(plot["html_error"])
    ancestor_attributes = {}
    obj = dataset.parent
    while True:
        ancestor_attributes[obj.name] = read_attributes(obj)
        if obj.name == "/":
            break
        obj = obj.parent
    metadata = {
        "source_file": str(Path(source_path).resolve()), "dataset_path": dataset_path,
        "source_shape": list(dataset.shape), "source_dtype": str(dataset.dtype),
        "field": selection.field, "index_base": 0,
        "layout": selection_layout(selection),
        "x_axis": selection.x_axis, "y_axis": selection.y_axis,
        "x_range": [selection.x_indices.start, selection.x_indices.stop, selection.x_indices.step],
        "y_range": [selection.y_indices.start, selection.y_indices.stop, selection.y_indices.step],
        "fixed_indices": selection.fixed, "range_convention": "start, stop (exclusive), step",
        "attributes": read_attributes(dataset), "ancestor_attributes": ancestor_attributes,
        "axis_labels": [dataset.dims[axis].label for axis in range(dataset.ndim)],
        "plot": plot,
        "plot_file": png_path.name if plot["saved"] else None,
        "html_file": plot.get("html_file"),
    }
    if selection.plot_kind == "lines":
        metadata.update({"curve_axis": selection.y_axis,
                         "curve_label": selection.curve_label or f"Axis {selection.y_axis}",
                         "curve_range": metadata["y_range"],
                         "curve_label_source": "User label; indices are array positions, not physical IDs"})
    return metadata



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", help="Optional HDF5 path or filename in h5_files/")
    parser.add_argument("--output-dir", type=Path, default=BASE / "outputs" / "extracted")
    parser.add_argument("--wv-analysis", action="store_true",
                        help="Explicitly use WVValue analysis after choosing a dataset")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    print("HDF5 plot extractor (PNG/HTML only). Enter q at any prompt to quit.")
    try:
        file_path = resolve_input(args.file) if args.file else choose_file()
        if not h5py.is_hdf5(file_path):
            raise ValueError(f"Not a valid HDF5 file: {file_path}")
        with h5py.File(file_path, "r") as handle:
            dataset, dataset_path = browse_dataset(handle)
            describe_dimensions(dataset)
            appears_wv = "wvvalue" in dataset_path.lower().split("/")
            selection = "wv" if args.wv_analysis else choose_selection(dataset, allow_wv=appears_wv)
            if selection == "wv":
                from wv_analysis import run_wv_analysis
                run_wv_analysis(dataset, dataset_path, file_path, args.output_dir, ask)
                return 0
            second_axis = "Curve axis" if selection.plot_kind == "lines" else "Y axis"
            print(f"\nX axis: {selection.x_axis}; {second_axis}: {selection.y_axis}")
            print(f"Fixed indices: {selection.fixed}")
            print(f"Selected values: {len(selection.x_indices) * len(selection.y_indices):,}")
            print("Small preview (first 5 selected rows / 6 selected columns):")
            with np.printoptions(threshold=30, linewidth=100):
                preview = str(read_selection(dataset, selection, selection.x_indices[:6], selection.y_indices[:5]))
            print(preview if len(preview) <= 4000 else preview[:4000] + " ... [text truncated]")
            export_selection(dataset, dataset_path, selection, file_path, args.output_dir)
        return 0
    except (Cancelled, EOFError, KeyboardInterrupt):
        print("\nExtraction cancelled.")
        return 0
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
