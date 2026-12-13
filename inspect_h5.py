"""Inspect any HDF5 file without modifying it (requires h5py and NumPy).

Usage:
    python inspect_h5.py h5_files/SAMRES.h5
    python inspect_h5.py SAMRES.h5 --dataset /some/dataset --preview 10
    python inspect_h5.py SAMRES.h5 --search price --summary

Bare filenames are also looked up in h5_files/ beside this script. Reports
default to outputs/ beside this script. Import inspect_file() to reuse its
dataset dictionaries and exact HDF5 paths in later analysis scripts.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np


BASE = Path(__file__).resolve().parent
MAX_STATS_VALUES = 1_000_000
MAX_STATS_BYTES = 16 * 1024 * 1024
CSV_COLUMNS = [
    "file", "dataset_path", "parent_group", "dataset_name", "shape", "ndim",
    "dtype", "size", "attribute_names",
]


def read_attributes(obj):
    """Return readable attribute values, retaining names when a read fails.

    HDF5 attributes cannot be sliced: each attribute is read as a whole.
    Large array representations are abbreviated to keep reports readable.
    """
    attributes = {}
    try:
        names = list(obj.attrs)
    except (OSError, RuntimeError, ValueError) as exc:
        return {"<attribute error>": str(exc)}
    for name in names:
        try:
            with np.printoptions(threshold=20, edgeitems=3, linewidth=100):
                attributes[name] = repr(obj.attrs[name])
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            attributes[name] = f"<unreadable: {exc}>"
    return attributes


def dataset_metadata(dataset, file_path=None, dataset_path=None):
    """Read metadata only; shape is a tuple (or None for a null dataspace).

    dataset_path can retain the exact traversal path when hard/soft links alias
    an object. No dataset values are read here.
    """
    path = dataset_path if dataset_path is not None else dataset.name
    parent, _, name = path.rpartition("/")
    return {
        "file": str(file_path if file_path is not None else dataset.file.filename),
        "dataset_path": path,
        "parent_group": parent or "/",
        "dataset_name": name,
        "shape": dataset.shape,
        "ndim": dataset.ndim,
        "dtype": str(dataset.dtype),
        "size": dataset.size,
        "attribute_names": list(dataset.attrs),
    }


def walk_group(group, file_path, path="/", prefix="", ancestors=(),
               include_attributes=True):
    """Yield group/dataset entries, preserving aliases and stopping link cycles.

    Unreadable objects and dangling links become explicit error entries so
    inspection can continue with their siblings. Linked groups are traversed,
    including external links, but ancestors are never traversed again.
    """
    identity = (str(Path(group.file.filename).resolve()),
                h5py.h5o.get_info(group.id).addr)
    ancestors = ancestors + (identity,)
    names = list(group.keys())
    for index, name in enumerate(names):
        last = index == len(names) - 1
        full_path = path.rstrip("/") + "/" + name
        entry = {
            "path": full_path, "name": name,
            "tree_prefix": prefix + ("└── " if last else "├── "),
            "child_prefix": prefix + ("    " if last else "│   "),
        }
        try:
            obj = group[name]
            entry["attributes"] = read_attributes(obj) if include_attributes else {}
            if isinstance(obj, h5py.Dataset):
                entry["kind"] = "dataset"
                entry["metadata"] = dataset_metadata(obj, file_path, full_path)
            elif isinstance(obj, h5py.Group):
                entry["kind"] = "group"
                obj_identity = (str(Path(obj.file.filename).resolve()),
                                h5py.h5o.get_info(obj.id).addr)
                entry["cycle"] = obj_identity in ancestors
            else:
                entry["kind"] = "named datatype"
            yield entry
            if entry["kind"] == "group" and not entry["cycle"]:
                yield from walk_group(obj, file_path, full_path,
                                      entry["child_prefix"], ancestors,
                                      include_attributes)
        except (KeyError, OSError, RuntimeError, ValueError, TypeError) as exc:
            yield {**entry, "kind": "error", "error": str(exc)}


def inspect_file(file_path, include_attributes=True):
    """Return entries and reusable dataset metadata; close the file on return."""
    with h5py.File(file_path, "r") as handle:
        root = {
            "kind": "group", "path": "/", "name": "/",
            "tree_prefix": "", "child_prefix": "",
            "attributes": read_attributes(handle) if include_attributes else {},
        }
        entries = [root, *walk_group(handle, file_path,
                                    include_attributes=include_attributes)]
    return {
        "entries": entries,
        "datasets": [entry["metadata"] for entry in entries
                     if entry["kind"] == "dataset"],
    }


def tree_lines(entries):
    """Build the same hierarchical tree for the terminal and text report."""
    lines = []
    for entry in entries:
        line = entry["tree_prefix"] + entry["name"]
        if entry["kind"] == "dataset":
            meta = entry["metadata"]
            line += (f"    shape={meta['shape']}, ndim={meta['ndim']}, "
                     f"dtype={meta['dtype']}, path={meta['dataset_path']!r}")
        elif entry["kind"] == "error":
            line += f"    [ERROR: {entry['error']}]"
        elif entry.get("cycle"):
            line += "    [group link to ancestor; recursion stopped]"
        elif entry["kind"] == "named datatype":
            line += "    [named datatype]"
        lines.append(line)
        if entry["kind"] != "error":
            for name, value in entry.get("attributes", {}).items():
                lines.append(entry["child_prefix"] + f"@{name!r} = {value}")
    return lines


def print_tree(entries):
    print("\n".join(tree_lines(entries)))


def search_paths(entries, term):
    """Return entries matching a case-insensitive substring; paths stay intact."""
    return [entry for entry in entries
            if term.casefold() in entry["path"].casefold()]


def save_structure_csv(datasets, output_path):
    """Write one row per dataset. attribute_names is a JSON array of names."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for metadata in datasets:
            row = {key: metadata[key] for key in CSV_COLUMNS}
            row["shape"] = str(metadata["shape"])
            row["attribute_names"] = json.dumps(metadata["attribute_names"],
                                                ensure_ascii=False)
            writer.writerow(row)


def numeric_statistics(dataset):
    """Read only modest real/complex numeric arrays; explicitly skip large ones."""
    if dataset.dtype.kind not in "biufc":
        print("Statistics: non-numeric dtype; min/max and NaN count do not apply.")
        return
    if dataset.size is None or dataset.size == 0:
        print("Statistics: no values (empty or null dataset).")
        return
    if (dataset.size > MAX_STATS_VALUES or
            dataset.size * dataset.dtype.itemsize > MAX_STATS_BYTES):
        print("Statistics skipped: dataset exceeds 1,000,000 values or 16 MiB. "
              "Min/max and NaN count would require scanning the dataset.")
        return
    values = np.asarray(dataset[()])
    if dataset.dtype.kind in "fc":
        nan_mask = np.isnan(values)
        print(f"NaN count: {np.count_nonzero(nan_mask)}")
        values = values[~nan_mask]
    else:
        print("NaN count: not applicable to integer/boolean data")
    if values.size == 0:
        print("Minimum / maximum: undefined (all values are NaN)")
    elif dataset.dtype.kind == "c":
        # Complex values have no natural minimum/maximum ordering.
        print(f"Real component min / max: {values.real.min()} / {values.real.max()}")
        print(f"Imaginary component min / max: {values.imag.min()} / {values.imag.max()}")
        print("Complex data: component extrema exclude values with a NaN component.")
    else:
        print(f"Minimum: {values.min()}")
        print(f"Maximum: {values.max()}")


def preview_dataset(dataset, preview=5):
    """Print metadata and at most preview values along the last dimension.

    For multidimensional data, all preceding axes are fixed at index zero.
    Variable-length values can themselves be large even in a small selection.
    """
    print(f"\nDataset: {dataset.name}")
    print(f"Shape: {dataset.shape}; ndim: {dataset.ndim}; dtype: {dataset.dtype}")
    print("Attributes:")
    attributes = read_attributes(dataset)
    for name, value in attributes.items():
        print(f"  {name!r} = {value}")
    if not attributes:
        print("  (none)")
    failed = False
    try:
        numeric_statistics(dataset)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        print(f"ERROR reading statistics: {exc}")
        failed = True
    if dataset.size is None or dataset.size == 0:
        print("Preview: no values (empty or null dataset).")
        return not failed
    if preview == 0:
        print("Preview disabled (--preview 0).")
        return not failed
    if dataset.ndim == 0:
        selection, label = (), "[()] (scalar)"
    else:
        count = min(preview, dataset.shape[-1])
        selection = (0,) * (dataset.ndim - 1) + (slice(0, count),)
        label = "[" + ", ".join(["0"] * (dataset.ndim - 1) + [f"0:{count}"]) + "]"
    try:
        values = dataset[selection]
        print(f"Preview indices {label}:")
        with np.printoptions(threshold=max(preview, 1), linewidth=100):
            rendered = str(values)
        print(rendered if len(rendered) <= 4000 else rendered[:4000] + " ... [text truncated]")
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        print(f"ERROR reading preview: {exc}")
        failed = True
    return not failed


def print_summary(overview):
    print("Top-level groups:")
    for entry in overview["entries"]:
        if entry["kind"] == "group" and entry["path"].count("/") == 1 and entry["path"] != "/":
            print(f"  {entry['path']}")
    print("Datasets:")
    for metadata in overview["datasets"]:
        print(f"  {metadata['dataset_path']}    shape={metadata['shape']}, dtype={metadata['dtype']}")


def resolve_input(path):
    path = Path(path)
    if not path.exists() and path.parent == Path("."):
        candidate = BASE / "h5_files" / path.name
        if candidate.exists():
            path = candidate
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist or is not a file: {path}")
    return path.resolve()


def nonnegative_int(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", help="HDF5 path, or a filename in h5_files/")
    parser.add_argument("--dataset", help="Exact HDF5 dataset path, with or without a leading /")
    parser.add_argument("--preview", type=nonnegative_int, default=5,
                        help="Maximum preview values along the last axis (default: 5; 0 disables)")
    parser.add_argument("--search", help="Case-insensitive substring of group/dataset paths")
    parser.add_argument("--summary", action="store_true",
                        help="Only top-level groups and dataset paths/shapes/dtypes in terminal; "
                             "suppresses --dataset details. Reports still contain the full tree.")
    parser.add_argument("--output-dir", type=Path, default=BASE / "outputs",
                        help="Report directory (default: outputs/ beside this script)")
    args = parser.parse_args(argv)

    # Windows terminals may use a legacy encoding; reports are always UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        file_path = resolve_input(args.file)
        if not h5py.is_hdf5(file_path):
            raise ValueError(f"Not a valid HDF5 file: {file_path}")
        overview = inspect_file(file_path)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = file_path.stem + "_structure"
        csv_path = args.output_dir / (stem + ".csv")
        text_path = args.output_dir / (stem + ".txt")
        save_structure_csv(overview["datasets"], csv_path)
        report = (f"File: {file_path}\n"
                  "Attributes: large arrays are abbreviated with ellipses.\n\n"
                  + "\n".join(tree_lines(overview["entries"])) + "\n")
        text_path.write_text(report, encoding="utf-8")
        if args.summary:
            print_summary(overview)
        else:
            print_tree(overview["entries"])
        if args.search is not None:
            print(f"\nSearch results for {args.search!r}:")
            matches = search_paths(overview["entries"], args.search)
            for entry in matches:
                print(f"  {entry['path']} [{entry['kind']}]")
            if not matches:
                print("  (no matches)")
        print(f"\nSaved CSV: {csv_path}\nSaved report: {text_path}", file=sys.stderr)
        errors = [entry for entry in overview["entries"] if entry["kind"] == "error"]
        for entry in errors:
            print(f"WARNING: {entry['path']}: {entry['error']}", file=sys.stderr)
        if args.dataset is not None:
            with h5py.File(file_path, "r") as handle:
                try:
                    dataset = handle[args.dataset]
                except KeyError as exc:
                    raise ValueError(f"Dataset does not exist or cannot be opened: {args.dataset!r} ({exc})") from exc
                if not isinstance(dataset, h5py.Dataset):
                    raise ValueError(f"Requested path is not a dataset: {args.dataset!r}")
                if not args.summary and not preview_dataset(dataset, args.preview):
                    return 1
        return 1 if errors else 0
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
