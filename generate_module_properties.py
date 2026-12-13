"""Create the module CSV used by both cut explorers, joining by physical ID.

python generate_module_properties.py --model h5_files/model.h5 \
    --cuts h5_files/SOVNWaterValue.h5 --output outputs/module_properties.csv

Reads /hydro_data/<area>/Module_data and the cut file's Info/Module.
No units are inferred or converted. Modules with MaxReservoir below 0.2 in
the cut identity table are excluded; 0.2 is included. The explorers retain
responsibility for their coefficient analysis filters.
"""

import argparse
import csv
from pathlib import Path
import sys

import h5py
import numpy as np


COLUMNS = ["module_id", "module_name", "area", "reg_level", "category", "max_flow"]


def text(value, encoding):
    return value.decode(encoding).strip() if isinstance(value, bytes) else str(value).strip()


def integer_id(value, source):
    if not np.isfinite(value) or value != int(value):
        raise ValueError(f"{source}: module IDs must be finite integers")
    return int(value)


def require_fields(dataset, fields):
    missing = set(fields) - set(dataset.dtype.names or ())
    if missing:
        raise ValueError(f"{dataset.name}: missing fields {sorted(missing)}")


def one_dataset(handle, paths):
    found = [handle[p] for p in paths if p in handle and isinstance(handle[p], h5py.Dataset)]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one dataset among {paths}")
    return found[0]


def category(value):
    """Use the explorers' thresholds on the stored value, without rounding."""
    if np.isnan(value):
        return ""
    return 1 if value <= 0.2 else 2 if value <= 1 else 3


def build_rows(model_path, cut_path, encoding="cp1252"):
    """Return compatible CSV rows and warnings; never read coefficient arrays."""
    properties = {}
    notes = []
    with h5py.File(model_path, "r") as model:
        if "/hydro_data" not in model:
            raise ValueError("Model file has no /hydro_data group")
        for area, group in model["/hydro_data"].items():
            if not isinstance(group, h5py.Group) or "Module_data" not in group:
                continue
            dataset = group["Module_data"]
            require_fields(dataset, ["res_id", "res_name", "reg_level"])
            if dataset.ndim != 1:
                raise ValueError(f"{dataset.name}: expected a one-dimensional module table")
            fields = ["res_id", "res_name", "reg_level"]
            has_flow = "max_flow" in dataset.dtype.names
            if has_flow:
                fields.append("max_flow")
            else:
                notes.append(f"{dataset.name}: max_flow absent; CSV cells left blank.")
            for row in dataset.fields(fields)[:]:
                module_id = integer_id(row["res_id"], dataset.name)
                if module_id in properties:
                    raise ValueError(f"Duplicate model module ID: {module_id}")
                regulation = float(row["reg_level"])
                flow = float(row["max_flow"]) if has_flow else np.nan
                for label, value in [("reg_level", regulation), ("max_flow", flow)]:
                    if np.isinf(value) or value < 0:
                        raise ValueError(f"Module {module_id}: invalid {label}={value}")
                name = text(row["res_name"], encoding)
                if not name:
                    raise ValueError(f"Module {module_id}: empty model name")
                properties[module_id] = dict(module_id=module_id, module_name=name, area=area,
                    reg_level="" if np.isnan(regulation) else regulation,
                    category=category(regulation), max_flow="" if np.isnan(flow) else flow)
                if np.isnan(regulation):
                    notes.append(f"Module {module_id}: reg_level is NaN; regulation and category left blank.")
    if not properties:
        raise ValueError("No /hydro_data/<area>/Module_data records found")

    rows = []
    seen = set()
    with h5py.File(cut_path, "r") as cuts:
        coefficients = one_dataset(cuts, ("/Cut/CutValues", "/Cut/Cutvalues"))
        if (coefficients.ndim != 4 or min(coefficients.shape) < 1
                or coefficients.shape[1] < 2 or coefficients.dtype.kind not in "fiu"):
            raise ValueError("CutValues must have real numeric axes [cut, module+constant, scenario, week]")
        info = one_dataset(cuts, ("/Info/Module", "/info/Module"))
        require_fields(info, ["ModuleNumber", "ModuleName", "MaxReservoir"])
        if info.shape != (coefficients.shape[1] - 1,):
            raise ValueError("Info/Module row count does not match CutValues module count")
        excluded = []
        for row in info.fields(["ModuleNumber", "ModuleName", "MaxReservoir"])[:]:
            module_id = integer_id(row["ModuleNumber"], info.name)
            if module_id in seen:
                raise ValueError(f"Duplicate cut-file module ID: {module_id}")
            seen.add(module_id)
            if module_id not in properties:
                raise ValueError(f"Cut-file module {module_id} is missing from model Module_data")
            record = properties[module_id]
            if text(row["ModuleName"], encoding) != record["module_name"]:
                raise ValueError(f"Module {module_id}: model and cut-file names disagree; check files/encoding")
            capacity = float(row["MaxReservoir"])
            if not np.isfinite(capacity) or capacity < 0:
                raise ValueError(f"Module {module_id}: invalid MaxReservoir={capacity}")
            if capacity < 0.2:
                excluded.append(module_id)
            else:
                rows.append(record)
        if excluded:
            notes.append(f"Excluded {len(excluded)} modules with MaxReservoir < 0.2: {excluded}")
    extra = sorted(set(properties) - seen)
    if extra:
        notes.append(f"Model IDs absent from the cut file were omitted: {extra}")
    return rows, notes


def write_csv(rows, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects earlier mappings and any input file.
    with output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="FanSi model.h5")
    parser.add_argument("--cuts", type=Path, required=True, help="Corresponding cut HDF5 file")
    parser.add_argument("--output", type=Path, default=Path("outputs/module_properties.csv"))
    parser.add_argument("--encoding", default="cp1252", help="Stored name encoding (default: cp1252, as in the explorers)")
    args = parser.parse_args(argv)
    try:
        rows, notes = build_rows(args.model.expanduser(), args.cuts.expanduser(), args.encoding)
        write_csv(rows, args.output.expanduser())
    except (OSError, ValueError, KeyError, TypeError, LookupError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Saved {len(rows)} modules to {args.output.resolve()}")
    for note in notes:
        print(f"NOTE: {note}")
    print("Units are not inferred or converted. Category thresholds use unrounded stored reg_level values.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
