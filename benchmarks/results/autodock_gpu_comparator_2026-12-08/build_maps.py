#!/usr/bin/env python3
"""Build and validate one frozen development receptor's AutoGrid 4 maps."""

import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import time

BENCHMARKS = Path(__file__).resolve().parents[2]
V1_SHA256 = "1f40f4a923a8418e9337ab2abbcdd90924e592ce460b5fe0b0564187b2777c88"
V2_SHA256 = "ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950"
AUTOGRID = Path("/data/shared/appl/autogrid/4.2.6/bin/autogrid4")
AUTOGRID_SHA256 = "6ad31872e63777cb1795b7c211d93921c383163b8bfac77495da82b7902816ff"
PARAMETERS = Path("/data/shared/appl/ad4/params/AD4.1_bound.dat")
PARAMETERS_SHA256 = "b94d7f46bdae8b3a7f635943cf467c0b1a40f8347284ee18d0876f7ef8c9a9aa"
SPACING = Decimal("0.25")
CENTER_PRECISION = Decimal("0.001")
MAP_HEADERS = ("GRID_PARAMETER_FILE", "GRID_DATA_FILE", "MACROMOLECULE",
               "SPACING", "NELEMENTS", "CENTER")
TARGET_FILES = ("box.json", "crystal_ligand_heavy.json", "ligand.fdmol",
                "ligand.pdbqt", "receptor.fdmol", "receptor.pdbqt")


def file_receipt(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        size = stream.tell()
    return {"sha256": digest, "bytes": size}


def pin(path, expected):
    evidence = file_receipt(path)
    if evidence["sha256"] != expected:
        raise ValueError(f"{path.name} checksum differs from pin")
    return evidence


def load_inputs(root, target, receipt):
    target_list = BENCHMARKS / "results/external_comparator_2026-12-08/targets.txt"
    if target not in target_list.read_text().split():
        raise ValueError("target is outside the frozen 24-target cohort")
    first = BENCHMARKS / "panel_v1/manifest.json"
    second = root / "panel_v2_manifest.json"
    receipt["panel_manifests"] = {"v1": pin(first, V1_SHA256), "v2": pin(second, V2_SHA256)}
    v1, v2 = (json.loads(path.read_text())["targets"][target] for path in (first, second))
    if (v1["split"], v2["split"], v2["panel_origin"]) != ("dev", "dev", "panel_v1"):
        raise ValueError("target has inconsistent split or origin")
    case = root / "targets" / target
    for name in TARGET_FILES:
        actual = file_receipt(case / name)
        if actual != v1["files"][name] or actual != v2["files"][name]:
            raise ValueError(f"frozen payload differs for {name}")
        receipt["inputs"][name] = actual
    return case


def grid_geometry(box, policy):
    center, size = ([Decimal(str(value)) for value in box[name]] for name in ("center", "size"))
    if len(center) != 3 or len(size) != 3 or not all(v.is_finite() for v in center + size):
        raise ValueError("invalid box geometry")
    if min(size) <= 0:
        raise ValueError("nonpositive box size")
    serialized_center = [v.quantize(CENTER_PRECISION, rounding=ROUND_HALF_UP) for v in center]
    radius = [s / 2 + abs(c - g) for s, c, g in zip(size, center, serialized_center)]
    intervals = [2 * int((r / SPACING).to_integral_value(rounding=ROUND_CEILING)) for r in radius]
    if max(intervals) + 1 > 256:
        raise ValueError("grid exceeds AutoDock-GPU's 256 samples per dimension")
    actual_size = [n * SPACING for n in intervals]
    if policy == "exact" and (center != serialized_center or size != actual_size):
        raise ValueError("box is not exactly representable at 0.25 Å spacing and 0.001 Å center precision")
    lower = [g - s / 2 for g, s in zip(serialized_center, actual_size)]
    upper = [g + s / 2 for g, s in zip(serialized_center, actual_size)]
    return dict(
        policy=policy, spacing=str(SPACING), intervals=intervals,
        frozen_center=list(map(str, center)), frozen_size=list(map(str, size)),
        actual_center=list(map(str, serialized_center)), actual_size=list(map(str, actual_size)),
        actual_lower=list(map(str, lower)), actual_upper=list(map(str, upper)),
        center_delta=[str(g - c) for g, c in zip(serialized_center, center)],
        size_delta=[str(a - s) for a, s in zip(actual_size, size)],
        lower_extension=[str(c - s / 2 - g) for c, s, g in zip(center, size, lower)],
        upper_extension=[str(g - c - s / 2) for c, s, g in zip(center, size, upper)],
    )


def atom_types(pdbqt):
    types = set()
    for line in pdbqt.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            types.add(line[77:].strip())
    if not types or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", item) for item in types):
        raise ValueError(f"invalid AutoDock atom types in {pdbqt.name}")
    return sorted(types)


def configure(out, geometry, receptor_types, ligand_types):
    map_types = ligand_types + ["e", "d"]
    names = [f"receptor.{kind}.map" for kind in map_types]
    gpf = [
        "parameter_file AD4.1_bound.dat",
        "npts " + " ".join(map(str, geometry["intervals"])),
        "gridfld receptor.maps.fld",
        f"spacing {geometry['spacing']}",
        "receptor_types " + " ".join(receptor_types),
        "ligand_types " + " ".join(ligand_types),
        "receptor receptor.pdbqt",
        "gridcenter " + " ".join(geometry["actual_center"]),
        "smooth 0.5",
        *[f"map {name}" for name in names[:-2]],
        f"elecmap {names[-2]}",
        f"dsolvmap {names[-1]}",
        "dielectric -0.1465",
    ]
    (out / "receptor.gpf").write_text("\n".join(gpf) + "\n")
    return names


def check_geometry(header, geometry):
    if (Decimal(header["SPACING"]) != SPACING
            or list(map(int, header["NELEMENTS"].split())) != geometry["intervals"]
            or list(map(Decimal, header["CENTER"].split())) != list(map(Decimal, geometry["actual_center"]))):
        raise ValueError("AutoGrid output geometry differs from the requested grid")
    if (header["MACROMOLECULE"].removeprefix("./") != "receptor.pdbqt"
            or header["GRID_PARAMETER_FILE"].removeprefix("./") != "receptor.gpf"):
        raise ValueError("AutoGrid output identifies unexpected inputs")


def validate_outputs(out, geometry, names, max_bytes, receipt):
    fld = out / "receptor.maps.fld"
    body = fld.read_text().splitlines()
    field_header = dict(line[1:].split(maxsplit=1) for line in body
                        if line.startswith(tuple(f"#{name} " for name in MAP_HEADERS)))
    check_geometry(field_header, geometry)
    labels = [line.split()[0].removeprefix("label=") for line in body if line.startswith("label=")]
    expected_labels = [f"{name.split('.')[1]}-affinity" for name in names[:-2]]
    if labels != expected_labels + ["Electrostatics", "Desolvation"]:
        raise ValueError("field descriptor map labels differ from GPF")
    variables = [line.split() for line in body if line.startswith("variable ")]
    expected_variables = [["variable", str(i), f"file={name}", "filetype=ascii", "skip=6"]
                          for i, name in enumerate(names, 1)]
    if [line[:5] for line in variables] != expected_variables:
        raise ValueError("field descriptor map references differ from GPF")
    xyz = out / "receptor.maps.xyz"
    coords = [line.split()[:5] for line in body if line.startswith("coord ")]
    if coords != [["coord", str(axis + 1), f"file={xyz.name}", "filetype=ascii", f"offset={2 * axis}"]
                  for axis in range(3)]:
        raise ValueError("unexpected field coordinate references")
    dims = math.prod(n + 1 for n in geometry["intervals"])
    bounds = [list(map(Decimal, line.split())) for line in xyz.read_text().splitlines()]
    expected_bounds = [list(map(Decimal, pair))
                       for pair in zip(geometry["actual_lower"], geometry["actual_upper"])]
    if bounds != expected_bounds:
        raise ValueError("field coordinate bounds differ from planned extents")
    receipt["field_header"] = field_header
    paths = [out / name for name in names]
    if sum(path.stat().st_size for path in paths) > max_bytes:
        raise ValueError("generated maps exceed total map-byte limit")
    for path in paths:
        with path.open() as stream:
            header = {}
            for key in MAP_HEADERS:
                actual, _, value = stream.readline().strip().partition(" ")
                if actual != key or not value.strip():
                    raise ValueError(f"{path.name}: malformed map header")
                header[key] = value.strip()
            check_geometry(header, geometry)
            if header["GRID_DATA_FILE"].removeprefix("./") != fld.name:
                raise ValueError(f"{path.name}: field reference differs from GPF")
            count = 0
            for line in stream:
                count += 1
                if count > dims or not math.isfinite(float(line)):
                    raise ValueError(f"{path.name}: invalid grid sample")
            if count != dims:
                raise ValueError(f"{path.name}: wrong grid sample count")
        kind = path.name.split(".")[1]
        receipt["files"][path.name] = {
            **file_receipt(path), "header": header, "sample_count": count,
            "kind": {"e": "electrostatic", "d": "desolvation"}.get(kind, "affinity"),
        }
    for path in (fld, xyz, out / "receptor.gpf"):
        receipt["files"][path.name] = file_receipt(path)


def build(args, receipt):
    receipt["failure_stage"] = "inputs"
    case = load_inputs(args.data_dir, args.target, receipt)
    receipt["failure_stage"] = "geometry"
    box = json.loads((case / "box.json").read_text(), parse_float=Decimal)
    geometry = grid_geometry(box, args.box_policy)
    receipt["geometry"] = geometry
    receipt["failure_stage"] = "tools"
    receipt["tools"] = {"autogrid": pin(AUTOGRID, AUTOGRID_SHA256),
                        "parameters": pin(PARAMETERS, PARAMETERS_SHA256)}
    version = subprocess.check_output([AUTOGRID, "--version"], text=True, timeout=15)
    if not re.search(r"^AutoGrid 4\.2\.6\s*$", version, re.MULTILINE):
        raise ValueError("unexpected AutoGrid version")
    receipt["tools"]["autogrid"]["version"] = "4.2.6"
    receipt["failure_stage"] = "gpf"
    receptor_types = atom_types(case / "receptor.pdbqt")
    ligand_types = atom_types(case / "ligand.pdbqt")
    known_types = {line.split()[1] for line in PARAMETERS.read_text().splitlines()
                   if line.startswith("atom_par ")}
    if set(receptor_types + ligand_types) - known_types or len(receptor_types) > 20 or len(ligand_types) > 14:
        raise ValueError("AutoGrid parameters or executable do not support frozen atom type set")
    receipt["receptor_types"] = receptor_types
    receipt["ligand_types"] = ligand_types
    out = args.out_dir
    shutil.copyfile(PARAMETERS, out / PARAMETERS.name)
    shutil.copyfile(case / "receptor.pdbqt", out / "receptor.pdbqt")
    names = configure(out, geometry, receptor_types, ligand_types)
    samples = math.prod(n + 1 for n in geometry["intervals"])
    if samples * len(names) * 2 > args.max_map_bytes:
        raise ValueError("minimum map payload exceeds requested map-byte limit")
    receipt["failure_stage"] = "autogrid"

    def limits():
        memory = args.max_memory_mib * (1 << 20)
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        resource.setrlimit(resource.RLIMIT_FSIZE, (args.max_map_bytes, args.max_map_bytes))

    start = time.perf_counter()
    try:
        with (out / "autogrid.stdout.log").open("wb") as log:
            result = subprocess.run(
                [AUTOGRID, "-p", "receptor.gpf", "-l", "autogrid.glg"],
                cwd=out, stdout=log, stderr=subprocess.STDOUT,
                timeout=args.timeout, preexec_fn=limits, check=False,
            )
    finally:
        receipt["wall_seconds"] = time.perf_counter() - start
    receipt["exit_code"] = result.returncode
    if result.returncode or "Successful Completion." not in (out / "autogrid.glg").read_text():
        raise ValueError("AutoGrid did not attest successful completion")
    receipt["failure_stage"] = "validation"
    validate_outputs(out, geometry, names, args.max_map_bytes, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="Fresh target directory")
    parser.add_argument("--box-policy", choices=("exact", "cover"), required=True)
    parser.add_argument("--timeout", type=int, default=150)
    parser.add_argument("--max-map-bytes", type=int, default=536870912)
    parser.add_argument("--max-memory-mib", type=int, default=2048)
    args = parser.parse_args()
    if min(args.timeout, args.max_map_bytes, args.max_memory_mib) <= 0:
        parser.error("limits must be positive")
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, mode=0o700)
    receipt = dict(schema="fd-adgpu-map-v1", success=False, target=args.target,
                   box_policy=args.box_policy, wall_seconds=None, inputs={}, files={},
                   tools={}, geometry=None, timeout_seconds=args.timeout,
                   max_map_bytes=args.max_map_bytes, max_memory_mib=args.max_memory_mib)
    start = time.perf_counter()
    try:
        build(args, receipt)
        receipt["success"] = True
        receipt["failure_stage"] = None
    except (OSError, ValueError, KeyError, ArithmeticError, subprocess.SubprocessError) as error:
        receipt["failure"] = "timeout" if isinstance(error, subprocess.TimeoutExpired) else type(error).__name__
        print(error, file=sys.stderr)
    finally:
        receipt["build_wall_seconds"] = time.perf_counter() - start
        with (args.out_dir / "map_receipt.json").open("x", encoding="utf-8") as output:
            json.dump(receipt, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
    return 0 if receipt["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
