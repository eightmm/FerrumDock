#!/usr/bin/env python3
"""Capture pinned AD4 grid score evidence from a Slurm job step."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


PTX_MANIFEST = Path("kernels/rust-ptx/manifest.json")
FIXTURES = Path("fixtures/pdb_complexes")
ENERGY_TOLERANCE_KCAL_MOL = 1e-3
ENERGIES = (
    "intermolecular_ad4_kcal_mol",
    "torsional_entropy_kcal_mol",
    "ad4_inter_plus_tors_kcal_mol",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def environment(binary, output):
    manifest = json.loads(PTX_MANIFEST.read_text())
    ptx_path = Path(manifest["ptx_path"])
    ptx_sha256 = sha256(ptx_path)
    if ptx_sha256 != manifest["ptx_sha256"]:
        raise ValueError("bundled PTX does not match the checked-in manifest")
    smi = command("nvidia-smi")
    cuda_version = re.search(r"CUDA Version:\s*([\d.]+)", smi)
    status = {
        "commit": command("git", "rev-parse", "HEAD"),
        "binary_sha256": sha256(binary),
        "bundled_ptx": {
            "path": str(ptx_path),
            "sha256": ptx_sha256,
            "manifest_sha256": sha256(PTX_MANIFEST),
            "ptx_isa_version": manifest["ptx_version"],
            "ptx_target": manifest["target"],
            "source_sha256": manifest["source_sha256"],
            "kernel_compiler_revision": manifest["cuda_rust_commit"],
            "kernel_rustc_version": manifest["rustc_version"],
            "kernel_rustup_toolchain": manifest["rustup_toolchain"],
        },
        "rustc": command("rustc", "+1.100.1", "-Vv"),
        "cargo": command("cargo", "+1.100.1", "-V"),
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "slurm_node": os.environ["SLURMD_NODENAME"],
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_step_gpus": os.environ.get("SLURM_STEP_GPUS"),
        "driver_max_cuda_version_reported_by_smi": (
            cuda_version.group(1) if cuda_version else None
        ),
        "gpu_inventory_csv": command(
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,compute_cap,memory.total",
            "--format=csv",
        ),
        "oracle_fixture_supplied": bool(os.environ.get("FD_AD4_1IEP_SOLUTION")),
    }
    write_json(output, status)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def score_args(binary, fixture, backend):
    box = fixture / "box.json"
    receptor = fixture / "receptor.fdmol"
    ligand = fixture / "ligand.fdmol"
    geometry = json.loads(box.read_text())
    args = [
        str(binary), "score-complex", "--receptor", str(receptor),
        "--ligand", str(ligand), "--scoring", "ad4", "--mode", "grid",
        "--center", ",".join(map(str, geometry["center"])),
        "--size", ",".join(map(str, geometry["size"])),
        "--spacing", "0.5", "--backend", backend,
    ]
    if backend == "cuda":
        args += ["--device-ordinal", "0"]

    return args


def timed_score(binary, fixture, backend):
    args = score_args(binary, fixture, backend)
    box = fixture / "box.json"
    receptor = fixture / "receptor.fdmol"
    ligand = fixture / "ligand.fdmol"
    start = time.perf_counter_ns()
    process = subprocess.run(args, capture_output=True, text=True, check=False)
    wall_ns = time.perf_counter_ns() - start
    def redact(text):
        return text.replace(str(binary), "ferrumdock").replace(str(Path.cwd()) + "/", "")

    stdout, stderr = redact(process.stdout), redact(process.stderr)
    fields = dict(
        line.split(" = ", 1)
        for line in stdout.splitlines()
        if " = " in line
    )
    return {
        "fixture": fixture.name,
        "backend": backend,
        "argv": ["ferrumdock", *args[1:]],
        "input_sha256": {
            str(path): sha256(path)
            for path in (box, receptor, ligand, receptor.with_suffix(".pdbqt"),
                         ligand.with_suffix(".pdbqt"))
        },
        "wall_ns": wall_ns,
        "exit_code": process.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "reported_fields": fields,
    }


def score(binary, output):
    runs = []
    comparisons = {}
    expected_ptx = sha256(Path(json.loads(PTX_MANIFEST.read_text())["ptx_path"]))
    for name in ("3ptb", "10gs"):
        cpu, cuda = (timed_score(binary, FIXTURES / name, backend)
                     for backend in ("cpu", "cuda"))
        runs.extend((cpu, cuda))
        try:
            if cpu["exit_code"] or cuda["exit_code"]:
                raise ValueError("score-complex returned a nonzero exit code")
            cpu_fields, cuda_fields = (run["reported_fields"] for run in (cpu, cuda))
            for fields in (cpu_fields, cuda_fields):
                if fields["scoring"] != "ad4" or fields["evaluation_mode"] != "grid":
                    raise ValueError("missing AD4 grid scoring output")
            if cuda_fields["backend"] != "cuda" or cuda_fields["ptx_sha256"] != expected_ptx:
                raise ValueError("CUDA backend or embedded PTX identity mismatch")
            expected = {
                "device_ordinal": "0",
                "grid_source": "native-analytic",
                "energy_only_evaluations": "1",
                "joint_evaluations": "0",
                "local_optimizer_evaluations": "0",
            }
            for key, value in expected.items():
                if cuda_fields[key] != value:
                    raise ValueError(f"unexpected CUDA {key}")
            for key in (
                "pose", "box_center_angstrom", "box_size_angstrom",
                "grid_spacing_angstrom", "torsdof_used",
            ):
                if cpu_fields[key] != cuda_fields[key]:
                    raise ValueError(f"CPU/CUDA mismatch in {key}")
            energy_errors = {
                key: abs(float(cpu_fields[key]) - float(cuda_fields[key]))
                for key in ENERGIES
            }
            if not all(map(math.isfinite, energy_errors.values())):
                raise ValueError("non-finite score or score difference")
            within_tolerance = all(
                error < ENERGY_TOLERANCE_KCAL_MOL for error in energy_errors.values()
            )
            comparisons[name] = {
                "absolute_difference_kcal_mol": energy_errors,
                "within_tolerance": within_tolerance,
            }
        except (KeyError, ValueError) as error:
            comparisons[name] = {"error": str(error)}

    write_json(output, {
        "timing": "One invocation per backend and fixture, including process startup, "
                  "input loading, grid construction, scoring, and teardown. Earlier test "
                  "lanes may warm the job-local CUDA JIT cache.",
        "absolute_tolerance_kcal_mol": ENERGY_TOLERANCE_KCAL_MOL,
        "runs": runs,
        "comparisons": comparisons,
    })
    return int(any(not result.get("within_tolerance") for result in comparisons.values()))


SYSTEM_REPORTS = (
    "cuda_gpu_kern_sum",
    "cuda_gpu_mem_time_sum",
    "cuda_gpu_mem_size_sum",
)
COMPUTE_SECTIONS = {
    "LaunchStats": "Launch Statistics",
    "Occupancy": "Occupancy",
    "MemoryWorkloadAnalysis": "Memory Workload Analysis",
}
KERNEL_PREFIXES = ("fd_ad4_analytic_grid", "fd_ad4_grid_pose")


def profile(binary, output):
    folder = output.parent / "profiles"
    folder.mkdir()
    args = score_args(binary, FIXTURES / "3ptb", "cuda")

    def invoke(command_args, stem, csv_output=False):
        # Keep full diagnostics and unprocessed profiler output in the ignored job directory.
        process = subprocess.run(command_args, capture_output=True, text=True, check=False)
        suffix = "csv" if csv_output else "log"
        (folder / f"{stem}.{suffix}").write_text(process.stdout)
        (folder / f"{stem}.stderr.log").write_text(process.stderr)
        if re.search(r"ERR_NVGPUCTRPERM|permission denied|insufficient permissions",
                     process.stdout + process.stderr, re.IGNORECASE):
            raise ValueError(f"{stem}: permission denied (exit {process.returncode})")
        if process.returncode:
            raise ValueError(f"{stem}: tool exited {process.returncode}")
        return process.stdout

    statuses = {}
    for name in ("nsys", "ncu"):
        tool = shutil.which(name) or shutil.which(name, path="/usr/local/cuda/bin")
        if tool is None:
            statuses[name] = {"status": "unavailable", "reason": "tool absent from PATH"}
            continue
        record = statuses[name] = {}
        try:
            record["version"] = invoke([tool, "--version"], f"{name}-version").strip()
            if name == "nsys":
                base = folder / "nsys-3ptb"
                invoke([
                    tool, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                    "--output", str(base), *args,
                ], "nsys-capture")
                report = base.with_suffix(".nsys-rep")
                for metric in SYSTEM_REPORTS:
                    exported = invoke([
                        tool, "stats", "--force-export=true", "--report", metric, "--format", "csv",
                        "--output", "-", str(report),
                    ], metric, csv_output=True)
                    if metric == "cuda_gpu_kern_sum":
                        if any(prefix not in exported for prefix in KERNEL_PREFIXES):
                            raise ValueError(f"{metric}: expected AD4 kernels absent")
                    elif "CUDA memcpy" not in exported:
                        raise ValueError(f"{metric}: CUDA transfer rows absent")
            else:
                base = folder / "ncu-3ptb"
                sections = [option for section in COMPUTE_SECTIONS for option in ("--section", section)]
                invoke([
                    tool, "--kernel-name", r"regex:fd_ad4_(analytic_grid|grid_pose).*",
                    *sections, "--export", str(base), *args,
                ], "ncu-capture")
                report = base.with_suffix(".ncu-rep")
                exported = invoke([
                    tool, "--import", str(report), "--page", "details", "--csv",
                ], "ncu-sections", csv_output=True)
                lines = exported.splitlines()
                header = next((i for i, line in enumerate(lines) if '"Section Name"' in line), len(lines))
                rows = list(csv.DictReader(lines[header:]))
                for prefix in KERNEL_PREFIXES:
                    available = {
                        row.get("Section Name", "").split(" (")[0]
                        for row in rows
                        if prefix in row.get("Kernel Name", "")
                        and row.get("Metric Value") not in (None, "", "N/A", "n/a")
                    }
                    if not set(COMPUTE_SECTIONS.values()) <= available:
                        raise ValueError(f"ncu-sections: incomplete metrics for {prefix}")
            record["status"] = "collected"
        except (OSError, ValueError) as error:
            record["status"] = "failed"
            record["reason"] = str(error).replace(str(folder) + "/", "")
    write_json(output, {
        "fixture": "3ptb",
        "argv": ["ferrumdock", *args[1:]],
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "profilers": statuses,
    })
    for name, status in statuses.items():
        print(f"profile-{name}\t{status['status']}\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("environment", "score", "profile"))
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "environment":
        environment(args.binary.resolve(), args.output)
        return 0
    if args.stage == "profile":
        profile(args.binary.resolve(), args.output)
        return 0
    return score(args.binary.resolve(), args.output)


if __name__ == "__main__":
    raise SystemExit(main())
