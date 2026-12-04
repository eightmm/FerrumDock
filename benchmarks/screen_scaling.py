#!/usr/bin/env python3
"""Qualify fixed-work CUDA screen routing on 1/2/4 visible physical devices."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
COMPLEXES = ("3ptb", "1stp", "1hsg", "10gs")
ARTIFACTS = ("scores.tsv", "poses.pdbqt", "poses.sdf")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def physical_devices(required):
    """Use CUDA's visible ordinals. Two partitions of one board cannot qualify."""
    driver = ctypes.CDLL("libcuda.so.1")

    def check(call, *args):
        status = getattr(driver, call)(*args)
        if status:
            raise ValueError(f"{call} failed with CUDA status {status}")

    check("cuInit", 0)
    count = ctypes.c_int()
    check("cuDeviceGetCount", ctypes.byref(count))
    if count.value < required:
        raise ValueError(f"requested {required} GPUs, CUDA exposes {count.value}")
    devices = []
    for ordinal in range(required):
        device = ctypes.c_int()
        bus = ctypes.create_string_buffer(32)
        name = ctypes.create_string_buffer(256)
        identifier = (ctypes.c_ubyte * 16)()
        check("cuDeviceGet", ctypes.byref(device), ordinal)
        check("cuDeviceGetPCIBusId", bus, len(bus), device)
        check("cuDeviceGetName", name, len(name), device)
        check("cuDeviceGetUuid", ctypes.byref(identifier), device)
        devices.append(dict(ordinal=ordinal, pci_bus=bus.value.decode(),
                            uuid=str(uuid.UUID(bytes=bytes(identifier))), name=name.value.decode()))
    if len({d["pci_bus"] for d in devices}) != required:
        raise ValueError("selected CUDA ordinals share a physical PCI device")
    return devices


def tasks(count):
    result = []
    for index in range(count):
        complex_id = COMPLEXES[index % len(COMPLEXES)]
        base = ROOT / "fixtures" / "pdb_complexes" / complex_id
        result.append(dict(task_id=f"{complex_id}-{index}", receptor=str(base / "receptor.fdmol"),
                           ligand=str(base / "ligand.fdmol"), box_json=str(base / "box.json"),
                           seed=100 + index // len(COMPLEXES)))
    return result


def audit(output, planned, width, ptx):
    batch = read_json(output / "batch_manifest.json")
    totals = batch["accounting"]
    if (totals["completed"] != len(planned) or totals["failed"] or totals["cancelled"]
            or not totals["pipeline_drained"] or not totals["credits_released"]):
        raise ValueError(f"incomplete screen accounting: {totals}")
    rows = batch["tasks"]
    if [row["task_id"] for row in rows] != [t["task_id"] for t in planned]:
        raise ValueError("missing, duplicate or out-of-order task results")
    signatures = {}
    counts = [0] * width
    for row, task in zip(rows, planned):
        task_dir = output / "tasks" / task["task_id"]
        m = read_json(task_dir / "manifest.json")
        device = row["device_ordinal"]
        execution = m["cuda_execution"]
        config = m["configuration"]
        if (row["status"] != "completed" or m["status"] != "completed"
                or device not in range(width) or not execution
                or execution["device_ordinal"] != device or execution["ptx_sha256"] != ptx
                or config["backend"] != "cuda" or task["seed"] != config["seed"]
                or row["seed"] != task["seed"]
                or m["effort"]["total_evaluations"] != row["total_evaluations"]
                or row["modes_written"] < 1):
            raise ValueError(f"invalid task provenance or work: {task['task_id']}")
        counts[device] += 1
        signatures[task["task_id"]] = {
            "config": config["config_sha256"], "effort": m["effort"],
            "quality": m["pose_geometry"], "best": row["best_reported_score"],
            "artifacts": {name: digest(task_dir / name) for name in ARTIFACTS},
        }
    if 0 in counts:
        raise ValueError(f"requested GPU did no completed work: {counts}")
    return signatures, counts


def compare(reference, results):
    for key, result in results.items():
        if reference.get(key) != result:
            changes = [field for field in result if reference.get(key, {}).get(field) != result[field]]
            raise ValueError(f"{key} differs from 1-GPU reference: {', '.join(changes)}")


def summarize(trials):
    grouped = {}
    for row in trials:
        key = (row["mode"], row["schedule"], row["gpu_count"])
        grouped.setdefault(key, []).append(row["throughput"])
    result = []
    for (mode, schedule, width), rates in grouped.items():
        baseline = statistics.median(grouped[(mode, "static", 1)])
        ratio = statistics.median(rates) / baseline
        result.append(dict(mode=mode, schedule=schedule, gpu_count=width,
                           median_tasks_s=statistics.median(rates), min_tasks_s=min(rates),
                           max_tasks_s=max(rates), throughput_ratio=ratio, efficiency=ratio / width))
    return result


def run(args, root, report):
    widths = [w for w in (1, 2, 4) if w <= args.gpus]
    report["devices"] = physical_devices(args.gpus)
    binary = args.binary.resolve(strict=True)
    report["binary_sha256"] = digest(binary)
    report["source_revision"] = subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    report["source_dirty"] = bool(subprocess.check_output(
        ["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"]))
    ptx = digest(ROOT / "kernels/rust-ptx/fd_cuda_kernels.ptx")
    report["ptx_sha256"] = ptx
    largest = args.tasks_per_gpu * args.gpus
    workload = tasks(largest)
    files = {t[k] for t in workload for k in ("receptor", "ligand", "box_json")}
    report["input_sha256"] = {f: digest(Path(f)) for f in sorted(files)}
    reference = None
    for mode in ("strong", "weak"):
        for width in widths:
            planned = workload[:largest if mode == "strong" else args.tasks_per_gpu * width]
            manifest = root / f"{mode}-{width}.json"
            write_json(manifest, {"tasks": planned})
            schedules = ("static",) if width == 1 else ("static", "dynamic")
            for trial in range(args.repeats):
                # Alternate schedule order to reduce systematic thermal/order bias.
                for schedule in schedules[::1 if trial % 2 == 0 else -1]:
                    label = f"{mode}-{width}-{schedule}-{trial}"
                    output = root / label
                    cmd = [str(binary), "screen", "--manifest", str(manifest), "--out-dir", str(output),
                           "--backend", "cuda", "--resident-mc", "--devices", ",".join(map(str, range(width))),
                           "--exhaustiveness", "8", "--mc-steps", "16", "--local-evals", "128",
                           "--max-inflight", "4", "--grid-cache-entries", "4"]
                    if width > 1:
                        cmd.extend(["--device-schedule", schedule])
                    row = dict(mode=mode, gpu_count=width, schedule=schedule, trial=trial,
                               argv=cmd, tasks_planned=len(planned), status="running")
                    report["trials"].append(row)
                    write_json(root / "report.json", report)
                    with (root / f"{label}.log").open("w") as log:
                        start = time.perf_counter()
                        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
                        row["seconds"] = time.perf_counter() - start
                    row["exit_code"] = rc
                    if rc:
                        raise ValueError(f"{label} returned {rc}, see {label}.log")
                    results, counts = audit(output, planned, width, ptx)
                    if reference is None:
                        reference = results
                    compare(reference, results)
                    row.update(status="passed", completed_per_device=counts,
                               throughput=sum(counts) / row["seconds"])
    report["summary"] = summarize(report["trials"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/ferrumdock")
    parser.add_argument("--out", required=True, type=Path, help="new result directory")
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tasks-per-gpu", type=int, default=16)
    args = parser.parse_args()
    if args.repeats < 1 or args.tasks_per_gpu < len(COMPLEXES):
        parser.error("positive repeats and at least four tasks per GPU required")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(schema="fd-screen-scaling-v1", status="running", trials=[],
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    try:
        run(args, root, report)
        report["status"] = "passed"
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc) or type(exc).__name__)
        if report["trials"] and report["trials"][-1]["status"] == "running":
            report["trials"][-1]["status"] = "failed"
    finally:
        write_json(root / "report.json", report)
    print(report.get("error", "passed"), file=sys.stderr)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
