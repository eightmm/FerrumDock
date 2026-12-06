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
import os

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


def cpu_tasks():
    """Four pinned, heterogeneous prepared fixture tasks with stable identities."""
    result = []
    for index, complex_id in enumerate(COMPLEXES):
        base = ROOT / "fixtures" / "pdb_complexes" / complex_id
        result.append(dict(task_id=f"cpu-{complex_id}", receptor=str(base / "receptor.fdmol"),
                           ligand=str(base / "ligand.fdmol"), box_json=str(base / "box.json"),
                           seed=100 + index))
    return result


def cpu_input_identity(task):
    inputs = {}
    for role in ("receptor", "ligand"):
        source = Path(task[role])
        inputs[role] = {
            "fdmol_sha256": digest(source),
            "pdbqt_sha256": digest(source.with_suffix(".pdbqt")),
        }
    box = read_json(Path(task["box_json"]))
    return dict(inputs=inputs, box=dict(center_angstrom=box["center"], size_angstrom=box["size"],
                                        penalty_stiffness=1000.0))


def _run_screen(binary, manifest, output, *, cpu_threads=2):
    cmd = [str(binary), "screen", "--manifest", str(manifest), "--out-dir", str(output),
           "--backend", "cpu", "--scoring", "vina", "--exhaustiveness", "1",
           "--mc-steps", "8", "--local-evals", "64", "--num-modes", "1",
           "--cpu-threads", str(cpu_threads), "--max-inflight", "2"]
    start = time.perf_counter()
    with (output.parent / (output.name + ".log")).open("w") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        _, status, usage = os.wait4(process.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        process.returncode = rc
    seconds = time.perf_counter() - start
    rss_bytes = int(usage.ru_maxrss * 1024)
    if rss_bytes <= 0:
        raise ValueError("wait4 returned no positive per-process RSS measurement")
    return cmd, rc, seconds, rss_bytes


def audit_cpu(output, planned):
    batch = read_json(output / "batch_manifest.json")
    accounting = batch["accounting"]
    rows = batch["tasks"]
    if (accounting["tasks_total"] != len(planned) or accounting["completed"] != len(planned)
            or accounting["failed"] or accounting["cancelled"]
            or not accounting["pipeline_drained"] or not accounting["credits_released"]):
        raise ValueError(f"CPU smoke accounting incomplete: {accounting}")
    if [row["task_id"] for row in rows] != [task["task_id"] for task in planned]:
        raise ValueError("missing, duplicate or out-of-order CPU terminal task results")
    if batch["configuration"]["backend"] != "cpu" or batch["configuration"]["devices"] != 0:
        raise ValueError("CPU smoke output reports non-CPU backend or devices")
    latencies = {}
    signatures = {}
    for row, task in zip(rows, planned):
        directory = output / "tasks" / task["task_id"]
        run = read_json(directory / "manifest.json")
        if (row["status"] != "completed" or run["status"] != "completed"
                or run["configuration"]["backend"] != "cpu"
                or run["configuration"]["seed"] != task["seed"]
                or row["seed"] != task["seed"] or run["cuda_execution"] is not None
                or run["effort"]["total_evaluations"] != row["total_evaluations"]
                or row["modes_written"] < 1):
            raise ValueError(f"invalid CPU task provenance or work: {task['task_id']}")
        native_ms = row["total_ms"]
        if not isinstance(native_ms, (int, float)) or native_ms < 0:
            raise ValueError(f"invalid native task timing: {task['task_id']}")
        latencies[task["task_id"]] = native_ms
        entries = {entry["path"]: entry["sha256"] for entry in run["artifacts"]}
        if not set(ARTIFACTS) <= entries.keys():
            raise ValueError(f"missing published CPU artifacts: {task['task_id']}")
        artifacts = {}
        for name in ARTIFACTS:
            actual = digest(directory / name)
            if entries[name] != actual:
                raise ValueError(f"published CPU artifact hash mismatch: {task['task_id']}/{name}")
            artifacts[name] = actual
        signatures[task["task_id"]] = dict(seed=task["seed"], evaluations=row["total_evaluations"],
                                            artifacts=artifacts)
    return batch, latencies, signatures


def cpu_smoke(args, root, report):
    if sys.platform != "linux":
        raise ValueError("--cpu-smoke currently requires Linux wait4 RSS accounting")
    if args.binary is None:
        raise ValueError("--cpu-smoke requires an explicit --binary path")
    binary = args.binary.resolve(strict=True)
    report["binary_sha256"] = digest(binary)
    report["source_revision"] = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    report["source_dirty"] = bool(subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]))
    import importlib.util
    spec = importlib.util.spec_from_file_location("ops_qualification", ROOT / "benchmarks/ops_qualification.py")
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    source_hash, ptx_hash = ops.kernel_identity()
    report["kernel_source_sha256"] = source_hash
    report["bundled_ptx_sha256"] = ptx_hash
    report["cuda_probe"] = "not_requested; physical_devices and ctypes.CDLL bypassed"
    tasks = cpu_tasks()
    manifest = root / "cpu-smoke-manifest.json"
    write_json(manifest, {"tasks": tasks})
    output = root / "cpu-smoke"
    cmd, rc, wall_seconds, rss_bytes = _run_screen(binary, manifest, output,
                                                     cpu_threads=args.cpu_threads)
    if rc:
        raise ValueError(f"CPU smoke returned {rc}; see cpu-smoke.log")
    batch, latencies, signatures = audit_cpu(output, tasks)
    planned = []
    for task in tasks:
        identity = ops.input_identity(cpu_input_identity(task))
        planned.append(dict(task_id=task["task_id"], seed=task["seed"], input_sha256=identity))
    request = dict(profile="vina", precision="fp64",
                   effort=dict(exhaustiveness=1, mc_steps=8, local_evals=64),
                   selection=dict(num_modes=1, rmsd_metric="direct", rmsd_cutoff_angstrom=2.0,
                                  refine_direct="none"), tasks=planned)
    import hashlib
    evidence = dict(schema="fd-ops-qualification-v1",
                    host=dict(cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                              driver_version=None, cuda_version=None, devices=[]),
                    provenance=dict(source_revision=report["source_revision"],
                                    binary_sha256=report["binary_sha256"],
                                    kernel_source_sha256=source_hash, bundled_ptx_sha256=ptx_hash),
                    rows=[dict(id="cpu-screen-smoke", kind="smoke", gpu_count=0, status="measured",
                               request=request, request_sha256=hashlib.sha256(json.dumps(
                                   request, sort_keys=True, separators=(",", ":"), allow_nan=False
                               ).encode("ascii")).hexdigest(), loaded_ptx_sha256=None,
                               comparison="cpu-smoke", argv=cmd,
                               screen=dict(out_dir="cpu-smoke", batch_manifest_sha256=digest(
                                   output / "batch_manifest.json")), gpu_metrics=[],
                               metrics=dict(planned=len(tasks), completed=len(tasks), failed=0, cancelled=0,
                                            wall_seconds=wall_seconds, tasks_per_s=len(tasks) / wall_seconds,
                                            p50_task_ms=sorted(latencies.values())[1],
                                            p95_task_ms=sorted(latencies.values())[-1],
                                            host_rss_bytes=rss_bytes, task_latency_ms=latencies))])
    write_json(root / "ops-evidence.json", evidence)
    report["cpu_smoke"] = dict(status="passed", argv=cmd, wall_seconds=wall_seconds,
                               host_peak_rss_bytes=rss_bytes, tasks_planned=len(tasks),
                               tasks_completed=batch["accounting"]["completed"],
                               failed=0, cancelled=0, task_signatures=signatures,
                               ops_evidence="ops-evidence.json")
    # A separate deliberately invalid task checks terminal failure classification and drain.
    failing = [dict(tasks[0], task_id="cpu-intentional-preparation-failure",
                    receptor=str(root / "missing-receptor.fdmol"))]
    fail_manifest = root / "cpu-failure-manifest.json"
    write_json(fail_manifest, {"tasks": failing})
    fail_output = root / "cpu-failure"
    fail_cmd, fail_rc, fail_wall, fail_rss = _run_screen(binary, fail_manifest, fail_output,
                                                          cpu_threads=args.cpu_threads)
    failure_batch = read_json(fail_output / "batch_manifest.json")
    fail_rows = failure_batch["tasks"]
    accounting = failure_batch["accounting"]
    if (len(fail_rows) != 1 or fail_rows[0]["task_id"] != failing[0]["task_id"]
            or fail_rows[0]["status"] != "failed" or fail_rows[0]["failure_kind"] != "preparation"
            or fail_rows[0]["artifact_dir"] is not None
            or accounting["tasks_total"] != 1 or accounting["failed"] != 1
            or accounting["completed"] != 0 or accounting["cancelled"] != 0
            or not accounting["pipeline_drained"] or not accounting["credits_released"]
            or fail_rc != 1):
        raise ValueError("intentional failure probe did not produce one drained classified terminal failure")
    report["intentional_failure_probe"] = dict(status="expected-failure-classified",
                                                task_id=fail_rows[0]["task_id"],
                                                failure_kind=fail_rows[0]["failure_kind"],
                                                planned=1, completed=0, failed=1, cancelled=0,
                                                wall_seconds=fail_wall, host_peak_rss_bytes=fail_rss,
                                                denominator_tasks=1, argv=fail_cmd,
                                                pipeline_drained=True, credits_released=True)
    rehearsal_seconds = wall_seconds + fail_wall
    report["cpu_rehearsal_accounting"] = dict(
        planned_tasks=len(tasks) + 1, completed_tasks=len(tasks), failed_tasks=1,
        cancelled_tasks=0, completed_tasks_per_process_second=len(tasks) / rehearsal_seconds,
        planned_tasks_per_process_second=(len(tasks) + 1) / rehearsal_seconds,
        measured_process_wall_seconds=rehearsal_seconds,
        terminal_task_ids=[task["task_id"] for task in tasks] + [fail_rows[0]["task_id"]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="explicit native executable")
    parser.add_argument("--cpu-smoke", action="store_true", help="run bounded CPU-only mixed-fixture rehearsal")
    parser.add_argument("--cpu-threads", type=int, default=2,
                        help="bounded CPU workers for --cpu-smoke (default: 2)")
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
        if args.cpu_smoke:
            cpu_smoke(args, root, report)
        else:
            if args.binary is None:
                args.binary = ROOT / "target/release/ferrumdock"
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
