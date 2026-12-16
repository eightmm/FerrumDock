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
# Counters that every native run manifest writes; direct refinement adds one more.
NATIVE_EFFORT = ("chains_requested", "chains_completed", "mc_proposals_requested",
                 "mc_proposals_completed", "total_evaluations", "energy_only_evaluations",
                 "total_local_solves", "converged_local_solves", "truncated_local_solves",
                 "failed_local_solves", "feasible_candidates_observed", "num_modes_requested",
                 "num_modes_written")
# Resident LGA runs do not measure these counters and report null.
NULLABLE_EFFORT = {"converged_local_solves", "truncated_local_solves"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def physical_devices(required, *, first_ordinal=0, details=False):
    """Use CUDA's visible ordinals. Two partitions of one board cannot qualify."""
    driver = ctypes.CDLL("libcuda.so.1")

    def check(call, *args):
        status = getattr(driver, call)(*args)
        if status:
            raise ValueError(f"{call} failed with CUDA status {status}")

    check("cuInit", 0)
    count = ctypes.c_int()
    check("cuDeviceGetCount", ctypes.byref(count))
    if not 0 <= first_ordinal < first_ordinal + required <= count.value:
        raise ValueError(f"requested {required} GPUs from {first_ordinal}, CUDA exposes {count.value}")
    version = ctypes.c_int()
    if details:
        check("cuDriverGetVersion", ctypes.byref(version))
    devices = []
    for ordinal in range(first_ordinal, first_ordinal + required):
        device = ctypes.c_int()
        bus = ctypes.create_string_buffer(32)
        name = ctypes.create_string_buffer(256)
        identifier = (ctypes.c_ubyte * 16)()
        check("cuDeviceGet", ctypes.byref(device), ordinal)
        check("cuDeviceGetPCIBusId", bus, len(bus), device)
        check("cuDeviceGetName", name, len(name), device)
        check("cuDeviceGetUuid", ctypes.byref(identifier), device)
        info = dict(ordinal=ordinal, pci_bus=bus.value.decode(),
                    uuid=str(uuid.UUID(bytes=bytes(identifier))), name=name.value.decode())
        if details:
            # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_{MAJOR,MINOR}, as in fd-cuda.
            major, minor = ctypes.c_int(), ctypes.c_int()
            check("cuDeviceGetAttribute", ctypes.byref(major), 75, device)
            check("cuDeviceGetAttribute", ctypes.byref(minor), 76, device)
            info.update(driver_version=version.value, compute_capability=[major.value, minor.value])
        devices.append(info)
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


def is_int(value, expected):
    # JSON true and 1.0 compare equal to 1 but are not the integer identity.
    return type(value) is int and value == expected


def is_measured(value, minimum=0):
    # A bounded comparison also rejects NaN, infinities and integers beyond the float range.
    return type(value) in (int, float) and minimum <= value <= sys.float_info.max


def all_measured(value):
    """Check every number in a native record of counts and distances; null means unavailable."""
    if isinstance(value, dict):
        return all(map(all_measured, value.values()))
    if isinstance(value, list):
        return all(map(all_measured, value))
    return type(value) not in (int, float) or is_measured(value)


def requested_execution(cmd):
    """The search_execution that native screen records for this argv; screen has no LGA or CSA flag."""
    return "resident-mc" if "--resident-mc" in cmd else "host-mc"


def requested_routing(cmd):
    """The (routing, device_ordinals) the native screen reports for this argv."""
    if "--devices" not in cmd:
        raise ValueError("screen argv has no --devices")
    ordinals = [int(value) for value in cmd[cmd.index("--devices") + 1].split(",")]
    if len(ordinals) == 1:
        return "single-device", ordinals
    schedule = cmd[cmd.index("--device-schedule") + 1] if "--device-schedule" in cmd else None
    routing = {"static": "static-estimated-work-shards", "dynamic": "dynamic-work-queue"}.get(schedule)
    if routing is None:
        raise ValueError(f"multi-device screen argv has an unknown --device-schedule: {schedule}")
    return routing, ordinals


def requested_budget(cmd):
    """The (exhaustiveness, mc steps per chain, local evaluation cap) the argv asks for."""
    return tuple(int(cmd[cmd.index(flag) + 1]) for flag in ("--exhaustiveness", "--mc-steps", "--local-evals"))


def check_budget(run, task_id, budget):
    """Bind the reported configuration and requested effort to the issued command budget."""
    exhaustiveness, steps, local = budget
    config, effort = run["configuration"], run["effort"]
    if not (is_int(config.get("exhaustiveness"), exhaustiveness)
            and is_int(config.get("mc_steps_per_chain"), steps)
            and is_int(config.get("local_max_evaluations"), local)
            and isinstance(effort, dict)
            and is_int(effort.get("chains_requested"), exhaustiveness)
            and is_int(effort.get("mc_proposals_requested"), exhaustiveness * steps)):
        raise ValueError(f"run did not report the issued budget {budget}: {task_id}")
    # Completed work cannot exceed what was requested, nor what the initialized chains can propose.
    # Counters a legacy record omits are left to check_effort.
    chains = effort.get("chains_completed")
    proposals = effort.get("mc_proposals_completed")
    if ("chains_completed" in effort
            and not (type(chains) is int and 0 <= chains <= exhaustiveness)):
        raise ValueError(f"run did not report the issued budget {budget}: {task_id}: "
                         f"chains_completed {chains!r}")
    if ("mc_proposals_completed" in effort
            and not (type(proposals) is int and 0 <= proposals <= exhaustiveness * steps
                     and (type(chains) is not int or proposals <= chains * steps))):
        raise ValueError(f"run did not report the issued budget {budget}: {task_id}: "
                         f"mc_proposals_completed {proposals!r}")


def check_effort(run, task_id, *, require_native=False, expected_execution=None):
    """Every per-run effort field is a count; only the documented counters may be unavailable.

    require_native also rejects omitted native counters, and unavailable ones outside resident LGA.
    expected_execution is the requested mode, which the record must match. Without it, the
    record's own claim decides whether counters may be unavailable.
    """
    execution = run["configuration"].get("search_execution")
    if expected_execution is not None and execution != expected_execution:
        raise ValueError(f"invalid task execution: {task_id}: search_execution {execution!r} "
                         f"is not the requested {expected_execution!r}")
    effort = run["effort"]
    missing = [key for key in NATIVE_EFFORT if key not in effort]
    if require_native and missing:
        raise ValueError(f"invalid task telemetry: {task_id}: effort omits {', '.join(missing)}")
    nullable = not require_native or execution == "resident-lga"
    for key, value in effort.items():
        if value is None and nullable and key in NULLABLE_EFFORT:
            continue
        if type(value) is not int or not is_measured(value):
            raise ValueError(f"invalid task telemetry: {task_id}: effort {key} "
                             "must be a nonnegative integer count")


def read_accounting(batch):
    totals = batch["accounting"]
    if not isinstance(totals, dict):
        raise ValueError(f"screen accounting must be a JSON object, not {type(totals).__name__}")
    return totals


def check_planned(planned):
    ids = [task["task_id"] for task in planned]
    if not all(type(tid) is str and tid for tid in ids) or len(set(ids)) != len(ids):
        raise ValueError("planned task IDs must be unique non-empty strings")


def all_drained(totals, completed, failed=0):
    return (is_int(totals.get("completed"), completed) and is_int(totals.get("failed"), failed)
            and is_int(totals.get("cancelled"), 0) and totals.get("pipeline_drained") is True
            and totals.get("credits_released") is True)


def same_work(row, run, task, *, require_native=False):
    evaluations = row["total_evaluations"]
    # Only older rows may omit evaluations_complete; a reported value must confirm the exact count.
    return (row.get("evaluations_complete", not require_native) is True and isinstance(run["effort"], dict)
            and is_int(row["seed"], task["seed"]) and is_int(run["configuration"]["seed"], task["seed"])
            and type(evaluations) is int and evaluations > 0
            and is_int(run["effort"].get("total_evaluations"), evaluations)
            and type(row["modes_written"]) is int and row["modes_written"] >= 1)


def published_artifacts(run, directory, task_id, backend):
    """Hash each required artifact and match it to its only entry in the run manifest."""
    entries = run.get("artifacts")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError(f"missing published {backend} artifacts: {task_id}")
    artifacts = {}
    for name in ARTIFACTS:
        recorded = [entry.get("sha256") for entry in entries if entry.get("path") == name]
        if len(recorded) != 1:
            problem = "duplicate" if recorded else "missing"
            raise ValueError(f"{problem} published {backend} artifacts: {task_id}/{name}")
        artifacts[name] = digest(directory / name)
        if recorded[0] != artifacts[name]:
            raise ValueError(f"published {backend} artifact hash mismatch: {task_id}/{name}")
    return artifacts


def audit(output, planned, width, ptx, *, require_native=False, expected_execution=None,
          expected_routing=None, expected_budget=None):
    """Audit one screen. require_native rejects older records without batch identity, full effort,
    confirmed evaluation counts or published artifact hashes.

    expected_execution also requires every run to report that search_execution.
    expected_routing, a (routing, device_ordinals) pair from requested_routing, also requires the
    batch to report that routing and exactly those ordinals as integers, in order.
    expected_budget, from requested_budget, binds every run's reported exhaustiveness, steps and
    local cap, and its requested chains and proposals, to the command that was issued.
    """
    check_planned(planned)
    batch = read_json(output / "batch_manifest.json")
    totals = read_accounting(batch)
    if require_native:
        native = batch.get("configuration")
        if (not isinstance(native, dict) or native.get("backend") != "cuda"
                or not is_int(native.get("devices"), width)
                or not is_int(totals.get("tasks_total"), len(planned))):
            raise ValueError(f"native screen record must report backend cuda, {width} devices "
                             f"and {len(planned)} total tasks")
    if expected_routing is not None:
        routing, ordinals = expected_routing
        native = batch.get("configuration")
        reported = native.get("device_ordinals") if isinstance(native, dict) else None
        if (not isinstance(native, dict) or native.get("routing") != routing
                or not isinstance(reported, list) or len(reported) != len(ordinals)
                or not all(is_int(got, want) for got, want in zip(reported, ordinals))):
            raise ValueError(f"screen did not report routing {routing} on devices {ordinals}")
    if (not all_drained(totals, len(planned))
            or not is_int(totals.get("tasks_total", len(planned)), len(planned))):
        raise ValueError(f"incomplete screen accounting: {totals}")
    if "configuration" in batch and not is_int(batch["configuration"]["devices"], width):
        raise ValueError(f"screen did not report the {width} requested devices")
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
                or type(device) is not int or device not in range(width) or not execution
                or not is_int(execution["device_ordinal"], device) or execution["ptx_sha256"] != ptx
                or config["backend"] != "cuda"
                or not same_work(row, m, task, require_native=require_native)):
            raise ValueError(f"invalid task provenance or work: {task['task_id']}")
        if (not is_measured(row["best_reported_score"], -sys.float_info.max)
                or not all_measured(m["pose_geometry"])):
            raise ValueError(f"invalid task telemetry: {task['task_id']}")
        if expected_budget is not None:
            check_budget(m, task["task_id"], expected_budget)
        check_effort(m, task["task_id"], require_native=require_native,
                     expected_execution=expected_execution)
        artifacts = (published_artifacts(m, task_dir, task["task_id"], "CUDA") if require_native
                     else {name: digest(task_dir / name) for name in ARTIFACTS})
        counts[device] += 1
        signatures[task["task_id"]] = {
            "config": config["config_sha256"], "effort": m["effort"],
            "quality": m["pose_geometry"], "best": row["best_reported_score"],
            "artifacts": artifacts,
        }
    if 0 in counts:
        raise ValueError(f"requested GPU did no completed work: {counts}")
    return signatures, counts


TRIAL_EFFORT = ("chains_requested", "chains_completed", "mc_proposals_requested",
                "mc_proposals_completed", "total_evaluations")


def trial_effort(results):
    """Per-trial totals of the audited task efforts; requested and completed stay separate."""
    return {key: sum(signature["effort"][key] for signature in results.values())
            for key in TRIAL_EFFORT}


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


def _run_child(cmd, log_path):
    """Run one child, log both streams, and take resource usage from its own wait4 record.

    Earlier children do not count towards host_peak_rss_bytes, but Linux can floor it
    at the launcher's own peak RSS, which the child briefly shares at spawn.
    """
    start = time.perf_counter()
    with log_path.open("w") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            try:
                affinity = sorted(os.sched_getaffinity(process.pid))
            except (AttributeError, OSError):
                affinity = None
            _, status, usage = os.wait4(process.pid, 0)
        except BaseException:
            process.kill()
            process.wait()
            raise
        process.returncode = os.waitstatus_to_exitcode(status)
    seconds = time.perf_counter() - start
    # Linux reports ru_maxrss in KiB; a non-positive value means unavailable, not zero memory.
    rss = usage.ru_maxrss * 1024 if sys.platform == "linux" and usage.ru_maxrss > 0 else None
    return process.returncode, seconds, dict(
        host_peak_rss_bytes=rss, user_cpu_seconds=usage.ru_utime,
        system_cpu_seconds=usage.ru_stime, cpu_affinity=affinity)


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
                    rc, seconds, usage = _run_child(cmd, root / f"{label}.log")
                    row.update(usage, seconds=seconds, exit_code=rc)
                    if rc:
                        raise ValueError(f"{label} returned {rc}, see {label}.log")
                    results, counts = audit(output, planned, width, ptx, require_native=True,
                                            expected_execution=requested_execution(cmd),
                                            expected_routing=requested_routing(cmd),
                                            expected_budget=requested_budget(cmd))
                    if reference is None:
                        reference = results
                    compare(reference, results)
                    row.update(status="passed", completed_per_device=counts,
                               effort=trial_effort(results),
                               tasks_completed=sum(counts),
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
    rc, seconds, usage = _run_child(cmd, output.parent / (output.name + ".log"))
    if usage["host_peak_rss_bytes"] is None:
        raise ValueError("wait4 returned no positive per-process RSS measurement")
    return cmd, rc, seconds, usage["host_peak_rss_bytes"]


def audit_cpu(output, planned, *, require_native=False, expected_execution=None, expected_budget=None):
    """Audit one CPU screen. require_native rejects older records without full effort or
    confirmed evaluation counts.

    expected_execution also requires every run to report that search_execution.
    expected_budget, from requested_budget, also binds the reported configuration and effort.
    """
    check_planned(planned)
    batch = read_json(output / "batch_manifest.json")
    accounting = read_accounting(batch)
    rows = batch["tasks"]
    if (not is_int(accounting.get("tasks_total"), len(planned))
            or not all_drained(accounting, len(planned))):
        raise ValueError(f"CPU smoke accounting incomplete: {accounting}")
    if [row["task_id"] for row in rows] != [task["task_id"] for task in planned]:
        raise ValueError("missing, duplicate or out-of-order CPU terminal task results")
    if (batch["configuration"]["backend"] != "cpu" or not is_int(batch["configuration"]["devices"], 0)
            or any(row.get("device_ordinal") is not None for row in rows)):
        raise ValueError("CPU smoke output reports non-CPU backend or devices")
    latencies = {}
    signatures = {}
    for row, task in zip(rows, planned):
        directory = output / "tasks" / task["task_id"]
        run = read_json(directory / "manifest.json")
        if (row["status"] != "completed" or run["status"] != "completed"
                or run["configuration"]["backend"] != "cpu"
                or run["cuda_execution"] is not None
                or not same_work(row, run, task, require_native=require_native)):
            raise ValueError(f"invalid CPU task provenance or work: {task['task_id']}")
        check_effort(run, task["task_id"], require_native=require_native,
                     expected_execution=expected_execution)
        if expected_budget is not None:
            check_budget(run, task["task_id"], expected_budget)
        native_ms = row["total_ms"]
        if not is_measured(native_ms):
            raise ValueError(f"invalid native task timing: {task['task_id']}")
        latencies[task["task_id"]] = native_ms
        artifacts = published_artifacts(run, directory, task["task_id"], "CPU")
        signatures[task["task_id"]] = dict(seed=task["seed"], evaluations=row["total_evaluations"],
                                            artifacts=artifacts)
    return batch, latencies, signatures


def audit_failure(output, task_id, exit_code):
    """Require one drained, classified preparation failure and return its terminal row."""
    batch = read_json(output / "batch_manifest.json")
    rows = batch["tasks"]
    accounting = read_accounting(batch)
    if (len(rows) != 1 or rows[0]["task_id"] != task_id
            or rows[0]["status"] != "failed" or rows[0]["failure_kind"] != "preparation"
            or rows[0]["artifact_dir"] is not None
            or not is_int(accounting.get("tasks_total"), 1)
            or not all_drained(accounting, 0, failed=1) or exit_code != 1):
        raise ValueError("intentional failure probe did not produce one drained classified terminal failure")
    return rows[0]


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
    batch, latencies, signatures = audit_cpu(output, tasks, require_native=True,
                                             expected_execution=requested_execution(cmd),
                                             expected_budget=requested_budget(cmd))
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
    failure = audit_failure(fail_output, failing[0]["task_id"], fail_rc)
    report["intentional_failure_probe"] = dict(status="expected-failure-classified",
                                                task_id=failure["task_id"],
                                                failure_kind=failure["failure_kind"],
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
        terminal_task_ids=[task["task_id"] for task in tasks] + [failure["task_id"]],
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
        if not args.cpu_smoke:
            statuses = [row["status"] for row in report["trials"]]
            report["trial_counts"] = dict(started=len(statuses), passed=statuses.count("passed"),
                                          failed=statuses.count("failed"))
        write_json(root / "report.json", report)
    print(report.get("error", "passed"), file=sys.stderr)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
