#!/usr/bin/env python3
"""Validate FerrumDock operational evidence and write qualification reports."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys
import tempfile
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (1, 2, 4)
KINDS = ("smoke", "strong", "weak", "sustained")
MODES = ("smoke", "scaling", "sustained", "fault-check", "report")
EVIDENCE_SCHEMA = "fd-ops-qualification-v1"
RECOVERY_SCHEMA = "fd-ops-recovery-v1"
SNAPSHOT_SCHEMA = "fd-ops-snapshot-v1"
SUMMARY_SCHEMA = "fd-ops-summary-v1"
ARTIFACTS = {"scores.tsv", "poses.pdbqt", "poses.sdf"}
TERMINAL = ("completed", "failed", "cancelled")
PHASE_TIMINGS = tuple(f"{name}_ms_total" for name in (
    "prepare", "grid_build", "grid_build_failed", "search", "refine_direct", "write", "task_phases",
    "cuda_kernel", "cuda_htod", "cuda_dtoh", "cuda_grid_kernel"))
# scheduler_wave_history counters that must be zero once an owner has drained.
WAVE_EXIT_ZERO = (
    "unfinished", "ready", "running_batches", "occupied_slots", "grid_pins", "pending_loads",
    "work_bytes", "idle_workspace_charge_bytes", "host_items", "host_bytes", "staging_bytes",
    "output_items", "output_bytes")
# Envelope written together by screen --profile-stages (write_batch_json and write_wave_history).
SCHEDULER_FIELDS = (
    "scheduler_wave_interval_tasks", "scheduler_wave_samples", "scheduler_wave_history",
    "scheduler_drain_samples", "scheduler_drain_max", "ready_wait_attempts", "max_ready_wait_ms")
WAVE_SAMPLE_FIELDS = WAVE_EXIT_ZERO + (
    "phase", "device_ordinal", "terminal", "owner_elapsed_ms", "grid_charge_bytes",
    "ready_wait_attempts", "max_ready_wait_ms_so_far")
# Wave samples print milliseconds to three decimal places; the batch maximum is not rounded.
SAMPLE_ROUNDING_MS = 0.000501


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_value(value, label):
    require(isinstance(value, dict), f"{label} must be an object")
    return value


def array(value, label):
    require(isinstance(value, list), f"{label} must be an array")
    return value


def label_text(value, label):
    require(isinstance(value, str) and value.strip() and value.isprintable(),
            f"{label} must be printable, nonempty text")
    return value


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f"{label} must be an integer >= {minimum}")
    return value


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            f"{label} must be a finite, nonnegative number")
    return value


def hex_digest(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
            f"{label} must be a lowercase SHA-256 digest")
    return value


def unique_objects(rows, key):
    found = {}
    for row in array(rows, key + " rows"):
        object_value(row, key + " row")
        name = label_text(row[key], key)
        require(name not in found, f"duplicate {key}: {name}")
        found[name] = row
    return found


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def finite_json_float(token):
    value = float(token)
    require(math.isfinite(value), f"non-finite JSON number: {token}")
    return value


def decode_json(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=no_duplicate_keys,
                      parse_float=finite_json_float, parse_constant=finite_json_float)


def json_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(root, name, *, directory=False):
    # Snapshot paths refer to quiescent exports. Reject aliases and traversal before hashing.
    label_text(name, "evidence path")
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and "\\" not in name
            and all(part not in ("", ".", "..") for part in name.split("/")),
            f"unsafe evidence path: {name}")
    path = root
    for part in relative.parts:
        path = path / part
        require(not path.is_symlink(), f"symbolic link in evidence path: {path}")
    require(path.is_dir() if directory else path.is_file(), f"missing evidence: {path}")
    return path


def read_json(path):
    require(path.is_file(), f"missing JSON file: {path}")
    try:
        return object_value(decode_json(path.read_bytes()), str(path))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def verified_json(root, name, digest):
    path = local_path(root, name)
    hex_digest(digest, name + " SHA-256")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"artifact SHA-256 mismatch: {path}")
    return object_value(decode_json(data), str(path))


def kernel_identity(root=ROOT):
    manifest = read_json(root / "kernels/rust-ptx/manifest.json")
    require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
            "unsupported Rust PTX manifest")
    ptx = hex_digest(manifest["ptx_sha256"], "bundled PTX")
    require(file_digest(local_path(root, manifest["ptx_path"])) == ptx,
            "bundled PTX SHA-256 mismatch")
    source = hex_digest(manifest["source_sha256"], "kernel source")
    crate = local_path(root, manifest["crate_dir"], directory=True)
    files = object_value(manifest["source_files"], "kernel source files")
    require(files, "empty kernel source file list")
    # Match the ordered sha256sum input used by tools/build-kernels/build_rust_ptx.sh.
    source_lines = []
    for name, digest in files.items():
        actual = file_digest(local_path(crate, name))
        require(actual == hex_digest(digest, name), f"kernel source SHA-256 mismatch: {name}")
        source_lines.append(f"{actual}  {name}\n")
    require(hashlib.sha256("".join(source_lines).encode()).hexdigest() == source,
            "aggregate kernel source SHA-256 mismatch")
    return source, ptx


def validate_host(host):
    object_value(host, "host")
    visibility = host["cuda_visible_devices"]
    if visibility is not None and visibility != "":
        label_text(visibility, "CUDA visibility")
    devices = array(host["devices"], "visible devices")
    driver = host["driver_version"]
    cuda = host["cuda_version"]
    if devices or driver is not None:
        label_text(driver, "NVIDIA driver version")
    if devices or cuda is not None:
        integer(cuda, "CUDA Driver API version", 1)
    uuids = set()
    buses = set()
    for ordinal, device in enumerate(devices):
        object_value(device, "device")
        require(integer(device["ordinal"], "device ordinal") == ordinal,
                "visible CUDA ordinals must be contiguous and in order")
        label_text(device["name"], "GPU name")
        identifier = label_text(device["uuid"], "GPU UUID").lower().removeprefix("gpu-")
        require(re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", identifier)
                and uuid.UUID(identifier).int, "invalid physical GPU UUID")
        bus = label_text(device["pci_bus"], "PCI bus").lower()
        require(re.fullmatch(r"(?:[0-9a-f]{4}|[0-9a-f]{8}):[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bus),
                "invalid GPU PCI bus")
        domain, address = bus.split(":", 1)
        bus = (int(domain, 16), address)
        require(identifier not in uuids and bus not in buses, "duplicate physical GPU")
        uuids.add(identifier)
        buses.add(bus)
    if visibility is not None:
        visible_tokens = visibility.split(",")
        require(len(devices) <= len(visible_tokens)
                and (not devices or (visibility and visible_tokens[0] != "-1")),
                "GPU list conflicts with CUDA_VISIBLE_DEVICES")
    return devices


def input_identity(run):
    inputs = run["inputs"]
    return json_digest({
        "molecules": {role: {key: hex_digest(inputs[role][key], key)
                             for key in ("fdmol_sha256", "pdbqt_sha256")}
                      for role in ("receptor", "ligand")},
        "box": {key: run["box"][key]
                for key in ("center_angstrom", "size_angstrom", "penalty_stiffness")},
    })


def validate_request(row):
    request = object_value(row["request"], "scientific request")
    require(hex_digest(row["request_sha256"], "scientific request") == json_digest(request),
            "scientific request SHA-256 mismatch")
    require(request["profile"] in ("vina", "vinardo"), "unsupported screen scoring profile")
    precision = "fp32" if row["gpu_count"] else "fp64"
    require(request["precision"] == precision, f"screen search precision must be {precision}")
    effort = object_value(request["effort"], "fixed effort")
    for key in ("exhaustiveness", "mc_steps", "local_evals"):
        integer(effort[key], key, 1)
    selection = object_value(request["selection"], "selection")
    integer(selection["num_modes"], "num_modes", 1)
    number(selection["rmsd_cutoff_angstrom"], "RMSD cutoff")
    require(selection["rmsd_metric"] in ("direct", "symmetry"), "invalid RMSD metric")
    require(selection["refine_direct"] in ("none", "rescore", "minimize"),
            "invalid direct refinement mode")
    tasks = unique_objects(request["tasks"], "task_id")
    require(tasks, "empty scientific request")
    for task in tasks.values():
        require(integer(task["seed"], "seed") < 2**64, "seed exceeds u64")
        hex_digest(task["input_sha256"], "task input")
    return request, tasks


def validate_artifacts(root, artifacts):
    object_value(artifacts, "artifact hashes")
    for name, digest in artifacts.items():
        expected = hex_digest(digest, "artifact SHA-256")
        require(file_digest(local_path(root, name)) == expected,
                f"artifact SHA-256 mismatch: {root / name}")


def check_identity(actual, expected, label):
    # JSON types affect identity (for example, true is not a valid seed).
    require(type(actual) is type(expected) and actual == expected, f"{label} mismatch")


def stage_profile(batch, width):
    """Raw --profile-stages values; summed intervals may overlap and exceed wall time."""
    peak = "managed_host_charge_peak_bytes"
    reused = None
    if "verified_tasks_reused" in batch:
        reused = integer(batch["verified_tasks_reused"], "verified_tasks_reused")
        require(reused <= integer(batch["accounting"]["tasks_total"], "tasks_total"),
                "verified_tasks_reused exceeds tasks_total")
    if "stage_profile_ms" not in batch:
        require(peak not in batch, f"{peak} without stage_profile_ms")
        return None
    stages = object_value(batch["stage_profile_ms"], "stage_profile_ms")
    timings = object_value(batch["stage_timing_ms"], "stage_timing_ms")
    profile = {
        "total_ms": number(batch["total_ms"], "total_ms"),
        "stage_profile_ms": {label_text(key, "profile stage"): number(value, f"stage {key}")
                             for key, value in stages.items()},
        "stage_timing_ms": {key: number(timings[key], key) for key in PHASE_TIMINGS},
    }
    # The producer reports scheduler charges (not process RSS) only for CPU or one device.
    if width <= 1:
        profile[peak] = integer(batch[peak], peak)
    else:
        require(peak not in batch, f"{peak} reported for multiple devices")
    if reused is not None:
        profile["verified_tasks_reused"] = reused
    if reused:
        # Restored task records feed stage_timing_ms, except failed grid builds, which are run-local.
        profile["mixed_timing_scope"] = {
            **{key: "current_invocation" for key in ("total_ms", "stage_profile_ms", peak) if key in profile},
            "stage_timing_ms": "reused_and_current_tasks",
            "stage_timing_ms.grid_build_failed_ms_total": "current_invocation",
        }
    return profile


def audit_screen(root, row, host, ptx, request, tasks, gpu):
    evidence = object_value(row["screen"], "screen evidence")
    out_dir = local_path(root, evidence["out_dir"], directory=True)
    batch = verified_json(out_dir, "batch_manifest.json", evidence["batch_manifest_sha256"])
    require(batch["schema_version"] == "fd-screen-batch-v1", "unsupported screen batch manifest")
    native_tasks = unique_objects(batch["tasks"], "task_id")
    require(native_tasks.keys() == tasks.keys(), "screen task IDs differ from scientific request")
    config = batch["configuration"]
    backend = "cuda" if gpu else "cpu"
    require(config["backend"] == backend, "screen backend mismatch")
    require(config["scoring_profile"] == request["profile"], "screen scoring profile mismatch")
    check_identity(config["devices"], len(gpu), "native screen device count")
    native_ordinals = array(config["device_ordinals"], "native screen device ordinals")
    require({integer(value, "device ordinal") for value in native_ordinals} == gpu.keys()
            and len(native_ordinals) == len(gpu), "native screen device assignment mismatch")
    counts = Counter()
    loads = Counter()
    failures = {}
    signatures = {}
    effort = request["effort"]
    selection = request["selection"]
    for task_id, native in native_tasks.items():
        task = tasks[task_id]
        check_identity(native["seed"], task["seed"], f"{task_id} seed")
        status = native["status"]
        require(status in TERMINAL, f"{task_id}: missing terminal task state")
        counts[status] += 1
        if status != "completed":
            failures[task_id] = status + "/" + label_text(native["failure_kind"], "failure kind")
            continue
        ordinal = native["device_ordinal"]
        if gpu:
            require(integer(ordinal, "task device ordinal") in gpu, "task uses an unselected GPU")
            loads[ordinal] += 1
        else:
            require(ordinal is None, "CPU task reports a CUDA device")
        task_dir = local_path(out_dir, f"tasks/{task_id}", directory=True)
        require(native["artifact_dir"] == f"tasks/{task_id}", f"{task_id}: native artifact directory mismatch")
        run = read_json(local_path(task_dir, "manifest.json"))
        require(run["schema_version"] == "fd-dock-run-v1" and run["status"] == "completed",
                f"{task_id}: incomplete docking manifest")
        require(input_identity(run) == task["input_sha256"], f"{task_id}: task input digest mismatch")
        require(run["objective"]["scoring_profile"] == request["profile"], f"{task_id}: profile mismatch")
        config = object_value(run["configuration"], "native docking configuration")
        for key, expected in (
            ("backend", backend), ("seed", task["seed"]),
            ("exhaustiveness", effort["exhaustiveness"]), ("mc_steps_per_chain", effort["mc_steps"]),
            ("local_max_evaluations", effort["local_evals"]), ("num_modes", selection["num_modes"]),
            ("rmsd_metric", selection["rmsd_metric"]),
        ):
            check_identity(config[key], expected, f"{task_id} {key}")
        require(number(config["rmsd_cutoff_angstrom"], "native RMSD cutoff") == selection["rmsd_cutoff_angstrom"]
                and config.get("refine_direct", "none") == selection["refine_direct"],
                f"{task_id}: pose selection mismatch")
        evaluations = integer(native["total_evaluations"], "completed evaluations", 1)
        check_identity(run["effort"]["total_evaluations"], evaluations, f"{task_id} evaluations")
        signatures[task_id] = (hex_digest(config["config_sha256"], "native task configuration"), evaluations)
        require(native["evaluations_complete"] is True, f"{task_id}: completed task has unknown evaluations")
        execution = run["cuda_execution"]
        if gpu:
            require(execution["ptx_source"] == "rust-bundled" and execution["ptx_sha256"] == ptx,
                    f"{task_id}: native loaded PTX mismatch")
            check_identity(execution["device_ordinal"], ordinal, f"{task_id} CUDA ordinal")
            check_identity(execution["driver_version"], host["cuda_version"], f"{task_id} CUDA version")
            require(execution["device_name"] == host["devices"][ordinal]["name"],
                    f"{task_id}: CUDA device name mismatch")
        else:
            require(execution is None, f"{task_id}: CPU row carries CUDA execution")
        artifacts = unique_objects(run["artifacts"], "path")
        require(ARTIFACTS <= artifacts.keys(), f"{task_id}: missing completed task artifacts")
        validate_artifacts(task_dir, {name: entry["sha256"] for name, entry in artifacts.items()})
    accounting = batch["accounting"]
    for key, expected in (("tasks_total", len(tasks)), *[(state, counts[state]) for state in TERMINAL]):
        check_identity(accounting[key], expected, f"native screen {key}")
    require(accounting["pipeline_drained"] is True and accounting["credits_released"] is True,
            "native screen pipeline did not drain or release credits")
    return counts, loads, failures, signatures, stage_profile(batch, len(gpu)), batch


def validate_metrics(row, tasks, counts, gpu):
    metrics = object_value(row["metrics"], "metrics")
    for key, expected in (("planned", len(tasks)), ("completed", counts["completed"]),
                          ("failed", counts["failed"]), ("cancelled", counts["cancelled"])):
        check_identity(metrics[key], expected, f"metrics {key}")
    wall = number(metrics["wall_seconds"], "wall_seconds")
    require(wall > 0, "wall_seconds must be positive")
    latencies = object_value(metrics["task_latency_ms"], "task latency samples")
    require(latencies.keys() == tasks.keys(), "latency samples must cover every planned task")
    samples = sorted(number(value, "task latency") for value in latencies.values())
    require(samples[-1] <= wall * 1000 + 0.001, "task latency exceeds wall time")
    for key, expected in (("tasks_per_s", counts["completed"] / wall),
                          ("p50_task_ms", samples[math.ceil(0.50 * len(samples)) - 1]),
                          ("p95_task_ms", samples[math.ceil(0.95 * len(samples)) - 1])):
        require(math.isclose(number(metrics[key], key), expected, rel_tol=1e-6, abs_tol=1e-9),
                f"{key} disagrees with task accounting or latency samples")
    integer(metrics["host_rss_bytes"], "host RSS", 1)
    return {key: value for key, value in metrics.items() if key != "task_latency_ms"} | {
        "gpu": list(gpu.values())
    }


def _check_interval_history(batch, history, scheduled):
    """Native WaveHistory: one ledger per owner, retaining the last 512 samples."""
    interval = integer(batch['scheduler_wave_interval_tasks'], 'wave interval', 1)
    live = integer(batch['scheduler_wave_samples'], 'scheduler_wave_samples')
    drains = integer(batch['scheduler_drain_samples'], 'scheduler_drain_samples')
    require(len(history) == min(live + drains, 512), 'incorrect retained scheduler history length')
    require(live <= scheduled // interval, 'scheduler_wave_samples exceed terminal intervals')
    segment_size, last_bucket = None, 0
    terminal_sum = attempts = exits = 0
    waits = []
    for sample in history:
        size = sample['terminal'] + sample['unfinished']
        require(segment_size in (None, size), 'scheduler segment task count changed')
        if sample['phase'] == 'live':
            bucket = sample['terminal'] // interval
            require(bucket > last_bucket, 'live sample did not cross a terminal interval')
            segment_size, last_bucket = size, bucket
        else:
            exits += 1
            terminal_sum += size
            attempts += sample['ready_wait_attempts']
            if sample['max_ready_wait_ms_so_far'] is not None:
                waits.append(sample['max_ready_wait_ms_so_far'])
            segment_size, last_bucket = None, 0
    # Every evicted exit drained an owner holding at least one task.
    require(exits <= drains and terminal_sum + drains - exits <= scheduled,
            'scheduler exit totals exceed scheduled tasks')
    top = batch['ready_wait_attempts']
    require(attempts <= top, 'exit attempts exceed total ready_wait_attempts')
    # A lost live sample does not imply a lost exit. If every exit survived,
    # the per-owner totals and maxima must still account for the entire run.
    if exits == drains:
        require(terminal_sum == scheduled and attempts == top, 'inconsistent complete scheduler totals')
        if waits:
            require(abs(max(waits) - number(batch['max_ready_wait_ms'], 'max_ready_wait_ms'))
                    <= SAMPLE_ROUNDING_MS, 'inconsistent complete scheduler maximum wait')


def _unlaunched_tasks(batch, gpu):
    """Fresh multi-GPU tasks failed for an unavailable device; no scheduler ever held them."""
    # screen writes verified_tasks_reused for every resume, which aborts instead of failing them.
    if gpu is None or len(gpu) < 2 or "verified_tasks_reused" in batch:
        return 0
    return sum(task.get("status") == "failed" and task.get("failure_kind") == "device"
               and integer(task.get("attempts"), "device failure attempts") == 0
               for task in batch.get("tasks", ()))


def validate_native_waves(batch, planned, gpu=None, *, wait_limit=None, wall_ms=None,
                          max_wave_wait=None):
    """Check the scheduler receipts that screen --profile-stages adds, when present."""
    reused = 0
    if "verified_tasks_reused" in batch:
        reused = integer(batch["verified_tasks_reused"], "verified_tasks_reused")
        require(reused <= planned, "verified_tasks_reused exceeds planned tasks")
    scheduled = planned - reused - _unlaunched_tasks(batch, gpu)
    require(scheduled >= 0, "unlaunched device failures exceed planned tasks")
    enveloped = any(key.startswith("scheduler_") for key in batch)
    if enveloped:
        for key in SCHEDULER_FIELDS:
            require(key in batch, f"incomplete native scheduler envelope: missing {key}")
    host_peak = None
    if "managed_host_charge_peak_bytes" in batch:
        host_peak = integer(batch["managed_host_charge_peak_bytes"], "managed_host_charge_peak_bytes")

    drain = batch.get("scheduler_drain_max")
    if drain is not None:
        required = {"unfinished", "running_batches", "occupied_slots", "grid_pins", "pending_loads", "work_bytes"}
        require(required <= object_value(drain, "scheduler drain").keys(), "incomplete scheduler drain")
        require(all(integer(value, "scheduler drain counter") == 0 for value in drain.values()),
                "native scheduler drain is not empty")

    history = array(batch["scheduler_wave_history"], "scheduler wave history") if enveloped else []
    if history:
        require(drain is not None, "scheduler wave history requires non-null scheduler_drain_max")
    elif enveloped:
        require(drain is None, "non-null scheduler_drain_max with empty scheduler_wave_history")

    top_wait = None
    has_attempts = "ready_wait_attempts" in batch
    has_wait = "max_ready_wait_ms" in batch
    top_attempts = integer(batch["ready_wait_attempts"], "ready_wait_attempts") if has_attempts else None
    if has_wait and batch["max_ready_wait_ms"] is not None:
        top_wait = number(batch["max_ready_wait_ms"], "native max_ready_wait_ms")
        if has_attempts:
            require(top_attempts > 0, "native max_ready_wait_ms present with zero ready_wait_attempts")
        if wait_limit is not None:
            require(top_wait <= wait_limit, "native max_ready_wait_ms exceeds ready queue starvation bound")
        if wall_ms is not None:
            require(top_wait <= wall_ms, "native max_ready_wait_ms exceeds run wall time")
        if max_wave_wait is not None:
            require(top_wait <= max_wave_wait,
                    "native max_ready_wait_ms exceeds reported sustained wave waits")
    elif has_attempts and top_attempts > 0 and has_wait:
        require(False, "native max_ready_wait_ms is null with positive ready_wait_attempts")

    # Owners and task windows are concatenated: live samples, then that segment's exit.
    # Terminal counts restart after each exit. Retention may trim the oldest samples.
    unset = object()
    previous = None
    segment_device = unset
    segment_elapsed = None
    segment_attempts = None
    segment_wait = None
    live_count = 0
    exit_count = 0
    exit_terminal_total = 0

    for sample in history:
        object_value(sample, "wave sample")
        for key in WAVE_SAMPLE_FIELDS:
            require(key in sample, f"incomplete native interval sample: missing {key}")
        phase = sample["phase"]
        require(phase in ("live", "exit"), "invalid wave sample phase")
        terminal = integer(sample["terminal"], "wave sample terminal count")
        counters = {key: integer(sample[key], f"wave sample {key}") for key in WAVE_EXIT_ZERO}
        unfinished = counters["unfinished"]
        require(terminal <= scheduled and terminal + unfinished <= scheduled,
                "wave sample terminal count exceeds scheduled tasks")
        require(previous is None or terminal > previous or (phase == "exit" and terminal == previous),
                "duplicate or decreasing wave terminal checkpoint")
        integer(sample["grid_charge_bytes"], "wave sample grid_charge_bytes")
        if gpu is not None:
            dev = sample["device_ordinal"]
            if gpu:
                require(integer(dev, "wave sample device_ordinal") in gpu,
                        "wave sample device_ordinal is not a selected GPU")
            else:
                require(dev is None, "CPU wave sample carries a CUDA device_ordinal")
            require(segment_device is unset or dev == segment_device,
                    "wave sample device_ordinal changed within a segment")
            segment_device = dev
        elapsed = number(sample["owner_elapsed_ms"], "wave sample owner_elapsed_ms")
        require(segment_elapsed is None or elapsed >= segment_elapsed,
                "decreasing owner_elapsed_ms within wave segment")
        if wall_ms is not None:
            require(elapsed <= wall_ms + SAMPLE_ROUNDING_MS,
                    "wave sample owner_elapsed_ms exceeds run wall time")
        segment_elapsed = elapsed
        s_attempts = integer(sample["ready_wait_attempts"], "wave sample ready_wait_attempts")
        require(segment_attempts is None or s_attempts >= segment_attempts,
                "decreasing ready_wait_attempts within wave segment")
        segment_attempts = s_attempts
        s_wait = sample["max_ready_wait_ms_so_far"]
        if s_wait is None:
            require(s_attempts == 0,
                    "wave sample missing max_ready_wait_ms_so_far with positive ready_wait_attempts")
        else:
            s_wait = number(s_wait, "wave sample max_ready_wait_ms_so_far")
            require(s_attempts > 0, "wave sample max_ready_wait_ms_so_far without ready_wait_attempts")
            if wait_limit is not None:
                require(s_wait <= wait_limit + SAMPLE_ROUNDING_MS,
                        "native wave ready queue wait exceeds starvation bound")
            if wall_ms is not None:
                require(s_wait <= wall_ms + SAMPLE_ROUNDING_MS,
                        "native wave ready queue wait exceeds run wall time")
            if top_wait is not None:
                require(s_wait <= top_wait + SAMPLE_ROUNDING_MS,
                        "wave sample max_ready_wait_ms_so_far exceeds native max_ready_wait_ms")
            require(segment_wait is None or s_wait >= segment_wait,
                    "decreasing max_ready_wait_ms_so_far within wave segment")
            segment_wait = s_wait
        if phase == "exit":
            require(all(value == 0 for value in counters.values()),
                    "exit wave sample did not drain all leases and credits")
            exit_count += 1
            exit_terminal_total += terminal
            previous = None
            segment_device = unset
            segment_elapsed = None
            segment_attempts = None
            segment_wait = None
        else:
            live_count += 1
            require(terminal >= 1 and unfinished >= 1,
                    "live wave sample must have positive terminal and unfinished counts")
            host_items = counters["host_items"]
            host_bytes = counters["host_bytes"]
            staging_bytes = counters["staging_bytes"]
            output_items = counters["output_items"]
            output_bytes = counters["output_bytes"]
            ready = counters["ready"]
            running = counters["running_batches"]
            slots = counters["occupied_slots"]
            pins = counters["grid_pins"]
            work_bytes = counters["work_bytes"]
            require(host_items <= unfinished and ready + output_items <= host_items,
                    "live wave sample host/output/ready item invariant violated")
            require(staging_bytes <= host_bytes, "live wave sample staging_bytes exceeds host_bytes")
            require(host_items > 0 or (host_bytes == 0 and ready == 0 and staging_bytes == 0),
                    "live wave sample leaked host credits with zero host_items")
            require(output_items > 0 or output_bytes == 0,
                    "live wave sample leaked output_bytes with zero output_items")
            require(running == slots == pins and running <= output_items,
                    "live wave sample batch/slot/pin invariant violated")
            require(running > 0 or (work_bytes == 0 and staging_bytes == 0),
                    "live wave sample leaked work or staging bytes with zero running batches")
            if host_peak is not None:
                require(host_bytes <= host_peak,
                        "live wave sample host_bytes exceeds managed_host_charge_peak_bytes")
            previous = terminal

    require(previous is None, "scheduler wave history does not end with an exit sample")
    require(exit_terminal_total <= scheduled, "scheduler wave exit terminal sum exceeds scheduled tasks")
    if enveloped:
        drain_samples = integer(batch["scheduler_drain_samples"], "scheduler_drain_samples")
        if drain is None:
            require(drain_samples == 0, "nonzero scheduler_drain_samples without scheduler_drain_max")
        else:
            require(drain_samples >= max(1, exit_count),
                    "scheduler_drain_samples inconsistent with scheduler drain or exit waves")
        wave_samples = integer(batch["scheduler_wave_samples"], "scheduler_wave_samples")
        require(live_count <= wave_samples, "retained live wave samples exceed scheduler_wave_samples")
        require(wave_samples == 0 or bool(history),
                "nonzero scheduler_wave_samples with empty scheduler_wave_history")
        _check_interval_history(batch, history, scheduled)
        if gpu:
            # Each exit covers just its owner's tasks. Reused completions and
            # evicted exits can explain deficits, but only once across all GPUs.
            missing = Counter(task["device_ordinal"] for task in batch.get("tasks", ())
                              if task.get("status") == "completed")
            for sample in history:
                if sample["phase"] == "exit":
                    missing[sample["device_ordinal"]] -= sample["terminal"]
            unobserved = reused + scheduled - exit_terminal_total
            require(sum(max(0, count) for count in missing.values()) <= unobserved,
                    "GPU completions exceed per-device scheduler drain receipts")
        if "accounting" in batch:
            # Each freshly completed task was dispatched at least once.
            completed = integer(batch["accounting"]["completed"], "native screen completed")
            require(top_attempts >= completed - reused,
                    "ready_wait_attempts below freshly completed tasks")


def validate_sustained(row, tasks, metrics, gpu, batch=None):
    limits = object_value(row["limits"], "sustained limits")
    rss_limit = integer(limits["host_rss_growth_bytes"], "host RSS growth limit")
    vram_limit = integer(limits["vram_growth_bytes"], "VRAM growth limit")
    wait_limit = number(limits["max_ready_wait_ms"], "ready queue wait limit")
    waves = array(row["waves"], "sustained waves")
    require(len(waves) >= 3, "sustained evidence requires at least three waves")
    seen = set()
    rss = []
    vram = defaultdict(list)
    summary = []
    for index, wave in enumerate(waves, 1):
        object_value(wave, f"wave {index}")
        check_identity(wave["wave"], index, "sustained wave number")
        planned = [label_text(value, "planned task ID")
                   for value in array(wave["planned_task_ids"], "wave planned tasks")]
        terminal = [label_text(value, "terminal task ID")
                    for value in array(wave["terminal_task_ids"], "wave terminal tasks")]
        require(len(set(planned)) == len(planned) and not seen.intersection(planned),
                f"wave {index}: duplicate logical task ID")
        require(not (set(planned) - tasks.keys()), f"wave {index}: unplanned logical task ID")
        require(planned or index == len(waves), f"wave {index}: empty workload before final drain")
        require(len(terminal) == len(set(terminal)) and set(planned) == set(terminal),
                f"wave {index}: missing or duplicate terminal task IDs")
        seen.update(planned)
        require(wave["tail_flushed"] is True, f"wave {index}: incomplete tail flush")
        for key in ("pending_tasks", "outstanding_credits", "outstanding_leases"):
            require(integer(wave[key], key) == 0, f"wave {index}: leaked {key}")
        wait = number(wave["max_ready_wait_ms"], "wave ready queue wait")
        require(wait <= wait_limit, f"wave {index}: ready queue starvation bound exceeded")
        require(wait <= metrics["wall_seconds"] * 1000 + 0.001,
                f"wave {index}: ready queue wait exceeds run wall time")
        rss.append(integer(wave["host_rss_bytes"], "wave host RSS", 1))
        require(rss[-1] <= metrics["host_rss_bytes"], f"wave {index}: host RSS exceeds run peak")
        peaks = object_value(wave["gpu_high_water_bytes"], "wave GPU high-water bytes")
        require(peaks.keys() == {str(ordinal) for ordinal in gpu}, f"wave {index}: missing GPU samples")
        for ordinal, device in gpu.items():
            peak = integer(peaks[str(ordinal)], "wave GPU high-water bytes", 1)
            require(peak <= device["high_water_bytes"], f"wave {index}: GPU memory exceeds run peak")
            vram[ordinal].append(peak)
        summary.append(dict(wave=index, tasks=len(planned), host_rss_bytes=rss[-1],
                            gpu_high_water_bytes=peaks, max_ready_wait_ms=wait))
    require(seen == tasks.keys(), "sustained waves do not cover all logical task IDs")
    require(sum(wave["tasks"] > 0 for wave in summary) >= 3,
            "sustained evidence requires at least three non-empty workload waves")
    for name, series, limit in [
        ("host RSS", rss, rss_limit),
        *((f"GPU {ordinal} VRAM", values, vram_limit) for ordinal, values in vram.items()),
    ]:
        require(max(series) - series[0] <= limit,
                f"sustained {name} growth exceeds configured bound")
    if batch is not None:
        validate_native_waves(batch, len(tasks), gpu, wait_limit=wait_limit,
                              wall_ms=metrics["wall_seconds"] * 1000,
                              max_wave_wait=max(wave["max_ready_wait_ms"] for wave in summary))
    return {"limits": limits, "waves": summary}


def measured_row(root, row, host, ptx):
    width = row["gpu_count"]
    devices = host["devices"]
    require(width <= len(devices), "measured GPU row has insufficient visible physical devices")
    check_identity(row["loaded_ptx_sha256"], ptx if width else None, "loaded PTX")
    request, tasks = validate_request(row)
    argv = array(row["argv"], "run argv")
    require(len(argv) >= 2 and argv[1] == "screen", "run argv must invoke screen")
    for arg in argv:
        label_text(arg, "run argument")
    gpu = {}
    for device in array(row["gpu_metrics"], "per-device metrics"):
        object_value(device, "GPU metrics")
        ordinal = integer(device["ordinal"], "GPU metric ordinal")
        require(ordinal < len(devices) and ordinal not in gpu, "duplicate or invisible GPU metric ordinal")
        integer(device["high_water_bytes"], "GPU memory high-water", 1)
        integer(device["min_free_bytes"], "GPU free memory")
        for key in ("h2d_ms", "d2h_ms", "compute_ms"):
            number(device[key], key)
        gpu[ordinal] = device.copy()
    require(len(gpu) == width, "per-device telemetry does not match requested width")
    counts, loads, failures, signatures, profile, batch = audit_screen(
        root, row, host, ptx, request, tasks, gpu)
    for ordinal, device in gpu.items():
        device["completed"] = loads[ordinal]
    metrics = validate_metrics(row, tasks, counts, gpu)
    result = {
        "metrics": metrics, "request_sha256": row["request_sha256"],
        "profile": request["profile"], "precision": request["precision"],
        "effort": request["effort"], "argv": argv, "screen": row["screen"],
        "loaded_ptx_sha256": row["loaded_ptx_sha256"], "failures": failures,
        "qualified": not failures and all(loads[ordinal] > 0 for ordinal in gpu),
    }
    if profile is not None:
        result["stage_profile"] = profile
    if row["kind"] == "sustained":
        result["sustained"] = validate_sustained(row, tasks, metrics, gpu, batch)
    return result, request, signatures


def scaling_summary(groups):
    summary = []
    for (kind, comparison), arms in groups.items():
        require(1 in arms, f"{kind}/{comparison}: missing 1-GPU baseline")
        reference, _, _ = arms[1][0]
        base_tasks = unique_objects(reference["tasks"], "task_id")
        reference_config = {key: value for key, value in reference.items() if key != "tasks"}
        reference_rates = [rate for _, rate, _ in arms[1] if rate is not None]
        baseline = statistics.median(reference_rates) if reference_rates else None
        previous_tasks = base_tasks
        observed = {}
        for width, trials in sorted(arms.items()):
            width_tasks = unique_objects(trials[0][0]["tasks"], "task_id")
            for request, _, signatures in trials:
                config = {key: value for key, value in request.items() if key != "tasks"}
                require(json_digest(config) == json_digest(reference_config),
                        f"{kind}/{comparison}: fixed scientific options changed across scaling arms")
                require(json_digest(unique_objects(request["tasks"], "task_id")) == json_digest(width_tasks),
                        f"{kind}/{comparison}: repeated trials have different task/seed/input identities")
                for task_id, signature in signatures.items():
                    require(observed.setdefault(task_id, signature) == signature,
                            f"{kind}/{comparison}: {task_id} native configuration or evaluations changed")
            if kind == "strong":
                require(json_digest(base_tasks) == json_digest(width_tasks),
                        f"{kind}/{comparison}: task/seed/input identities changed")
            else:
                require(len(width_tasks) == len(base_tasks) * width
                        and previous_tasks.keys() <= width_tasks.keys()
                        and json_digest(previous_tasks) == json_digest({k: width_tasks[k] for k in previous_tasks}),
                        f"{kind}/{comparison}: weak arms must extend the baseline at constant tasks per GPU")
            previous_tasks = width_tasks
            rates = [rate for _, rate, _ in trials if rate is not None]
            median = statistics.median(rates) if rates else None
            ratio = median / baseline if baseline and median is not None else None
            summary.append(dict(kind=kind, comparison=comparison, gpu_count=width, trials=len(trials),
                                passing_trials=len(rates), median_tasks_s=median,
                                min_tasks_s=min(rates, default=None), max_tasks_s=max(rates, default=None),
                                throughput_ratio=ratio, efficiency=ratio / width if ratio is not None else None))
    return summary


def validate_report(data, root, mode, require_live=False, require_multi=False):
    require(data["schema"] == EVIDENCE_SCHEMA, f"expected {EVIDENCE_SCHEMA}")
    host = object_value(data["host"], "host")
    devices = validate_host(host)
    source, ptx = kernel_identity()
    provenance = object_value(data["provenance"], "provenance")
    revision = label_text(provenance["source_revision"], "source revision")
    require(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision), "invalid source revision")
    hex_digest(provenance["binary_sha256"], "binary")
    check_identity(provenance["kernel_source_sha256"], source, "kernel source SHA-256")
    check_identity(provenance["bundled_ptx_sha256"], ptx, "bundled PTX SHA-256")

    rows = []
    errors = []
    groups = defaultdict(lambda: defaultdict(list))
    existing = unique_objects(data["rows"], "id")
    for row in existing.values():
        kind = row["kind"]
        width = integer(row["gpu_count"], "GPU count")
        status = row["status"]
        require(kind in KINDS and width in (0, *WIDTHS), "invalid qualification kind or GPU count")
        require(kind not in ("strong", "weak") or width > 0, "scaling arms require CUDA")
        result = {key: row[key] for key in ("id", "kind", "gpu_count", "status")}
        if status == "measured":
            detail, request, signatures = measured_row(root, row, host, ptx)
            result.update(detail)
            if not result["qualified"]:
                errors.append(f"{row['id']}: measured run has terminal failures or an idle selected GPU")
            if kind in ("strong", "weak"):
                comparison = label_text(row["comparison"], "scaling comparison")
                rate = detail["metrics"]["tasks_per_s"] if result["qualified"] else None
                groups[kind, comparison][width].append((request, rate, signatures))
                result["comparison"] = comparison
        else:
            require(status in ("blocked_insufficient_devices", "blocked", "skipped", "mock", "dry_run"),
                    f"invalid row status: {status}")
            require(not {"metrics", "gpu_metrics", "screen", "loaded_ptx_sha256", "waves"}.intersection(row),
                    f"{row['id']}: non-measured row carries measured evidence")
            if width > len(devices):
                result["status"] = "blocked_insufficient_devices"
            else:
                require(status != "blocked_insufficient_devices", f"{row['id']}: visible devices are sufficient")
            result["reason"] = label_text(row["reason"], "reason")
        rows.append(result)

    measured = [row for row in rows if row["status"] == "measured"]
    for width in WIDTHS:
        if width > len(devices) and not any(row["gpu_count"] == width for row in rows):
            rows.append(dict(id=f"{width}-gpu", kind="availability", gpu_count=width,
                             status="blocked_insufficient_devices",
                             reason=f"{len(devices)} visible physical GPU(s)"))
    needed = {"smoke": {"smoke"}, "scaling": {"strong", "weak"}, "sustained": {"sustained"}}
    passing = [row for row in measured if row["qualified"]]
    if mode in needed and not any(row["kind"] in needed[mode] for row in passing):
        errors.append(f"{mode}: no passing measured evidence")
    if require_live:
        gpu_smokes = [row for row in rows if row["gpu_count"] and row["kind"] == "smoke"]
        if (not any(row in passing for row in gpu_smokes)
                or any(row["gpu_count"] and row["kind"] == "smoke"
                       and row["status"] in ("mock", "dry_run", "skipped")
                       for row in existing.values())):
            errors.append("live GPU smoke requires passing native CUDA evidence and rejects mock, dry-run or skipped smoke")
    if require_multi:
        for width in (2, 4):
            if width > len(devices):
                errors.append(f"{width}-gpu: blocked_insufficient_devices ({len(devices)} visible)")
            elif not any(row["gpu_count"] == width and row["kind"] in ("strong", "weak") for row in passing):
                errors.append(f"{width}-gpu: missing passing scaling evidence")

    cases = unique_objects(data.get("recovery", []), "id")
    if mode == "report" and not passing and not cases:
        errors.append("report contains no passing measured evidence or validated recovery cases")
    summary = dict(schema=SUMMARY_SCHEMA, mode=mode, host=host, provenance=provenance,
                   rows=rows, scaling=scaling_summary(groups), gate_passed=not errors, errors=errors)
    if cases:
        summary["recovery"] = [validate_recovery(case, root) for case in cases.values()]
    return summary


def snapshot(root):
    manifest = read_json(local_path(root, "manifest.json"))
    require(manifest["schema"] == SNAPSHOT_SCHEMA, f"{root}: expected {SNAPSHOT_SCHEMA}")
    identity = object_value(manifest["identity"], "restart identity")
    for key in ("config_sha256", "input_sha256", "binary_sha256", "kernel_sha256"):
        hex_digest(identity[key], key)
    tasks = object_value(manifest["planned_evaluations"], "planned evaluations")
    require(tasks, "empty restart task plan")
    for task_id, planned in tasks.items():
        label_text(task_id, "logical task ID")
        integer(planned, "task evaluation budget")
    journal = local_path(root, "journal.jsonl")
    expected = hex_digest(manifest["journal_sha256"], "journal SHA-256")
    require(file_digest(journal) == expected, f"journal SHA-256 mismatch: {journal}")
    return identity, tasks, journal


def replay(journal, tasks):
    state = {key: dict(attempts=0, worked=0, unknown=0, unstarted=planned, status=None)
             for key, planned in tasks.items()}
    claimed = set()
    with journal.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                require(line.endswith(b"\n"), "truncated JSONL journal tail")
                entry = object_value(decode_json(line), "journal record")
                task_id = label_text(entry["task_id"], "logical task ID")
                require(task_id in state, f"unplanned task: {task_id}")
                task = state[task_id]
                require(task["status"] is None, f"already-completed or terminal task rewritten: {task_id}")
                require(integer(entry["attempt"], "attempt", 1) == task["attempts"] + 1,
                        f"non-contiguous attempt lineage: {task_id}")
                terminal = entry["terminal"]
                status = entry["status"]
                require(type(terminal) is bool and status in (*TERMINAL, "interrupted")
                        and (status != "interrupted" or not terminal)
                        and (status not in ("completed", "cancelled") or terminal),
                        "invalid attempt terminal state")
                effort = object_value(entry["effort"], "attempt effort")
                planned, worked, unstarted, unknown = (
                    integer(effort[key], f"attempt {key}") for key in ("planned", "worked", "unstarted", "unknown")
                )
                require(planned == task["unstarted"] and worked + unstarted + unknown == planned,
                        "evaluation conservation mismatch or retry exceeds known unstarted budget")
                require(task["attempts"] == 0 or planned > 0 or (terminal and status != "completed"),
                        "fresh attempt has no known unstarted budget")
                artifacts = object_value(entry["artifacts"], "attempt artifacts")
                if status == "completed":
                    require(artifacts and unknown + task["unknown"] == 0,
                            "completed attempt must have artifacts and fully known effort")
                    require(not claimed.intersection(artifacts)
                            and not artifacts.keys() & {"manifest.json", "journal.jsonl"},
                            "attempt artifacts reuse an existing publication or control path")
                    validate_artifacts(journal.parent, artifacts)
                    claimed.update(artifacts)
                else:
                    label_text(entry["reason"], "attempt failure reason")
                    require(not artifacts, "non-successful attempt claims published artifacts")
                task.update(attempts=entry["attempt"], worked=task["worked"] + worked,
                            unstarted=unstarted, unknown=task["unknown"] + unknown,
                            status=status if terminal else None)
            except (KeyError, OSError, ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"{journal}:{line_number}: {exc}") from exc
    return state


def validate_recovery(case, root):
    object_value(case, "restart case")
    case_id = label_text(case["id"], "restart case ID")
    before = local_path(root, case["interrupted_dir"], directory=True)
    after = local_path(root, case["recovered_dir"], directory=True)
    require(before != after and before not in after.parents and after not in before.parents,
            "restart requires two separate output snapshots")
    before_identity, before_tasks, before_journal = snapshot(before)
    after_identity, after_tasks, after_journal = snapshot(after)
    require(json_digest(before_identity) == json_digest(after_identity),
            "restart config/input/binary/kernel identity mismatch")
    require(before_tasks == after_tasks, "restart evaluation plan mismatch")
    replay(before_journal, before_tasks)
    with before_journal.open("rb") as prefix, after_journal.open("rb") as journal:
        for block in iter(lambda: prefix.read(1024 * 1024), b""):
            require(journal.read(len(block)) == block, "recovered journal rewrites interrupted history")
    state = replay(after_journal, after_tasks)
    missing = [task_id for task_id, task in state.items() if task["status"] is None]
    require(not missing, f"missing terminal state for {len(missing)} task(s), first: {missing[0] if missing else ''}")
    counts = Counter(task["status"] for task in state.values())
    return dict(id=case_id, status="integrity_verified", planned_tasks=len(state),
                **{key: counts[key] for key in TERMINAL},
                planned_evaluations=sum(after_tasks.values()),
                **{key: sum(task[key] for task in state.values())
                   for key in ("worked", "unknown", "unstarted")})


def markdown(summary):
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4g}"
        return re.sub(r"([\\\x60*_|\[\]<>])", r"\\\1", str(value))

    def table(headers, rows):
        lines = ["", "| " + " | ".join(headers) + " |",
                 "| " + " | ".join("---" for _ in headers) + " |"]
        lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
        return lines

    lines = ["# FerrumDock operational qualification", "",
             "**Evidence gate passed.**" if summary["gate_passed"] else "**Evidence gate failed.**"]
    lines.extend(f"- {cell(error)}" for error in summary["errors"])
    if "host" in summary:
        host = summary["host"]
        lines.extend(["", "## Provenance", "",
                      f"- NVIDIA driver {cell(host['driver_version'])}, CUDA Driver API {cell(host['cuda_version'])}",
                      f"- CUDA_VISIBLE_DEVICES {cell(host['cuda_visible_devices'])}",
                      *[f"- {key.replace('_', ' ')} `{value}`" for key, value in summary["provenance"].items()
                        if key in ("source_revision", "binary_sha256", "kernel_source_sha256", "bundled_ptx_sha256")]])
        if host["devices"]:
            lines.extend(table(("Ordinal", "GPU", "UUID", "PCI bus"),
                               ((d["ordinal"], d["name"], d["uuid"], d["pci_bus"]) for d in host["devices"])))
    measured = [row for row in summary.get("rows", []) if row["status"] == "measured"]
    lanes = [("CPU and one-GPU measurements", [r for r in measured if r["gpu_count"] <= 1]),
             ("Multi-GPU measurements", [r for r in measured if r["gpu_count"] > 1])]
    for title, rows in lanes:
        if rows:
            lines.extend(["", f"## {title}"])
            lines.extend(table(
                ("Run", "Kind", "GPUs", "Planned", "Completed", "Failed", "Cancelled",
                 "Tasks/s", "p50 ms", "p95 ms", "Host RSS B", "Gate"),
                ((r["id"], r["kind"], r["gpu_count"], r["metrics"]["planned"], r["metrics"]["completed"],
                  r["metrics"]["failed"], r["metrics"]["cancelled"], r["metrics"]["tasks_per_s"],
                  r["metrics"]["p50_task_ms"], r["metrics"]["p95_task_ms"], r["metrics"]["host_rss_bytes"],
                  "pass" if r["qualified"] else "fail") for r in rows)))
    if measured:
        lines.extend(["", "## Scientific requests"])
        lines.extend(table(("Run", "Profile", "Search precision", "Request SHA-256", "Loaded PTX SHA-256"),
                           ((r["id"], r["profile"], r["precision"], r["request_sha256"], r["loaded_ptx_sha256"])
                            for r in measured)))
        gpu_metrics = [(r["id"], gpu) for r in measured for gpu in r["metrics"]["gpu"]]
        if gpu_metrics:
            lines.extend(["", "## CUDA telemetry"])
            lines.extend(table(("Run", "Ordinal", "Completed", "High-water B", "Min free B",
                                "H2D ms", "D2H ms", "Compute ms"),
                               ((run, d["ordinal"], d["completed"], d["high_water_bytes"], d["min_free_bytes"],
                                 d["h2d_ms"], d["d2h_ms"], d["compute_ms"]) for run, d in gpu_metrics)))
        profiled = [(r, r["stage_profile"]) for r in measured if "stage_profile" in r]
        if profiled:
            lines.extend(["", "## Stage profiles", "",
                          "Stage and phase times are summed intervals that may overlap; "
                          "they are not a critical-path breakdown. "
                          "Managed host charge is scheduler accounting, not host RSS."])
            lines.extend(f"\n**Mixed timing scope in {cell(r['id'])}.** "
                         f"{p['verified_tasks_reused']} verified task(s) were reused. "
                         "`stage_timing_ms` covers reused and current tasks, except "
                         "`grid_build_failed_ms_total`. That field, screen total, `stage_profile_ms` "
                         "and managed host charge cover the current invocation only."
                         for r, p in profiled if "mixed_timing_scope" in p)
            lines.extend(table(("Run", "GPUs", "Evidence wall s", "Screen total ms", "Managed host charge peak B",
                                "Verified tasks reused"),
                               ((r["id"], r["gpu_count"], r["metrics"]["wall_seconds"], p["total_ms"],
                                 p.get("managed_host_charge_peak_bytes"), p.get("verified_tasks_reused"))
                                for r, p in profiled)))
            # str() keeps the JSON precision that cell() would round to four digits.
            lines.extend(table(("Run", "Section", "Field", "Summed ms"),
                               ((r["id"], section, name, str(value)) for r, p in profiled
                                for section in ("stage_profile_ms", "stage_timing_ms")
                                for name, value in p[section].items())))
        failures = [(r["id"], task_id, reason) for r in measured for task_id, reason in r["failures"].items()]
        if failures:
            lines.extend(["", "## Terminal failures"])
            lines.extend(table(("Run", "Task", "Outcome"), failures))
    other = [row for row in summary.get("rows", []) if row["status"] != "measured"]
    if other:
        lines.extend(["", "## Blocked and unmeasured rows"])
        lines.extend(table(("Run", "Kind", "GPUs", "Status", "Reason"),
                           ((r["id"], r["kind"], r["gpu_count"], r["status"], r["reason"]) for r in other)))
    if summary.get("scaling"):
        lines.extend(["", "## Scaling"])
        lines.extend(table(("Kind", "Comparison", "GPUs", "Passing trials", "Total trials",
                            "Median tasks/s", "Min tasks/s", "Max tasks/s", "Ratio", "Efficiency"),
                           ((r["kind"], r["comparison"], r["gpu_count"], r["passing_trials"], r["trials"],
                             r["median_tasks_s"], r["min_tasks_s"], r["max_tasks_s"], r["throughput_ratio"],
                             r["efficiency"]) for r in summary["scaling"])))
    sustained = [(r["id"], wave) for r in measured if "sustained" in r for wave in r["sustained"]["waves"]]
    if sustained:
        lines.extend(["", "## Sustained memory and queue samples"])
        lines.extend(table(("Run", "Wave", "Tasks", "RSS B", "GPU peaks B by ordinal", "Max ready wait ms"),
                           ((run, w["wave"], w["tasks"], w["host_rss_bytes"],
                             ", ".join(f"{ordinal}={peak}" for ordinal, peak in w["gpu_high_water_bytes"].items()),
                             w["max_ready_wait_ms"]) for run, w in sustained)))
    if summary.get("recovery"):
        lines.extend(["", "## Restart and fault integrity"])
        lines.extend(table(("Case", "Outcome", "Tasks", "Completed", "Failed", "Cancelled",
                            "Planned evals", "Worked", "Unstarted", "Unknown"),
                           ((r["id"], r["status"], r["planned_tasks"], r["completed"], r["failed"], r["cancelled"],
                             r["planned_evaluations"], r["worked"], r["unstarted"], r["unknown"])
                            for r in summary["recovery"])))
    lines.extend(["", "## Operator commands", "", "```sh",
                  "PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/ops_qualification.py --self-test",
                  "PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/ops_qualification.py --mode smoke --input evidence.json --require-live-gpu",
                  "PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/ops_qualification.py --mode scaling --input evidence.json --require-multi-gpu",
                  "PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/ops_qualification.py --mode sustained --input evidence.json",
                  "PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/ops_qualification.py --mode fault-check --input recovery.json",
                  "PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/ops_qualification.py --mode report --input evidence.json --out-json qualification.json --out-md qualification.md",
                  "```", ""])
    return "\n".join(lines)


def publish(path, content):
    # Stage in the destination directory and atomically publish without replacing evidence.
    with tempfile.TemporaryDirectory(prefix=".ops-report-", dir=path.parent) as scratch:
        staged = Path(scratch) / "report"
        staged.write_text(content, encoding="utf-8")
        path.hardlink_to(staged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run CPU-only validator tests")
    parser.add_argument("--mode", choices=MODES, help="validation gate (default: report)")
    parser.add_argument("--input", type=Path, help="qualification or recovery JSON evidence")
    parser.add_argument("--out-json", type=Path, help="new JSON summary path (default: stdout)")
    parser.add_argument("--out-md", type=Path, help="new Markdown summary path")
    parser.add_argument("--require-live-gpu", action="store_true",
                        help="require successful native CUDA smoke evidence")
    parser.add_argument("--require-multi-gpu", action="store_true",
                        help="require successful 2- and 4-GPU scaling evidence")
    args = parser.parse_args(argv)
    gpu_gate = args.require_live_gpu or args.require_multi_gpu
    if args.self_test:
        if args.input or args.out_json or args.out_md or args.mode or gpu_gate:
            parser.error("--self-test takes no evidence or gate options")
        suite = unittest.defaultTestLoader.discover(str(ROOT / "benchmarks/tests"),
                                                   pattern="test_ops_qualification.py")
        if not suite.countTestCases():
            print("qualification self-test found no tests", file=sys.stderr)
            return 1
        return int(not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful())
    mode = args.mode or "report"
    if args.input is None:
        parser.error("--input is required")
    if mode == "fault-check" and gpu_gate:
        parser.error("GPU gates apply to qualification evidence")
    try:
        paths = [path for path in (args.out_json, args.out_md) if path is not None]
        require(len({path.resolve() for path in paths}) == len(paths), "output paths must be distinct")
        for path in paths:
            require(path.parent.is_dir() and not (path.exists() or path.is_symlink()),
                    f"output needs an existing parent and a fresh path: {path}")
        data = read_json(args.input)
        root = args.input.resolve().parent
        if mode == "fault-check":
            require(data["schema"] == RECOVERY_SCHEMA, f"expected {RECOVERY_SCHEMA}")
            cases = unique_objects(data["cases"], "id")
            require(cases, "fault-check requires at least one recovery case")
            summary = dict(schema=SUMMARY_SCHEMA, mode=mode, gate_passed=True, errors=[], recovery=[
                validate_recovery(case, root) for case in cases.values()
            ])
        else:
            summary = validate_report(data, root, mode, args.require_live_gpu, args.require_multi_gpu)
        encoded = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        if args.out_json:
            publish(args.out_json, encoded)
        else:
            sys.stdout.write(encoded)
        if args.out_md:
            publish(args.out_md, markdown(summary))
        for error in summary["errors"]:
            print(error, file=sys.stderr)
        return int(not summary["gate_passed"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
        print(f"qualification evidence rejected: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
