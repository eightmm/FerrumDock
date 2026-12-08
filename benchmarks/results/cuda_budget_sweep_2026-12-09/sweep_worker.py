"""Measure a resident CUDA search budget and probe retained misses with the #151 direct objective."""

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "search_vs_scoring_full_2026-12-09"))
import measure as full
from measure_four import native_scores
from assigned_gpu import assigned_gpu

prior = full.prior
require = full.require
TIMEOUT = 150
SAMPLE_SECONDS = 0.05
GPU_MODEL = "NVIDIA GeForce RTX 5070 Ti"
PTX = "6848831bd0997ba315d9e66baedcc7e4654c9c6bf4d42a6e388c73d96d6f03f5"


class MemoryInfo(ctypes.Structure):
    _fields_ = [(key, ctypes.c_ulonglong) for key in ("total", "free", "used")]


class DeviceMemory:
    """NVML v1 framebuffer usage for the physical GPU assigned by Slurm."""

    def __init__(self):
        uuid = assigned_gpu()["uuid"].encode()
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        require(self.lib.nvmlInit_v2() == 0, "nvml_init_failed")
        self.handle = ctypes.c_void_p()
        require(self.lib.nvmlDeviceGetHandleByUUID(uuid, ctypes.byref(self.handle)) == 0, "nvml_device_failed")

    def used(self):
        info = MemoryInfo()
        require(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(info)) == 0,
                "nvml_memory_sample_failed")
        require(info.total > 0 and info.used <= info.total, "invalid_nvml_memory_sample")
        return info.used

    def close(self):
        self.lib.nvmlShutdown()


def timed_command(argv, row, memory, timeout):
    baseline = memory.used()
    peak = baseline
    count = 1
    start = time.monotonic()
    deadline = start + timeout
    with subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
        try:
            pidfd = os.pidfd_open(proc.pid)
            try:
                timed_out = False
                while True:
                    remaining = max(0., deadline - time.monotonic())
                    if select.select([pidfd], [], [], min(SAMPLE_SECONDS, remaining))[0]:
                        break
                    if time.monotonic() >= deadline:
                        proc.kill()
                        timed_out = True
                        break
                    peak = max(peak, memory.used())
                    count += 1
                _, status, usage = os.wait4(proc.pid, 0)
                row["wall_seconds"] = time.monotonic() - start
                proc.returncode = os.waitstatus_to_exitcode(status)
            finally:
                os.close(pidfd)
        finally:
            if proc.returncode is None:
                proc.kill()
                proc.wait()
    row.update(exit_code=proc.returncode, max_rss_kib=usage.ru_maxrss,
               gpu_memory=dict(scope="device", baseline_used_bytes=baseline, peak_used_bytes=peak,
                               peak_minus_baseline_bytes=peak-baseline, interval_seconds=SAMPLE_SECONDS, samples=count))
    require(usage.ru_maxrss > 0, "missing_child_rss")
    if timed_out:
        raise subprocess.TimeoutExpired(argv, timeout)
    require(proc.returncode == 0, f"subprocess_exit_{proc.returncode}")


def command(args, case, scratch, seed):
    argv, pose = prior.run_stage1.command("fd-cuda", args.ferrumdock, case[0], case[1], scratch, seed, "high")
    for switch, old, new in (("--exhaustiveness", "16", args.chains), ("--mc-steps", "15", args.steps)):
        require(argv.count(switch) == 1 and argv[argv.index(switch)+1] == old, "stage1_command_changed")
        argv[argv.index(switch)+1] = str(new)
    return argv, pose


def execution(manifest, chains, steps, seed):
    expected = dict(backend="cuda", seed=seed, exhaustiveness=chains, mc_steps_per_chain=steps,
                    local_max_evaluations=128, num_modes=9, optimizer="opt00", search_strategy="mc-chains@1",
                    search_execution="resident-mc", cuda_mapping="warp-per-chain", cuda_kernels="rust")
    require(all(manifest["configuration"].get(k) == v for k,v in expected.items()), "configuration_mismatch")
    require(manifest["objective"]["scoring_profile"] == "vina" and manifest["code_build"]["evaluation_mode"] == "grid"
            and manifest["status"] == "completed" and manifest["exit_code"] == 0, "objective_or_completion_mismatch")
    effort = manifest["effort"]
    require(effort["chains_requested"] == chains and effort["mc_proposals_requested"] == chains * steps,
            "requested_effort_mismatch")
    require(0 < effort["chains_completed"] <= chains and
            0 <= effort["mc_proposals_completed"] <= chains * steps, "invalid_completed_effort")
    cuda = manifest["cuda_execution"]
    require(cuda["device_name"] == GPU_MODEL and cuda["ptx_sha256"] == PTX, "device_or_kernel_mismatch")
    timing = manifest["timing_ms"]
    require(all(math.isfinite(timing[k]) and timing[k] >= 0 for k in
                ("search_ms", "grid_build_ms", "write_ms", "total_ms")), "invalid_stage_timing")
    return dict(configuration=expected, effort=effort, stages=timing,
                cuda_execution={k: cuda[k] for k in ("ptx_sha256", "driver_version", "compute_capability",
                                "device_name", "grid_kernel_ms", "kernel_ms", "htod_ms", "dtoh_ms") if k in cuda})


def dock(args, case, policy, row, scratch, memory):
    argv, pose = command(args, case, scratch, row["seed"])
    subst = {str(p): p.name for p in case[0].values()}
    subst[str(args.ferrumdock)] = "fd-cuda"
    row.update(argv=[subst.get(str(v), str(v).replace(str(scratch), "{scratch}")) for v in argv],
               binary_sha256=policy["binary_sha256"], input_sha256=policy["inputs"], timeout_seconds=TIMEOUT,
               pose_count=0, top1_direct=None, top9_direct=None, pose_file_sha256=None,
               direct_rmsd_by_rank=[], full_atom_identity_verified=False)
    timed_command(argv, row, memory, TIMEOUT)
    extra = execution(json.loads(pose.with_name("manifest.json").read_text()), args.chains, args.steps, row["seed"])
    poses = full.cmp.parse_poses(pose)
    metrics = full.pose_metrics(poses, case)
    require(extra["effort"]["num_modes_written"] == len(poses), "pose_count_mismatch")
    native = native_scores(pose.with_name("scores.tsv"), poses)
    private_pose = full.pose_path(args, row["seed"])
    full.publish(private_pose, pose.read_bytes())
    row.update(**metrics, **extra, native_score_source="scores.tsv/reported_score", native_reported_score_by_rank=native,
               native_top1_reported_score=native[0], pose_file_sha256=full.cmp.digest(private_pose), status="success")


def probe(args, case, policy, row, scratch):
    previous = json.loads(full.receipt_path(args, "dock", row["seed"]).read_text())
    require(all(previous[k] == row[k] for k in ("target", "engine", "preset", "seed", "chains", "steps")),
            "wrong_dock_key")
    if previous["status"] == "success" and previous["top1_direct"] <= 2:
        require(full.cmp.digest(full.pose_path(args, row["seed"])) == previous["pose_file_sha256"],
                "retained_pose_digest_mismatch")
        row.update(status="top1_hit", ranks=[], pose_file_sha256=previous["pose_file_sha256"],
                   objective_sha256=prior.identity_hash(prior.encoded(policy)))
    else:
        full.probe(args, case, policy, row, scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dock", "probe", "crystal"))
    parser.add_argument("--target", required=True)
    parser.add_argument("--chains", type=int, required=True, choices=(16, 32, 64, 128))
    parser.add_argument("--steps", type=int, required=True, choices=(15, 30))
    parser.add_argument("--seed", type=int, choices=full.SEEDS, action="append")
    for name in ("data-dir", "private-root", "ferrumdock"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if (args.chains, args.steps) == (16, 15):
        parser.error("the 16-chain, 15-step baseline uses archived measurements")
    args.engine = "fd-cuda"
    preset = f"c{args.chains}-s{args.steps}"
    args.private_root = args.private_root / preset
    targets = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"]
    if targets.get(args.target, {}).get("split") != "dev":
        parser.error("registered development target required")
    os.umask(0o077)
    seeds = [None] if args.stage == "crystal" else (args.seed or full.SEEDS)
    require(len(set(seeds)) == len(seeds), "duplicate_seed")
    case = prior.checked_case(args.data_dir / "targets" / args.target, targets[args.target]["files"])
    policy = dict(scoring="vina", backend="cpu", precision="fp64", mode="direct", optimizer="opt00",
                  objective="search_objective", local_evals=prior.BUDGET, binary_sha256=full.cmp.digest(args.ferrumdock),
                  inputs={p.name: full.cmp.digest(p) for p in case[0].values()})
    sensor = DeviceMemory() if args.stage == "dock" else None
    try:
        for seed in seeds:
            dest = full.receipt_path(args, args.stage, seed)
            require(not dest.exists(), "receipt_already_exists")
            row = dict(type=args.stage, target=args.target, status="failure", reason=None)
            if seed is not None:
                row.update(engine=args.engine, preset=preset, chains=args.chains, steps=args.steps, seed=seed)
            with tempfile.TemporaryDirectory() as scratch:
                try:
                    if args.stage == "dock":
                        dock(args, case, policy, row, Path(scratch), sensor)
                    elif args.stage == "probe":
                        probe(args, case, policy, row, Path(scratch))
                    else:
                        measurement = prior.measure(args.ferrumdock, case, case[2], Path(scratch)/"crystal", 0)
                        row.update(status="measured", measurement=measurement, policy=policy,
                                   objective_sha256=prior.identity_hash(prior.encoded(policy)))
                except subprocess.TimeoutExpired:
                    row.update(status="timeout", reason="timeout")
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    row.update(status="failure", reason=prior.error_label(exc))
            full.publish(dest, (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
    finally:
        if sensor is not None:
            sensor.close()


if __name__ == "__main__":
    main()
