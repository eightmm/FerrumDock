"""Paired host/resident CUDA S0 pilot on frozen prepared development cases."""
import argparse
from pathlib import Path
import hashlib
import json
import math
import os
import re
import runpy
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
S0 = runpy.run_path(str(HERE.parent / "ferrumscore_vs_vina_dev_2026-12-09/s0_worker.py"))
full, prior, require = (S0[key] for key in ("full", "prior", "require"))
TARGETS = ("10gs", "1stp")
GPUS = {"NVIDIA GeForce RTX 5070 Ti": "12.0", "NVIDIA GeForce RTX 4070 Ti SUPER": "8.9"}
PRESETS = ((16, 5), (128, 30))
FIELDS = ("initialized_chains", "initialization_attempts", "proposals_attempted", "proposals_accepted",
          "local_iterations", "joint_evaluations", "replay_evaluations")
CONSUMED = ("initialized_chains", "initialization_attempts", "proposals_attempted",
            "joint_evaluations", "replay_evaluations")
ARCHIVE = "03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208"
LIMIT = 150
SEED = 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches_binary_seal(seal, binary, actual_sha):
    lines = seal.read_text().splitlines()
    if len(lines) != 1:
        return False
    entry = re.fullmatch(r"([0-9a-f]{64})  (.+)", lines[0])
    if not entry or entry[1] != actual_sha:
        return False
    try:
        return Path(entry[2]).samefile(binary)
    except OSError:
        return False


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def command(binary, case, output, arm, chains, steps, seed=SEED):
    argv = S0["command"](binary, case[0], output, seed)
    for switch, value in (("--exhaustiveness", chains), ("--mc-steps", steps)):
        argv[argv.index(switch) + 1] = str(value)
    if arm == "resident":
        argv.append("--resident-mc")
    return argv


def validate(manifest, box, arm, chains, steps, gpu, ptx, seed=SEED):
    expected = dict(schema_version="fd-ferrum-s0-dock-v1", scoring="ferrum-s0",
                    profile_id=S0["PROFILE"], energy_unit="kcal/mol", score_direction="lower_is_better",
                    rank_by="search_objective", backend="cuda", mode="direct", optimizer="opt00", precision="fp32",
                    execution={"host": "host-mc", "resident": "resident-mc"}[arm], local_evals=128, num_modes=9,
                    seed=seed, chains=chains, mc_steps=steps, ptx_sha256=ptx,
                    device_name=gpu["name"], device_ordinal=0)
    expected.update(box_center=box["center"], box_size=box["size"])
    require(all(manifest[key] == value for key, value in expected.items()), "unexpected_manifest_configuration")
    ledger = {key: manifest[key] for key in FIELDS}
    require(all(type(value) is int and value >= 0 for value in ledger.values()), "invalid_effort_field")
    require(ledger["initialized_chains"] <= chains and ledger["initialization_attempts"] <= 5 * chains
            and ledger["proposals_attempted"] <= chains * steps
            and ledger["proposals_accepted"] <= ledger["proposals_attempted"], "invalid_attempt_counts")
    solves = ledger["initialization_attempts"] + ledger["proposals_attempted"]
    require(ledger["joint_evaluations"] <= solves * 128 and ledger["replay_evaluations"] <= solves,
            "solve_budget_exceeded")
    require(finite(manifest["search_seconds"]), "invalid_search_time")
    for key in ("ligand_prepared_digest", "receptor_prepared_digest"):
        require(re.fullmatch("[0-9a-f]{64}", manifest[key]), "invalid_prepared_digest")
    if arm == "resident":
        stages = manifest["resident_stage_ms"]
        require(set(stages) == {"upload", "search_kernel", "bank_kernel", "download"}
                and all(finite(value) for value in stages.values()), "invalid_resident_stages")
        require(type(manifest["device_workspace_bytes"]) is int and manifest["device_workspace_bytes"] > 0,
                "invalid_resident_workspace")
    return ledger


def ranked(path, chains, steps, count):
    rows = S0["read_rank_scores"](path, count)
    require(all(row["chain_id"] < chains and row["proposal_index"] <= steps for row in rows),
            "candidate_outside_pilot_budget")
    return rows


def profiling_admin_only():
    try:
        params = Path("/proc/driver/nvidia/params").read_text()
    except OSError:
        return None
    match = re.search(r"(?m)^RmProfilingAdminOnly:\s*([01])(?:\s|$)", params)
    return bool(int(match[1])) if match else None


def start_memory_sampler(gpu, stream):
    try:
        return subprocess.Popen(
            ["nvidia-smi", "-i", gpu["uuid"], "--query-gpu=memory.used",
             "--format=csv,noheader,nounits", "-l", "1"],
            stdout=stream, stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None


def stop_memory_sampler(sampler):
    if sampler is None:
        return
    try:
        sampler.terminate()
        sampler.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            sampler.kill()
            sampler.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass
    except OSError:
        pass


def measured(args, case, arm, chains, steps, order, gpu, binary_sha, output, *, seed=SEED, cache_state=None):
    row = dict(target=args.target, seed=seed, arm=arm, chains=chains, steps=steps,
               rank_in_run=order, timeout_seconds=LIMIT, status="failure", reason=None,
               cuda_cache_state=cache_state or ("fresh" if chains == 16 and order == 0 else "reused"),
               binary_sha256=binary_sha, ptx_sha256=args.ptx_sha256, device_model=gpu["name"])
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        dock = scratch / "dock"
        stderr = scratch / "stderr"
        argv = command(args.ferrumdock, case, dock, arm, chains, steps, seed)
        with tempfile.TemporaryFile(mode="w+t") as memory_log:
            sampler = start_memory_sampler(gpu, memory_log)
            start = time.monotonic()
            try:
                with stderr.open("wb") as log:
                    proc = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=log, timeout=LIMIT, check=False)
                row["exit_code"] = proc.returncode
            except subprocess.TimeoutExpired:
                row.update(status="timeout", reason="command_timeout")
            except OSError:
                row.update(reason="command_launch_failed")
            finally:
                row["wall_seconds"] = time.monotonic() - start
                stop_memory_sampler(sampler)
            memory_log.seek(0)
            samples = [int(line) for line in memory_log if line.strip().isascii() and line.strip().isdigit()]
        row["device_memory_sample_count"] = len(samples)
        row["device_memory_sampled_peak_mib"] = max(samples, default=None)
        if row.get("exit_code"):
            row["failure_stage"], row["reason"] = S0["fail_reason"](stderr, row["exit_code"])
        manifest_path = dock / "manifest.json"
        if manifest_path.exists() or row.get("exit_code") == 0:
            try:
                manifest = json.loads(manifest_path.read_text())
                ledger = validate(manifest, case[1], arm, chains, steps, gpu, args.ptx_sha256, seed)
                row.update(effort=ledger, search_seconds=manifest["search_seconds"], stop_reason=manifest["stop_reason"],
                           native_driver=manifest["driver_version"],
                           prepared_digests={key: manifest[key] for key in ("receptor_prepared_digest", "ligand_prepared_digest")},
                           device_workspace_bytes=manifest.get("device_workspace_bytes"),
                           resident_stage_ms=manifest.get("resident_stage_ms"), manifest_sha256=digest(manifest_path))
                contents, hashes = S0["read_artifacts"](dock, manifest)
                poses = full.cmp.parse_poses(dock / "poses.pdbqt")
                if row.get("exit_code") == 0:
                    require(1 <= len(poses) <= 9, "invalid_retained_pose_count")
                    row.update(full.pose_metrics(poses, case))
                    row["native_rank_scores"] = ranked(dock / "scores.tsv", chains, steps, len(poses))
                    row["status"] = "success"
                for name, data in contents.items():
                    full.publish(output / name, data)
                row["artifacts"] = hashes
                full.publish(output / "manifest.json", manifest_path.read_bytes())
            except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
                if row["reason"] is None:
                    row["reason"] = prior.error_label(exc)
                row["status"] = "failure"
    S0["write_json"](output / "receipt.json", row)
    return row


def compare(host, resident):
    complete = host["status"] == resident["status"] == "success"
    work = all("effort" in row for row in (host, resident))
    difference = {key: resident["effort"][key] - host["effort"][key] for key in FIELDS} if work else None
    consumed_equal = work and all(difference[key] == 0 for key in CONSUMED)
    full_equal = work and all(delta == 0 for delta in difference.values())
    prepared_equal = complete and host["prepared_digests"] == resident["prepared_digests"]
    return dict(host_status=host["status"], resident_status=resident["status"], complete=complete,
                consumed_ledger_equal=consumed_equal, full_ledger_equal=full_equal,
                prepared_identity_equal=prepared_equal, effort_delta_resident_minus_host=difference,
                scientific_effort_gate=bool(prepared_equal and complete and consumed_equal),
                top1_rmsd=[row.get("top1_direct") for row in (host, resident)],
                top9_rmsd=[row.get("top9_direct") for row in (host, resident)],
                rank1_native_scores=[(row.get("native_rank_scores") or [None])[0] for row in (host, resident)],
                ordered_heavy_pose_hash_equal=(host["observed_coordinate_payload_sha256"] ==
                                               resident["observed_coordinate_payload_sha256"]) if complete else None,
                wall_seconds=[row["wall_seconds"] for row in (host, resident)],
                device_memory_sample_count=[row.get("device_memory_sample_count") for row in (host, resident)],
                device_memory_sampled_peak_mib=[row.get("device_memory_sampled_peak_mib")
                                               for row in (host, resident)],
                warm_wall_delta_seconds=(resident["wall_seconds"] - host["wall_seconds"])
                    if complete and host["cuda_cache_state"] == resident["cuda_cache_state"] == "reused" else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=TARGETS, required=True)
    p.add_argument("--expected-gpu", choices=GPUS, required=True)
    p.add_argument("--ptx-sha256", required=True)
    for name in ("ferrumdock", "binary-seal", "panel", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    require(re.fullmatch("[0-9a-f]{64}", args.ptx_sha256), "invalid_expected_ptx")
    require(args.ferrumdock.is_absolute() and os.access(args.ferrumdock, os.X_OK), "invalid_binary")
    binary_sha = digest(args.ferrumdock)
    require(matches_binary_seal(args.binary_seal, args.ferrumdock, binary_sha), "binary_seal_mismatch")
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get("SLURM_CPUS_PER_TASK") == "1",
            "one_slurm_bound_cpu_required")
    gpu = S0["assigned_gpu"]()
    require(gpu["name"] == args.expected_gpu and gpu["compute_capability"] == GPUS[args.expected_gpu],
            "assigned_gpu_class_mismatch")
    require(os.environ.get("CUDA_CACHE_PATH"), "dedicated_cuda_cache_required")
    meta = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"][args.target]
    require(meta["split"] == "dev", "not_development_target")
    case = prior.checked_case(args.panel / "targets" / args.target, meta["files"])
    inputs = {path.name: digest(path) for path in case[0].values()}
    audit = runpy.run_path(str(HERE.parent / "candidate_diversity_audit_2026-12-09/measure.py"))
    targets = (prior.STAGE / "targets.txt").read_text().split()
    archived, archive_sha = audit["archived_attempts"](targets)
    require(archive_sha == ARCHIVE and archived[args.target, SEED]["input_sha256"] == inputs,
            "archived_panel_input_mismatch")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    S0["write_json"](root / "environment.json", dict(
        target=args.target, seed=SEED, gpu={k: gpu[k] for k in ("name", "driver", "compute_capability", "memory_mib", "binding_method")},
        allocated_logical_cpus=1, binary_sha256=binary_sha, ptx_sha256=args.ptx_sha256, input_sha256=inputs,
        archive_sha256=archive_sha, worker_sha256=digest(Path(__file__)), job=os.environ.get("SLURM_JOB_ID"),
        profiler="none", kernel_occupancy="unmeasured", hardware_counters="unmeasured",
        rm_profiling_admin_only=profiling_admin_only(),
        device_memory="one-second assigned-device-wide nvidia-smi samples; not process-attributed"))
    for index, (chains, steps) in enumerate(PRESETS):
        preset = root / f"c{chains}-s{steps}"
        arms = ("host", "resident") if (TARGETS.index(args.target) + index) % 2 == 0 else ("resident", "host")
        outcomes = {}
        for order, arm in enumerate(arms):
            dest = preset / arm
            dest.mkdir(parents=True)
            outcomes[arm] = measured(args, case, arm, chains, steps, order, gpu, binary_sha, dest)
        paired = compare(outcomes["host"], outcomes["resident"])
        S0["write_json"](preset / "comparison.json", dict(target=args.target, chains=chains, steps=steps,
                         arm_order=arms, **paired))
        print(json.dumps(dict(target=args.target, chains=chains, steps=steps, **paired), sort_keys=True), flush=True)


if __name__ == "__main__":
    sys.exit(main())
