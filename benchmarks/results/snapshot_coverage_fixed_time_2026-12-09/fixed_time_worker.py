"""Run the paired resident-MC commands under the archived Vina e8 deadline."""

import argparse
import json
import lzma
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cuda_budget_sweep_2026-12-09"))
import sweep_worker as sweep

ARMS = ((256, 15), (64, 60), (128, 30))
REFERENCE = (128, 30)
DEADLINE = 22.773971110989805
VINA_SHA256 = "80788a0d54b360b19327e7273037eb94a2e28db2766d1ce140174ccd2ef947a7"
require = sweep.require
full = sweep.full


def archived_deadline(targets):
    path = sweep.prior.STAGE / "measure-cpu/runs.jsonl.xz"
    require(full.cmp.digest(path) == VINA_SHA256, "archived_vina_checksum_mismatch")
    with lzma.open(path, "rt") as stream:
        rows = [row for row in map(json.loads, stream)
                if row["engine"] == "vina" and row["preset"] == "high"]
    keys = [(row["target"], row["seed"]) for row in rows]
    require(len(keys) == len(set(keys)) and set(keys) == {(target, seed) for target in targets for seed in full.SEEDS},
            "archived_vina_cohort_mismatch")
    value = statistics.median(row["wall_seconds"] for row in rows)
    require(value == DEADLINE, "archived_vina_deadline_mismatch")
    return value


def publish(path, data):
    full.publish(path, (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode())


def attempt(args, case, policy, memory, target, seed, arm, order):
    chains, steps = arm
    preset = f"c{chains}-s{steps}"
    config = SimpleNamespace(**vars(args), target=target, chains=chains, steps=steps, engine="fd-cuda",
                             private_root=args.out / preset)
    dest = full.receipt_path(config, "dock", seed)
    require(not dest.exists(), "receipt_already_exists")
    row = dict(type="dock", target=target, seed=seed, engine=config.engine, preset=preset, chains=chains, steps=steps,
               order=order, status="failure", reason=None, deadline_seconds=DEADLINE,
               proposals_requested=chains * steps, proposals_completed=None, proposals_within_nominal_5pct=None)
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        _, pose = sweep.command(config, case, temp, seed)
        manifest = pose.with_name("manifest.json")
        try:
            sweep.dock(config, case, policy, row, temp, memory)
        except subprocess.TimeoutExpired:
            row.update(status="timeout", reason="deadline_kill")
        except (OSError, KeyError, TypeError, ValueError) as error:
            row.update(status="failure", reason=sweep.prior.error_label(error))
        if manifest.is_file():
            raw = manifest.read_bytes()
            full.publish(dest.with_suffix(".manifest.json"), raw)
            if "effort" not in row:
                try:
                    # A complete, validated native manifest can attest work even
                    # when the outer process was late or its pose was invalid.
                    row.update(**sweep.execution(json.loads(raw), chains, steps, seed))
                except (KeyError, TypeError, ValueError) as error:
                    row["manifest_error"] = sweep.prior.error_label(error)
        count = row.get("effort", {}).get("mc_proposals_completed")
        row["proposals_completed"] = count
        if count is not None:
            row["proposals_within_nominal_5pct"] = abs(count - chains * steps) * 20 <= chains * steps
    row["met_deadline"] = row["status"] == "success" and row["wall_seconds"] <= DEADLINE
    if row["status"] == "success" and not row["met_deadline"]:
        row.update(status="late", reason="exit_observed_after_deadline")
    for rank in ("top1", "top9"):
        rmsd = row.get(f"{rank}_direct")
        row[f"{rank}_by_deadline"] = row["met_deadline"] and rmsd is not None and rmsd <= 2.0
    return dest, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "ferrumdock", "binary-seal", "out", "source-seal", "targets"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--shard", required=True, type=int, choices=range(48))
    args = parser.parse_args()
    targets = args.targets.read_text().split()
    require(len(set(targets)) == len(targets) == 24, "invalid_target_count")
    target = targets[args.shard // 2]
    first_seed = 42 + 5 * (args.shard % 2)
    seeds = list(range(first_seed, first_seed + 5))
    archived_deadline(targets)
    require(args.ferrumdock.is_absolute() and args.ferrumdock.is_file()
            and os.access(args.ferrumdock, os.X_OK), "expected_absolute_ferrumdock_executable")
    digest = full.cmp.digest(args.ferrumdock)
    require(args.binary_seal.read_text().splitlines() == [f"{digest}  {args.ferrumdock}"],
            "ferrumdock_binary_seal_mismatch")
    affinity = sorted(os.sched_getaffinity(0))
    require(len(affinity) == 1 and os.environ.get("SLURM_CPUS_PER_TASK") == "1", "expected_one_bound_host_cpu")
    gpu = sweep.assigned_gpu()
    require(gpu["name"] == sweep.GPU_MODEL and gpu["compute_capability"] == "12.0", "incorrect_gpu_model")
    target_data = json.loads((sweep.prior.BENCH / "panel_v1/manifest.json").read_text())["targets"][target]
    require(target_data["split"] == "dev", "expected_dev_target")
    case = sweep.prior.checked_case(args.panel / "targets" / target, target_data["files"])
    policy = {"binary_sha256": digest, "inputs": {p.name: full.cmp.digest(p) for p in case[0].values()}}
    launch = dict(target=target, seeds=seeds, arms=ARMS, deadline_seconds=DEADLINE, vina_archive_sha256=VINA_SHA256,
                  panel_manifest_sha256=full.cmp.digest(args.panel / "panel_v2_manifest.json"),
                  source_seal_sha256=full.cmp.digest(args.source_seal), binary_seal_sha256=full.cmp.digest(args.binary_seal),
                  ptx_sha256=sweep.PTX, job=os.environ["SLURM_JOB_ID"], shard=args.shard,
                  affinity=affinity, gpu=gpu, platform=platform.platform(), python=platform.python_version(), **policy)
    publish(args.out / "environment" / f"shard-{args.shard:02}.json", launch)
    # Keep audit tracing off. The historical worker provides the launch/exit clock, memory sampling,
    # native manifest checks, and identical pose/reference handling.
    sweep.TIMEOUT = DEADLINE
    sensor = sweep.DeviceMemory()
    try:
        for seed in seeds:
            first = (args.shard + seed - first_seed) % len(ARMS)
            results = [attempt(args, case, policy, sensor, target, seed, ARMS[(first + offset) % len(ARMS)], offset)
                       for offset in range(len(ARMS))]
            reference = next(row["proposals_completed"] for _, row in results
                             if (row["chains"], row["steps"]) == REFERENCE)
            for dest, row in results:
                count = row["proposals_completed"]
                row["reference_proposals_completed"] = reference
                row["proposals_within_5pct_of_reference"] = (
                    abs(count - reference) * 20 <= reference if count is not None and reference else None)
                publish(dest, row)
    finally:
        sensor.close()


if __name__ == "__main__":
    main()
