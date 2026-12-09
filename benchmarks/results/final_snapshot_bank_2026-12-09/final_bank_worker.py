#!/usr/bin/env python3
"""Measure regular and final-current selection in paired resident CUDA MC commands."""

import argparse
import csv
import json
import lzma
import os
from pathlib import Path
import platform
import runpy
import subprocess
import tempfile
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(HERE.parent / "candidate_diversity_audit_2026-12-09" / "measure.py"))
from assigned_gpu import assigned_gpu

full = AUDIT["full"]
prior = AUDIT["prior"]
require = AUDIT["require"]
TIMEOUT = AUDIT["TIMEOUT"]
BANK_FLAG = "--audit-resident-mc-admit-final-current"
BANK_PREFIX = b"FD_RESIDENT_MC_FINAL_BANK\t"
ARMS = ("baseline", "admit")
FIXED = HERE.parent / "snapshot_coverage_fixed_time_2026-12-09"
FIXED_SHA256 = "8125e291d6ed8f74259ebcda3d2af2c76550174afa414d1e18968b68e6823509"


def publish(path, data):
    full.publish(path, (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode())


def rank_ids(path, pose_count):
    with path.open() as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    ids = [int(row["candidate_id"]) for row in records]
    require([int(row["rank"]) for row in records] == list(range(1, pose_count + 1))
            and len(set(ids)) == pose_count and all(candidate >= 0 for candidate in ids),
            "invalid_native_rank_candidate_ids")
    return ids


def final_bank(path, arm, candidate_ids):
    with path.open("rb") as stream:
        records = [line[len(BANK_PREFIX):] for line in stream if line.startswith(BANK_PREFIX)]
    if arm == "baseline":
        require(not records, "unexpected_baseline_final_bank_record")
        return None
    require(len(records) == 1 and len(records[0]) <= 4096, "invalid_final_bank_record_count_or_size")
    data = json.loads(records[0])
    require(isinstance(data, dict) and set(data) == {
        "added_candidates", "first_admitted_id", "ranked_candidate_ids", "ranked_admitted",
    }, "invalid_final_bank_record_schema")
    added = data["added_candidates"]
    first = data["first_admitted_id"]
    ranks = data["ranked_admitted"]
    require(type(added) is int and 0 <= added <= 128 and (first is None and added == 0 or
            type(first) is int and first >= 0), "invalid_final_bank_admission_span")
    ids = data["ranked_candidate_ids"]
    require(isinstance(ids, list) and all(type(candidate) is int for candidate in ids)
            and ids == candidate_ids, "invalid_final_bank_rank_candidate_ids")
    expected = [first is not None and first <= candidate < first + added for candidate in ids]
    require(isinstance(ranks, list) and all(type(item) is bool for item in ranks)
            and ranks == expected, "invalid_final_bank_rank_attribution")
    return data


def archived_fixed_rows(originals):
    path = FIXED / "attempts.jsonl.xz"
    require(full.cmp.digest(path) == FIXED_SHA256, "fixed_time_archive_checksum_mismatch")
    seen = set()
    with lzma.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("lane") != "fixed_deadline" or row.get("preset") != "c128-s30":
                continue
            key = row["target"], row["seed"]
            require(key in originals and key not in seen and row["status"] == "success"
                    and row["archive_effort_match"] and row["archive_ranked_match"],
                    "invalid_fixed_time_reference")
            original = originals[key]
            require(row["ranked_sha256"] == original["observed_coordinate_payload_sha256"]
                    and row["proposals_completed"] == original["effort"]["mc_proposals_completed"]
                    and row["evaluations"] == original["effort"]["total_evaluations"],
                    "fixed_time_reference_parity_mismatch")
            seen.add(key)
    require(seen == originals.keys(), "incomplete_fixed_time_reference")


def measure(binary, case, original, policy, shard, seed, arm, order, first_pair, output):
    row = dict(schema="fd-final-snapshot-bank-v1", target=original["target"], seed=seed, arm=arm,
               shard=shard, order_in_pair=order, shard_first_pair=first_pair,
               shard_first_command=first_pair and order == 0, engine="fd-cuda", chains=128, steps=30,
               status="failure", reason=None, exit_code=None, wall_seconds=None, timeout_seconds=TIMEOUT,
               pose_count=0, direct_rmsd_by_rank=[], rank_heavy_coordinate_sha256=[], rank_candidate_ids=[],
               observed_coordinate_payload_sha256=None, pose_file_sha256=None,
               effort=None, configuration=None, historical_parity=None, final_bank=None,
               source_ranked_pose_sha256=original["observed_coordinate_payload_sha256"],
               source_effort=original["effort"], **policy)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        args = SimpleNamespace(ferrumdock=binary, chains=128, steps=30)
        argv, pose = AUDIT["command"](args, case, root, seed)
        if arm == "admit":
            argv.append(BANK_FLAG)
        stderr = root / "stderr"
        with stderr.open("wb") as stream:
            start = time.monotonic()
            try:
                proc = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=stream,
                                      timeout=TIMEOUT, check=False)
                row["exit_code"] = proc.returncode
                if proc.returncode:
                    row["reason"] = f"subprocess_exit_{proc.returncode}"
            except subprocess.TimeoutExpired:
                row.update(status="timeout", reason="timeout")
            except OSError:
                row["reason"] = "subprocess_launch_failed"
            finally:
                row["wall_seconds"] = time.monotonic() - start
        if row["exit_code"] == 0:
            try:
                manifest = json.loads(pose.with_name("manifest.json").read_text())
                row.update(AUDIT["execution"](manifest, 128, 30, seed))
                cfg = manifest["configuration"]
                require(cfg["rmsd_metric"] == "direct" and cfg["rmsd_cutoff_angstrom"] == 2,
                        "rmsd_selection_policy_mismatch")
                require(cfg["rng_policy"] == "pcg32-device-splitmix-v1", "rng_policy_mismatch")
                require(cfg.get("resident_mc_admit_final_current") is (True if arm == "admit" else None),
                        "final_bank_configuration_mismatch")
                row["configuration"]["resident_mc_admit_final_current"] = arm == "admit"
                for key in ("rmsd_metric", "rmsd_cutoff_angstrom", "rng_policy", "config_sha256"):
                    row["configuration"][key] = cfg[key]
                poses = full.cmp.parse_poses(pose)
                metrics = full.pose_metrics(poses, case)
                require(row["effort"]["num_modes_written"] == len(poses), "pose_count_mismatch")
                batches = manifest["cuda_execution"]["batches_executed"]
                require(type(batches) is int and batches >= 0, "invalid_cuda_batch_count")
                row["cuda_execution"]["batches_executed"] = batches
                candidate_ids = rank_ids(pose.with_name("scores.tsv"), len(poses))
                row["final_bank"] = final_bank(stderr, arm, candidate_ids)
                row["rank_candidate_ids"] = candidate_ids
                row.update(metrics)
                row["historical_parity"] = AUDIT["replay_parity"](original, row)
                row["rank_heavy_coordinate_sha256"] = [
                    prior.identity_hash(prior.encoded([atoms[serial][1] for serial in case[3]]))
                    for atoms, _ in poses
                ]
                retained = output / "poses.pdbqt"
                full.publish(retained, pose.read_bytes())
                row["pose_file_sha256"] = full.cmp.digest(retained)
                row["status"] = "success"
            except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
                row["reason"] = prior.error_label(exc)
    publish(output / "receipt.json", row)


def arm_order(shard, pair_index):
    first = (shard + pair_index) % len(ARMS)
    return ARMS[first:] + ARMS[:first]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "ferrumdock", "binary-seal", "out", "source-seal"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--shard", required=True, type=int, choices=range(24))
    args = parser.parse_args()
    os.umask(0o077)
    targets = (prior.STAGE / "targets.txt").read_text().split()
    require(len(targets) == len(set(targets)) == 24, "invalid_target_count")
    target = targets[args.shard]
    seeds = full.SEEDS
    require(args.ferrumdock.is_absolute() and args.ferrumdock.is_file()
            and os.access(args.ferrumdock, os.X_OK), "expected_absolute_ferrumdock_executable")
    digest = full.cmp.digest(args.ferrumdock)
    require(args.binary_seal.read_text().splitlines() == [f"{digest}  {args.ferrumdock}"],
            "ferrumdock_binary_seal_mismatch")
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get("SLURM_CPUS_PER_TASK") == "1",
            "expected_one_bound_host_cpu")
    gpu = assigned_gpu()
    require(gpu["name"] == "NVIDIA GeForce RTX 5070 Ti" and gpu["compute_capability"] == "12.0",
            "incorrect_gpu_model")
    target_data = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"][target]
    require(target_data["split"] == "dev", "expected_dev_target")
    files = target_data["files"]
    case = prior.checked_case(args.panel / "targets" / target, files)
    inputs = {path.name: files[path.name]["sha256"] for path in case[0].values()}
    originals, archive_digest = AUDIT["archived_attempts"](targets)
    archived_fixed_rows(originals)
    policy = dict(binary_sha256=digest, input_sha256=inputs, source_archive_sha256=archive_digest,
                  fixed_time_archive_sha256=FIXED_SHA256,
                  source_seal_sha256=full.cmp.digest(args.source_seal),
                  binary_seal_sha256=full.cmp.digest(args.binary_seal),
                  panel_manifest_sha256=full.cmp.digest(args.panel / "panel_v2_manifest.json"))
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    launch = dict(target=target, seeds=list(seeds), job=job, shard=args.shard,
                  allocated_logical_cpus=1, platform=platform.platform(), python=platform.python_version(),
                  gpu={key: gpu[key] for key in ("name", "driver", "compute_capability", "memory_mib", "binding_method")},
                  **policy)
    publish(args.out / "environment" / f"{job}_{args.shard}.json", launch)
    for index, seed in enumerate(seeds):
        original = originals[target, seed]
        require(original["input_sha256"] == inputs, "archived_input_mismatch")
        for order, arm in enumerate(arm_order(args.shard, index)):
            output = args.out / target / str(seed) / arm
            output.mkdir(parents=True, exist_ok=False)
            measure(args.ferrumdock, case, original, policy, args.shard, seed, arm, order, index == 0, output)


if __name__ == "__main__":
    main()
