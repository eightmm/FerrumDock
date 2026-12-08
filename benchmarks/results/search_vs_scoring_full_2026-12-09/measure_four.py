"""Measure the matched four-chain #146 FerrumDock arms using the full diagnostic's pose protocol."""

import argparse
import csv
import json
import lzma
import math
import os
from pathlib import Path
import subprocess
import tempfile

import measure as full

prior = full.prior
require = full.require


def low_rows(target, engine):
    lane = engine.split("-")[1]
    with lzma.open(prior.STAGE / f"measure-{lane}/runs.jsonl.xz", "rt") as source:
        rows = [row for line in source if (row := json.loads(line))["target"] == target
                and row["engine"] == engine and row["preset"] == "low"]
    require(sorted(row["seed"] for row in rows) == list(full.SEEDS), "invalid_original_shard")
    return {row["seed"]: row for row in rows}


def validate_config(config, engine, seed):
    backend = engine.split("-")[1]
    expected = dict(backend=backend, seed=seed, exhaustiveness=4, mc_steps_per_chain=15,
                    local_max_evaluations=128, num_modes=9, optimizer="opt00", search_strategy="mc-chains@1")
    if backend == "cpu":
        expected.update(search_execution="host-mc", cpu_threads=1)
    else:
        expected.update(search_execution="resident-mc", cuda_mapping="warp-per-chain", cuda_kernels="rust")
    require(all(config.get(k) == value for k, value in expected.items()), "fd_configuration_mismatch")
    return expected


def native_scores(scores_path, poses):
    with scores_path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    require([int(r["rank"]) for r in rows] == list(range(1, len(poses) + 1)), "rank_count_mismatch")
    scores = [float(r["reported_score"]) for r in rows]
    require(all(math.isfinite(score) and abs(score - header) <= 0.000501
                for score, (_, header) in zip(scores, poses)), "fd_score_header_mismatch")
    return scores


def dock(args, case, policy, original, row, scratch):
    row.update(binary_sha256=policy["binary_sha256"], original_binary_sha256=original["tools"][args.engine]["sha256"],
               input_sha256=policy["inputs"])
    require(row["input_sha256"] == original["inputs"], "original_input_mismatch")
    if args.engine == "fd-cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        require(bool(visible) and visible != "-1" and "," not in visible, "expected_one_assigned_gpu")
    run = dict(engine=args.engine, seed=row["seed"], preset="low")
    try:
        prior.run_stage1.measure(run, str(args.ferrumdock), case, scratch, original["timeout_seconds"])
    finally:
        if "argv" in run:
            substitutions = {str(p): p.name for p in case[0].values()}
            substitutions[str(args.ferrumdock)] = args.engine
            row["argv"] = [substitutions.get(v, v) for v in run["argv"]]
        if "wall_seconds" in run:
            row["wall_seconds"] = run["wall_seconds"]

    config = validate_config(run["configuration"], args.engine, row["seed"])
    pose = scratch / "dock/poses.pdbqt"
    poses = full.cmp.parse_poses(pose)
    metrics = full.pose_metrics(poses, case)
    scores = native_scores(pose.with_name("scores.tsv"), poses)
    if metrics["observed_coordinate_payload_sha256"] == row["archived_coordinate_payload_sha256"]:
        require(len(original["direct_rmsd_by_rank"]) == len(poses) and all(
            abs(a-b) < 1e-10 for a,b in zip(original["direct_rmsd_by_rank"], metrics["direct_rmsd_by_rank"])
        ), "archive_rmsd_mismatch")
    dest = full.pose_path(args, row["seed"])
    full.publish(dest, pose.read_bytes())
    cuda = run.get("cuda_execution") or {}
    row.update(**metrics, native_reported_score_by_rank=scores, native_top1_reported_score=scores[0],
               native_score_source="scores.tsv/reported_score", pose_file_sha256=full.cmp.digest(dest),
               configuration=config, effort=run["effort"], cuda_execution={k: cuda[k] for k in
               ("ptx_sha256", "compute_capability", "driver_version", "device_name") if k in cuda}, status="success")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dock", "probe"))
    parser.add_argument("--target", required=True)
    parser.add_argument("--engine", choices=("fd-cpu", "fd-cuda"), required=True)
    parser.add_argument("--seed", type=int, choices=full.SEEDS, action="append")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--ferrumdock", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    targets = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"]
    if targets.get(args.target, {}).get("split") != "dev":
        parser.error("registered development target required")
    seeds = args.seed or full.SEEDS
    require(len(seeds) == len(set(seeds)), "duplicate_seed")
    case = prior.checked_case(args.data_dir / "targets" / args.target, targets[args.target]["files"])
    policy = dict(scoring="vina", backend="cpu", precision="fp64", mode="direct", optimizer="opt00",
                  objective="search_objective", local_evals=prior.BUDGET, binary_sha256=full.cmp.digest(args.ferrumdock),
                  inputs={p.name: full.cmp.digest(p) for p in case[0].values()})
    originals = low_rows(args.target, args.engine) if args.stage == "dock" else {}
    for seed in seeds:
        dest = full.receipt_path(args, args.stage, seed)
        require(not dest.exists(), "receipt_already_exists")
        row = dict(type=args.stage, engine=args.engine, target=args.target, seed=seed, preset="low",
                   status="failure", reason=None)
        with tempfile.TemporaryDirectory() as scratch:
            try:
                if args.stage == "dock":
                    row.update(full.new_dock(originals[seed]))
                    dock(args, case, policy, originals[seed], row, Path(scratch))
                else:
                    full.probe(args, case, policy, row, Path(scratch))
            except subprocess.TimeoutExpired:
                row.update(status="timeout", reason="timeout")
            except (OSError, KeyError, ValueError, TypeError) as exc:
                row["reason"] = prior.error_label(exc)
        full.publish(dest, (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
