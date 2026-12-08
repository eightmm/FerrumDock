"""Validate frozen ranked PDBQTs and obtain within-attempt, direct Vina opt00 candidate energies."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "search_vs_scoring_full_2026-12-09"
sys.path.insert(0, str(FULL))
import measure as full

prior = full.prior
require = full.require
REVISION = "e1854f4a6d9ddb5cd04c962f205b298aba2012f7"
RECOVERY_KEYS = {"1hsg": (43,), "1hpx": (43, 44, 47, 50, 51)}
BASE_ARMS = {"vina-e8": ("vina", "high", None, None)}
for backend in ("cpu", "cuda"):
    for n, preset in ((4, "low"), (16, "high")):
        BASE_ARMS[f"fd-{backend}-c{n}"] = (f"fd-{backend}", preset, n, 15)
SWEEP_ARMS = {f"c{n}-s{steps}": ("fd-cuda", f"c{n}-s{steps}", n, steps)
              for n, steps in ((32, 15), (64, 15), (128, 15), (128, 30))}


def arm_fields(source, arm):
    arms = SWEEP_ARMS if source == "152" else BASE_ARMS
    require(arm in arms and (source != "recovery" or arm == "vina-e8"), "invalid_source_or_arm")
    return arms[arm]


def evidence_directory(args, preset, seed):
    if args.source == "152":
        return args.source_root / args.arm
    if args.source == "recovery":
        retry = (args.target, seed) == ("1hpx", 44)
        return args.source_root / ("raw-vina-retry" if retry else "raw-vina-recovery")
    return args.source_root / ("raw-four" if preset == "low" else "raw")


def read(path):
    return json.loads(path.read_bytes())


def build(path):
    receipt = read(path)
    require(receipt["runtime_revision"] == REVISION, "different_scoring_source")
    return receipt["ferrumdock_sha256"]


def policy_sha(inputs, binary):
    policy = dict(scoring="vina", backend="cpu", precision="fp64", mode="direct", optimizer="opt00",
                  objective="search_objective", local_evals=128, binary_sha256=binary, inputs=inputs)
    return prior.identity_hash(prior.encoded(policy))


def validate_rank(rank, number, frozen_rmsd):
    require(rank["rank"] == number and abs(rank["direct_rmsd"] - frozen_rmsd) <= 1e-10,
            "probe_frozen_rank_mismatch")
    require(math.isfinite(rank["minimized_direct_rmsd"]) and rank["minimized_direct_rmsd"] >= 0
            and type(rank["feasible"]) is bool and rank["termination"] in
            ("maximum-evaluations", "gradient-converged", "best-state-not-converged",
             "maximum-iterations", "line-search-failed"), "invalid_minimum")
    require(0 < rank["local_joint_evaluations"] <= 128, "invalid_minimization_budget")
    for scores in (rank["initial_score"], rank["final_score"]):
        require(math.isfinite(scores["intermolecular"]) and all(math.isfinite(v) for v in scores.values()),
                "invalid_interaction_energy")


def obtain_ranks(args, case, poses, rmsds, known, row, source_binary, current_binary):
    n = len(poses)
    require(len(known) <= n, "too_many_probe_ranks")
    for number, rank in enumerate(known, 1):
        validate_rank(rank, number, rmsds[number - 1])
    if len(known) == n:
        row.update(ranks=known, reused_ranks=list(range(1, n+1)), scoring_binary_sha256=source_binary)
        return
    # Never combine energies from different builds in a single candidate ordering.
    row.update(scoring_binary_sha256=current_binary)
    with tempfile.TemporaryDirectory() as tmp:
        for number, (atoms, _) in enumerate(poses, 1):
            measured = prior.measure(args.ferrumdock, case, atoms, Path(tmp)/f"rank-{number}", number)
            validate_rank(measured, number, rmsds[number - 1])
            if number <= len(known):
                previous = known[number - 1]["final_score"]["intermolecular"]
                delta = abs(previous - measured["final_score"]["intermolecular"])
                require(delta <= 1e-8, "overlap_intermolecular_energy_mismatch")
                row["overlap_abs_delta_kcal_mol"].append(delta)
            row["ranks"].append(measured)
            row["remeasured_ranks"].append(number)


def measure_attempt(args, case, inputs, source_binary, current_binary, seed):
    engine, preset, chains, steps = arm_fields(args.source, args.arm)
    root = evidence_directory(args, preset, seed)
    sub = Path(args.target) / engine
    dock_path = root / "dock" / sub / f"{seed}.json"
    probe_path = root / "probe" / sub / f"{seed}.json"
    pose_path = root / "poses" / sub / f"{seed}.pdbqt"
    dock, probe = read(dock_path), read(probe_path)
    key = dict(target=args.target, engine=engine, preset=preset, seed=seed)
    for receipt, kind in ((dock,"dock"),(probe,"probe")):
        require(receipt["type"] == kind and all(receipt[k] == v for k,v in key.items()), "wrong_receipt_key")
    require(dock["input_sha256"] == inputs, "different_prepared_input")
    old_objective = policy_sha(inputs, source_binary)
    require(probe["objective_sha256"] == old_objective, "source_probe_objective_mismatch")
    row = dict(**key, source=args.source, arm=args.arm, chains=chains, steps=steps,
               source_dock_status=dock["status"], source_probe_status=probe["status"],
               dock_receipt_sha256=full.cmp.digest(dock_path), probe_receipt_sha256=full.cmp.digest(probe_path),
               pose_file_sha256=dock["pose_file_sha256"], pose_count=dock["pose_count"],
               observed_coordinate_payload_sha256=dock["observed_coordinate_payload_sha256"],
               full_atom_payload_sha256=dock.get("full_atom_payload_sha256"), ranks=[],
               reused_ranks=[], remeasured_ranks=[], overlap_abs_delta_kcal_mol=[],
               objective_sha256=None, scoring_binary_sha256=None)
    if args.source == "recovery":
        primary = args.source_root / "raw/dock" / sub / f"{seed}.json"
        require(read(primary)["status"] == "timeout" and dock["primary_dock_sha256"] == full.cmp.digest(primary)
                and probe["primary_dock_sha256"] == dock["primary_dock_sha256"]
                and dock["archived_coordinate_payload_sha256"] == dock["observed_coordinate_payload_sha256"]
                and dock["status"] == "success", "unverified_supplemental_pose")
    if dock["status"] != "success":
        require(dock["status"] in ("failure", "timeout") and probe["status"] == "no_pose"
                and not pose_path.exists() and row["pose_count"] == 0 and row["pose_file_sha256"] is None,
                "inconsistent_absent_pose")
        return dict(row, status="no_pose")
    require(full.cmp.digest(pose_path) == row["pose_file_sha256"] == probe["pose_file_sha256"],
            "pose_file_digest_mismatch")
    poses = full.cmp.parse_poses(pose_path)
    metrics = full.pose_metrics(poses, case)
    require(all(dock[k] == value for k,value in metrics.items()), "frozen_pose_identity_mismatch")
    known = probe["ranks"]
    expected = 0 if args.source == "152" and dock["top1_direct"] <= 2 else (
        1 if dock["top1_direct"] <= 2 else len(poses))
    require(len(known) == expected and probe["status"] == ("measured" if expected else "top1_hit"),
            "source_probe_coverage_mismatch")
    row.update(full_atom_identity_verified=True, retained_hydrogen_count=metrics["retained_hydrogen_count"],
               retained_atom_count=metrics["retained_atom_count"], direct_rmsd_by_rank=metrics["direct_rmsd_by_rank"])
    try:
        obtain_ranks(args, case, poses, metrics["direct_rmsd_by_rank"], known, row, source_binary, current_binary)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(row, status="failure", reason=type(exc).__name__)
    row.update(objective_sha256=policy_sha(inputs, row["scoring_binary_sha256"]), status="measured")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=("151", "152", "recovery"))
    parser.add_argument("--target", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, choices=full.SEEDS, action="append")
    for name in ("source-root", "data-dir", "ferrumdock", "build-receipt", "private-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    arm_fields(args.source, args.arm)
    require(not args.private_root.resolve().is_relative_to(args.source_root.resolve()), "output_inside_source")
    targets = read(prior.BENCH / "panel_v1/manifest.json")["targets"]
    require(targets.get(args.target, {}).get("split") == "dev", "registered_dev_target_required")
    allowed = RECOVERY_KEYS.get(args.target, ()) if args.source == "recovery" else full.SEEDS
    seeds = args.seed or allowed
    require(bool(seeds) and len(seeds) == len(set(seeds)) and set(seeds) <= set(allowed), "invalid_seed_set")
    case = prior.checked_case(args.data_dir / "targets" / args.target, targets[args.target]["files"])
    inputs = {p.name: full.cmp.digest(p) for p in case[0].values()}
    source_binary = build(args.source_root / "build/environment.json")
    current_binary = build(args.build_receipt)
    require(current_binary == full.cmp.digest(args.ferrumdock), "score_binary_digest_mismatch")
    for seed in seeds:
        dest = args.private_root / args.source / args.arm / args.target / f"{seed}.json"
        require(not dest.exists(), "receipt_already_exists")
        row = measure_attempt(args, case, inputs, source_binary, current_binary, seed)
        full.publish(dest, (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
