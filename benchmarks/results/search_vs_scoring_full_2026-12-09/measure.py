"""Re-run one #146 high-effort dev shard and probe retained poses with the #150 objective."""

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
import lzma
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("sentinel_measure", HERE.parent / "search_vs_scoring_diagnostic_2026-12-09/measure.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
cmp = prior.cmp
require = prior.require
SEEDS = range(42, 52)
ENGINES = ("vina", "fd-cpu", "fd-cuda")


def publish(path, data):
    """Publish whole private artifacts, and verify identical bytes on replay after interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            require(path.read_bytes() == data, "conflicting_existing_artifact")


def archive_rows(target, engine):
    lane = "cuda" if engine == "fd-cuda" else "cpu"
    archive = prior.STAGE / f"measure-{lane}/runs.jsonl.xz"
    with lzma.open(archive, "rt") as stream:
        selected = [row for line in stream if (row := json.loads(line))["target"] == target
                    and row["engine"] == engine and row["preset"] == "high"]
    require(sorted(row["seed"] for row in selected) == list(SEEDS), "invalid_original_shard")
    return {row["seed"]: row for row in selected}


def pose_path(args, seed):
    return args.private_root / "poses" / args.target / args.engine / f"{seed}.pdbqt"


def receipt_path(args, stage, seed):
    if stage == "crystal":
        return args.private_root / stage / f"{args.target}.json"
    return args.private_root / stage / args.target / args.engine / f"{seed}.json"


def pose_metrics(poses, case):
    _, _, template, heavy, reference = case
    require(0 < len(poses) <= 9, "invalid_pose_count")
    for atoms, _ in poses:
        prior.validate_atoms(atoms, template)
    digest = prior.identity_hash(prior.encoded([[atoms[i][1] for i in heavy] for atoms, _ in poses]))
    all_ids = sorted(template)
    all_digest = prior.identity_hash(prior.encoded([
        [[i, *atoms[i][0], *atoms[i][1]] for i in all_ids] for atoms, _ in poses]))
    direct = [prior.rmsd(atoms, heavy, reference) for atoms, _ in poses]
    return dict(observed_coordinate_payload_sha256=digest, full_atom_payload_sha256=all_digest,
                full_atom_identity_verified=True, retained_atom_count=len(template),
                retained_hydrogen_count=len(template)-len(heavy), pose_count=len(poses),
                direct_rmsd_by_rank=direct, top1_direct=direct[0], top9_direct=min(direct))


def fd_native(directory, engine, seed, poses):
    manifest = json.loads((directory / "manifest.json").read_text())
    config = manifest["configuration"]
    backend = engine.split("-")[1]
    expected = dict(backend=backend, search_execution="resident-mc" if backend == "cuda" else "host-mc",
                    seed=seed, exhaustiveness=16, mc_steps_per_chain=15, local_max_evaluations=128,
                    optimizer="opt00", num_modes=9, search_strategy="mc-chains@1")
    if backend == "cpu":
        expected["cpu_threads"] = 1
    else:
        expected.update(cuda_mapping="warp-per-chain", cuda_kernels="rust")
    for key, value in expected.items():
        require(config[key] == value, "fd_configuration_mismatch")
    with (directory / "scores.tsv").open() as stream:
        scores = list(csv.DictReader(stream, delimiter="\t"))
    require([int(row["rank"]) for row in scores] == list(range(1, len(poses)+1)), "rank_count_mismatch")
    native = [float(row["reported_score"]) for row in scores]
    require(all(math.isfinite(x) and abs(x - pose[1]) <= 0.000501
                for x, pose in zip(native, poses)), "fd_score_header_mismatch")
    cuda = manifest.get("cuda_execution") or {}
    return native, dict(configuration=expected, effort=manifest["effort"],
                        cuda_execution={k: cuda[k] for k in ("ptx_sha256", "compute_capability",
                                        "driver_version", "device_name") if k in cuda},
                        native_score_source="scores.tsv/reported_score")


def dock(args, case, policy, original, row, directory):
    exe = args.vina if args.engine == "vina" else args.ferrumdock
    digest = cmp.digest(exe)
    row.update(binary_sha256=digest, original_binary_sha256=original["tools"][args.engine]["sha256"],
               input_sha256=policy["inputs"])
    require(row["input_sha256"] == original["inputs"], "original_input_mismatch")
    if args.engine == "vina":
        require(row["binary_sha256"] == row["original_binary_sha256"]
                and prior.run_stage1.vina_127(prior.run([exe, "--version"]).encode()), "vina_binary_mismatch")
    if args.engine == "fd-cuda":
        binding = os.getenv("CUDA_VISIBLE_DEVICES", "")
        require(bool(binding) and binding != "-1" and "," not in binding, "expected_one_assigned_gpu")
    argv, pose = prior.run_stage1.command(args.engine, exe, case[0], case[1], directory, row["seed"], "high")
    substitutions = {str(exe): args.engine, **{str(p): p.name for p in case[0].values()}}
    row["argv"] = [substitutions.get(str(v), str(v).replace(str(directory), "{scratch}")) for v in argv]
    started = time.monotonic()
    try:
        prior.run(argv, row["timeout_seconds"])
    finally:
        row["wall_seconds"] = time.monotonic() - started
    poses = cmp.parse_poses(pose)
    metrics = pose_metrics(poses, case)
    if args.engine == "vina":
        native = [score for _, score in poses]
        require(all(x is not None and math.isfinite(x) for x in native), "missing_vina_native_score")
        extra = dict(version="1.2.7", configuration={"exhaustiveness": 8, "cpu": 1, "num_modes": 9},
                     native_score_source="PDBQT/REMARK VINA RESULT")
    else:
        native, extra = fd_native(pose.parent, args.engine, row["seed"], poses)
    if metrics["observed_coordinate_payload_sha256"] == row["archived_coordinate_payload_sha256"]:
        require(len(original["direct_rmsd_by_rank"]) == len(poses) and all(abs(a-b) < 1e-10 for a,b in
                zip(original["direct_rmsd_by_rank"], metrics["direct_rmsd_by_rank"])), "archive_rmsd_mismatch")
    retained = pose_path(args, row["seed"])
    publish(retained, pose.read_bytes())
    row.update(**metrics, **extra, native_reported_score_by_rank=native,
               native_top1_reported_score=native[0], pose_file_sha256=cmp.digest(retained), status="success")


def new_dock(original):
    return dict(archived_success=original["success"], archived_native_top1_reported_score=None,
                archived_coordinate_payload_sha256=original["pose_verification"]["coordinate_payload_sha256"],
                timeout_seconds=original["timeout_seconds"], pose_file_sha256=None,
                observed_coordinate_payload_sha256=None, full_atom_identity_verified=False,
                pose_count=0, direct_rmsd_by_rank=[], top1_direct=None, top9_direct=None,
                native_top1_reported_score=None, native_reported_score_by_rank=[])


def probe(args, case, policy, row, directory):
    previous = json.loads(receipt_path(args, "dock", row["seed"]).read_text())
    require(all(previous[k] == row[k] for k in ("target", "engine", "preset", "seed")), "wrong_dock_key")
    row.update(objective_sha256=prior.identity_hash(prior.encoded(policy)), ranks=[],
               pose_file_sha256=previous["pose_file_sha256"])
    if previous["status"] != "success":
        row.update(status="no_pose", reason=previous.get("reason"))
        return
    path = pose_path(args, row["seed"])
    require(cmp.digest(path) == row["pose_file_sha256"], "retained_pose_digest_mismatch")
    poses = cmp.parse_poses(path)
    require(all(previous[k] == v for k,v in pose_metrics(poses, case).items()), "retained_pose_mismatch")
    for rank, (atoms, _) in enumerate(poses, 1):
        row["ranks"].append(prior.measure(args.ferrumdock, case, atoms, directory / f"rank-{rank}", rank))
        if previous["top1_direct"] <= 2.0:
            break
    row["status"] = "measured"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dock", "probe", "crystal"))
    p.add_argument("--target", required=True)
    p.add_argument("--engine", choices=ENGINES)
    p.add_argument("--seed", type=int, choices=SEEDS, action="append")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--private-root", required=True, type=Path)
    p.add_argument("--ferrumdock", required=True, type=Path)
    p.add_argument("--vina", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    targets = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"]
    if targets.get(args.target, {}).get("split") != "dev":
        p.error("registered development target required")
    if args.stage != "crystal" and not args.engine:
        p.error("dock and probe require --engine")
    if args.stage == "dock" and args.engine == "vina" and not args.vina:
        p.error("Vina docking requires --vina")
    seeds = [None] if args.stage == "crystal" else (args.seed or SEEDS)
    require(len(set(seeds)) == len(seeds), "duplicate_seed")
    originals = archive_rows(args.target, args.engine) if args.stage == "dock" else {}
    case = prior.checked_case(args.data_dir / "targets" / args.target, targets[args.target]["files"])
    policy = dict(scoring="vina", backend="cpu", precision="fp64", mode="direct", optimizer="opt00",
                  objective="search_objective", local_evals=prior.BUDGET, binary_sha256=cmp.digest(args.ferrumdock),
                  inputs={p.name: cmp.digest(p) for p in case[0].values()})
    for seed in seeds:
        dest = receipt_path(args, args.stage, seed)
        require(not dest.exists(), "receipt_already_exists")
        row = dict(type=args.stage, target=args.target, status="failure", reason=None)
        if seed is not None:
            row.update(engine=args.engine, preset="high", seed=seed)
        if args.stage == "dock":
            row.update(new_dock(originals[seed]))
        with tempfile.TemporaryDirectory() as scratch:
            try:
                if args.stage == "dock":
                    dock(args, case, policy, originals[seed], row, Path(scratch))
                elif args.stage == "probe":
                    probe(args, case, policy, row, Path(scratch))
                else:
                    measurement = prior.measure(args.ferrumdock, case, case[2], Path(scratch)/"crystal", 0)
                    row.update(status="measured", objective_sha256=prior.identity_hash(prior.encoded(policy)),
                               policy=policy, measurement=measurement)
            except subprocess.TimeoutExpired:
                row.update(status="timeout", reason="timeout")
            except (OSError, KeyError, ValueError, TypeError) as exc:
                row["reason"] = prior.error_label(exc)
        publish(dest, (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
