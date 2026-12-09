#!/usr/bin/env python3
"""Run the CUDA direct FerrumScore S0 arm on the frozen development panel."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(HERE.parent / "candidate_diversity_audit_2026-12-09" / "measure.py"))
from assigned_gpu import assigned_gpu

full = AUDIT["full"]
prior = AUDIT["prior"]
require = AUDIT["require"]
TIMEOUT = 150
GPU = "NVIDIA GeForce RTX 5070 Ti"
PTX = "6848831bd0997ba315d9e66baedcc7e4654c9c6bf4d42a6e388c73d96d6f03f5"
PROFILE = "ferrum-s0-eff-ff-2.2-v1"
BUDGET = dict(chains=128, mc_steps=30, local_evals=128, num_modes=9)
ARTIFACTS = {"poses.pdbqt", "poses.sdf", "scores.tsv"}
EFFORT_FIELDS = ("initialized_chains", "proposals_attempted", "joint_evaluations", "replay_evaluations")


def write_json(path, data):
    full.publish(path, (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode())


def command(binary, inputs, output, seed):
    return [str(binary), "dock", "--backend", "cuda", "--scoring", "ferrum-s0",
            "--search-strategy", "mc", "--optimizer", "opt00", "--device-ordinal", "0",
            "--receptor", str(inputs["receptor_manifest"]), "--ligand", str(inputs["ligand_manifest"]),
            "--box-json", str(inputs["box"]), "--seed", str(seed), "--exhaustiveness", str(BUDGET["chains"]),
            "--mc-steps", str(BUDGET["mc_steps"]), "--local-evals", str(BUDGET["local_evals"]),
            "--num-modes", str(BUDGET["num_modes"]), "--out-dir", str(output)]


def validate_manifest(manifest, box, seed):
    identity = dict(schema_version="fd-ferrum-s0-dock-v1", scoring="ferrum-s0", profile_id=PROFILE,
                    energy_unit="kcal/mol", score_direction="lower_is_better", rank_by="search_objective",
                    backend="cuda", execution="host-mc", mode="direct", optimizer="opt00", precision="fp32",
                    ptx_sha256=PTX, device_name=GPU, device_ordinal=0, seed=seed, **BUDGET)
    require(all(manifest[key] == expected for key, expected in identity.items()), "s0_configuration_mismatch")
    for field in ("center", "size"):
        require(manifest[f"box_{field}"] == box[field], "s0_search_box_mismatch")
    for field in ("receptor_prepared_digest", "ligand_prepared_digest"):
        require(re.fullmatch(r"[0-9a-f]{64}", manifest[field]), "invalid_prepared_molecule_digest")
    effort = {key: manifest[key] for key in EFFORT_FIELDS}
    require(all(type(value) is int and value >= 0 for value in effort.values()), "invalid_s0_effort")
    chains, steps, local = (BUDGET[key] for key in ("chains", "mc_steps", "local_evals"))
    require(effort["initialized_chains"] <= chains and effort["proposals_attempted"] <= chains * steps,
            "s0_proposal_budget_exceeded")
    # Default random starts allow one initialization plus up to four retries per chain.
    solve_limit = effort["proposals_attempted"] + chains * 5
    require(effort["joint_evaluations"] <= solve_limit * local
            and effort["replay_evaluations"] <= solve_limit, "s0_evaluation_budget_exceeded")
    require(math.isfinite(manifest["search_seconds"]) and manifest["search_seconds"] >= 0, "invalid_s0_search_time")
    return identity, effort


def read_artifacts(directory, manifest):
    records = {row["name"]: row for row in manifest["artifacts"]}
    require(set(records) == ARTIFACTS and len(manifest["artifacts"]) == len(ARTIFACTS), "invalid_s0_artifact_names")
    contents = {name: (directory / name).read_bytes() for name in ARTIFACTS}
    for name, content in contents.items():
        record = records[name]
        require(len(content) == record["bytes"] and hashlib.sha256(content).hexdigest() == record["sha256"],
                "s0_artifact_digest_mismatch")
    return contents, {name: row["sha256"] for name, row in records.items()}


def read_rank_scores(path, count):
    fields = ("rank", "candidate_id", "chain_id", "proposal_index", "physical_kcal_mol",
              "box_penalty", "search_objective")
    with path.open() as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        require(tuple(reader.fieldnames or ()) == fields, "s0_score_columns_mismatch")
        rows = [{key: (int if key in fields[:4] else float)(value)
                 for key, value in row.items()} for row in reader]
    require([row["rank"] for row in rows] == list(range(1, count + 1)), "s0_score_ranks_mismatch")
    require(len({row["candidate_id"] for row in rows}) == len(rows), "duplicate_s0_candidate_id")
    for row in rows:
        require(row["candidate_id"] >= 0 and 0 <= row["chain_id"] < BUDGET["chains"]
                and 0 <= row["proposal_index"] <= BUDGET["mc_steps"], "invalid_s0_candidate_identity")
        require(all(math.isfinite(row[key]) for key in fields[4:]), "nonfinite_s0_rank_score")
        require(math.isclose(row["physical_kcal_mol"] + row["box_penalty"], row["search_objective"],
                             abs_tol=5e-10, rel_tol=1e-10), "invalid_s0_objective_sum")
    return rows


def fail_reason(path, code):
    with path.open("rb") as stream:
        text = stream.read(16_384).lower()
    for fragment, stage, cause in (
        (b"unsupported prepared element or metal", "chemistry", "unsupported_prepared_element_or_metal"),
        (b"requires receptor/ligand roles and authoritative ligand graph", "chemistry", "invalid_prepared_chemistry"),
        (b"exceeds opt00 dof limit", "setup", "opt00_dof_limit"),
        (b"no feasible s0 candidate", "search", "no_feasible_candidate"),
        (b"cuda backend initialization failed", "cuda", "cuda_initialization_failed"),
        (b"native cuda s0 local optimization failed", "cuda", "cuda_local_optimization_failed"),
        (b"out of memory", "cuda", "out_of_memory"),
    ):
        if fragment in text:
            return stage, cause
    return "subprocess", f"subprocess_exit_{code}"


def measure(binary, case, target, seed, policy, output, first_command):
    row = dict(schema="fd-ferrum-s0-panel-attempt-v1", arm="s0_cuda_host_mc", target=target, seed=seed,
               status="failure", reason=None, failure_stage=None, exit_code=None, first_command=first_command,
               wall_seconds=None, timeout_seconds=TIMEOUT, search_seconds=None, pose_count=0,
               direct_rmsd_by_rank=[], rank_heavy_coordinate_sha256=[], observed_coordinate_payload_sha256=None,
               full_atom_payload_sha256=None, full_atom_identity_verified=False, top1_direct=None, top9_direct=None,
               pose_file_sha256=None, manifest_sha256=None, artifact_sha256=None, effort=None, configuration=None,
               **policy)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        result_dir = scratch / "dock"
        stderr = scratch / "stderr"
        with stderr.open("wb") as stream:
            start = time.monotonic()
            try:
                result = subprocess.run(command(binary, case[0], result_dir, seed),
                                        stdout=subprocess.DEVNULL, stderr=stream, timeout=TIMEOUT, check=False)
                row["exit_code"] = result.returncode
            except subprocess.TimeoutExpired:
                row.update(status="timeout", failure_stage="subprocess", reason="timeout")
            except OSError:
                row.update(failure_stage="launch", reason="subprocess_launch_failed")
            finally:
                row["wall_seconds"] = time.monotonic() - start
        if row["exit_code"]:
            row["failure_stage"], row["reason"] = fail_reason(stderr, row["exit_code"])
        stage = "manifest"
        try:
            path = result_dir / "manifest.json"
            if row["exit_code"] == 0 or path.is_file():
                raw = path.read_bytes()
                manifest = json.loads(raw)
                configuration, effort = validate_manifest(manifest, case[1], seed)
                row.update(configuration=configuration, effort=effort, search_seconds=manifest["search_seconds"],
                           stop_reason=manifest["stop_reason"], manifest_sha256=hashlib.sha256(raw).hexdigest())
                full.publish(output / "manifest.json", raw)
                stage = "artifact"
                contents, digests = read_artifacts(result_dir, manifest)
                for name, content in contents.items():
                    full.publish(output / name, content)
                row.update(artifact_sha256=digests, pose_file_sha256=digests["poses.pdbqt"])
                if row["exit_code"] == 0:
                    stage = "pose"
                    poses = full.cmp.parse_poses(result_dir / "poses.pdbqt")
                    metrics = full.pose_metrics(poses, case)
                    ranks = read_rank_scores(result_dir / "scores.tsv", len(poses))
                    row.update(metrics, native_rank_scores=ranks, rank_heavy_coordinate_sha256=[
                        prior.identity_hash(prior.encoded([atoms[serial][1] for serial in case[3]]))
                        for atoms, _ in poses
                    ])
                    row["status"] = "success"
        except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
            if row["reason"] is None:
                row.update(failure_stage=stage, reason=prior.error_label(exc))
    write_json(output / "receipt.json", row)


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
    binary = args.ferrumdock
    require(binary.is_absolute() and binary.is_file() and os.access(binary, os.X_OK), "invalid_ferrumdock_executable")
    digest = full.cmp.digest(binary)
    require(args.binary_seal.read_text().splitlines() == [f"{digest}  {binary}"], "binary_seal_mismatch")
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get("SLURM_CPUS_PER_TASK") == "1",
            "expected_one_bound_host_cpu")
    gpu = assigned_gpu()
    require(gpu["name"] == GPU and gpu["compute_capability"] == "12.0", "unexpected_gpu_class")
    panel_v1 = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())
    target_data = panel_v1["targets"][target]
    require(target_data["split"] == "dev", "expected_dev_target")
    case = prior.checked_case(args.panel / "targets" / target, target_data["files"])
    inputs = {path.name: target_data["files"][path.name]["sha256"] for path in case[0].values()}
    archived, archived_digest = AUDIT["archived_attempts"](targets)
    require(all(archived[target, seed]["input_sha256"] == inputs for seed in full.SEEDS), "archived_input_mismatch")
    policy = dict(binary_sha256=digest, input_sha256=inputs, source_archive_sha256=archived_digest,
                  source_seal_sha256=full.cmp.digest(args.source_seal),
                  binary_seal_sha256=full.cmp.digest(args.binary_seal),
                  panel_manifest_sha256=full.cmp.digest(args.panel / "panel_v2_manifest.json"))
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    cpu_models = sorted({line.partition(":")[2].strip()
                         for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")})
    env = dict(stage="s0_cuda_host_mc", target=target, seeds=list(full.SEEDS), job=job, shard=args.shard,
               allocated_logical_cpus=1, cpu_models=cpu_models, platform=platform.platform(),
               python=platform.python_version(),
               gpu={key: gpu[key] for key in ("name", "driver", "compute_capability", "memory_mib", "binding_method")},
               **policy)
    write_json(args.out / "environment" / f"{job}_{args.shard}.json", env)
    for index, seed in enumerate(full.SEEDS):
        output = args.out / target / str(seed)
        output.mkdir(parents=True, exist_ok=False)
        measure(binary, case, target, seed, policy, output, index == 0)


if __name__ == "__main__":
    main()
