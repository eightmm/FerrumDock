"""Collect one scalar Slurm environment file for each measured search budget."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / "external_comparator_2026-12-08"
PANEL_V2_SHA256 = "ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950"
spec = spec_from_file_location("full_environment", HERE.parent /
                              "search_vs_scoring_full_2026-12-09/collect_environment.py")
full = module_from_spec(spec)
spec.loader.exec_module(full)


def accounting(job_ids, original_node):
    lines = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", ",".join(job_ids),
         "-o", "JobID,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList%100"], text=True, timeout=30
    ).splitlines()
    rows = {}
    for line in lines:
        key, state, code, seconds, cpus, resources, node = line.split("|")
        if state not in {"COMPLETED", "FAILED"} or int(cpus) != 1 or node != original_node or key in rows:
            raise ValueError(f"{key}: unexpected terminal accounting")
        allocation = dict(value.split("=", 1) for value in resources.split(","))
        rows[key] = dict(job_id=key, state=state, exit_code=code, elapsed_seconds=int(seconds),
                         allocated_cpus=int(cpus), allocated_gpus=int(allocation.get("gres/gpu", 0)),
                         allocated_memory=allocation["mem"])
    return rows


def array_records(private, account, jobs, build_sha256, stage, steps, chains, targets):
    dock = stage == "dock"
    count = len(targets) * (2 if dock else 1)
    identifiers = [key for key in account if key.partition("_")[0] in jobs and "_" in key]
    passing = {int(key.partition("_")[2]): key for key in identifiers
               if account[key]["state"] == "COMPLETED" and account[key]["exit_code"] == "0:0"}
    if set(passing) != set(range(count)):
        raise ValueError(f"{jobs}: accounting does not cover all {count} planned shards")
    if sum(account[key]["state"] == "COMPLETED" for key in identifiers) != count:
        raise ValueError(f"{jobs}: duplicate completed shard")
    failed = [account[key] for key in identifiers if account[key]["state"] == "FAILED"]
    if any((private / "environment" / f"{row['job_id']}.json").exists() for row in failed):
        raise ValueError(f"{jobs}: one failed launch advanced beyond setup")
    settings = {}
    output = []
    for index in range(count):
        key = passing[index]
        job = key.partition("_")[0]
        raw = json.loads((private / "environment" / f"{key}.json").read_text())
        target = targets[index // 2 if dock else index]
        first_seed = 42 + (index % 2) * 5 if dock else 42
        if (
            raw["target"] != target or raw["ferrumdock_sha256"] != build_sha256
            or raw["seeds"] != list(range(first_seed, first_seed + (5 if dock else 10)))
            or raw["mc_steps_per_chain"] != steps or raw["chains"] != chains
            or (raw["stage"], raw["slurm_array_job_id"], raw["slurm_array_task_id"]) != (stage, job, str(index))
            or raw["allocated_logical_cpus"] != 1
            or ("gpu" in raw) != dock or account[key]["allocated_gpus"] != int(dock)
        ):
            raise ValueError(f"{key}: inconsistent worker environment")
        fixed = {field: raw[field] for field in ("stage", "platform", "cpu_models", "python", "slurm_partition")}
        if dock:
            fixed["gpu"] = raw["gpu"]
        signature = json.dumps(fixed, sort_keys=True)
        if signature not in settings:
            settings[signature] = len(settings)
        output.append(dict(target=target, seeds=raw["seeds"], environment=settings[signature], **account[key]))
    environments = [json.loads(key) for key in settings]
    return {"array_job_ids": jobs, "environments": environments,
            "interleaved_chain_settings": chains, "shards": output, "failed_launches": failed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--prior-seal", type=Path)
    parser.add_argument("--phase", action="append", required=True, metavar="STEPS:DOCK:PROBE:CHAINS")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    build = json.loads((args.build / "environment.json").read_text())
    build_job = build["slurm_job_id"]
    if len(build.pop("affinity")) != 1:
        raise ValueError("historical build did not have one bound CPU")
    build.pop("host")
    phases = [field.split(":") for field in args.phase]
    old = json.loads((STAGE / "build/environment.json").read_text())["jobs"][0]
    original_node = old["system_receipts"][0]["host"]
    account = accounting([build_job, *(job for _, dock, probe, _ in phases
                                      for group in (dock, probe) for job in group.split("+"))], original_node)
    if (account[build_job]["state"], account[build_job]["exit_code"]) != ("COMPLETED", "0:0"):
        raise ValueError("historical build failed")
    targets = (STAGE / "targets.txt").read_text().splitlines()
    source = full.receipt_hashes(args.seal)
    for steps, dock_job, probe_job, arms in phases:
        steps = int(steps)
        chains = [int(arm) for arm in arms.split(",")]
        shared = (args.private, account)
        dock = array_records(*shared, dock_job.split("+"), build["ferrumdock_sha256"], "dock", steps, chains, targets)
        probe = array_records(*shared, probe_job.split("+"), build["ferrumdock_sha256"], "probe", steps, chains, targets)
        for budget in chains:
            receipt = {
                "schema": "fd-cuda-budget-sweep-environment-v1",
                "chains": budget,
                "mc_steps_per_chain": steps,
                "build": {**build, **account[build_job], "historical_ferrumdock_sha256": old["binary_sha256"]},
                "dock": dock,
                "probe": probe,
                "placement": {"same_node_as_original": True, "logical_cpus": 1, "cpu_bind": "threads"},
                "frozen_panel_v2_manifest_sha256": PANEL_V2_SHA256,
                "submit_source_sha256": source,
            }
            if args.bundle:
                receipt["private_evidence_bundle"] = {
                    "name": args.bundle.name, "sha256": full.sha256(args.bundle), "bytes": args.bundle.stat().st_size
                }
            if args.prior_seal and dock["failed_launches"]:
                receipt["initial_submit_source_sha256"] = full.receipt_hashes(args.prior_seal)
            path = args.out_dir / f"environment-c{budget}-s{steps}.json"
            with path.open("x") as out:
                json.dump(receipt, out, indent=2, sort_keys=True)
                out.write("\n")


if __name__ == "__main__":
    main()
