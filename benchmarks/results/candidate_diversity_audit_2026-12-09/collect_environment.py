"""Collect build and paired GPU audit provenance with whole-shard Slurm accounting."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "external_comparator_2026-12-08"
spec = spec_from_file_location("full_environment", HERE.parent /
                              "search_vs_scoring_full_2026-12-09/collect_environment.py")
full = module_from_spec(spec)
spec.loader.exec_module(full)


def verification(job, host, expected_state):
    output = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", job,
         "-o", "JobID,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList%100"],
        text=True, timeout=30
    ).splitlines()
    if len(output) != 1:
        raise ValueError(f"{job}: expected one workspace check allocation")
    key, state, code, elapsed, cpus, resources, node = output[0].split("|")
    if (key, state, node) != (job, expected_state, host) or "gres/gpu" in resources or int(cpus) < 1:
        raise ValueError(f"{job}: workspace verification state or resources differ")
    if (code == "0:0") != (expected_state == "COMPLETED"):
        raise ValueError(f"{job}: workspace verification exit code differs")
    return dict(job_id=job, state=state, exit_code=code, allocated_cpus=int(cpus), allocated_gpus=0,
                elapsed_seconds=int(elapsed), cpu_bind="threads")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--gpu-job", required=True)
    parser.add_argument("--verify-job", required=True)
    parser.add_argument("--failed-verify-job")
    parser.add_argument("--verification-seal", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build = json.loads((args.build / "environment.json").read_text())
    host = build.pop("host")
    if build["allocated_logical_cpus"] != 1 or build["source_manifest_sha256"] != full.sha256(args.seal):
        raise ValueError("invalid historical build receipt")
    build_job = build["slurm_job_id"]
    rows = full.accounting([build_job, args.gpu_job], host)
    targets = (ORIGINAL / "targets.txt").read_text().splitlines()
    keys = [f"{args.gpu_job}_{index}" for index in range(len(targets))]
    if set(rows) != set(keys) | {build_job}:
        raise ValueError("missing or duplicate shard accounting")
    if any(rows[key]["allocated_gpus"] != int(key in keys) for key in rows):
        raise ValueError("unexpected GPU resource count")
    workers = []
    for index, (key, target) in enumerate(zip(keys, targets)):
        env = json.loads((args.private / "environment" / f"{key}.json").read_text())
        if ((env["target"], env["slurm_array_job_id"], env["slurm_array_task_id"]) !=
                (target, args.gpu_job, str(index)) or env["allocated_logical_cpus"] != 1
                or env["ferrumdock_sha256"] != build["ferrumdock_sha256"]):
            raise ValueError(f"{key}: GPU worker environment differs from the plan")
        workers.append({**env, **rows[key]})
    capture_sources = full.receipt_hashes(args.seal)
    verification_sources = full.receipt_hashes(args.verification_seal)
    changed = sorted(path for path in capture_sources.keys() | verification_sources.keys()
                     if capture_sources.get(path) != verification_sources.get(path))
    result = {
        "schema": "fd-candidate-diversity-audit-environment-v1",
        "build": {**build, **rows[build_job]},
        "workspace_verification": verification(args.verify_job, host, "COMPLETED"),
        "gpu_audit": {"array_job_id": args.gpu_job, "active_worker_limit": 2,
                      "cpu_bind": "threads", "shards": workers},
        "submit_source_sha256": capture_sources,
        "verification_source_sha256": verification_sources,
        "source_paths_changed_after_capture": changed,
        "frozen_panel_v2_manifest_sha256": full.PANEL_V2_SHA256,
        "private_evidence_bundle": {
            "name": args.bundle.name, "bytes": args.bundle.stat().st_size, "sha256": full.sha256(args.bundle)
        },
    }
    if args.failed_verify_job:
        result["initial_workspace_verification"] = verification(args.failed_verify_job, host, "FAILED") | {
            "failure": "public_help_leaves_execution_tuning_to_the_runtime",
            "change_before_retry": "restored public CLI help text"
        }
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
