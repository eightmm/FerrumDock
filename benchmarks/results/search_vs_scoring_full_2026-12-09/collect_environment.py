"""Collect sanitized stage environments and terminal Slurm accounting."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASELINE = HERE.parent / "external_comparator_2026-12-08"
PANEL_V2_SHA256 = "ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def accounting(job_ids, original_node):
    output = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", ",".join(job_ids),
         "-o", "JobID,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,NodeList%100"],
        timeout=30, text=True
    )
    rows = {}
    for line in output.splitlines():
        job, state, code, seconds, cpus, resources, node = line.split("|")
        if (state, code) != ("COMPLETED", "0:0"):
            raise ValueError(f"{job}: expected completed accounting, found {state} {code}")
        values = dict(field.split("=", 1) for field in resources.split(","))
        if job in rows or int(cpus) != 1 or node != original_node:
            raise ValueError(f"{job}: duplicate accounting, wrong CPU allocation, or wrong node")
        rows[job] = dict(job_id=job, state=state, exit_code=code, elapsed_seconds=int(seconds),
                         allocated_cpus=int(cpus), allocated_gpus=int(values.get("gres/gpu", 0)),
                         allocated_memory=values["mem"])
    return rows


def receipt_hashes(path):
    return {line.split(maxsplit=1)[1]: line.split(maxsplit=1)[0]
            for line in path.read_text().splitlines()}


def stage(phase, job, count, private, build, rows):
    members = {key for key in rows if key.startswith(f"{job}_")}
    if members != {f"{job}_{index}" for index in range(count)}:
        raise ValueError(f"{phase}: accounting does not cover all {count} shards")
    settings = {}
    shards = []
    for index in range(count):
        key = f"{job}_{index}"
        receipt = json.loads((private / "environment" / f"{key}.json").read_text())
        if (
            receipt["phase"] != phase.split("@", 1)[0].removeprefix("four-") or receipt["logical_cpus"] != 1
            or (receipt["slurm_array_job_id"], receipt["slurm_array_task_id"]) != (job, str(index))
            or receipt["ferrumdock_sha256"] != build["ferrumdock_sha256"]
            or rows[key]["allocated_gpus"] != int("gpu" in receipt)
        ):
            raise ValueError(f"{key}: worker environment disagrees with launch or build")
        setting = {k: v for k, v in receipt.items()
                   if k not in ("slurm_array_job_id", "slurm_array_task_id")}
        digest = hashlib.sha256(json.dumps(setting, sort_keys=True).encode()).hexdigest()
        settings[digest] = setting
        shards.append({"array_index": index, "environment_sha256": digest, **rows[key]})
    return dict(array_job_id=job, environments=settings, shards=shards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--four-private", type=Path)
    parser.add_argument("--recovery-private", type=Path)
    parser.add_argument("--recovery-retry-private", type=Path)
    parser.add_argument("--evidence-bundle", type=Path)
    parser.add_argument("--stage", required=True, action="append", metavar="NAME:JOB_ID:SHARDS")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    launch = [value.split(":") for value in args.stage]
    if len({phase for phase, _, _ in launch}) != len(launch):
        parser.error("stage names must be unique")
    four_stages = {"four-fd-cpu", "four-fd-cuda", "probe-four"}
    if not args.four_private and any(phase in four_stages for phase, _, _ in launch):
        parser.error("four-chain stages need --four-private")
    if not args.recovery_private and any(phase.startswith("recover-vina") for phase, _, _ in launch):
        parser.error("Vina recovery stages need --recovery-private")
    stage_receipts = {}
    for phase, _, _ in launch:
        path = args.private
        if phase in four_stages:
            path = args.four_private
        elif phase == "recover-vina@retry":
            path = args.recovery_retry_private
        elif phase.startswith("recover-vina"):
            path = args.recovery_private
        if path is None:
            parser.error(f"{phase} is missing its evidence root")
        stage_receipts[phase] = path
    build = json.loads((args.build / "environment.json").read_text())
    build_job = build["slurm_job_id"]
    if len(build.pop("affinity")) != 1:
        raise ValueError("expected one bound build CPU")
    build.pop("host")
    original = json.loads((BASELINE / "build/environment.json").read_text())["jobs"][0]
    rows = accounting([build_job, *(job for _, job, _ in launch)], original["system_receipts"][0]["host"])
    output = {
        "schema": "fd-full-search-versus-scoring-environment-v1",
        "benchmark_revision": subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "HEAD"], text=True
        ).strip(),
        "build": {**build, **rows[build_job], "historical_ferrumdock_sha256": original["binary_sha256"]},
        "placement": {"same_node_as_original": True, "threads_per_worker": 1,
                      "cpu_bind": "threads", "historical_logical_cpu_ids_compared": False},
        "stages": {phase: stage(phase, job, int(count), stage_receipts[phase], build, rows)
                   for phase, job, count in launch},
        "frozen_panel_v1_manifest_sha256": sha256(REPO / "benchmarks/panel_v1/manifest.json"),
        "frozen_panel_v2_manifest_sha256": PANEL_V2_SHA256,
        "stage_source_sha256": {
            phase: receipt_hashes(args.private / f"{phase}-sources.sha256") for phase in ("dock", "probe")
        },
    }
    if args.four_private:
        output["stage_source_sha256"]["four"] = receipt_hashes(args.four_private / "four-sources.sha256")
    if args.recovery_private:
        output["stage_source_sha256"]["recovery"] = {
            path.name: receipt_hashes(path) for path in sorted(args.recovery_private.glob("recovery-sources*.sha256"))
        }
    if args.recovery_retry_private:
        output["stage_source_sha256"]["recovery_retry"] = receipt_hashes(
            args.recovery_retry_private / "recovery-sources.sha256"
        )
    if args.evidence_bundle:
        output["private_evidence_bundle"] = {
            "name": args.evidence_bundle.name,
            "bytes": args.evidence_bundle.stat().st_size,
            "sha256": sha256(args.evidence_bundle),
        }
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(output, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
