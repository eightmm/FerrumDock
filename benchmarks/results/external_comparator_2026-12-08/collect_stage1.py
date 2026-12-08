#!/usr/bin/env python3
"""Collect shareable scalar evidence from stage-one Slurm job receipts."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import lzma
from pathlib import Path
import re
import subprocess

STAGES = ("build", "smoke-cpu", "smoke-cuda", "measure-cpu", "measure-cuda")
ACCOUNTING_FIELDS = (
    "JobIDRaw", "JobName", "State", "ExitCode", "DerivedExitCode", "Start", "End",
    "ElapsedRaw", "AllocCPUS", "AllocTRES", "ReqMem", "Timelimit", "Partition",
    "NodeList", "MaxRSS", "TotalCPU",
)
ENVIRONMENT_FIELDS = (
    "arm", "phase", "target", "revision", "source_seal", "host", "platform",
    "cpu_models", "affinity", "recorded_at_unix", "python", "rustc", "cargo",
)
SLURM_ENV_FIELDS = (
    "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_ACCOUNT",
    "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SLURM_CPU_BIND",
    "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES",
)
RUN_FIELDS = (
    "engine", "preset", "seed", "success", "failure_stage", "wall_seconds",
    "exit_code", "backend", "pose_count", "top1_direct", "top9_direct",
    "direct_rmsd_by_rank",
)
UUID = re.compile(r"(?:GPU|MIG)-[0-9a-f-]{16,}", re.IGNORECASE)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def select(data, keys):
    return {key: data[key] for key in keys if key in data}


def identity_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def publishable_device_binding(value):
    return UUID.sub(lambda match: "sha256:" + identity_hash(match.group()), value)


def system_receipt(path):
    raw = read_json(path)
    evidence = select(raw, ENVIRONMENT_FIELDS)
    evidence["slurm"] = {}
    for key, value in select(raw.get("slurm", {}), SLURM_ENV_FIELDS).items():
        if key in ("SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES") and value:
            value = publishable_device_binding(value)
        evidence["slurm"][key] = value
    if "gpu" in raw:
        index, uuid, name, driver, capability, memory = (
            field.strip() for field in raw["gpu"].split(",")
        )
        evidence["gpu"] = dict(index=int(index), uuid_sha256=identity_hash(uuid),
                               name=name, driver=driver, compute_capability=capability,
                               memory_mib=int(memory))
    return evidence


def scheduler_receipt(job_id):
    result = subprocess.run(
        ["sacct", "-n", "-P", "-j", job_id, "--format", ",".join(ACCOUNTING_FIELDS)],
        check=True, capture_output=True, text=True, timeout=30,
    )
    return [dict(zip(ACCOUNTING_FIELDS, line.split("|"), strict=True))
            for line in result.stdout.splitlines() if line.strip()]


def failure_category(row):
    failure = row.get("failure") or ""
    engine_exit = re.fullmatch(r"engine exit -?\d+ \(([a-z_ ]+)\)", failure)
    return engine_exit[1] if engine_exit else row.get("failure_stage") or "unclassified"


def scalar_rows(path):
    report = read_json(path)
    evidence = select(report, ("schema", "target", "arm", "inputs", "manifest_sha256",
                               "timeout_seconds", "smoke", "complete"))
    tool_fields = ("version", "sha256")
    evidence["tools"] = {
        name: select(tool, tool_fields)
        for name, tool in report["environment"]["tools"].items()
    }
    reference = report.get("reference_json")
    evidence["reference_verified"] = (
        reference is not None and identity_hash(reference)
        == report["inputs"].get("crystal_ligand_heavy.json")
    )
    for raw in report["rows"]:
        row = select(raw, RUN_FIELDS)
        row["failure_category"] = None if row["success"] else failure_category(raw)
        for key in ("effort", "stages"):
            row[key] = {name: value for name, value in (raw.get(key) or {}).items()
                        if value is None or isinstance(value, (int, float))}
        row["configuration"] = select(raw.get("configuration") or {}, (
            "backend", "search_execution", "search_strategy", "scoring", "optimizer",
            "seed", "cpu_threads", "rmsd_metric", "exhaustiveness", "mc_steps_per_chain",
            "local_max_evaluations", "num_modes", "cuda_kernels", "cuda_mapping",
        ))
        cuda = raw.get("cuda_execution") or {}
        row["cuda_execution"] = select(cuda, (
            "ptx_sha256", "kernel_variant", "cuda_kernels", "precision", "compute_capability",
            "device_name", "driver_version",
        ))
        row["cuda_execution"].update(
            (name, value) for name, value in cuda.items()
            if name.endswith("_ms") and (value is None or isinstance(value, (int, float)))
        )
        coords = raw.get("heavy_xyz_by_rank")
        row["pose_verification"] = dict(
            worker_checks_passed=row["success"],
            coordinate_payload_sha256=identity_hash(encoded(coords)) if coords else None,
        )
        yield evidence | row


def collect_stage(scratch, output, stage, job_ids):
    jobs = []
    rows = []
    for job_id in job_ids:
        accounting = scheduler_receipt(job_id)
        if stage == "build":
            directory = scratch / f"build-{job_id}"
            path = directory / "environment.json"
            receipt = [system_receipt(path)] if path.is_file() else []
            binary = directory / "binary.sha256"
            binary_sha256 = binary.read_text().split()[0] if binary.is_file() else None
            shard_names = []
        else:
            phase, arm = stage.split("-")
            directory = scratch / phase / arm / job_id
            receipt = [system_receipt(path)
                       for path in sorted(directory.glob("*.environment.json"))]
            shards = [path for path in sorted(directory.glob("*.json"))
                      if not path.name.endswith(".environment.json")]
            shard_names = [path.stem for path in shards]
            for shard in shards:
                rows.extend(dict(row, slurm_array_job_id=job_id) for row in scalar_rows(shard))
        job = dict(id=job_id, accounting=accounting, system_receipts=receipt,
                   result_shards=shard_names)
        if stage == "build":
            job["binary_sha256"] = binary_sha256
        jobs.append(job)
    output.mkdir()
    environment = output / "environment.json"
    environment.write_text(json.dumps(dict(
        schema="fd-external-stage1-environment-v1", stage=stage,
        collected_at_utc=datetime.now(timezone.utc).isoformat(),
        jobs=jobs, scalar_result_rows=len(rows),
    ), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    paths = [environment]
    if stage != "build":
        archive = output / "runs.jsonl.xz"
        with lzma.open(archive, "wt", encoding="utf-8") as stream:
            for row in rows:
                stream.write(encoded(row) + "\n")
        paths.append(archive)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checksums", action="store_true", help="Hash only the artifacts collected by this invocation")
    for stage in STAGES:
        parser.add_argument("--" + stage, action="append", default=[], metavar="JOBID")
    args = parser.parse_args()
    stages = {stage: getattr(args, stage.replace("-", "_")) for stage in STAGES}
    ids = [job_id for stage_ids in stages.values() for job_id in stage_ids]
    if not ids or any(not re.fullmatch(r"[0-9]+", job_id) for job_id in ids):
        parser.error("provide one or more numeric Slurm job IDs")
    if len(ids) != len(set(ids)):
        parser.error("assign each job ID to exactly one stage")
    if not args.scratch_root.is_absolute() or not args.scratch_root.is_dir():
        parser.error("--scratch-root must be an existing absolute directory")
    if not args.output_dir.is_absolute():
        parser.error("--output-dir must be absolute")
    stages = {stage: job_ids for stage, job_ids in stages.items() if job_ids}
    checksum_path = args.output_dir / "SHA256SUMS"
    if any((args.output_dir / stage).exists() for stage in stages) or (
        args.checksums and checksum_path.exists()
    ):
        parser.error("a collection destination already exists")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for stage, job_ids in stages.items():
        paths.extend(collect_stage(args.scratch_root, args.output_dir / stage, stage, job_ids))
    if args.checksums:
        with checksum_path.open("x", encoding="utf-8") as stream:
            for path in sorted(paths):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                stream.write(f"{digest}  {path.relative_to(args.output_dir).as_posix()}\n")


if __name__ == "__main__":
    main()
