#!/usr/bin/env python3
"""Archive sanitized AutoGrid and AutoDock-GPU receipts and Slurm accounting."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import lzma
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external_comparator_2026-12-08"))
from collect_stage1 import (RUN_FIELDS, encoded, failure_category, identity_hash,
                            read_json, scheduler_receipt, select, system_receipt)

STAGES = {
    "build-maps": ("measure", "maps", "maps.jsonl.xz"),
    "dock": ("measure", "dock", "runs.jsonl.xz"),
    "smoke-maps": ("smoke", "maps", "maps.jsonl.xz"),
    "smoke-dock": ("smoke", "dock", "runs.jsonl.xz"),
}
TARGET = re.compile(r"[0-9][a-z0-9]{3}")
MAP_FIELDS = (
    "schema", "target", "success", "box_policy", "failure_stage", "failure",
    "exit_code", "geometry", "wall_seconds", "build_wall_seconds", "timeout_seconds",
    "max_map_bytes", "max_memory_mib", "receptor_types", "ligand_types",
)
GEOMETRY_FIELDS = (
    "policy", "spacing", "intervals", "frozen_center", "frozen_size", "actual_center",
    "actual_size", "actual_lower", "actual_upper", "center_delta", "size_delta",
    "lower_extension", "upper_extension",
)
HEADER_FIELDS = ("SPACING", "NELEMENTS", "CENTER")
DIGEST_FIELDS = ("sha256", "bytes", "version")
EFFORT_FIELDS = (
    "runs_completed", "evaluations_requested_per_run", "evaluations_per_run_floor_mean",
    "generations_used", "population", "generation_limit",
)
TIMING_FIELDS = (
    "run_seconds", "idle_seconds", "processing_seconds", "job_set_seconds", "cuda_setup_seconds",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment_receipt(path):
    receipt = system_receipt(path)
    raw = read_json(path)
    for key in ("SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES"):
        receipt["slurm"].pop(key, None)
    if "gpu" in receipt:
        receipt["gpu"].pop("index", None)
    receipt.update(select(raw, ("stage", "box_policy")))
    receipt["receipt_sha256"] = digest(path)
    return receipt


def map_row(path):
    raw = read_json(path)
    if raw["schema"] != "fd-adgpu-map-v1" or raw["target"] != path.parent.name:
        raise ValueError(f"{path}: invalid map receipt identity")
    row = select(raw, MAP_FIELDS)
    if raw.get("geometry") is not None:
        row["geometry"] = select(raw["geometry"], GEOMETRY_FIELDS)
    if raw.get("failure"):
        # Only the builder's exception-class vocabulary is safe to share.
        failure = raw["failure"]
        row["failure"] = failure if re.fullmatch(r"(?:[A-Za-z]+Error|timeout)", failure) else "unclassified"
    for group in ("panel_manifests", "tools", "inputs"):
        row[group] = {name: select(data, DIGEST_FIELDS) for name, data in raw.get(group, {}).items()}
    row["field_header"] = select(raw.get("field_header", {}), HEADER_FIELDS)
    files = {}
    for name, data in raw["files"].items():
        if not re.fullmatch(r"receptor\.(?:gpf|maps\.(?:fld|xyz)|[A-Za-z0-9]+\.map)", name):
            raise ValueError(f"{path}: unexpected map artifact name")
        meta = select(data, ("sha256", "bytes", "kind", "sample_count"))
        if "header" in data:
            meta["header"] = select(data["header"], HEADER_FIELDS)
        files[name] = meta
    row["files"] = files
    row["receipt_sha256"] = digest(path)
    return row


def dock_rows(path):
    raw = read_json(path)
    if raw["schema"] != "fd-adgpu-v1" or raw["target"] != path.stem:
        raise ValueError(f"{path}: invalid docking receipt identity")
    evidence = select(raw, ("schema", "target", "inputs", "manifest_sha256", "map_receipt_sha256",
                            "smoke", "complete", "timeout_seconds"))
    evidence["receipt_sha256"] = digest(path)
    evidence["tool"] = select(raw["environment"].get("tool", {}), ("sha256", "source_revision", "version"))
    reference = raw.get("reference_json")
    evidence["reference_verified"] = (
        reference is not None and identity_hash(reference)
        == raw["inputs"].get("crystal_ligand_heavy.json")
    )
    for attempt in raw["rows"]:
        row = select(attempt, RUN_FIELDS + ("rank_run_ids",))
        row["failure_category"] = None if row["success"] else failure_category(attempt)
        row["effort"] = select(attempt.get("effort") or {}, EFFORT_FIELDS)
        row["stages"] = select(attempt.get("stages") or {}, TIMING_FIELDS)
        coords = attempt.get("heavy_xyz_by_rank")
        row["pose_verification"] = dict(
            worker_checks_passed=row["success"],
            coordinate_payload_sha256=identity_hash(encoded(coords)) if coords else None,
        )
        yield evidence | row


def collect_stage(scratch, output, stage, job_ids):
    phase, kind, archive = STAGES[stage]
    jobs, rows = [], []
    for job_id in job_ids:
        directory = scratch / phase / kind / job_id
        accounting = scheduler_receipt(job_id)
        if kind == "maps":
            environments = sorted(directory.glob("*.environment.json"))
            reports = [path for path in sorted(directory.glob("*/map_receipt.json"))
                       if TARGET.fullmatch(path.parent.name)]
            targets = [path.parent.name for path in reports]
            rows.extend(dict(map_row(path), slurm_job_id=job_id) for path in reports)
        else:
            env = directory / "environment.json"
            environments = [env] if env.is_file() else []
            reports = [path for path in sorted(directory.glob("*.json")) if TARGET.fullmatch(path.stem)]
            targets = [path.stem for path in reports]
            rows.extend(dict(row, slurm_job_id=job_id)
                        for path in reports for row in dock_rows(path))
        jobs.append(dict(id=job_id, accounting=accounting, result_targets=targets,
                         system_receipts=[environment_receipt(path) for path in environments]))
    output.mkdir()
    environment = output / "environment.json"
    environment.write_text(json.dumps(dict(
        schema="fd-adgpu-environment-v1", stage=stage,
        collected_at_utc=datetime.now(timezone.utc).isoformat(),
        jobs=jobs, scalar_result_rows=len(rows),
    ), sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    compressed = output / archive
    with lzma.open(compressed, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(encoded(row) + "\n")
    return [environment, compressed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checksums", action="store_true", help="Hash artifacts created in this invocation")
    for stage in STAGES:
        parser.add_argument("--" + stage, action="append", default=[], metavar="JOBID")
    args = parser.parse_args()
    requested = {stage: getattr(args, stage.replace("-", "_")) for stage in STAGES}
    requested = {stage: jobs for stage, jobs in requested.items() if jobs}
    ids = [job_id for jobs in requested.values() for job_id in jobs]
    if not ids or any(not re.fullmatch(r"[0-9]+", job_id) for job_id in ids) or len(set(ids)) != len(ids):
        parser.error("provide one or more unique numeric Slurm job IDs")
    if not args.scratch_root.is_absolute() or not args.scratch_root.is_dir():
        parser.error("--scratch-root must be an existing absolute directory")
    if not args.output_dir.is_absolute():
        parser.error("--output-dir must be absolute")
    checksum_path = args.output_dir / "SHA256SUMS"
    if any((args.output_dir / stage).exists() for stage in requested) or (
        args.checksums and checksum_path.exists()
    ):
        parser.error("a collection destination already exists")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for stage, ids in requested.items():
        paths.extend(collect_stage(args.scratch_root, args.output_dir / stage, stage, ids))
    if args.checksums:
        with checksum_path.open("x", encoding="utf-8") as stream:
            for path in sorted(paths):
                stream.write(f"{digest(path)}  {path.relative_to(args.output_dir).as_posix()}\n")


if __name__ == "__main__":
    main()
