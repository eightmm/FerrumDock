#!/usr/bin/env python3
"""Compare ordinary single-GPU screening with the same screen limited to one in-flight task."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

from screen_scaling import ARTIFACTS, COMPLEXES, ROOT, audit, compare, digest, physical_devices, read_json, write_json


def default_tasks():
    fixtures = ROOT / "fixtures/pdb_complexes"
    return [
        {"task_id": f"{ligand}-{seed}", "receptor": str(fixtures / "3ptb/receptor.fdmol"),
         "box_json": str(fixtures / "3ptb/box.json"), "ligand": str(fixtures / ligand / "ligand.fdmol"),
         "seed": seed}
        for seed in (42, 43, 44) for ligand in COMPLEXES
    ]


def workload(manifest):
    """Resolve paths before copying the workload to the new experiment directory."""
    if manifest is None:
        return default_tasks()
    source = read_json(manifest)
    if isinstance(source, dict):
        if (set(source) - {"schema_version", "tasks"}
                or source.get("schema_version", "fd-screen-manifest-v1") != "fd-screen-manifest-v1"):
            raise ValueError("unexpected screen manifest schema")
        source = source["tasks"]
    if not isinstance(source, list) or len(source) < 2:
        raise ValueError("at least two prepared tasks are required")
    tasks = []
    ids = set()
    for row in source:
        if not isinstance(row, dict) or set(row) - {"task_id", "receptor", "ligand", "box_json", "box", "seed"}:
            raise ValueError("supply prepared inputs and optional seeds only; the benchmark uses default effort")
        tid = row["task_id"]
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", tid) or tid in ids or tid in (".", ".."):
            raise ValueError(f"invalid or duplicate task_id {tid!r}")
        ids.add(tid)
        if ("box" in row) == ("box_json" in row):
            raise ValueError(f"{tid} requires one box")
        task = dict(row)
        for name in ("receptor", "ligand", "box_json"):
            if name != "box_json" or name in row:
                task[name] = str((manifest.parent / row[name]).resolve(strict=True))
        task["seed"] = int(row.get("seed", 0))
        if (not re.fullmatch(r"[0-9]+", str(row.get("seed", 0)))
                or not 0 <= task["seed"] < 2**64):
            raise ValueError(f"{tid} has an invalid seed")
        tasks.append(task)
    return tasks


def fingerprints(tasks):
    """Hash both prepared manifests and the PDBQT they actually reference."""
    files = {}
    for task in tasks:
        for name in ("receptor", "ligand", "box_json"):
            if name not in task or task[name] in files:
                continue
            path = Path(task[name])
            files[str(path)] = digest(path)
            if name != "box_json":
                refs = [line.split(maxsplit=1)[1] for line in path.read_text().splitlines()
                        if line.split()[:1] == ["pdbqt"]]
                if len(refs) != 1:
                    raise ValueError(f"expected one PDBQT reference in {path}")
                pdbqt = (path.parent / refs[0]).resolve(strict=True)
                files[str(pdbqt)] = digest(pdbqt)
    return files


def audit_trial(output, planned, ptx, mode):
    signatures, _ = audit(output, planned, 1, ptx)
    batch = read_json(output / "batch_manifest.json")
    mappings = Counter()
    per_task = {}
    for task, row in zip(planned, batch["tasks"]):
        tid = row["task_id"]
        task_dir = output / "tasks" / tid
        run = read_json(task_dir / "manifest.json")
        cfg = run["configuration"]
        execution = run["cuda_execution"]
        mapping = execution["kernel_mapping"]
        for role in ("ligand", "receptor"):
            if run["inputs"][role]["fdmol_path"] != task[role]:
                raise ValueError(f"{tid} used an unexpected {role} input")
        if len(run["poses"]) != row["modes_written"]:
            raise ValueError(f"{tid} is missing retained poses")
        signatures[tid].update(inputs=run["inputs"], box=run["box"], poses=run["poses"])
        if (mapping not in ("thread-per-pose", "warp-per-pose", "ragged-thread-per-pose")
                or cfg["exhaustiveness"] != 8 or cfg["search_execution"] != "host-mc"
                or cfg["rng_policy"] != "pcg64-host-v1" or cfg["search_strategy"] != "mc-chains@1"
                or not row["evaluations_complete"] or row["total_evaluations"] <= 0
                or not math.isfinite(row["best_reported_score"])):
            raise ValueError(f"{tid} lacks verified results under the expected default policy")
        recorded = {art["path"]: art for art in run["artifacts"]}
        for name in ARTIFACTS:
            record = recorded[name]
            if (record["sha256"] != signatures[tid]["artifacts"][name] or record["bytes"] <= 0
                    or record["bytes"] != (task_dir / name).stat().st_size):
                raise ValueError(f"{tid} artifact does not match manifest: {name}")
        mappings[mapping] += 1
        per_task[tid] = dict(mapping=mapping, evaluations=row["total_evaluations"],
                             best_score=row["best_reported_score"], modes=row["modes_written"])
    mixed = mappings["ragged-thread-per-pose"]
    counts = batch["batches"]
    if (counts["ragged_packed_tasks"] != mixed or bool(counts["ragged_packed_launches"]) != bool(mixed)
            or (mode == "solo" and (mixed or counts["max_tasks"] != 1))):
        raise ValueError("per-task CUDA mappings disagree with batch packing telemetry or solo width")
    prep = batch["input_preparation"]
    prefetched, fallback = prep["prefetched_tasks"], prep["inline_fallback_tasks"]
    discarded_ms = prep["discarded_prefetch_ms"]
    config = batch["configuration"]
    workers = {key: config[key] for key in ("prep_prefetch", "output_worker")}
    expected_prepared = len(planned) if workers["prep_prefetch"] else 0
    if (any(type(v) is not bool for v in workers.values())
            or any(type(n) is not int or n < 0 for n in (prefetched, fallback))
            or prefetched + fallback != expected_prepared
            or not math.isfinite(discarded_ms) or discarded_ms < 0
            or (fallback == 0 and discarded_ms != 0)):
        raise ValueError("input preparation telemetry disagrees with worker policy or completed task count")
    details = dict(mixed_tasks=mixed, mixed_fraction=mixed / len(planned), mapping_counts=dict(mappings),
                   workers=workers, input_preparation=prep,
                   per_task=per_task, batches=counts, stage_timing_ms=batch["stage_timing_ms"])
    return signatures, details


def command(binary, manifest, output, mode):
    cmd = [str(binary), "screen", "--manifest", str(manifest), "--out-dir", str(output), "--backend", "cuda"]
    if mode == "solo":
        cmd += ["--max-inflight", "1"]
    return cmd


def measure(args, root, planned, report):
    report["device"] = physical_devices(1)[0]
    binary = args.binary.resolve(strict=True)
    ptx = digest(ROOT / "kernels/rust-ptx/fd_cuda_kernels.ptx")
    report.update(binary_sha256=digest(binary), ptx_sha256=ptx)
    reference = None
    for trial in range(args.repeats):
        for mode in (("solo", "auto") if trial % 2 == 0 else ("auto", "solo")):
            label = f"{trial}-{mode}"
            output = root / label
            cmd = command(binary, root / "tasks.json", output, mode)
            row = dict(mode=mode, repeat=trial, argv=cmd, status="running")
            report["trials"].append(row)
            write_json(root / "report.json", report)
            with (root / f"{label}.log").open("w") as log:
                start = time.perf_counter()
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
                row.update(seconds=time.perf_counter() - start, exit_code=rc)
            if rc:
                raise ValueError(f"{label} exited {rc}, see {label}.log")
            signatures, details = audit_trial(output, planned, ptx, mode)
            row.update(details)
            if reference is None:
                reference = signatures
            compare(reference, signatures)
            row.update(status="passed", tasks_s=len(planned) / row["seconds"])
    auto = [r for r in report["trials"] if r["mode"] == "auto"]
    rates = {mode: statistics.median(r["tasks_s"] for r in report["trials"] if r["mode"] == mode)
             for mode in ("solo", "auto")}
    report["summary"] = dict(median_tasks_s=rates, auto_over_solo_throughput=rates["auto"] / rates["solo"],
                             auto_mixed_fractions=[r["mixed_fraction"] for r in auto],
                             exact_results_and_effort=True)
    return "passed" if any(r["mixed_tasks"] for r in auto) else "not_exercised"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new experiment directory")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/ferrumdock")
    parser.add_argument("--manifest", type=Path, help="prepared task manifest with default search effort")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--plan-only", action="store_true", help="write and hash the inputs without running docking")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one repeat required")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(schema="fd-screen-single-gpu-v1", status="running", trials=[],
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    try:
        planned = workload(args.manifest)
        write_json(root / "tasks.json", {"tasks": planned})
        report.update(task_count=len(planned), tasks_sha256=digest(root / "tasks.json"),
                      input_sha256=fingerprints(planned),
                      source_revision=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
                      tracked_changes=bool(subprocess.check_output(["git", "-C", ROOT, "diff", "HEAD", "--name-only"])))
        report["status"] = "planned" if args.plan_only else measure(args, root, planned, report)
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc) or type(exc).__name__)
        if report["trials"] and report["trials"][-1]["status"] == "running":
            report["trials"][-1]["status"] = "failed"
    write_json(root / "report.json", report)
    print(report.get("error", report["status"]), file=sys.stderr)
    return {"planned": 0, "passed": 0, "failed": 1, "not_exercised": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
