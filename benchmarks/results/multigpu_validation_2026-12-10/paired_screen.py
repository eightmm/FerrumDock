#!/usr/bin/env python3
"""Measure fixed-work static resident Vina MC screening on one and two GPUs."""
import argparse
import collections
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
from screen_scaling import ARTIFACTS, digest, physical_devices, read_json, tasks, write_json

POLL_SECONDS = 0.02
CHAINS = 64
STEPS = 30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matches(record, expected):
    for key, value in expected.items():
        require(record.get(key) == value, f"{key}: expected {value!r}, got {record.get(key)!r}")


def visibility(value):
    if value is None:
        return {"set": False, "selectors": None}
    return {
        "set": True,
        "selectors": [
            item if re.fullmatch(r"[0-9]+", item) else item.split("-", 1)[0] + "-redacted"
            if item.startswith(("GPU-", "MIG-")) else "redacted"
            for item in value.split(",")
        ],
    }


def manifest_inputs(planned):
    paths = {}
    for task in planned:
        for role in ("receptor", "ligand", "box_json"):
            file = Path(task[role])
            paths[file.as_posix()] = digest(ROOT / file)
            if role != "box_json":
                pdbqt = file.with_suffix(".pdbqt")
                paths[pdbqt.as_posix()] = digest(ROOT / pdbqt)
    return dict(sorted(paths.items()))


def run_child(cmd, output, planned, trial):
    first_artifact = None
    with output.with_suffix(".stdout").open("wb") as stdout, output.with_suffix(".stderr").open("wb") as stderr:
        trial["start_epoch_seconds"] = time.time()
        start = time.monotonic()
        child = subprocess.Popen(cmd, cwd=ROOT, stdout=stdout, stderr=stderr)
        try:
            while True:
                pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                observed = time.monotonic() - start
                if pid:
                    child.returncode = os.waitstatus_to_exitcode(status)
                    trial.update(exit_code=child.returncode, wall_seconds=observed,
                                 end_epoch_seconds=time.time(),
                                 host_peak_rss_bytes=usage.ru_maxrss * 1024)
                if first_artifact is None:
                    for task in planned:
                        directory = output / "tasks" / task["task_id"]
                        try:
                            ready = all((directory / artifact).is_file() for artifact in ARTIFACTS)
                            if ready and read_json(directory / "manifest.json")["status"] == "completed":
                                first_artifact = (task["task_id"], time.monotonic() - start)
                                break
                        except (FileNotFoundError, json.JSONDecodeError):
                            continue
                if pid:
                    break
                time.sleep(POLL_SECONDS)
        finally:
            if child.returncode is None:
                child.kill()
                _, status, _ = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(status)
    trial["first_artifact"] = (
        None if first_artifact is None else dict(task_id=first_artifact[0], seconds=first_artifact[1])
    )


def task_signature(output, row, task, width, chains, steps, report):
    device = row["device_ordinal"]
    require(type(device) is int and device in range(width), "unexpected assigned CUDA ordinal")
    require(row["artifact_dir"] == f"tasks/{task['task_id']}", "unexpected task artifact directory")
    directory = output / row["artifact_dir"]
    result = read_json(directory / "manifest.json")
    matches(result, {"status": "completed"})
    config = result["configuration"]
    expected = dict(seed=task["seed"], backend="cuda", search_execution="resident-mc",
                    rng_policy="pcg32-device-splitmix-v1", optimizer="opt00",
                    exhaustiveness=chains, mc_steps_per_chain=steps, local_max_evaluations=128,
                    rmsd_metric="direct", num_modes=9)
    matches(config, expected)
    require(config.get("refine_direct", "none") == "none", "unexpected direct refinement")
    matches(result["objective"], {"scoring_profile": "vina"})
    matches(result["cuda_execution"], dict(device_ordinal=device,
                                            device_name=report["devices"][device]["name"],
                                            ptx_sha256=report["ptx_sha256"]))
    require(result["cuda_execution"]["batches_executed"] > 0, "no CUDA batches recorded")
    effort = result["effort"]
    require(row["evaluations_complete"] and row["total_evaluations"] > 0, "incomplete evaluation ledger")
    require(1 <= row["modes_written"] <= 9 and math.isfinite(row["best_reported_score"]), "invalid output score")
    matches(effort, dict(chains_requested=chains, mc_proposals_requested=chains * steps,
                         total_evaluations=row["total_evaluations"],
                         num_modes_written=row["modes_written"]))
    require(0 < effort["chains_completed"] <= chains, "invalid completed chain count")
    require(effort["mc_proposals_completed"] == effort["chains_completed"] * steps,
            "completed chains did not complete the fixed proposal horizon")
    require(row["direct_refine_evaluations"] == 0, "unexpected refinement work")
    for role in ("receptor", "ligand"):
        source = Path(task[role])
        matches(result["inputs"][role], {
            "fdmol_sha256": report["input_sha256"][source.as_posix()],
            "pdbqt_sha256": report["input_sha256"][source.with_suffix(".pdbqt").as_posix()],
        })
    box = read_json(ROOT / task["box_json"])
    matches(result["box"], {
        "center_angstrom": [round(value, 6) for value in box["center"]],
        "size_angstrom": [round(value, 6) for value in box["size"]],
    })
    declared = {artifact["path"]: artifact["sha256"] for artifact in result["artifacts"]}
    artifacts = {name: digest(directory / name) for name in ARTIFACTS}
    matches(declared, artifacts)
    with (directory / "scores.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        require(reader.fieldnames is not None and
                {"rank", "reported_score", "search_objective", "optimizer"} <= set(reader.fieldnames),
                "invalid score table header")
        scores = list(reader)
    require(len(scores) == row["modes_written"] and
            all(score["rank"] == str(rank) for rank, score in enumerate(scores, 1)),
            "invalid score table ranks")
    numeric = [[float(score[field]) for field in ("reported_score", "search_objective")] for score in scores]
    require(all(math.isfinite(value) for pair in numeric for value in pair), "nonfinite score table value")
    require(numeric[0][0] == row["best_reported_score"], "score table disagrees with terminal row")
    return dict(science={key: config[key] for key in expected}, effort=effort, scores=numeric,
                artifacts=artifacts, geometry=result["pose_geometry"],
                config_sha256=config["config_sha256"],
                driver_version=result["cuda_execution"]["driver_version"])


def audit(output, planned, width, chains, steps, report, trial):
    batch = read_json(output / "batch_manifest.json")
    trial["batch_manifest_sha256"] = digest(output / "batch_manifest.json")
    trial["batch_summary_sha256"] = digest(output / "batch_summary.tsv")
    rows = batch["tasks"]
    expected_ids = [task["task_id"] for task in planned]
    observed_ids = [row["task_id"] for row in rows]
    id_counts = collections.Counter(observed_ids)
    stdout = output.with_suffix(".stdout").read_text()
    counts = collections.Counter(row["status"] for row in rows)
    trial["terminal_counts"] = dict(
        planned=len(planned), completed=counts["completed"], failed=counts["failed"],
        cancelled=counts["cancelled"], missing=sum(task_id not in id_counts for task_id in expected_ids),
        unexpected=sum(task_id not in expected_ids for task_id in observed_ids),
        duplicate=sum(count - 1 for count in id_counts.values()),
    )
    issues = trial["issues"]
    try:
        matches(batch, {"schema_version": "fd-screen-batch-v1"})
        matches(batch["configuration"], dict(backend="cuda", resident_mc=True, optimizer="opt00",
                                             scoring_profile="vina", cpu_threads=report["cpu_threads"],
                                             refine_direct="none", devices=width,
                                             device_ordinals=list(range(width)),
                                             routing="single-device" if width == 1 else "static-estimated-work-shards"))
        matches(batch["accounting"], dict(tasks_total=len(planned), completed=counts["completed"],
                                          failed=counts["failed"], cancelled=counts["cancelled"],
                                          pipeline_drained=True, credits_released=True))
        for field, expected in {
            "backend": "cuda", "scoring": "vina", "optimizer": "opt00", "tasks_total": len(planned),
            "tasks_completed": counts["completed"], "tasks_failed": counts["failed"] + counts["cancelled"],
        }.items():
            require(stdout.splitlines().count(f"{field} = {expected}") == 1,
                    f"missing or conflicting stdout receipt for {field}")
        require(observed_ids == expected_ids, "terminal identity order or multiplicity differs from plan")
        with (output / "batch_summary.tsv").open(newline="") as stream:
            table = list(csv.DictReader(stream, delimiter="\t"))
        require([(row["task_id"], row["status"]) for row in table] ==
                [(row["task_id"], row["status"]) for row in rows], "summary TSV differs from terminal rows")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        issues.append(str(exc))
    by_id = {row["task_id"]: row for row in rows}
    for task in planned:
        task_id = task["task_id"]
        row = by_id.get(task_id)
        if row is None:
            trial["tasks"].append(dict(task_id=task_id, seed=task["seed"], status="missing"))
            continue
        receipt = {field: row.get(field) for field in (
            "task_id", "seed", "status", "failure_kind", "device_ordinal", "total_evaluations",
            "evaluations_complete", "modes_written",
        )}
        trial["tasks"].append(receipt)
        try:
            matches(row, dict(seed=task["seed"], status="completed"))
            receipt["signature"] = task_signature(output, row, task, width, chains, steps, report)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"{task_id}: {exc}")
    valid = collections.Counter(
        row["device_ordinal"] for row in trial["tasks"] if "signature" in row
    )
    trial["validated_per_device"] = [valid[device] for device in range(width)]
    if not all(trial["validated_per_device"]):
        issues.append("at least one requested device had no validated completed task")
    if trial["first_artifact"] is None and counts["completed"]:
        issues.append("successful artifact publication was not observed")


def execute(root, binary, manifest, planned, width, chains, steps, trial, report):
    output = root / trial["label"]
    options = ["screen", "--manifest", str(manifest), "--out-dir", str(output),
               "--backend", "cuda", "--resident-mc", "--devices", "0" if width == 1 else "0,1",
               "--device-schedule", "static", "--scoring", "vina", "--optimizer", "opt00",
               "--rmsd-metric", "direct", "--refine-direct", "none", "--exhaustiveness", str(chains),
               "--mc-steps", str(steps), "--local-evals", "128", "--num-modes", "9",
               "--cpu-threads", str(report["cpu_threads"]), "--max-inflight", "4", "--grid-cache-entries", "4"]
    trial.update(argv=["{BINARY}", *["{OUT}/" + Path(arg).name
                                    if arg in (str(manifest), str(output)) else arg for arg in options]],
                 output=output.name, stdout=output.name + ".stdout", stderr=output.name + ".stderr",
                 status="running", issues=[], tasks=[])
    write_json(root / "report.json", report)
    try:
        run_child([str(binary), *options], output, planned, trial)
        if trial["exit_code"]:
            trial["issues"].append(f"screen returned {trial['exit_code']}")
        audit(output, planned, width, chains, steps, report, trial)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        trial["issues"].append(str(exc))
    trial.setdefault("terminal_counts", dict(planned=len(planned), completed=0, failed=0, cancelled=0,
                                              missing=len(planned), unexpected=0, duplicate=0))
    if not trial["tasks"]:
        trial["tasks"] = [dict(task_id=task["task_id"], seed=task["seed"], status="missing") for task in planned]
    trial["status"] = "failed" if trial["issues"] else "passed"
    if trial.get("wall_seconds"):
        trial["completed_per_second"] = trial["terminal_counts"]["completed"] / trial["wall_seconds"]
    write_json(root / "report.json", report)


def compare(one, two):
    fields = ("science", "effort", "scores", "artifacts", "geometry")
    pairs = []
    for left, right in zip(one["tasks"], two["tasks"]):
        a, b = left.get("signature"), right.get("signature")
        pairs.append(dict(task_id=left["task_id"], one_status=left["status"], two_status=right["status"],
                          differences=None if a is None or b is None else
                          [field for field in fields if a[field] != b[field]]))
    return pairs


def run(args, root, report):
    binary = args.binary.resolve(strict=True)
    report["source_revision"] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                        text=True).strip()
    report["runner_sha256"] = digest(Path(__file__))
    report["binary_sha256"] = digest(binary)
    report["ptx_sha256"] = digest(ROOT / "kernels/rust-ptx/fd_cuda_kernels.ptx")
    report["devices"] = [{key: device[key] for key in ("ordinal", "name")} for device in physical_devices(2)]
    require(len({device["name"] for device in report["devices"]}) == 1, "matched GPU models required")
    require(args.cpu_threads <= len(os.sched_getaffinity(0)), "CPU request exceeds process affinity")
    report["affinity_cpu_count"] = len(os.sched_getaffinity(0))
    workload = tasks(32)
    for task in workload:
        for key in ("receptor", "ligand", "box_json"):
            task[key] = Path(task[key]).relative_to(ROOT).as_posix()
    report.update(input_sha256=manifest_inputs(workload), tasks=workload)
    full = root / "workload.json"
    warm = root / "warmup.json"
    # Screen resolves input paths relative to the manifest, not the process cwd.
    private_workload = [
        dict(task, **{key: str(ROOT / task[key]) for key in ("receptor", "ligand", "box_json")})
        for task in workload
    ]
    write_json(full, {"tasks": private_workload})
    write_json(warm, {"tasks": private_workload[:4]})
    warmup = dict(label="warmup", gpu_count=2)
    report["warmup"] = warmup
    execute(root, binary, warm, workload[:4], 2, 4, 2, warmup, report)
    for repeat, order in enumerate(((1, 2), (2, 1)), 1):
        for width in order:
            trial = dict(label=f"repeat-{repeat}-gpu-{width}", repeat=repeat, gpu_count=width)
            report["trials"].append(trial)
            execute(root, binary, full, workload, width, CHAINS, STEPS, trial, report)
    report["pairs"] = []
    for repeat in (1, 2):
        one, two = sorted((trial for trial in report["trials"] if trial["repeat"] == repeat),
                          key=lambda trial: trial["gpu_count"])
        comparisons = compare(one, two)
        exact = sum(pair["differences"] == [] for pair in comparisons)
        report["pairs"].append(dict(
            repeat=repeat, matched_science=exact, tasks=comparisons,
            wall_speedup=one["wall_seconds"] / two["wall_seconds"]
            if one["status"] == two["status"] == "passed" and exact == len(workload) else None,
        ))
    ratios = [pair["wall_speedup"] for pair in report["pairs"]]
    report["median_wall_speedup"] = statistics.median(ratios) if all(ratio is not None for ratio in ratios) else None
    report["status"] = "passed" if (warmup["status"] == "passed" and
                                   report["median_wall_speedup"] is not None) else "failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new private result directory")
    parser.add_argument("--cpu-threads", required=True, type=int)
    args = parser.parse_args()
    if args.cpu_threads < 1 or sys.platform != "linux":
        parser.error("requires Linux and a positive CPU thread budget")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(schema="fd-paired-resident-screen-v1", status="running", trials=[],
                  cpu_threads=args.cpu_threads, artifact_poll_seconds=POLL_SECONDS,
                  cuda_visibility=visibility(os.environ.get("CUDA_VISIBLE_DEVICES")),
                  cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"))
    try:
        run(args, root, report)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc) or type(exc).__name__)
    finally:
        # Raw stdout/stderr are private. Keep absolute roots out of the shareable report.
        sanitized = json.dumps(report).replace(str(root), "{OUT}").replace(str(ROOT), "{REPO}")
        sanitized = sanitized.replace(str(args.binary.resolve()), "{BINARY}")
        write_json(root / "report.json", json.loads(sanitized))
    print(f"{report['status']}: {root / 'report.json'}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
