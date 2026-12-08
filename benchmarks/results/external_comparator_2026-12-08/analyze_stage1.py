#!/usr/bin/env python3
"""Validate the frozen comparator cohort and summarize measured operating points."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import lzma
import math
from pathlib import Path
import statistics

from collect_stage1 import failure_category, publishable_device_binding, select, system_receipt

ROOT = Path(__file__).resolve().parents[3]
PANEL_V1 = ROOT / "benchmarks/panel_v1/manifest.json"
PANEL_V2 = ROOT / "benchmarks/results/search_policy_rebh_2026-12-07/panel_v2_manifest_summary.json"
BUDGETS = {"vina_cpu": (2, 8), "fd_cpu": (4, 16), "fd_cuda": (4, 16)}
SEEDS = tuple(range(42, 52))
METRICS = ("top1", "top9")
TARGET_ORDER = Path(__file__).with_name("targets.txt")
THRESHOLD = 2.0
FAILURE_STAGES = {"setup", "tool", "subprocess", "timeout", "manifest", "pose"}
STAGES = {
    "grid_build", "search", "write", "total", "refine_direct", "cuda_grid_upload",
    "cuda_grid_kernel", "cuda_grid_validate_dtoh", "cuda_htod", "cuda_kernel", "cuda_dtoh",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_targets():
    v1 = json.loads(PANEL_V1.read_text())["targets"]
    v2 = json.loads(PANEL_V2.read_text())["targets"]
    selected = {row["target_id"]: row for row in v2
                if row["panel_origin"] == "panel_v1" and row["split"] == "dev"}
    if len(selected) != 24 or set(selected) != {
        key for key, row in v1.items() if row["split"] == "dev"
    }:
        raise ValueError("panel versions disagree on the frozen 24 development targets")
    for target, row in selected.items():
        for field in ("raw_pdb_sha256", "ccd_sha256"):
            if row[field] != v1[target][field]:
                raise ValueError(f"{target}: panel versions disagree on {field}")
    order = TARGET_ORDER.read_text().splitlines()
    if len(order) != len(selected) or set(order) != set(selected):
        raise ValueError("scheduled target order differs from the frozen development cohort")
    return sorted(selected)


def nonnegative(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: expected a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label}: expected a finite nonnegative number")
    return value


def distribution(values):
    present = sorted(value for value in values if value is not None)
    result = {"observed": len(present), "missing": len(values) - len(present)}
    if present:
        result.update(
            min=present[0], median=statistics.median(present),
            p90=present[math.ceil(0.9 * len(present)) - 1], max=present[-1],
        )
    return result


def summarize_point(runs, targets, stage_names):
    by_target = {}
    for target in targets:
        cases = [run for run in runs if run["target"] == target]
        by_target[target] = {
            "attempts": len(cases),
            **{metric: sum(case[metric] for case in cases) for metric in METRICS},
            "failed": sum(case["failure_stage"] is not None for case in cases),
            "pre_pose_failures": sum(case["failure_stage"] in FAILURE_STAGES - {"pose"} for case in cases),
            "command_e2e_seconds": distribution([case["wall"] for case in cases]),
        }
    result = {
        "attempts": len(runs),
        "targets": by_target,
        "failure_stages": dict(sorted(Counter(
            run["failure_stage"] for run in runs if run["failure_stage"] is not None
        ).items())),
        "command_e2e_seconds": distribution([run["wall"] for run in runs]),
        "stage_seconds": {
            name: distribution([run["stages"].get(name) for run in runs])
            for name in stage_names
        },
        "systems": {
            system: distribution([run["wall"] for run in runs if run["system"] == system])
            for system in sorted({run["system"] for run in runs})
        },
        "effort": {
            key: distribution([run["effort"].get(key) for run in runs])
            for key in sorted({key for run in runs for key in run["effort"]})
        },
        "cuda_provenance": [
            json.loads(receipt) for receipt in sorted({
                json.dumps(run["cuda_provenance"], sort_keys=True)
                for run in runs if run["cuda_provenance"]
            })
        ],
    }
    for metric in METRICS:
        count = sum(run[metric] for run in runs)
        result[metric] = {"successes": count, "rate": count / len(runs)}
    return result


def paired_difference(left, right, targets):
    def difference(metric):
        deltas = {
            target: (left["targets"][target][metric] - right["targets"][target][metric])
            / len(SEEDS)
            for target in targets
        }
        return {"mean_rate_difference": statistics.mean(deltas.values()),
                "per_target_rate_difference": deltas}
    pairs = {metric: difference(metric) for metric in METRICS}
    ratios = {}
    for target in targets:
        left_timing = left["targets"][target]["command_e2e_seconds"]
        right_timing = right["targets"][target]["command_e2e_seconds"]
        if (left_timing["missing"] or right_timing["missing"] or not right_timing["median"]
            or left["targets"][target]["pre_pose_failures"]
            or right["targets"][target]["pre_pose_failures"]):
            ratios[target] = None
        else:
            ratios[target] = left_timing["median"] / right_timing["median"]
    pairs["command_e2e_ratio_left_over_right"] = {
        "per_target_ratio_of_medians": ratios, **distribution(list(ratios.values()))
    }
    return pairs


def comparison(points, metric):
    """Compare measured sweeps only inside both ranges of observed support."""
    if any(len(sweep) != 2 for sweep in points.values()):
        return {"unavailable_reason": "each configuration needs two complete measured points"}
    for sweep in points.values():
        if any(point["command_e2e_seconds"]["missing"] for _, point in sweep):
            return {"unavailable_reason": "command E2E timing is missing within an operating point"}
        if any(set(point["failure_stages"]) - {"pose"} for _, point in sweep):
            return {"unavailable_reason": "failures before pose evaluation can shorten or censor latency"}

    observed = {
        arm: [(budget, row["command_e2e_seconds"]["median"], row[metric]["successes"])
              for budget, row in sweep]
        for arm, sweep in points.items()
    }
    times = {arm: [time for _, time, _ in rows] for arm, rows in observed.items()}
    qualities = {arm: [quality for _, _, quality in rows] for arm, rows in observed.items()}

    def shared_values(values):
        lower = max(min(sequence) for sequence in values.values())
        upper = min(max(sequence) for sequence in values.values())
        return sorted({value for sequence in values.values() for value in sequence
                       if lower <= value <= upper})

    def show(point):
        budget, time, quality = point
        return {"budget": budget, "median_command_e2e_seconds": time, "successes": quality}

    quality_at_time = []
    for cap in shared_values(times):
        selected = {
            arm: show(max((point for point in rows if point[1] <= cap),
                          key=lambda point: (point[2], -point[1])))
            for arm, rows in observed.items()
        }
        quality_at_time.append({"median_command_e2e_seconds_cap": cap, "observed": selected})

    time_at_quality = []
    for floor in shared_values(qualities):
        if floor == 0:
            continue
        selected = {
            arm: show(min((point for point in rows if point[2] >= floor),
                          key=lambda point: (point[1], -point[2])))
            for arm, rows in observed.items()
        }
        time_at_quality.append({"successes_floor": floor, "observed": selected})

    return {
        "quality_at_common_time_cap": quality_at_time or None,
        "time_at_common_quality_floor": time_at_quality or None,
    }


ENGINE_NAMES = {"vina": "vina_cpu", "fd-cpu": "fd_cpu", "fd-cuda": "fd_cuda"}
PRESETS = ("low", "high")


def read_shard(path):
    opener = lzma.open if path.suffix == ".xz" else Path.open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def option(argv, flag):
    if argv.count(flag) != 1 or argv.index(flag) + 1 >= len(argv):
        raise ValueError(f"expected one value for {flag}")
    return argv[argv.index(flag) + 1]


def coordinates(value, label):
    if not isinstance(value, list) or len(value) != 3 or any(
        type(component) not in (int, float) or not math.isfinite(component) for component in value
    ):
        raise ValueError(f"{label}: invalid coordinate")
    return value


def recompute_rmsd(row, reference, label):
    poses = row["heavy_xyz_by_rank"]
    if len(poses) != row["pose_count"] or not 1 <= len(poses) <= 9:
        raise ValueError(f"{label}: invalid saved pose count")
    result = []
    for pose in poses:
        if len(pose) != len(reference):
            raise ValueError(f"{label}: saved pose heavy atom count differs from reference")
        squared = (math.dist(coordinates(point, label), crystal) ** 2
                   for point, crystal in zip(pose, reference))
        result.append(math.sqrt(math.fsum(squared) / len(reference)))
    return result


def normalize_row(row, target, arm, budget, label, environment, reference):
    seed = row["seed"]
    if type(seed) is not int or type(row["success"]) is not bool:
        raise ValueError(f"{label}: invalid seed or terminal success flag")
    wall = row["wall_seconds"]
    if wall is not None:
        nonnegative(wall, f"{label}: wall time")
    failure = row["failure"]
    failure_stage = row.get("failure_stage")
    if not row["success"]:
        if not failure or any(row[field] is not None for field in ("top1_direct", "top9_direct")):
            raise ValueError(f"{label}: incomplete or contradictory failure")
        if failure_stage not in FAILURE_STAGES:
            raise ValueError(f"{label}: failure has no recognized stage")
    elif failure is not None or failure_stage is not None or wall is None or row.get("exit_code") != 0:
        raise ValueError(f"{label}: incomplete or contradictory successful exit")

    top1 = top9 = False
    if row["success"]:
        argv = row["argv"]
        requested = {"--seed": seed, "--scoring": "vina", "--exhaustiveness": budget}
        backend = "cuda" if arm == "fd_cuda" else "cpu"
        if row["backend"] != backend:
            raise ValueError(f"{label}: unexpected backend")
        if arm == "vina_cpu":
            requested.update({"--cpu": 1, "--num_modes": 9})
        else:
            requested.update({
                "--backend": backend, "--optimizer": "opt00", "--cpu-threads": 1,
                "--search-strategy": "mc", "--mc-steps": 15, "--local-evals": 128,
                "--num-modes": 9,
            })
            if ("--resident-mc" in argv) != (backend == "cuda"):
                raise ValueError(f"{label}: inconsistent CUDA resident execution request")
            config = row["configuration"]
            for name, value in {
                "backend": backend, "seed": seed,
                "search_execution": "resident-mc" if backend == "cuda" else "host-mc",
                "search_strategy": "mc-chains@1", "optimizer": "opt00", "exhaustiveness": budget,
                "rmsd_metric": "direct",
                "mc_steps_per_chain": 15, "local_max_evaluations": 128, "num_modes": 9,
            }.items():
                if config[name] != value:
                    raise ValueError(f"{label}: unexpected resolved {name}: {config[name]!r}")
            if backend == "cpu" and config["cpu_threads"] != 1:
                raise ValueError(f"{label}: CPU runtime did not resolve to one thread")
            if backend == "cuda" and (config["cuda_kernels"], config["cuda_mapping"]) != ("rust", "warp-per-chain"):
                raise ValueError(f"{label}: unexpected resident kernel configuration")
            effort = row["effort"]
            if effort["chains_requested"] != budget or effort["mc_proposals_requested"] != budget * 15:
                raise ValueError(f"{label}: unexpected chain or proposal receipt")
            if (
                not 0 <= effort["chains_completed"] <= budget
                or not 0 <= effort["mc_proposals_completed"] <= budget * 15
                or effort["num_modes_written"] != row["pose_count"]
            ):
                raise ValueError(f"{label}: inconsistent completed chain, proposal, or mode count")
        for flag, value in requested.items():
            if option(argv, flag) != str(value):
                raise ValueError(f"{label}: unexpected {flag}")
        ranks = row["direct_rmsd_by_rank"]
        if len(ranks) != row["pose_count"] or not 1 <= len(ranks) <= 9:
            raise ValueError(f"{label}: invalid ranked pose count")
        for value in ranks:
            nonnegative(value, f"{label}: ranked RMSD")
        if row["top1_direct"] != ranks[0] or row["top9_direct"] != min(ranks):
            raise ValueError(f"{label}: reported RMSD disagrees with the ranked poses")
        audited = recompute_rmsd(row, reference, label)
        for reported, calculated in zip(ranks, audited):
            if not math.isclose(reported, calculated, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"{label}: reported and independently recomputed RMSD differ")
        top1, top9 = audited[0] <= THRESHOLD, min(audited) <= THRESHOLD

    cuda = row.get("cuda_execution") or {}
    stages = {
        key.removesuffix("_ms"): nonnegative(value, f"{label}: {key}") / 1000
        for key, value in (row["stages"] or {}).items() if value is not None
    }
    for key, value in cuda.items():
        if key.endswith("_ms") and value is not None:
            stages[f"cuda_{key.removesuffix('_ms')}"] = nonnegative(value, f"{label}: {key}") / 1000
    system = environment["node"]
    if cuda:
        if arm != "fd_cuda":
            raise ValueError(f"{label}: unexpected CUDA receipt")
        system += f" / {cuda['device_name']} (driver {cuda['driver_version']})"
    elif arm == "fd_cuda" and row["success"]:
        raise ValueError(f"{label}: CUDA run missing its device receipt")
    return {
        "target": target, "top1": top1, "top9": top9, "wall": wall,
        "failure_stage": failure_stage, "system": system, "stages": stages,
        "effort": row["effort"] or {},
        "cuda_provenance": {key: value for key, value in cuda.items() if not key.endswith("_ms")},
    }


def summarize(shards, targets):
    manifest = json.loads(PANEL_V1.read_text())["targets"]
    manifest_sha = sha256(PANEL_V1)
    target_order = TARGET_ORDER.read_text().splitlines()
    expected = set(itertools.product(targets, ("cpu", "cuda")))
    seen = set()
    runs = {}
    receipts = []
    failures = []
    stage_names = set(STAGES)
    source_seals = set()
    tool_digests = {}
    timeout_policy = set()
    for path in shards:
        shard = read_shard(path)
        target, arm = shard["target"], shard["arm"]
        key = (target, arm)
        if key not in expected or key in seen or shard.get("complete") is not True or shard.get("smoke") is not False:
            raise ValueError(f"{path}: unexpected, duplicate, or incomplete shard {key}")
        seen.add(key)
        if shard.get("schema") != "fd-external-stage1-v1" or shard["manifest_sha256"] != manifest_sha:
            raise ValueError(f"{path}: unexpected worker schema or frozen manifest digest")
        timeout = nonnegative(shard["timeout_seconds"], f"{path}: command timeout")
        if timeout == 0:
            raise ValueError(f"{path}: command timeout is zero")
        timeout_policy.add(timeout)
        environment, inputs = shard["environment"], shard["inputs"]
        if not isinstance(environment, dict) or not environment:
            raise ValueError(f"{path}: missing environment receipt")
        if not isinstance(inputs, dict) or not inputs:
            raise ValueError(f"{path}: missing input receipt")
        expected_inputs = {name: file["sha256"] for name, file in manifest[target]["files"].items()}
        if inputs != expected_inputs:
            raise ValueError(f"{path}: input receipt differs from the frozen panel")
        if len(environment["affinity"]) != 1:
            raise ValueError(f"{path}: expected one logical CPU in scheduler affinity")
        if arm == "cpu" and environment["tools"]["vina"].get("version") != "1.2.7":
            raise ValueError(f"{path}: missing Vina 1.2.7 verification")
        report_name = path.name.removesuffix(".xz").removesuffix(".json")
        environment_path = path.with_name(f"{report_name}.environment.json")
        scheduler = read_shard(environment_path)
        if (
            (scheduler["target"], scheduler["arm"], scheduler["phase"])
            != (target, arm, "measure")
            or scheduler["affinity"] != environment["affinity"]
            or scheduler["host"] != environment["node"]
            or not scheduler["cpu_models"]
            or (arm == "cuda" and not scheduler.get("gpu"))
        ):
            raise ValueError(f"{path}: worker and scheduler hardware receipts disagree")
        for field in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK", "CUDA_VISIBLE_DEVICES"):
            if scheduler["slurm"][field] != environment["variables"][field]:
                raise ValueError(f"{path}: worker and scheduler {field} receipts disagree")
        if scheduler["slurm"]["SLURM_ARRAY_TASK_ID"] != str(target_order.index(target)):
            raise ValueError(f"{path}: scheduler array index differs from the frozen target order")
        expected_tools = {"vina", "fd-cpu"} if arm == "cpu" else {"fd-cuda"}
        if set(environment["tools"]) != expected_tools:
            raise ValueError(f"{path}: worker tool set disagrees with the scheduled arm")
        source_seals.add(scheduler["source_seal"])
        for name, tool in environment["tools"].items():
            family = "ferrumdock" if name.startswith("fd-") else name
            tool_digests.setdefault(family, set()).add(tool["sha256"])
        publishable = select(environment, ("node", "platform", "python", "affinity"))
        publishable["tools"] = {
            name: select(tool, ("version", "sha256"))
            for name, tool in environment["tools"].items()
        }
        publishable["variables"] = {
            name: publishable_device_binding(value) if name == "CUDA_VISIBLE_DEVICES" and value else value
            for name, value in environment["variables"].items()
        }
        receipts.append({
            "shard": path.name, "sha256": sha256(path), "target": target, "arm": arm,
            "environment": publishable, "inputs": inputs,
            "scheduler_hardware": system_receipt(environment_path),
            "scheduler_hardware_sha256": sha256(environment_path),
        })
        reference_json = shard["reference_json"]
        if hashlib.sha256(reference_json.encode("utf-8")).hexdigest() != inputs["crystal_ligand_heavy.json"]:
            raise ValueError(f"{path}: embedded crystal reference digest differs from frozen panel")
        reference_rows = sorted(json.loads(reference_json), key=lambda row: row["serial"])
        serials = [atom["serial"] for atom in reference_rows]
        if not serials or len(set(serials)) != len(serials):
            raise ValueError(f"{path}: invalid crystal heavy-atom serials")
        reference = [coordinates(atom["coords"], path) for atom in reference_rows]
        expected_rows = set(itertools.product(
            ("vina", "fd-cpu") if arm == "cpu" else ("fd-cuda",), PRESETS, SEEDS
        ))
        seen_rows = set()
        for row in shard["rows"]:
            engine, preset, seed = row["engine"], row["preset"], row["seed"]
            case = (engine, preset, seed)
            label = f"{path}: {case}"
            if case not in expected_rows or case in seen_rows:
                raise ValueError(f"{label}: unexpected or duplicate row")
            seen_rows.add(case)
            arm_name = ENGINE_NAMES[engine]
            budget = BUDGETS[arm_name][PRESETS.index(preset)]
            run = normalize_row(row, target, arm_name, budget, label, environment, reference)
            runs.setdefault((arm_name, budget), []).append(run)
            stage_names.update(run["stages"])
            if run["failure_stage"] is not None:
                failures.append({
                    "target": target, "seed": seed, "arm": arm_name, "budget": budget,
                    "stage": run["failure_stage"], "category": failure_category(row),
                    "exit_code": row.get("exit_code"),
                })
        if seen_rows != expected_rows:
            raise ValueError(f"{path}: missing rows {sorted(expected_rows - seen_rows)}")
    if seen != expected:
        raise ValueError(f"missing complete shards: {sorted(expected - seen)}")

    if len(source_seals) != 1 or any(len(digests) != 1 for digests in tool_digests.values()):
        raise ValueError("source seal or binary digests differ across measurements")
    if len(timeout_policy) != 1:
        raise ValueError("command timeout policy differs across measurements")

    points = {
        arm: [(budget, summarize_point(runs[(arm, budget)], targets, sorted(stage_names)))
              for budget in budgets]
        for arm, budgets in BUDGETS.items()
    }
    pairwise = {}
    for left, right in itertools.combinations(points, 2):
        pair = f"{left}_vs_{right}"
        sweeps = {name: points[name] for name in (left, right)}
        pairwise[pair] = {
            "paired_preset_differences": {
                preset: paired_difference(points[left][i][1], points[right][i][1], targets)
                for i, preset in enumerate(PRESETS)
            },
            "discrete_common_support": {metric: comparison(sweeps, metric) for metric in METRICS},
        }
    return {
        "schema": "ferrumdock-external-comparator-stage1-analysis-v1",
        "scope": {"split": "dev", "targets": targets, "seeds": SEEDS, "budget_points": BUDGETS,
                  "direct_rmsd_threshold_angstrom": THRESHOLD,
                  "command_timeout_seconds": next(iter(timeout_policy)),
                  "attempts": sum(len(rows) for rows in runs.values()),
                  "coordinate_verified_attempts": sum(
                      run["failure_stage"] is None for rows in runs.values() for run in rows
                  )},
        "source_seal": next(iter(source_seals)),
        "scheduled_targets_sha256": sha256(TARGET_ORDER),
        "binary_sha256": {name: next(iter(digests)) for name, digests in tool_digests.items()},
        "panel_manifest_sha256": {"panel_v1": sha256(PANEL_V1), "panel_v2": sha256(PANEL_V2)},
        "receipts": sorted(receipts, key=lambda row: (row["target"], row["arm"])),
        "points": {arm: dict(sweep) for arm, sweep in points.items()},
        "paired": pairwise,
        "failures": sorted(failures, key=lambda row: (row["target"], row["arm"],
                                                          row["budget"], row["seed"])),
    }


def render_markdown(result):
    scope = result["scope"]
    lines = [
        "# External comparator stage 1", "",
        f"Frozen development subset of {len(scope['targets'])} holo self-redocking targets, "
        f"{len(scope['seeds'])} seeds per target and operating point, "
        f"{scope['attempts']} command attempts overall. Direct receptor-frame heavy-atom RMSD "
        f"at or below {THRESHOLD:g} Å defines success. Every failed attempt contributes "
        "to the denominator. The analysis includes coordinate verification, target-level counts "
        "and paired differences. [Machine-readable analysis](analysis.json)",
        "", "| Arm | Budget | Top-1 successes | Top-9 successes | Failures | Median command E2E |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, sweep in result["points"].items():
        for budget, row in sweep.items():
            n = row["attempts"]
            timing = row["command_e2e_seconds"]
            median = f"{timing['median']:.4f} s" if timing["observed"] else "Unavailable"
            lines.append(
                f"| {arm} | {budget} | {row['top1']['successes']}/{n} "
                f"| {row['top9']['successes']}/{n} "
                f"| {sum(row['failure_stages'].values())} | {median} |"
            )
    jobs = {
        arm: sorted({receipt["scheduler_hardware"]["slurm"]["SLURM_ARRAY_JOB_ID"]
                     for receipt in result["receipts"] if receipt["arm"] == arm})
        for arm in ("cpu", "cuda")
    }
    models = sorted({
        model for receipt in result["receipts"] for model in receipt["scheduler_hardware"]["cpu_models"]
    })
    devices = sorted({
        receipt["scheduler_hardware"]["gpu"]["name"]
        for receipt in result["receipts"] if "gpu" in receipt["scheduler_hardware"]
    })
    counts = Counter(row["stage"] for row in result["failures"])
    build = result.get("build")
    lines.extend([
        "", "## Measured systems", "",
        f"Slurm arrays {', '.join(jobs['cpu'])} (CPU) and {', '.join(jobs['cuda'])} (CUDA). "
        f"Host CPU model {', '.join(models)}. CUDA device {', '.join(devices)}.",
        "",
        *([f"FerrumDock revision `{build['source_revision']}`, build job {build['job_id']}.", ""]
          if build else []),
        "Vina 1.2.7 used one CPU thread. FerrumDock used one pinned host CPU, resident "
        "Monte Carlo on CUDA, 15 proposals per chain, and opt00 with a local evaluation cap "
        "of 128. Low and high settings were Vina exhaustiveness 2 and 8 and FerrumDock "
        "4 and 16 chains. Each command requested nine modes. The scheduler receipts record "
        "logical-CPU placement on the hybrid host. Each target shard started with a fresh CUDA "
        "JIT cache and reused it across fresh command processes. OS cache and process warm-up "
        "conditions reflect the recorded run order. These measurements describe command latency "
        "on the tested systems. Workload throughput is outside this stage.",
        "",
        f"Timeouts {counts['timeout']}, pose-output rejections {counts['pose']}, "
        f"other failures {sum(counts.values()) - counts['timeout'] - counts['pose']}. "
        "The JSON analysis records each failure stage and exit status.",
        "",
        "The stage protocol and Slurm accounting describe the frozen workload, execution "
        "and hardware. [Protocol](PROTOCOL.md) · [Build environment](build/environment.json) · "
        "[CPU environment and sacct](measure-cpu/environment.json) · [CUDA environment and sacct](measure-cuda/environment.json)",
        "",
        "Scalar run receipts retain every seed, failure and reported RMSD. "
        "[CPU runs](measure-cpu/runs.jsonl.xz) · [CUDA runs](measure-cuda/runs.jsonl.xz)",
    ])
    lines.extend(["", "## Measured common support", "",
                  "The comparison applies a shared median command E2E cap or a shared "
                  "success-count floor within both observed ranges. Each selected setting "
                  "was measured. These development-set results reflect the recorded hardware "
                  "and engine-specific budgets.", "",
                  "| Pair | RMSD rank | At common time cap | At common quality floor |",
                  "| --- | --- | --- | --- |"])

    def compact(matches, key):
        if not matches:
            return "Unavailable"
        segments = []
        for match in matches:
            threshold = match[key]
            label = f"{threshold:.4f} s" if isinstance(threshold, float) else str(threshold)
            observed = " vs. ".join(
                f"{point['successes']} in {point['median_command_e2e_seconds']:.4f} s"
                for point in match["observed"].values()
            )
            segments.append(f"{label} → {observed}")
        return "<br>".join(segments)

    for pair, paired in result["paired"].items():
        for metric, common in paired["discrete_common_support"].items():
            if "unavailable_reason" in common:
                values = [common["unavailable_reason"]] * 2
            else:
                values = [
                    compact(common["quality_at_common_time_cap"], "median_command_e2e_seconds_cap"),
                    compact(common["time_at_common_quality_floor"], "successes_floor"),
                ]
            lines.append(f"| {pair.replace('_vs_', ' vs. ')} | {metric} | {values[0]} | {values[1]} |")
    lines.extend(["", "## Stage timing and failures", "",
                  "Times are in seconds. The observed count reports telemetry coverage. "
                  "Command E2E measures prepared-input invocation including process startup "
                  "and output generation. Prepared-input creation and analysis are outside "
                  f"that interval. Commands timed out at the configured {scope['command_timeout_seconds']:g} s limit. "
                  "Observed durations include the wait through failed attempts. "
                  "CUDA device subtimings may overlap the engine stages.", "",
                  "| Arm | Budget | Stage | Observed/attempts | Median |",
                  "| --- | ---: | --- | ---: | ---: |"])
    for arm, sweep in result["points"].items():
        for budget, row in sweep.items():
            for stage, timing in row["stage_seconds"].items():
                median = f"{timing['median']:.4f}" if timing["observed"] else "Unavailable"
                lines.append(f"| {arm} | {budget} | {stage} | {timing['observed']}/{row['attempts']} | {median} |")
    lines.extend(["", "Failure stages and input and environment receipts are in the JSON analysis.", ""])
    return "\n".join(lines)


def validate_build_receipt(path, binary_sha256):
    receipt = read_shard(path)
    if receipt.get("schema") != "fd-external-stage1-environment-v1" or receipt["stage"] != "build":
        raise ValueError(f"{path}: unexpected build environment schema")
    jobs = [job for job in receipt["jobs"] if job["binary_sha256"] == binary_sha256]
    if len(jobs) != 1:
        raise ValueError(f"{path}: expected one build job for the measured FerrumDock binary")
    job = jobs[0]
    revisions = {row.get("revision") for row in job["system_receipts"]}
    if len(revisions) != 1 or None in revisions:
        raise ValueError(f"{path}: missing or inconsistent source revision")
    return {
        "job_id": job["id"], "source_revision": next(iter(revisions)),
        "environment_sha256": sha256(path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path, help="complete worker JSON or JSON.xz files with sibling .environment.json receipts")
    parser.add_argument("--build-receipt", type=Path,
                        default=Path(__file__).with_name("build") / "environment.json")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--results-out", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.shards, frozen_targets())
    result["build"] = validate_build_receipt(args.build_receipt, result["binary_sha256"]["ferrumdock"])
    with args.json_out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with args.results_out.open("x", encoding="utf-8") as stream:
        stream.write(render_markdown(result))


if __name__ == "__main__":
    main()
