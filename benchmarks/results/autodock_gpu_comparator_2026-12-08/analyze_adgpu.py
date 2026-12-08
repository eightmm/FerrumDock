#!/usr/bin/env python3
"""Audit AutoDock-GPU measurements against the frozen development cohort."""

import argparse
from collections import Counter
from decimal import Decimal
import itertools
import json
import lzma
import math
from pathlib import Path
import sys

STAGE1 = Path(__file__).resolve().parent.parent / "external_comparator_2026-12-08"
sys.path.insert(0, str(STAGE1))
import analyze_stage1 as stage1
from collect_stage1 import encoded, failure_category, identity_hash, select, system_receipt

PRESETS = {"low": 4, "high": 16}
EVALUATIONS_PER_LGA_RUN = 2048
ADGPU_SHA256 = "37c85ec8ef0e1d6d0c1d7177f31ddc493122b625b309dc8159decf55cc064842"
NATIVE_STAGES = ("run_seconds", "idle_seconds", "processing_seconds", "job_set_seconds")
OPTIONAL_STAGES = ("cuda_setup_seconds",)
FAILURE_STAGES = {"setup", "tool", "map", "subprocess", "timeout", "provenance", "pose"}
EXPECTED_ROWS = set(itertools.product(PRESETS, stage1.SEEDS))
METRICS = stage1.METRICS


def classify(top1, top9):
    return {
        metric: value is not None and value <= stage1.THRESHOLD
        for metric, value in zip(METRICS, (top1, top9))
    }


def optional_nonnegative(value, label):
    return None if value is None else stage1.nonnegative(value, label)


def baseline_rows(targets, manifest):
    checksums = {
        name: checksum for checksum, name in (
            line.split(maxsplit=1) for line in (STAGE1 / "SHA256SUMS").read_text().splitlines()
        )
    }
    archives = {
        "cpu": ("vina", "fd-cpu"),
        "cuda": ("fd-cuda",),
    }
    results = {}
    evidence = {}
    for arm, engines in archives.items():
        relpath = f"measure-{arm}/runs.jsonl.xz"
        path = STAGE1 / relpath
        digest = stage1.sha256(path)
        if digest != checksums[relpath]:
            raise ValueError(f"{path}: merged stage-one checksum differs")
        evidence[relpath] = digest
        expected = set(itertools.product(targets, engines, PRESETS, stage1.SEEDS))
        with lzma.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                target, engine, preset, seed = (
                    row["target"], row["engine"], row["preset"], row["seed"]
                )
                key = (target, engine, preset, seed)
                if key not in expected:
                    raise ValueError(f"{path}: unexpected or duplicate baseline key {key}")
                expected.remove(key)
                if (
                    not row["complete"] or row["smoke"] or not row["reference_verified"]
                    or row["inputs"] != input_digests(manifest[target])
                ):
                    raise ValueError(f"{path}: invalid baseline cohort receipt {key}")
                if row["success"]:
                    ranks = row["direct_rmsd_by_rank"]
                    if not ranks or ranks[0] != row["top1_direct"] or min(ranks) != row["top9_direct"]:
                        raise ValueError(f"{path}: inconsistent archived RMSD {key}")
                elif row["top1_direct"] is not None or row["top9_direct"] is not None:
                    raise ValueError(f"{path}: failed baseline row has RMSD {key}")
                results[(target, stage1.ENGINE_NAMES[engine], preset, seed)] = (
                    classify(row["top1_direct"], row["top9_direct"])
                    | {"wall_seconds": optional_nonnegative(row["wall_seconds"], key),
                       "failure_stage": row["failure_stage"]}
                )
        if expected:
            raise ValueError(f"{path}: missing {len(expected)} baseline rows")
    return results, evidence


def input_digests(target):
    return {name: item["sha256"] for name, item in target["files"].items()}


def summarize_preset(rows, targets, map_seconds):
    latency = stage1.distribution
    per_target = {}
    effort = sorted({metric for row in rows.values() for metric in row["effort"]})
    for target in targets:
        group = [rows[target, seed] for seed in stage1.SEEDS]
        command = [r["wall_seconds"] for r in group]
        preprocessing = map_seconds[target]
        combined = [v + preprocessing if v is not None and preprocessing is not None else None for v in command]
        per_target[target] = {
            "attempts": len(group),
            **{metric: sum(r[metric] for r in group) for metric in METRICS},
            "failures": sum(r["failure_stage"] is not None for r in group),
            "command_e2e_seconds": latency(command),
            "map_generation_seconds": preprocessing,
            "single_command_plus_map_seconds": latency(combined),
            "ten_commands_plus_one_map_component_sum_seconds": (
                math.fsum(command) + preprocessing
                if preprocessing is not None and all(v is not None for v in command) else None
            ),
        }
    return {
        "attempts": len(rows),
        **{metric: sum(row[metric] for row in rows.values()) for metric in METRICS},
        "failure_stages": dict(Counter(row["failure_stage"] for row in rows.values() if row["failure_stage"])),
        "command_e2e_seconds": latency([row["wall_seconds"] for row in rows.values()]),
        "single_command_plus_map_seconds": latency([
            row["wall_seconds"] + map_seconds[target]
            if row["wall_seconds"] is not None and map_seconds[target] is not None else None
            for (target, _), row in rows.items()
        ]),
        "stage_seconds": {
            stage: latency([row["stages"].get(stage) for row in rows.values()]) for stage in (*NATIVE_STAGES, *OPTIONAL_STAGES)
        },
        "effort": {metric: latency([row["effort"].get(metric) for row in rows.values()])
                   for metric in effort},
        "targets": per_target,
    }


def compare(baselines, measured, targets):
    results = {}
    for arm, budgets in stage1.BUDGETS.items():
        series = {}
        for preset, budget in zip(PRESETS, budgets):
            baseline = {(target, seed): baselines[target, arm, preset, seed]
                        for target, seed in itertools.product(targets, stage1.SEEDS)}
            adgpu = measured[preset]
            deltas = {
                metric: {
                    target: sum(adgpu[target, seed][metric] - baseline[target, seed][metric]
                                for seed in stage1.SEEDS) / len(stage1.SEEDS)
                    for target in targets
                } for metric in METRICS
            }
            series[preset] = {
                "preset_pairing": "Same target/seed and ordinal preset; engine effort is not calibrated",
                "attempts": len(baseline),
                "baseline_budget": budget,
                **{metric: sum(row[metric] for row in baseline.values()) for metric in METRICS},
                "baseline_command_e2e_seconds": stage1.distribution(
                    [row["wall_seconds"] for row in baseline.values()]
                ),
                "baseline_failure_stages": dict(Counter(
                    row["failure_stage"] for row in baseline.values() if row["failure_stage"]
                )),
                "adgpu_minus_baseline_per_target_rate": deltas,
            }
        results[arm] = series
    return results


def observed_support(presets, comparators):
    def overlap(left, right):
        if any(value is None for value in left + right):
            return None
        lower, upper = max(min(left), min(right)), min(max(left), max(right))
        return [lower, upper] if lower <= upper else None

    result = {}
    for arm, points in comparators.items():
        result[arm] = {
            f"{metric}_success_count_overlap": overlap(
                [point[metric] for point in presets.values()],
                [point[metric] for point in points.values()],
            ) for metric in METRICS
        }
        result[arm]["command_e2e_median_seconds_overlap"] = overlap(
            [point["command_e2e_seconds"].get("median") for point in presets.values()],
            [point["baseline_command_e2e_seconds"].get("median") for point in points.values()],
        )
        result[arm]["matched_effort_available"] = False
    return result


def normalize_row(row, reference, label):
    preset, seed = row["preset"], row["seed"]
    if row["engine"] != "adgpu" or type(seed) is not int or type(row["success"]) is not bool:
        raise ValueError(f"{label}: invalid engine or terminal row")
    failure = row["failure_stage"]
    wall = optional_nonnegative(row["wall_seconds"], label)
    if row.get("argv"):
        expected = {"--seed": seed, "--nrun": PRESETS[preset], "--nev": EVALUATIONS_PER_LGA_RUN,
                    "--heuristics": 0, "--autostop": 0, "--lsmet": "ad", "--devnum": 1,
                    "--clustering": 1, "--rmstol": 2, "--hsym": 1,
                    "--output-cluster-poses": "all", "--dlgoutput": 1, "--xmloutput": 1}
        if any(stage1.option(row["argv"], flag) != str(value) for flag, value in expected.items()):
            raise ValueError(f"{label}: command differs from frozen configuration")
    effort = {key: optional_nonnegative(value, label) for key, value in (row["effort"] or {}).items()}
    if row["success"]:
        if (failure is not None or row["failure"] is not None or wall is None
            or row.get("exit_code") != 0 or row["backend"] != "cuda" or not row.get("argv")):
            raise ValueError(f"{label}: contradictory success")
        if (
            effort["runs_completed"] != PRESETS[preset]
            or effort["evaluations_requested_per_run"] != EVALUATIONS_PER_LGA_RUN
            or not set(NATIVE_STAGES) <= row["stages"].keys() <= set(NATIVE_STAGES + OPTIONAL_STAGES)
        ):
            raise ValueError(f"{label}: missing or inconsistent native timings or effort")
        audited = stage1.recompute_rmsd(row, reference, label)
        ranks = row["direct_rmsd_by_rank"]
        if len(ranks) != len(audited) or any(
            not math.isclose(value, stage1.nonnegative(reported, label), abs_tol=1e-12, rel_tol=1e-12)
            for value, reported in zip(audited, ranks)
        ):
            raise ValueError(f"{label}: independently recomputed RMSD differs")
        if ranks[0] != row["top1_direct"] or min(ranks) != row["top9_direct"]:
            raise ValueError(f"{label}: ranked RMSD summary differs")
        run_ids = row["rank_run_ids"]
        if len(run_ids) != len(ranks) or len(set(run_ids)) != len(run_ids) or any(
            type(run_id) is not int or not 1 <= run_id <= PRESETS[preset] for run_id in run_ids
        ):
            raise ValueError(f"{label}: invalid ranked LGA run linkage")
        quality = classify(audited[0], min(audited))
        pose_sha256 = identity_hash(encoded(row["heavy_xyz_by_rank"]))
    else:
        if failure not in FAILURE_STAGES or not row["failure"] or any(
            row[field] is not None for field in ("top1_direct", "top9_direct")
        ):
            raise ValueError(f"{label}: incomplete failed attempt")
        if row["pose_count"] or row.get("heavy_xyz_by_rank"):
            raise ValueError(f"{label}: failed attempt contains audited poses")
        quality = classify(None, None)
        pose_sha256 = None
    return {
        **quality, "wall_seconds": wall, "failure_stage": failure,
        "failure_category": failure_category(row) if failure else None,
        "pose_count": row["pose_count"], "coordinate_payload_sha256": pose_sha256,
        "effort": effort,
        "stages": {key: optional_nonnegative(value, label)
                   for key, value in (row["stages"] or {}).items()},
    }


def crystal_reference(shard, label):
    raw = shard["reference_json"]
    if identity_hash(raw) != shard["inputs"]["crystal_ligand_heavy.json"]:
        raise ValueError(f"{label}: crystal reference disagrees with frozen digest")
    atoms = sorted(json.loads(raw), key=lambda atom: atom["serial"])
    if not atoms or len({atom["serial"] for atom in atoms}) != len(atoms):
        raise ValueError(f"{label}: invalid crystal reference atom identities")
    return [stage1.coordinates(atom["coords"], label) for atom in atoms]


def audit_geometry(geometry, label):
    spacing = Decimal(geometry["spacing"])
    policy = geometry["policy"]
    intervals = geometry["intervals"]
    if spacing != Decimal("0.25") or policy not in {"cover", "exact"}:
        raise ValueError(f"{label}: unexpected grid spacing or policy")
    if len(intervals) != 3 or any(
        type(n) is not int or not 0 < n <= 254 or n % 2 for n in intervals
    ):
        raise ValueError(f"{label}: invalid AutoGrid grid interval counts")
    vectors = [
        [Decimal(value) for value in geometry[field]]
        for field in ("frozen_center", "frozen_size", "actual_center", "actual_size",
                      "actual_lower", "actual_upper", "lower_extension", "upper_extension",
                      "center_delta", "size_delta")
    ]
    for values in zip(intervals, *vectors, strict=True):
        n, center, width, grid_center, grid_width, lower, upper, low_ext, high_ext, offset, expansion = values
        if (
            not all(value.is_finite() for value in values[1:]) or width <= 0
            or grid_width != spacing * n or offset != grid_center - center
            or expansion != grid_width - width or abs(offset) > Decimal("0.0005")
            or lower != grid_center - grid_width / 2 or upper != grid_center + grid_width / 2
            or low_ext != center - width / 2 - lower or high_ext != upper - center - width / 2
            or min(low_ext, high_ext) < 0 or min(low_ext, high_ext) >= spacing
            or (policy == "exact" and (low_ext != 0 or high_ext != 0))
        ):
            raise ValueError(f"{label}: requested and actual grid geometry are inconsistent")
    return geometry


def audit_map(path, shard, target, expected):
    digest = stage1.sha256(path)
    receipt = stage1.read_shard(path)
    if digest != shard["map_receipt_sha256"] and (
        receipt["success"] or shard["map_receipt_sha256"] is not None
    ):
        raise ValueError(f"{path}: AutoDock-GPU worker and map receipt hashes disagree")
    if receipt["schema"] != "fd-adgpu-map-v1" or receipt["target"] != target:
        raise ValueError(f"{path}: map receipt has wrong schema or target")
    if not isinstance(receipt["success"], bool) or receipt["success"] != (receipt["failure_stage"] is None):
        raise ValueError(f"{path}: inconsistent terminal map state")
    inputs = receipt["inputs"]
    if any(name not in expected or evidence != expected[name] for name, evidence in inputs.items()):
        raise ValueError(f"{path}: map receipt has unexpected frozen input")
    geometry = receipt["geometry"]
    if receipt["success"]:
        if inputs != expected or receipt["tools"]["autogrid"]["version"] != "4.2.6":
            raise ValueError(f"{path}: successful mapping lacks frozen input and tool verification")
        if "receptor.maps.fld" not in receipt["files"] or receipt.get("exit_code") != 0:
            raise ValueError(f"{path}: map receipt lacks confirmed AutoGrid output")
        audit_geometry(geometry, path)
    build_time = stage1.nonnegative(receipt["build_wall_seconds"], path)
    process_time = optional_nonnegative(receipt["wall_seconds"], path)
    if (receipt["success"] and process_time is None) or (process_time is not None and process_time > build_time):
        raise ValueError(f"{path}: incomplete or inconsistent map timing")
    return {
        "sha256": digest, "success": receipt["success"], "failure_stage": receipt["failure_stage"],
        "failure_category": receipt.get("failure"), "geometry": geometry,
        "build_wall_seconds": build_time, "autogrid_wall_seconds": process_time,
        "tools": receipt["tools"], "inputs": inputs, "files": {
            name: select(data, ("sha256", "bytes", "sample_count")) for name, data in receipt["files"].items()
        },
    }


def summarize(shards, maps_root, gpu_environment):
    targets = stage1.frozen_targets()
    manifest = json.loads(stage1.PANEL_V1.read_text())["targets"]
    baseline, baseline_evidence = baseline_rows(targets, manifest)
    measured = {preset: {} for preset in PRESETS}
    maps, workers, failures = {}, {}, []
    gpu_raw = stage1.read_shard(gpu_environment)
    gpu_receipt = system_receipt(gpu_environment) | select(gpu_raw, ("box_policy", "stage"))
    policy = gpu_raw["box_policy"]
    if (
        len(gpu_receipt["affinity"]) != 1 or not gpu_receipt.get("gpu")
        or (gpu_raw["stage"], gpu_raw["phase"]) != ("dock", "measure")
        or policy not in {"cover", "exact"}
    ):
        raise ValueError(f"{gpu_environment}: expected one pinned CPU and one visible GPU in measure")
    timeout_policy = set()
    expected_manifest = stage1.sha256(stage1.PANEL_V1)
    target_order = stage1.TARGET_ORDER.read_text().splitlines()
    for path in shards:
        shard = stage1.read_shard(path)
        target = shard["target"]
        if (
            shard.get("schema") != "fd-adgpu-v1" or shard.get("complete") is not True
            or shard.get("smoke") is not False or target not in targets or target in workers
            or shard.get("manifest_sha256") != expected_manifest or shard.get("engine") != "adgpu"
        ):
            raise ValueError(f"{path}: invalid, duplicate, or incomplete measure shard")
        timeout_policy.add(stage1.nonnegative(shard["timeout_seconds"], path))
        worker = shard["environment"]
        if worker["node"] != gpu_receipt["host"] or worker["affinity"] != gpu_receipt["affinity"]:
            raise ValueError(f"{path}: worker host or pinned CPU differs from dock job")
        for key in ("SLURM_JOB_ID", "SLURM_JOB_GPUS", "SLURM_CPUS_PER_TASK", "CUDA_VISIBLE_DEVICES"):
            if worker["variables"][key] != gpu_raw["slurm"][key]:
                raise ValueError(f"{path}: worker differs from dock job on {key}")
        tool = worker.get("tool")
        if tool and tool.get("sha256") != ADGPU_SHA256:
            raise ValueError(f"{path}: wrong AutoDock-GPU binary")
        if worker.get("gpu_index_uuid_name_driver") and (
            [v.strip() for v in worker["gpu_index_uuid_name_driver"].split(",")]
            != [v.strip() for v in gpu_raw["gpu"].split(",")[:4]]
        ):
            raise ValueError(f"{path}: worker and allocation GPU identity differ")
        expected_inputs = input_digests(manifest[target])
        if any(expected_inputs.get(name) != digest for name, digest in shard["inputs"].items()):
            raise ValueError(f"{path}: AutoDock-GPU input differs from frozen manifest")
        target_map = audit_map(
            maps_root / target / "map_receipt.json", shard, target, manifest[target]["files"]
        )
        maps[target] = target_map
        map_environment = maps_root / f"{target}.environment.json"
        map_raw = stage1.read_shard(map_environment)
        map_system = system_receipt(map_environment) | select(map_raw, ("box_policy", "stage"))
        if (
            len(map_system["affinity"]) != 1 or map_system["target"] != target
            or (map_raw["stage"], map_raw["phase"], map_raw["box_policy"]) != ("maps", "measure", policy)
            or map_raw["source_seal"] != gpu_raw["source_seal"]
            or map_raw["slurm"]["SLURM_ARRAY_TASK_ID"] != str(target_order.index(target))
            or (target_map["success"] and target_map["geometry"]["policy"] != policy)
        ):
            raise ValueError(f"{map_environment}: map job scope, target, source, or CPU binding differs")
        maps[target]["environment"] = map_system
        maps[target]["environment_sha256"] = stage1.sha256(map_environment)
        reference = None
        if target_map["success"]:
            if shard["inputs"] != expected_inputs:
                raise ValueError(f"{path}: successful mapping needs the complete frozen input receipt")
            reference = crystal_reference(shard, path)
        seen = set()
        worker_rows = []
        for row in shard["rows"]:
            key = (row["preset"], row["seed"])
            label = f"{path}: {key}"
            if key not in EXPECTED_ROWS or key in seen:
                raise ValueError(f"{label}: unexpected or duplicate measurement")
            seen.add(key)
            eligible = target_map["success"]
            if row["success"] and (not tool or not worker.get("gpu_index_uuid_name_driver")):
                raise ValueError(f"{label}: successful result without engine and device provenance")
            if not eligible and (row["success"] or row["wall_seconds"] is not None):
                raise ValueError(f"{label}: docking ran after map validation failed")
            audited = normalize_row(row, reference, label)
            measured[key[0]][target, key[1]] = audited
            worker_rows.append({
                "preset": key[0], "seed": key[1], "pose_count": audited["pose_count"],
                "coordinate_payload_sha256": audited["coordinate_payload_sha256"],
            })
            if audited["failure_stage"]:
                failures.append({
                    "target": target, "preset": key[0], "seed": key[1],
                    "stage": audited["failure_stage"], "category": audited["failure_category"],
                })
        if seen != EXPECTED_ROWS:
            raise ValueError(f"{path}: missing attempts {sorted(EXPECTED_ROWS - seen)}")
        workers[target] = {"shard": path.name, "sha256": stage1.sha256(path),
                           "tool": select(tool, ("sha256", "source_revision")) if tool else None,
                           "coordinate_audit": worker_rows}
    if set(workers) != set(targets):
        raise ValueError(f"missing terminal targets {sorted(set(targets) - set(workers))}")

    if len(timeout_policy) != 1 or min(timeout_policy) <= 0:
        raise ValueError("inconsistent docking timeout policy")
    map_seconds = {target: item["build_wall_seconds"] if item["success"] else None
                   for target, item in maps.items()}
    presets = {preset: summarize_preset(rows, targets, map_seconds) for preset, rows in measured.items()}
    combined = {}
    for target in targets:
        sums = [point["targets"][target]["ten_commands_plus_one_map_component_sum_seconds"]
                for point in presets.values()]
        combined[target] = (
            math.fsum(sums) - map_seconds[target] if all(value is not None for value in sums) else None
        )
    comparators = compare(baseline, measured, targets)
    return {
        "schema": "fd-adgpu-analysis-v1",
        "scope": {"targets": targets, "seeds": stage1.SEEDS, "attempts": len(targets) * len(EXPECTED_ROWS),
                  "presets_lga_runs": PRESETS, "evaluations_per_lga_run": EVALUATIONS_PER_LGA_RUN,
                  "direct_rmsd_threshold_angstrom": stage1.THRESHOLD,
                  "command_timeout_seconds": next(iter(timeout_policy)),
                  "box_policy": policy, "panel_v1_sha256": expected_manifest},
        "prior_stage": {"source": "merged external comparator stage #146",
                        "scalar_archive_sha256": baseline_evidence},
        "gpu_environment": gpu_receipt,
        "gpu_environment_sha256": stage1.sha256(gpu_environment),
        "worker_receipts": workers,
        "map_receipts": maps,
        "map_timing_seconds": {
            "build_all_attempts": stage1.distribution([row["build_wall_seconds"] for row in maps.values()]),
            "build_successful": stage1.distribution(list(map_seconds.values())),
            "autogrid": stage1.distribution([row["autogrid_wall_seconds"] for row in maps.values()]),
        },
        "presets": presets,
        "twenty_commands_plus_one_map_component_sum_seconds_by_target": combined,
        "comparisons": comparators,
        "observed_support": observed_support(presets, comparators),
        "failures": sorted(failures, key=lambda row: (row["target"], row["preset"], row["seed"])),
    }


def median_text(distribution):
    return f"{distribution['median']:.4f}" if distribution["observed"] else "Unavailable"


def render(result):
    scope, presets = result["scope"], result["presets"]
    gpu = result["gpu_environment"]["gpu"]
    failures = Counter(row["stage"] for row in result["failures"])
    geometries = [row["geometry"] for row in result["map_receipts"].values() if row["success"]]
    lines = [
        "# AutoDock-GPU comparator", "",
        f"Frozen development cohort of {len(scope['targets'])} holo self-redocking targets and "
        f"{len(scope['seeds'])} seeds per target and preset. The analysis covers {scope['attempts']} "
        "planned AutoDock-GPU attempts. Direct receptor-frame heavy-atom RMSD at or below 2 Å "
        "defines top-1 or top-9 success. Every failure contributes to the planned denominator. "
        "Top-9 uses the best RMSD among up to nine poses returned by each engine. AutoDock-GPU "
        "ranks cluster representatives, so its four-run preset can contribute at most four poses "
        "to that metric. [Machine-readable analysis](analysis.json)",
        "",
        "AutoDock-GPU 1.6 scored with AD4 using a requested threshold of "
        f"{scope['evaluations_per_lga_run']:,} evaluations per LGA run. Cross-engine quality uses pose RMSD. "
        "The CPU Vina and FerrumDock CPU/CUDA rows come from the merged stage-one experiment. "
        "[Protocol](PROTOCOL.md) · [Merged comparator results](../external_comparator_2026-12-08/RESULTS.md)",
        "",
        "| Arm | Preset and budget | Top-1 | Top-9 | Failures | Median command seconds |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for preset, point in presets.items():
        n = point["attempts"]
        lines.append(
            f"| AutoDock-GPU | {preset}, {scope['presets_lga_runs'][preset]} LGA runs | "
            f"{point['top1']}/{n} | {point['top9']}/{n} | "
            f"{sum(point['failure_stages'].values())} | {median_text(point['command_e2e_seconds'])} |"
        )
    for arm, series in result["comparisons"].items():
        for preset, point in series.items():
            n = point["attempts"]
            lines.append(
                f"| {arm} | {preset}, {point['baseline_budget']} | "
                f"{point['top1']}/{n} | {point['top9']}/{n} | "
                f"{sum(point['baseline_failure_stages'].values())} | "
                f"{median_text(point['baseline_command_e2e_seconds'])} |"
            )
    lines.extend([
        "", "Each paired comparison uses the same target and seed at the same ordinal preset. "
        "LGA run limits, Vina exhaustiveness, and FerrumDock chains specify different "
        "amounts of search work. Matched-effort speedup is unavailable. "
        "The reported timings characterize each tested command and hardware allocation. "
        "The JSON analysis records observed ranges of common support without interpolating "
        "between preset measurements.", "", "## AutoGrid geometry and preprocessing", "",
    ])
    if geometries:
        max_center_delta = max(abs(Decimal(value)) for g in geometries for value in g["center_delta"])
        max_width_delta = max(Decimal(value) for g in geometries for value in g["size_delta"])
        max_face_extension = max(
            Decimal(value) for g in geometries for side in ("lower_extension", "upper_extension")
            for value in g[side]
        )
        expanded = sum(any(Decimal(value) for value in g["size_delta"]) for g in geometries)
        policies = ", ".join(sorted({g["policy"] for g in geometries}))
        lines.append(
            f"Grid policy `{policies}` at 0.25 Å spacing. Validated grids enclosed the requested "
            f"frozen box on every axis. {expanded}/{len(geometries)} validated grids expanded at "
            f"least one axis. Maximum absolute center displacement was {max_center_delta:f} Å "
            f"and maximum full-width increase was {max_width_delta:f} Å. The maximum single-face "
            f"extension was {max_face_extension:f} Å. The two face extensions can differ because "
            "of center rounding. Axis order is x, y, z. [Map receipts](build-maps/maps.jsonl.xz)"
        )
    else:
        lines.append("Validated AutoGrid geometry was unavailable for the entire cohort.")
    lines.extend([
        "", "| Target | Signed center shift (Å) | Actual axis bounds (Å) | Actual widths (Å) | Added widths (Å) |",
        "| --- | --- | --- | --- | --- |",
    ])
    for target in scope["targets"]:
        receipt = result["map_receipts"][target]
        if not receipt["success"]:
            lines.append(f"| {target} | Unavailable | Unavailable | Unavailable | Unavailable |")
            continue
        g = receipt["geometry"]
        shifts = ", ".join(f"{Decimal(value):+f}" for value in g["center_delta"])
        bounds = ", ".join(f"[{lower}, {upper}]" for lower, upper in zip(g["actual_lower"], g["actual_upper"]))
        widths = ", ".join(g["actual_size"])
        expansions = ", ".join(g["size_delta"])
        lines.append(f"| {target} | {shifts} | {bounds} | {widths} | {expansions} |")
    lines.extend([
        "",
        f"Maps were successfully built for {len(geometries)}/{len(scope['targets'])} targets. "
        f"Median observed AutoGrid subprocess time was "
        f"{median_text(result['map_timing_seconds']['autogrid'])} s. Median full preprocessing "
        f"time over successful maps was {median_text(result['map_timing_seconds']['build_successful'])} s. "
        "A successful map set was reused across all commands for the target. The table reports "
        "the component sum for a single command with one map build. The analysis also gives per-target "
        "command medians and the sum of ten commands plus one map build per preset. Component sums "
        "exclude queue time and gaps between measured components.",
        "", "| AutoDock-GPU preset | Command plus one map median seconds | Observable sums |",
        "| --- | ---: | ---: |",
    ])
    for preset, point in presets.items():
        sums = point["single_command_plus_map_seconds"]
        lines.append(f"| {preset} | {median_text(sums)} | {sums['observed']}/{point['attempts']} |")
    lines.extend([
        "", "| Target | Successful map build (s) | Low median command (s) | High median command (s) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for target in scope["targets"]:
        low, high = (presets[preset]["targets"][target] for preset in ("low", "high"))
        map_seconds = low["map_generation_seconds"]
        map_text = f"{map_seconds:.4f}" if map_seconds is not None else "Unavailable"
        lines.append(
            f"| {target} | {map_text} | {median_text(low['command_e2e_seconds'])} "
            f"| {median_text(high['command_e2e_seconds'])} |"
        )
    lines.extend([
        "", "## AutoDock-GPU timing and failures", "",
        f"CUDA device {gpu['name']}, driver {gpu['driver']}. The GPU task used one pinned host CPU. "
        f"Command E2E covers subprocess launch through exit or the {scope['command_timeout_seconds']:g} s timeout. "
        "Internal stage timings are shown where available and may overlap. [Map environment and accounting](build-maps/environment.json) · "
        "[Dock environment and accounting](dock/environment.json) · [Scalar runs](dock/runs.jsonl.xz)",
        "", "| Preset | Stage | Observed / planned | Median seconds |",
        "| --- | --- | ---: | ---: |",
    ])
    for preset, point in presets.items():
        for name, timing in point["stage_seconds"].items():
            lines.append(
                f"| {preset} | {name} | {timing['observed']}/{point['attempts']} | {median_text(timing)} |"
            )
    lines.extend([
        "", "The native report gives the realized floor of mean energy evaluations per LGA run "
        "for each command. The requested threshold was "
        f"{scope['evaluations_per_lga_run']:,} evaluations per run. The earlier exact-box 1C86 "
        "smoke command reported a floor mean of 14,292 realized evaluations per run. The table below uses only "
        "the COVER measurement cohort. [Exact-box smoke receipts](smoke-dock/runs.jsonl.xz)", "",
        "| Preset | Observed / planned | Min | Median | P90 | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for preset, point in presets.items():
        observed = point["effort"].get("evaluations_per_run_floor_mean", {"observed": 0})
        values = " | ".join(
            f"{observed[key]:,g}" if observed["observed"] else "Unavailable"
            for key in ("min", "median", "p90", "max")
        )
        lines.append(f"| {preset} | {observed['observed']}/{point['attempts']} | {values} |")
    failure_text = ", ".join(f"{name} {count}" for name, count in sorted(failures.items())) or "0"
    lines.extend(["", f"AutoDock-GPU failed attempts by stage were {failure_text}.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-root", type=Path, required=True)
    parser.add_argument("--gpu-environment", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--results-out", type=Path, required=True)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    result = summarize(args.shards, args.maps_root, args.gpu_environment)
    with args.json_out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    with args.results_out.open("x", encoding="utf-8") as output:
        output.write(render(result))


if __name__ == "__main__":
    main()
