#!/usr/bin/env python3
"""Validate the frozen CUDA resident-MC sweep and summarize measured settings."""

import argparse
from collections import Counter
import importlib.util
import itertools
import json
import lzma
import math
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "search_vs_scoring_full_2026-12-09"
ADGPU = HERE.parent / "autodock_gpu_comparator_2026-12-08"
spec = importlib.util.spec_from_file_location("full_classification", FULL / "analyze.py")
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)
from collect_stage1 import encoded, identity_hash, select

BASE_SETTING = (16, 15)
PRIMARY_SETTINGS = ((32, 15), (64, 15), (128, 15))
METRICS = ("top1", "top9")
SEEDS = full.SEEDS
LIMIT = full.RMSD_LIMIT
BOOTSTRAP_SEED = 20261209
BOOTSTRAP_DRAWS = 10000


def name(setting):
    return f"c{setting[0]}-s{setting[1]}"


def optional_nonnegative(value, label):
    return full.diagnostic.nonnegative(value, label) if value is not None else None


def verify_archive(directory, relative):
    checksums = {
        filename: digest for digest, filename in (
            line.split(maxsplit=1) for line in (directory / "SHA256SUMS").read_text().splitlines()
        )
    }
    path = directory / relative
    observed = full.diagnostic.sha256(path)
    if observed != checksums[relative]:
        raise ValueError(f"{path}: archive digest differs from merged evidence")
    return path, observed


def baseline_data():
    original, digests = full.diagnostic.baseline()
    targets = sorted({key[0] for key in original})
    expected = set(itertools.product(targets, SEEDS))
    fd_archive, digest = verify_archive(FULL, "attempts.jsonl.xz")
    digests = {"#146": digests, "#151": {fd_archive.name: digest}, "#147": {}}
    diagnoses = {(row["target"], row["seed"]): row for row in full.diagnostic.read_jsonl(fd_archive)
                 if row["engine"] == "fd-cuda" and row["preset"] == "high"}
    if set(diagnoses) != expected:
        raise ValueError("#151 CUDA-16 diagnosis archive does not cover all 240 attempts")
    baseline, vina = [], []
    for target, seed in sorted(expected):
        source = original[target, "fd-cuda", "high", seed]
        diag = diagnoses[target, seed]
        archive_heavy = source["pose_verification"]["coordinate_payload_sha256"]
        if (
            not source["success"] or diag["archive_heavy_pose_match"] != "exact"
            or diag["observed_coordinate_payload_sha256"] != archive_heavy
            or (diag["top1_direct"], diag["top9_direct"]) != (source["top1_direct"], source["top9_direct"])
        ):
            raise ValueError(f"#146 and #151 CUDA-16 pose provenance differs for {target}/{seed}")
        baseline.append({
            "target": target, "seed": seed, "engine": "fd-cuda", "chains": 16, "steps": 15,
            "preset": name(BASE_SETTING), "status": "success", "source": "#146/#151",
            "top1_direct": source["top1_direct"], "top9_direct": source["top9_direct"],
            "wall_seconds": source["wall_seconds"], "search_seconds": source["stages"]["search_ms"] / 1000,
            "pose_count": source["pose_count"], "observed_coordinate_payload_sha256": archive_heavy,
            "stages": source["stages"], "effort": source["effort"],
        } | select(diag, ("classification", "best_found_minus_crystal_kcal_mol", "objective_sha256",
                          "crystal_minimized_direct_rmsd", "gap_sign")))
        vina.append(original[target, "vina", "high", seed])
    map_archive, map_digest = verify_archive(ADGPU, "build-maps/maps.jsonl.xz")
    ad_archive, ad_digest = verify_archive(ADGPU, "dock/runs.jsonl.xz")
    digests["#147"] = {"build-maps/maps.jsonl.xz": map_digest, "dock/runs.jsonl.xz": ad_digest}
    map_times = {row["target"]: row["build_wall_seconds"] if row["success"] else None
                 for row in full.diagnostic.read_jsonl(map_archive)}
    seen = set()
    adgpu = []
    for row in full.diagnostic.read_jsonl(ad_archive):
        if row["preset"] != "high":
            continue
        target, seed = row["target"], row["seed"]
        if (target, seed) not in expected or (target, seed) in seen:
            raise ValueError("#147 AutoDock-GPU high archive has duplicate or unexpected keys")
        if row["inputs"] != original[target, "fd-cuda", "high", seed]["inputs"]:
            raise ValueError("#147 AutoDock-GPU frozen inputs differ")
        seen.add((target, seed))
        map_seconds = map_times[target]
        command = row["wall_seconds"]
        adgpu.append(row | {
            "single_command_plus_map_seconds": map_seconds + command
            if map_seconds is not None and command is not None else None,
        })
    if seen != expected or set(map_times) != set(targets):
        raise ValueError("#147 high cohort or map time coverage differs")
    return original, targets, baseline, vina, adgpu, digests


def check_crystals(private, targets, original):
    results = {}
    root = private / name(PRIMARY_SETTINGS[0]) / "crystal"
    for target in targets:
        path = root / f"{target}.json"
        row = full.read(path)
        if row["type"] != "crystal" or row["target"] != target:
            raise ValueError(f"{path}: crystal identity differs")
        if row["status"] == "measured":
            expected = {"scoring": "vina", "backend": "cpu", "precision": "fp64", "mode": "direct",
                        "optimizer": "opt00", "objective": "search_objective", "local_evals": 128}
            if (
                any(row["policy"][field] != value for field, value in expected.items())
                or row["policy"]["inputs"] != original[target, "fd-cuda", "high", SEEDS[0]]["inputs"]
                or identity_hash(encoded(row["policy"])) != row["objective_sha256"]
            ):
                raise ValueError(f"{path}: crystal objective differs")
        elif row["status"] not in {"timeout", "failure"} or not row["reason"]:
            raise ValueError(f"{path}: unexpected crystal terminal status")
        results[target] = row
    return results


def hit(row, metric):
    value = row.get(f"{metric}_direct")
    return value is not None and value <= LIMIT


def check_key(receipt, setting, target, seed, kind, path):
    expected = (target, "fd-cuda", name(setting), seed)
    if (
        receipt.get("type") != kind or full.diagnostic.run_key(receipt) != expected
        or (receipt["chains"], receipt["steps"]) != setting
    ):
        raise ValueError(f"{path}: receipt key or budget differs")


def check_memory(memory, label):
    if memory is None:
        return
    if memory["scope"] != "device" or type(memory["samples"]) is not int or memory["samples"] < 1:
        raise ValueError(f"{label}: invalid device memory sampling metadata")
    for field in ("baseline_used_bytes", "peak_used_bytes", "peak_minus_baseline_bytes", "interval_seconds"):
        full.diagnostic.nonnegative(memory[field], label)
    if memory["peak_used_bytes"] - memory["baseline_used_bytes"] != memory["peak_minus_baseline_bytes"]:
        raise ValueError(f"{label}: inconsistent device sample peaks")


def check_dock(root, case, setting, original, target, seed):
    path = root / "dock" / target / "fd-cuda" / f"{seed}.json"
    row = full.read(path)
    check_key(row, setting, target, seed, "dock", path)
    if row["status"] not in {"success", "failure", "timeout"} or row["timeout_seconds"] != 150:
        raise ValueError(f"{path}: invalid dock terminal state or timeout")
    status = row["status"]
    value = row["wall_seconds"] if status == "success" else row.get("wall_seconds")
    wall = optional_nonnegative(value, path)
    optional_nonnegative(row.get("max_rss_kib"), path)
    check_memory(row.get("gpu_memory"), path)
    if status == "success":
        if wall is None or row["input_sha256"] != original["inputs"]:
            raise ValueError(f"{path}: missing command timer or frozen input provenance")
        expected = dict(backend="cuda", seed=seed, exhaustiveness=setting[0],
                        mc_steps_per_chain=setting[1], local_max_evaluations=128, optimizer="opt00",
                        num_modes=9, search_execution="resident-mc", search_strategy="mc-chains@1",
                        cuda_kernels="rust", cuda_mapping="warp-per-chain")
        if any(row["configuration"].get(field) != value for field, value in expected.items()):
            raise ValueError(f"{path}: native runtime does not match scheduled budget")
        poses = root / "poses" / target / "fd-cuda" / f"{seed}.pdbqt"
        full.audit_current_poses(poses, case, row)
        full.diagnostic.nonnegative(row["stages"]["search_ms"], path)
        effort = row["effort"]
        if (
            effort["chains_requested"] != setting[0]
            or effort["mc_proposals_requested"] != math.prod(setting)
            or not 0 <= effort["chains_completed"] <= setting[0]
            or not 0 <= effort["mc_proposals_completed"] <= math.prod(setting)
        ):
            raise ValueError(f"{path}: inconsistent requested or completed scientific effort")
    elif status != "success" and (row["pose_count"] or row["top1_direct"] is not None
                                  or row["top9_direct"] is not None):
        raise ValueError(f"{path}: failed attempt has terminal ranked results")
    return row, full.diagnostic.sha256(path)


def load_cases(panel, targets, original):
    cases = {}
    for target in targets:
        case = full.comparator.load_case(panel / "targets" / target)
        actual = {path.name: full.diagnostic.sha256(path) for path in case[0].values()}
        if actual != original[target, "fd-cuda", "high", SEEDS[0]]["inputs"]:
            raise ValueError(f"{target}: audit inputs do not match the frozen panel")
        cases[target] = case
    return cases


def load_setting(private, cases, original, setting, crystals=None):
    root = private / name(setting)
    expected = set(itertools.product(cases, SEEDS))
    observed = {
        (path.parents[1].name, int(path.stem))
        for path in (root / "dock").glob("*/fd-cuda/*.json")
    }
    if observed != expected:
        raise ValueError(f"{root}: expected exactly {len(expected)} dock outcomes, got {len(observed)}")
    if crystals is not None:
        probe_keys = {(path.parents[1].name, int(path.stem))
                      for path in (root / "probe").glob("*/fd-cuda/*.json")}
        if probe_keys != expected:
            raise ValueError(f"{root}: expected exactly {len(expected)} probe outcomes, got {len(probe_keys)}")
    results = []
    for target, seed in sorted(expected):
        row, dock_hash = check_dock(
            root, cases[target], setting, original[target, "fd-cuda", "high", seed], target, seed
        )
        kept = select(row, (
            "target", "seed", "engine", "chains", "steps", "preset", "status", "reason", "wall_seconds",
            "timeout_seconds", "pose_file_sha256", "full_atom_identity_verified", "full_atom_payload_sha256",
            "retained_atom_count", "retained_hydrogen_count", "observed_coordinate_payload_sha256",
            "pose_count", "top1_direct", "top9_direct", "direct_rmsd_by_rank", "binary_sha256",
            "input_sha256", "configuration", "effort", "cuda_execution", "stages", "max_rss_kib",
            "gpu_memory", "native_reported_score_by_rank", "native_top1_reported_score", "native_score_source",
        ))
        kept.update(source="measured", dock_receipt_sha256=dock_hash,
                    search_seconds=(row.get("stages") or {}).get("search_ms"))
        if kept["search_seconds"] is not None:
            kept["search_seconds"] /= 1000
        if crystals is not None:
            marker = root / "probe" / target / "fd-cuda" / f"{seed}.json"
            probe = full.read(marker)
            check_key(probe, setting, target, seed, "probe", marker)
            status = probe["status"]
            expected_status = "no_pose" if row["status"] != "success" else (
                "top1_hit" if hit(row, "top1") else "measured"
            )
            if status != expected_status and status not in {"failure", "timeout"}:
                raise ValueError(f"{marker}: unexpected probe terminal status {status}")
            if probe.get("pose_file_sha256") != row["pose_file_sha256"] and (
                status in {"top1_hit", "measured"} or probe.get("pose_file_sha256") is not None
            ):
                raise ValueError(f"{marker}: probe does not link to the measured rank file")
            crystal = crystals[target]
            if crystal["status"] == "measured":
                if row["status"] == "success" and row["binary_sha256"] != crystal["policy"]["binary_sha256"]:
                    raise ValueError(f"{marker}: native and common endpoint binaries differ")
                kept.update(full.classify_current(row, probe, crystal))
            else:
                kept["classification"] = (
                    "probe_failure" if row["status"] == "success" and not hit(row, "top1")
                    else full.classify_current(row, probe | {"status": "no_pose"}, crystal)["classification"]
                )
            kept.update(probe_status=status, probe_reason=probe.get("reason"),
                        probe_receipt_sha256=full.diagnostic.sha256(marker))
        results.append(kept)
    return results


def check_fresh_provenance(settings):
    gpu_keys = set()
    for arm, rows in settings.items():
        if arm == BASE_SETTING:
            continue
        for row in rows:
            if row["status"] != "success":
                continue
            cuda = row["cuda_execution"]
            gpu_keys.add((row["binary_sha256"], cuda["device_name"], cuda["driver_version"],
                          cuda["ptx_sha256"], tuple(cuda["compute_capability"])))
    if len(gpu_keys) != 1 or next(iter(gpu_keys))[1] != "NVIDIA GeForce RTX 5070 Ti":
        raise ValueError("fresh settings disagree on executable, PTX, driver or GPU model")


def choose_setting(settings):
    return max(settings, key=lambda arm: (sum(hit(row, "top1") for row in settings[arm]), -arm[0]))


def summarize_rows(rows, wall_field="wall_seconds"):
    counts = Counter(row.get("classification") for row in rows)
    wall = [optional_nonnegative(row.get(wall_field), wall_field) for row in rows]
    measured_total = math.fsum(v for v in wall if v is not None)
    completed = sum(row.get("status") == "success" or row.get("success") is True for row in rows)
    return {
        "n": len(rows),
        "completed": completed,
        "top1": sum(hit(row, "top1") for row in rows),
        "top9": sum(hit(row, "top9") for row in rows),
        "wall": full.diagnostic.distribution(wall),
        "search": full.diagnostic.distribution([row.get("search_seconds") for row in rows]),
        "completed_per_hour": 3600 * completed / measured_total
        if measured_total > 0 and all(v is not None for v in wall) else None,
        "rss_kib": full.diagnostic.distribution([row.get("max_rss_kib") for row in rows]),
        "device_baseline_bytes": full.diagnostic.distribution([
            (row.get("gpu_memory") or {}).get("baseline_used_bytes") for row in rows
        ]),
        "device_peak_bytes": full.diagnostic.distribution([
            (row.get("gpu_memory") or {}).get("peak_used_bytes") for row in rows
        ]),
        "device_increment_bytes": full.diagnostic.distribution([
            (row.get("gpu_memory") or {}).get("peak_minus_baseline_bytes") for row in rows
        ]),
        "counts": counts,
    }


def bootstrap(settings, targets):
    rng = random.Random(BOOTSTRAP_SEED)
    target_hits = {}
    for setting, rows in settings.items():
        by_target = {(target, metric): 0 for target in targets for metric in METRICS}
        for row in rows:
            for metric in METRICS:
                by_target[row["target"], metric] += hit(row, metric)
        target_hits[setting] = by_target
    values = {(setting, metric, mode): [] for setting in settings for metric in METRICS
              for mode in ("rate", "delta_from_cuda16")}
    doubled = [setting for setting in settings if isinstance(setting, tuple) and setting[1] == 30]
    for setting, metric in itertools.product(doubled, METRICS):
        values[setting, metric, "delta_from_same_chains"] = []
    total = len(targets) * len(SEEDS)
    for _ in range(BOOTSTRAP_DRAWS):
        sample = rng.choices(targets, k=len(targets))
        rates = {
            (setting, metric): sum(values[target, metric] for target in sample) / total
            for setting, values in target_hits.items() for metric in METRICS
        }
        for (setting, metric), rate in rates.items():
            values[setting, metric, "rate"].append(rate)
            values[setting, metric, "delta_from_cuda16"].append(rate - rates[BASE_SETTING, metric])
        for setting, metric in itertools.product(doubled, METRICS):
            baseline = setting[0], 15
            values[setting, metric, "delta_from_same_chains"].append(rates[setting, metric] - rates[baseline, metric])
    return {key: full.percentile_interval(sample) for key, sample in values.items()}


def seconds(stats):
    return f"{stats['median']:.4f} / {stats['p90']:.4f}" if stats["observed"] else "Unavailable"


def mib(stats, scale):
    return f"{stats['median'] / scale:.1f} / {stats['max'] / scale:.1f}" if stats["observed"] else "Unavailable"


def reference_landmarks(points, settings, references):
    lines = [
        "| Reference | Metric | Reference hits | Reference median E2E (s) | Fastest CUDA median at threshold | Earliest observed CUDA deadline at threshold | Best CUDA hits by reference deadline | Reference hits by deadline |",
        "| --- | --- | ---: | ---: | --- | --- | --- | ---: |",
    ]

    def hit_times(rows, metric, wall_field):
        return sorted(row[wall_field] for row in rows if hit(row, metric) and row.get(wall_field) is not None)

    for label, reference, reference_rows, field in references:
        timing = reference["wall"]
        for metric in METRICS:
            quality = reference[metric]
            when = timing.get("median") if not timing["missing"] else None
            comparable = [(arm, point) for arm, point in points.items() if not point["wall"]["missing"]]
            reach = [(arm, point) for arm, point in comparable if point[metric] >= quality]
            times = {arm: hit_times(rows, metric, "wall_seconds") for arm, rows in settings.items()}
            deadlines = [(values[quality - 1], arm) for arm, values in times.items()
                         if quality > 0 and len(values) >= quality]
            reach_text = "Unavailable"
            deadline_text = "Unavailable"
            cap_text = "Unavailable"
            ref_at_cap = "Unavailable"
            if reach:
                arm, point = min(reach, key=lambda pair: (pair[1]["wall"]["median"], pair[0]))
                reach_text = f"{name(arm)}, {point['wall']['median']:.4f} s, {point[metric]} hits"
            if deadlines:
                earliest, arm = min(deadlines)
                deadline_text = f"{name(arm)}, {earliest:.4f} s"
            if when is not None:
                zero_or_more = [(sum(value <= when for value in values), arm) for arm, values in times.items()]
                observed, arm = min(zero_or_more, key=lambda item: (-item[0], item[1]))
                cap_text = (f"{name(arm)}, {observed}/{reference['n']}" if observed else
                            f"0/{reference['n']} across settings")
                ref_at_cap = f"{sum(value <= when for value in hit_times(reference_rows, metric, field))}/{reference['n']}"
            timing_text = f"{when:.4f}" if when is not None else "Unavailable"
            lines.append(f"| {label} | {metric} | {quality}/{reference['n']} | {timing_text} "
                         f"| {reach_text} | {deadline_text} | {cap_text} | {ref_at_cap} |")
    return lines


def render(settings, targets, references, crystals, digests, chosen):
    n = len(targets) * len(SEEDS)
    points = {arm: summarize_rows(rows) for arm, rows in settings.items()}
    intervals = bootstrap(settings | {label: rows for label, _, rows, _ in references}, targets)
    crystal_retained = sum(row["status"] == "measured" and row["measurement"]["feasible"]
                           and row["measurement"]["minimized_direct_rmsd"] <= LIMIT
                           for row in crystals.values())
    lines = [
        "# CUDA resident Monte Carlo budget sweep", "",
        f"The sweep used {len(targets)} frozen development targets and seeds {SEEDS[0]}–{SEEDS[-1]}. "
        f"Each setting contributes {n} planned attempts. The RTX 5070 Ti measured the fresh resident MC "
        "settings, with two concurrent GPU slots and one assigned GPU and pinned host CPU per shard. "
        "The archive supplies CUDA 16 starts from "
        "#146 and its exact-pose diagnoses from #151. Vina 1.2.7 exhaustiveness 8 and AutoDock-GPU 1.6 "
        "at 16 LGA runs also come from the archived development comparisons. Setting labels "
        "give the requested chain count and proposals per chain. All fresh commands used "
        "Vina scoring, resident MC and opt00 with a 128-evaluation local cap. "
        "[Original comparator](../external_comparator_2026-12-08/RESULTS.md) · "
        "[AD4 comparator](../autodock_gpu_comparator_2026-12-08/RESULTS.md) · "
        "[Prior classification](../search_vs_scoring_full_2026-12-09/RESULTS.md)",
        "",
        f"Top-1 and top-9 use direct heavy-atom receptor-frame RMSD ≤{LIMIT:g} Å, with up to nine "
        "returned ranks. Failures remain in the planned denominator. Intervals resample complete "
        f"targets with all ten paired seeds using {BOOTSTRAP_DRAWS:,} deterministic percentile "
        f"bootstrap draws, seed {BOOTSTRAP_SEED}. The paired difference subtracts archival CUDA16 "
        "within each target draw.",
        "",
        "| Setting | Completed | Top-1 hits and 95% CI | Top-9 hits and 95% CI | Paired top-1 delta vs CUDA16, pp [95% CI] |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, point in points.items():
        cells = []
        for metric in METRICS:
            lo, hi = intervals[arm, metric, "rate"]
            cells.append(f"{point[metric]}/{n} [{100 * lo:.1f}%, {100 * hi:.1f}%]")
        low, high = intervals[arm, "top1", "delta_from_cuda16"]
        diff = 100 * (point["top1"] - points[BASE_SETTING]["top1"]) / n
        lines.append(f"| {name(arm)} | {point['completed']}/{n} | {' | '.join(cells)} "
                     f"| {diff:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] |")
    best_arm, best_point = min(points.items(), key=lambda pair: (
        -pair[1]["top1"], pair[0]
    ))
    vina = references[0][1]
    best_top9 = max(point["top9"] for point in points.values())
    lines.extend([
        "",
        f"The largest observed CUDA top-1 count was {best_point['top1']}/{n} at {name(best_arm)}, "
        f"and the largest top-9 count was {best_top9}/{n}. The archived Vina e8 counts were "
        f"{vina['top1']}/{n} and {vina['top9']}/{n}, respectively.",
    ])
    if (chosen[0], 30) in points:
        lines.extend([
            "",
            f"The exploratory 30-proposal arm was {name((chosen[0], 30))}. The rule selected the "
            "highest planned-denominator top-1 count at 15 proposals, including the archive, "
            "with ties resolved toward fewer chains. The follow-up used the same development "
            "seeds. Its comparison reflects an adaptively selected setting. [Selection receipt](selection.json)",
            "", "| Metric | Hit change at the selected chains, 30 minus 15 | Paired percentage-point change [95% CI] |",
            "| --- | ---: | ---: |",
        ])
        for metric in METRICS:
            arm = chosen[0], 30
            change = points[arm][metric] - points[chosen][metric]
            lo, hi = intervals[arm, metric, "delta_from_same_chains"]
            lines.append(f"| {metric} | {change:+d} | {100 * change / n:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    lines.extend([
        "", "| Archived setting | Top-1 hits and 95% CI | Top-9 hits and 95% CI |",
        "| --- | ---: | ---: |",
    ])
    for label, reference, _, _ in references[:2]:
        values = []
        for metric in METRICS:
            lo, hi = intervals[label, metric, "rate"]
            values.append(f"{reference[metric]}/{n} [{100 * lo:.1f}%, {100 * hi:.1f}%]")
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines.extend([
        "",
        "## Time, serial throughput and memory",
        "",
        "Command E2E covers launch through exit or timeout, including loading, grid work, search "
        "and native output. Search time comes from the native manifest. First-use JIT and "
        "cache state contribute to observed command variation. The primary launch rotates "
        "chain order across seed positions. Fresh commands ran with memory instrumentation "
        "and up to two concurrent GPU slots. Archived CUDA16 used the earlier uninstrumented "
        "command wrapper. Reported latency includes "
        "observed failed-command durations when available; timeouts are capped observations. "
        "Serialized throughput uses successful completions divided by the sum of observed command "
        "durations across all planned attempts. It describes one sequential command slot and "
        "excludes scheduling, external preparation, and diagnostic rescoring.",
        "",
        "| CUDA setting | E2E observed/planned | E2E median / P90 (s) | Search observed/planned | Search median / P90 (s) | Completed ligands/h, serialized |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, point in points.items():
        wall, search = point["wall"], point["search"]
        throughput = point["completed_per_hour"]
        throughput_text = f"{throughput:,.0f}" if throughput is not None else "Unavailable"
        lines.append(f"| {name(arm)} | {wall['observed']}/{n} | {seconds(wall)} "
                     f"| {search['observed']}/{n} | {seconds(search)} | {throughput_text} |")
    half_starts = (SEEDS[0], SEEDS[len(SEEDS) // 2])
    first_exposure = Counter(PRIMARY_SETTINGS[(seed - SEEDS[0]) % len(PRIMARY_SETTINGS)]
                             for seed in half_starts)
    lines.extend([
        "",
        "First-command positions were uneven across chains. At 15 proposals the seed rotation "
        "put 32 chains first in each seed-42 shard and 128 chains first in each seed-47 shard. "
        "The single-setting 30-proposal stage put 128 chains first in both shards. These positions "
        "expose each process to a potentially cold shard JIT cache. The full serialized rates "
        "describe the launch schedule, with first-command cache costs confounded with setting.",
        "",
        "The warm-position sensitivity below drops seeds 42 and 47 from every fresh setting. "
        "It aligns the remaining 192 target/seed keys and excludes the first seed of both shards. "
        "The archival CUDA16 setting has a different launch policy. Quality counts and all "
        "deadline comparisons still use all 240 attempts per setting.",
        "",
        "| Fresh setting | First commands across shards | Common warm-position keys | E2E median / P90 (s) | Search median / P90 (s) | Completed ligands/h, serialized |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, raw in settings.items():
        if arm == BASE_SETTING:
            continue
        first = (first_exposure[arm] if arm[1] == 15 else len(half_starts)) * len(targets)
        warm = summarize_rows([row for row in raw if row["seed"] not in half_starts])
        rate = warm["completed_per_hour"]
        per_hour = f"{rate:,.0f}" if rate is not None else "Unavailable"
        lines.append(f"| {name(arm)} | {first} | {warm['n']} | {seconds(warm['wall'])} "
                     f"| {seconds(warm['search'])} | {per_hour} |")
    lines.extend([
        "",
        "Host values are child-process peak RSS from wait4. GPU values are NVML device-wide "
        "samples around the command. The sampled baseline and peak include other device "
        "allocations, and polling can miss short peaks. Peak-minus-baseline is descriptive "
        "device usage. Process-allocation and total VRAM high-water metrics remain unmeasured.",
        "",
        "| Setting | RSS attempts/planned | RSS median / max (MiB) | Device-sampled attempts/planned | Device baseline median / max (MiB) | Device peak median / max (MiB) | Peak minus baseline median / max (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, point in points.items():
        rss, baseline, peak, increment = (point[field] for field in (
            "rss_kib", "device_baseline_bytes", "device_peak_bytes", "device_increment_bytes"
        ))
        lines.append(f"| {name(arm)} | {rss['observed']}/{n} | {mib(rss, 1024)} "
                     f"| {peak['observed']}/{n} | {mib(baseline, 2**20)} "
                     f"| {mib(peak, 2**20)} | {mib(increment, 2**20)} |")
    cadence = sorted({row["gpu_memory"]["interval_seconds"] for rows in settings.values() for row in rows
                      if row.get("gpu_memory")})
    if cadence:
        lines.extend(["", "Configured device polling interval in seconds was "
                      + ", ".join(f"{value:g}" for value in cadence) + "."])
    lines.extend([
        "", "| Setting | Attempts with an effort ledger | Fewer than requested chains completed | Objective evaluations, median / P90 |",
        "| --- | ---: | ---: | ---: |",
    ])
    failure_details = Counter()
    for arm, rows in settings.items():
        effort = [row["effort"] for row in rows if row.get("effort")]
        incomplete = sum(row["chains_completed"] < row["chains_requested"] for row in effort)
        evals = full.diagnostic.distribution([row.get("total_evaluations") for row in effort])
        text = f"{evals['median']:,.0f} / {evals['p90']:,.0f}" if evals["observed"] else "Unavailable"
        lines.append(f"| {name(arm)} | {len(effort)}/{n} | {incomplete} | {text} |")
        for row in rows:
            if row["status"] != "success":
                failure_details[name(arm), "dock", row["status"], row.get("reason") or "Unavailable"] += 1
            if row.get("classification") == "probe_failure":
                failure_details[name(arm), "probe", row.get("probe_status") or "Unavailable",
                                row.get("probe_reason") or "Unavailable"] += 1
    if failure_details:
        lines.extend([
            "", "| Setting | Stage | Terminal status | Cause | Count |",
            "| --- | --- | --- | --- | ---: |",
        ])
        for (arm, stage, status, reason), count in sorted(failure_details.items()):
            lines.append(f"| {arm} | {stage} | {status} | {reason or 'Unavailable'} | {count} |")
    lines.extend([
        "",
        "## Archived quality and timing landmarks",
        "",
        "Each reference supplies its planned-denominator hit count and observed median command "
        "duration. A hit counts by a shared deadline only when the successful command exited by "
        "that deadline. These are predeclared landmarks on observed command-return data. The earliest "
        "deadline at the target count is the corresponding ordered hit completion time, and the "
        "fastest median meeting the count describes whole-setting latency. These thresholds "
        "are descriptive, with no interpolation, time-until-internal-discovery estimate or "
        "independent interval for the selected deadline. Vina used one CPU and its 21 timeouts "
        "remain in all denominators and observed durations. "
        "AutoDock-GPU uses AD4 and different search and grid rules. The one-map boundary adds "
        "the observed map build once per compared command. Cross-engine quality compares pose RMSD.",
        "",
        *reference_landmarks(points, settings, references),
        "",
        "## Residual top-1 misses under the shared objective",
        "",
        f"The shared CPU FP64 direct Vina-form opt00 probe reused the #151 rules and "
        f"±{full.ENERGY_BAND:g} kcal/mol gap band. The fresh minimized crystal was feasible and "
        f"within 2 Å for {crystal_retained}/{len(crystals)} targets. Search-consistent and "
        "scoring/ranking-consistent labels describe returned candidates and finite local optima. "
        "The long-budget scoring-miss fraction remains unmeasured.",
        "",
        "| Setting | Successful top-1 misses | Search-consistent | Search / successful misses | Scoring/ranking | Local rescue | Ranking rescue | Ambiguous | Probe failures | Dock failures/timeouts |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, point in points.items():
        counts = point["counts"]
        misses = point["completed"] - point["top1"]
        fraction = f"{100 * counts['search'] / misses:.1f}%" if misses else "Unavailable"
        lines.append(f"| {name(arm)} | {misses} | {counts['search']} | {fraction} "
                     f"| {counts['scoring_or_ranking']} | {counts['local_rescue']} | {counts['ranking_rescue']} "
                     f"| {counts['ambiguous']} | {counts['probe_failure']} | {n - point['completed']} |")
    paired = {(row["target"], row["seed"], arm): row for arm, rows in settings.items() for row in rows}
    persistent = sum(all(paired[target, seed, arm]["classification"] == "scoring_or_ranking"
                         for arm in settings) for target, seed in itertools.product(targets, SEEDS))
    lines.extend([
        "", f"Scoring/ranking classifications persisted for {persistent}/{n} paired target/seed keys "
        "at every measured setting. Candidate sets and classification can change as the budget changes. "
        "This persistence describes only the tested search range.",
    ])
    best_counts = best_point["counts"]
    if best_counts["scoring_or_ranking"] > best_counts["search"]:
        lines.extend([
            "",
            f"At {name(best_arm)}, the probe found {best_counts['scoring_or_ranking']} "
            f"scoring/ranking-consistent misses and {best_counts['search']} search-consistent "
            "misses. A frozen-candidate reranking test is the next diagnostic for the larger "
            "residual class, alongside a fixed-time search control.",
        ])
    lines.extend([
        "",
        "| Setting | Search-consistent gap count | Min (kcal/mol) | Median | P90 | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, rows in settings.items():
        gaps = [row["best_found_minus_crystal_kcal_mol"] for row in rows if row["classification"] == "search"]
        lines.append(f"| {name(arm)} | {full.distribution_text(gaps)} |")
    lines.extend([
        "",
        "## Evidence",
        "",
        "Use the frozen prepared panel and the verified CUDA worker receipts. The recorded "
        "environment identifies launch placement, resource binding and timer/memory boundaries. "
        "The CUDA binary was built from the pinned e1854f4 source. Private retained rank files "
        "and raw receipts are preserved in a checksummed bundle referenced by the setting "
        "environments. Initial array 3075 had 47 pre-docking setup failures when GPU indices "
        "were resolved inside one-device cgroups. Corrected array 3124 retried those shards. "
        "The original 15 completed commands remain in the study, and each scientific key "
        "was measured once. Array 3127 performed the 15-proposal probes. Arrays 3183 and 3190 "
        "performed the selected 30-proposal docking and probes. [Launch script](sweep.sbatch) · "
        "[Worker](sweep_worker.py) · [Environment collector](collect_environments.py)",
        "",
        "Lint the supplied Slurm script with oms slurm-lint. The selection command emits "
        "the 30-proposal chain count from all 15-proposal dock receipts. After both planned "
        "docking and probe stages finish, use a fresh output directory for the scalar report.",
        "",
        "~~~sh",
        "DIAG=benchmarks/results/cuda_budget_sweep_2026-12-09",
        'PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --private "$PRIVATE" --panel-root "$PANEL" --select-chains',
        'OUT=$(mktemp -d target/cuda-budget-sweep/analysis.XXXXXX)',
        'PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --private "$PRIVATE" --panel-root "$PANEL" --include-double --out-dir "$OUT"',
        "~~~",
        "",
        "[Attempt archive](attempts.jsonl.xz) · [Crystal probes](crystal_baselines.jsonl.xz) · "
        "[Checksums](SHA256SUMS)",
        "",
        "Environments by fresh setting " + " · ".join(
            f"[{name(arm)}](environment-{name(arm)}.json)" for arm in settings if arm != BASE_SETTING
        ) + ".",
        "",
    ])
    for source, files in digests.items():
        lines.extend(f"- {source} {file} SHA-256 {digest}." for file, digest in files.items())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--select-chains", action="store_true", help="emit the predeclared 30-step chain count")
    parser.add_argument("--include-double", action="store_true", help="require the selected 30-step receipts")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    original, targets, baseline, vina, adgpu, digests = baseline_data()
    cases = load_cases(args.panel_root, targets, original)
    if args.select_chains:
        if args.include_double or args.out_dir is not None:
            parser.error("--select-chains emits a chain count only")
        crystals = None
    else:
        if args.out_dir is None:
            parser.error("provide --out-dir for final analysis")
        crystals = check_crystals(args.private, targets, original)
    settings = {BASE_SETTING: baseline}
    for setting in PRIMARY_SETTINGS:
        settings[setting] = load_setting(args.private, cases, original, setting, crystals)
    chosen = choose_setting(settings)
    if args.select_chains:
        check_fresh_provenance(settings)
        print(chosen[0])
        return
    if args.include_double:
        setting = chosen[0], 30
        settings[setting] = load_setting(args.private, cases, original, setting, crystals)
    check_fresh_provenance(settings)
    outputs = [args.out_dir / filename for filename in
               ("attempts.jsonl.xz", "crystal_baselines.jsonl.xz", "RESULTS.md")]
    if any(path.exists() for path in outputs):
        parser.error("an analyzer output already exists")
    references = [
        ("Vina e8, one CPU", summarize_rows(vina), vina, "wall_seconds"),
        ("AutoDock-GPU 16, prebuilt maps", summarize_rows(adgpu), adgpu, "wall_seconds"),
        ("AutoDock-GPU 16, one map build", summarize_rows(adgpu, "single_command_plus_map_seconds"),
         adgpu, "single_command_plus_map_seconds"),
    ]
    report = render(settings, targets, references, crystals, digests, chosen)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    full.write_xz(outputs[0], (row for group in settings.values() for row in group))
    full.write_xz(outputs[1], crystals.values())
    with outputs[2].open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
