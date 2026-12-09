"""Reduce private snapshot and fixed-work deadline receipts to scalar evidence."""

import argparse
from collections import Counter
import hashlib
import json
import lzma
import math
from pathlib import Path
import random
import re
import statistics

from prepare import PRIOR, cohort
from fixed_time_worker import ARMS, DEADLINE, VINA_SHA256, archived_deadline, sweep

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(42, 52))
PRESETS = tuple(f"c{c}-s{s}" for c, s in ARMS)
BASE = "c128-s30"
VINA = "vina-e8"
SWEEP_SHA = "03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208"
BOOTSTRAP_SEED = 20261209
DRAWS = 10_000
ORIGINAL_BOUNDARIES = {1, 2, 30}
PANEL_SHA = "ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    with lzma.open(path, "rt") as stream:
        yield from map(json.loads, stream)


def short_label(value):
    return value if isinstance(value, str) and re.fullmatch("[a-zA-Z0-9_-]{1,100}", value) else None


def receipt(path):
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}, "missing"
    except (OSError, UnicodeError, ValueError):
        return {}, "invalid_receipt"
    return (data, None) if isinstance(data, dict) else ({}, "invalid_receipt")


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def object_field(row, key):
    value = row.get(key)
    return value if isinstance(value, dict) else {}


def sha(value):
    return value if isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) else None


def selected(rows, expected):
    out = {}
    for row in rows:
        key = row["target"], row["seed"]
        if key not in expected or key in out:
            raise ValueError(f"invalid archive key {key}")
        out[key] = row
    if set(out) != expected:
        raise ValueError("incomplete comparison archive")
    return out


def snapshot_summary(raw, selection, historic, coarse):
    rows = []
    for key in selection["attempts"]:
        target, seed = key["target"], key["seed"]
        expected = historic[target, seed]
        previous = coarse[target, seed]
        payload, status = receipt(raw / target / str(seed) / "receipt.json")
        row = dict(lane="snapshot", **key, status=status, reason=None, eligible=False, recovered=None,
                   coarse_ingress_near_native_count=previous["ingress_near_native_count"],
                   coarse_top9_direct=number(expected["top9_direct"]),
                   coarse_bottleneck=short_label(previous["attempt_bottleneck"]))
        if status:
            rows.append(row)
            continue
        row["reason"] = short_label(payload.get("reason"))
        row["binary_sha256"] = sha(payload.get("binary_sha256"))
        row["events_sha256"] = sha(payload.get("events_sha256"))
        row["ranked_sha256"] = sha(payload.get("observed_coordinate_payload_sha256"))
        row["top1_sha256"] = sha(payload.get("top1_heavy_coordinate_payload_sha256"))
        row["source_ranked_sha256"] = expected["observed_coordinate_payload_sha256"]
        row["coarse_ingress_sha256"] = sha(payload.get("coarse_ingress_sha256"))
        if any(payload.get(field) != value for field, value in key.items()):
            row["status"] = "invalid_receipt"
        elif payload.get("status") != "success":
            row["status"] = payload.get("status") if payload.get("status") in ("timeout", "failure") else "invalid_receipt"
        else:
            parity = payload.get("parity")
            row["ranked_match"] = row["ranked_sha256"] == row["source_ranked_sha256"]
            row["effort_match"] = payload.get("effort") == expected["effort"]
            row["coarse_ingress_match"] = (row["coarse_ingress_sha256"] == previous["shared_ingress_sha256"]
                                           and payload.get("coarse_ingress_near_native_count")
                                           == previous["ingress_near_native_count"])
            row["rng_policy_match"] = object_field(payload, "configuration").get("rng_policy") == "pcg32-device-splitmix-v1"
            row["ranked_rmsd_match"] = isinstance(parity, dict) and parity.get("rmsd") is True
            if not all(row[field] for field in ("ranked_match", "effort_match", "coarse_ingress_match", "rng_policy_match",
                                                 "ranked_rmsd_match")):
                row["status"] = "parity_failure"
            else:
                count = payload.get("near_native_observations")
                first = payload.get("first_near_native_step")
                best = number(payload.get("best_observed_direct_rmsd_angstrom"))
                observations = payload.get("observations")
                by_step = payload.get("near_native_by_step")
                step_counts = {}
                if isinstance(by_step, dict):
                    for step, value in by_step.items():
                        if not re.fullmatch(r"[0-9]|[12][0-9]|30", step) or type(value) is not int or value <= 0:
                            break
                        step_counts[int(step)] = value
                    else:
                        by_step = step_counts
                if (by_step is step_counts and sum(step_counts.values()) == count
                        and min(step_counts, default=None) == first and type(count) is int and type(observations) is int and 0 <= count <= observations and observations > 0
                        and best is not None and (best <= 2) == (count > 0)
                        and ((count == 0 and first is None) or (count > 0 and type(first) is int and 0 <= first <= 30))
                        and payload.get("observed_steps") == list(range(31))):
                    row.update(status="success", eligible=True, recovered=count > 0, observations=observations,
                               near_native_observations=count, near_native_steps=sorted(step_counts),
                               first_near_native_step=first, best_fine_direct=best,
                               near_native_original_boundaries=sorted(ORIGINAL_BOUNDARIES & step_counts.keys()),
                               near_native_new_boundaries=sorted(step_counts.keys() - ORIGINAL_BOUNDARIES),
                               final_boundary_observations=step_counts.get(30, 0))
                else:
                    row["status"] = "invalid_observation"
        rows.append(row)
    return rows


def audit_final_roles(raw, panel, rows):
    from snapshot_worker import REPLAY, prior

    if digest(panel / "panel_v2_manifest.json") != PANEL_SHA:
        raise ValueError("panel manifest mismatch for optional final-boundary role audit")
    target_manifest = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"]
    references = {}
    for row in rows:
        if row["cohort"] != "case" or not row.get("final_boundary_observations"):
            continue
        target, seed = row["target"], row["seed"]
        event_path = raw / target / str(seed) / "events.jsonl"
        try:
            if digest(event_path) != row["events_sha256"]:
                raise ValueError("snapshot event digest mismatch")
            if target not in references:
                references[target] = prior.checked_case(panel / "targets" / target, target_manifest[target]["files"])[4]
            ref = references[target]
            counts = Counter()
            with event_path.open() as stream:
                header = json.loads(next(stream))
                crystal = [ref[serial] for serial in header["heavy_serials"]]
                for line in stream:
                    event = json.loads(line)
                    if event["kind"] == "observation" and event["step"] == 30:
                        coords = [tuple(round(value, 3) for value in atom) for atom in event["heavy_coords"]]
                        if REPLAY["direct_rmsd"](coords, crystal) <= 2:
                            counts[event["role"]] += 1
            if sum(counts.values()) != row["final_boundary_observations"] or set(counts) - {"current", "best"}:
                raise ValueError("snapshot final-boundary role evidence mismatch")
            row["final_boundary_near_native_roles"] = dict(sorted(counts.items()))
        except (OSError, ValueError, KeyError, StopIteration, TypeError):
            row["final_boundary_role_audit_failed"] = True


def fixed_summary(raw, targets, historic):
    rows = []
    for target in targets:
        for seed in SEEDS:
            pair = []
            for (chains, steps), preset in zip(ARMS, PRESETS):
                path = raw / preset / "dock" / target / "fd-cuda" / f"{seed}.json"
                payload, issue = receipt(path)
                validate = dict(target=target, seed=seed, preset=preset, chains=chains, steps=steps)
                status = issue or payload.get("status")
                if not issue and (any(payload.get(k) != v for k, v in validate.items()) or
                                  payload.get("engine") != "fd-cuda" or payload.get("deadline_seconds") != DEADLINE
                                  or status not in ("success", "timeout", "late", "failure")):
                    status = "invalid_receipt"
                effort = payload.get("effort")
                count = payload.get("proposals_completed")
                known = (status not in ("missing", "invalid_receipt") and isinstance(effort, dict) and type(count) is int
                         and 0 <= count <= chains * steps and effort.get("mc_proposals_completed") == count
                         and effort.get("mc_proposals_requested") == chains * steps)
                wall = number(payload.get("wall_seconds"))
                ranks = [number(payload.get(f"top{k}_direct")) for k in (1, 9)]
                if status == "success" and (not known or wall is None or wall > DEADLINE or None in ranks
                                            or payload.get("met_deadline") is not True):
                    status = "invalid_receipt"
                timely = status == "success"
                pair.append(dict(lane="fixed_deadline", **validate, status=status, reason=short_label(payload.get("reason")),
                                 wall_seconds=wall, search_ms=number(object_field(payload, "stages").get("search_ms")),
                                 top1_direct=ranks[0], top9_direct=ranks[1], top1_hit=timely and ranks[0] <= 2,
                                 top9_hit=timely and ranks[1] <= 2, proposals_completed=count if known else None,
                                 proposals_requested=chains * steps, proposals_nominal_match=(
                                     abs(count - chains * steps) * 20 <= chains * steps if known else None),
                                 evaluations=number(effort.get("total_evaluations")) if known else None,
                                 binary_sha256=sha(payload.get("binary_sha256")),
                                 ranked_sha256=sha(payload.get("observed_coordinate_payload_sha256"))))
                if preset == BASE:
                    archived = historic[target, seed]
                    pair[-1].update(archive_ranked_sha256=archived["observed_coordinate_payload_sha256"],
                                    archive_ranked_match=(pair[-1]["ranked_sha256"] == archived["observed_coordinate_payload_sha256"]
                                                          if pair[-1]["ranked_sha256"] else None),
                                    archive_effort_match=effort == archived["effort"] if known else None)
            ref = next(row["proposals_completed"] for row in pair if row["preset"] == BASE)
            timely = all(row["status"] == "success" for row in pair)
            counts = [row["proposals_completed"] for row in pair]
            three_match = (min(counts) > 0 and (max(counts) - min(counts)) * 20 <= min(counts)) if timely else None
            for row in pair:
                count = row["proposals_completed"]
                row["three_way_timely_proposal_match"] = three_match
                row["reference_proposals_completed"] = ref
                row["proposals_reference_match"] = abs(count - ref) * 20 <= ref if count is not None and ref else None
            rows.extend(pair)
    return rows


def interval(per_target, draws):
    totals = [sum(per_target[index][0] for index in draw) for draw in draws]
    counts = [sum(per_target[index][1] for index in draw) for draw in draws]
    samples = sorted(100 * n / d for n, d in zip(totals, counts) if d)
    if not samples:
        return "n/a"
    low, high = (samples[round(p * (len(samples) - 1))] for p in (0.025, 0.975))
    return f"[{low:.1f}, {high:.1f}]"


def cluster_rows(targets, left, right, metric, scope=None):
    groups = []
    for target in targets:
        diffs = []
        for seed in SEEDS:
            a = left[target, seed]
            b = right[target, seed] if right is not None else None
            if scope == "reference" and not (
                a["proposals_reference_match"] is True and a["status"] == b["status"] == "success"
            ):
                continue
            if scope == "all_three" and a["three_way_timely_proposal_match"] is not True:
                continue
            diffs.append(int(a[metric]) - (int(b[metric]) if b is not None else 0))
        groups.append((sum(diffs), len(diffs)))
    return groups


def aggregate_environment(path):
    # Allowlist provenance and per-shard hardware fields. Omit host paths and device IDs.
    counters = {k: set() for k in ("ferrumdock_sha256", "source_seal_sha256", "binary_seal_sha256",
                                  "panel_manifest_sha256", "ptx_sha256", "python", "gpu_name", "driver",
                                  "compute_capability", "memory_mib", "binding_method")}
    shards = []
    valid = invalid = 0
    for file in sorted((path / "environment").glob("*.json")):
        row, failure = receipt(file)
        gpu = row.get("gpu")
        if failure or not isinstance(gpu, dict):
            invalid += 1
            continue
        valid += 1
        hardware = {}
        for key in counters:
            if key == "gpu_name":
                value = gpu.get("name")
            elif key == "ferrumdock_sha256":
                value = row.get(key, row.get("binary_sha256"))
            else:
                value = row.get(key, gpu.get(key))
            if (key.endswith("sha256") and sha(value)) or (key == "memory_mib" and type(value) is int) or (
                key in ("python", "gpu_name", "driver", "compute_capability", "binding_method")
                and isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9 ._()-]+", value)
            ):
                counters[key].add(value)
                hardware[key] = value
        for key in ("cpu_models", "seeds"):
            values = row.get(key)
            if isinstance(values, list) and all(type(value) is int or
                    isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9 ._()-]+", value) for value in values):
                hardware[key] = values
        if type(row.get("allocated_logical_cpus")) is int:
            hardware["allocated_logical_cpus"] = row["allocated_logical_cpus"]
        elif isinstance(row.get("affinity"), list):
            hardware["allocated_logical_cpus"] = len(row["affinity"])
        index = row.get("shard", row.get("slurm_array_task_id"))
        if type(index) is int or isinstance(index, str) and index.isdecimal():
            hardware["shard"] = int(index)
        hardware["target"] = short_label(row.get("target"))
        shards.append(hardware)
    return {"valid_environment_receipts": valid, "invalid_environment_receipts": invalid,
            "shards": sorted(shards, key=lambda row: (row.get("shard", -1), json.dumps(row, sort_keys=True))),
            **{key: sorted(values) for key, values in counters.items() if values}}


def report(targets, snapshots, fixed, vina, cohort_sha):
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [rng.choices(range(len(targets)), k=len(targets)) for _ in range(DRAWS)]
    controls = [row for row in snapshots if row["cohort"] != "case"]
    cases = [row for row in snapshots if row["cohort"] == "case"]
    bins = {preset: {(row["target"], row["seed"]): row for row in fixed if row["preset"] == preset}
            for preset in PRESETS}
    bins[VINA] = {
        key: dict(status="timeout" if row["failure_stage"] == "timeout" else
                  "failure" if not row["success"] else "success" if row["wall_seconds"] <= DEADLINE else "late",
                  top1_hit=row["success"] is True and row["wall_seconds"] <= DEADLINE and row["top1_direct"] is not None
                  and row["top1_direct"] <= 2,
                  top9_hit=row["success"] is True and row["wall_seconds"] <= DEADLINE and row["top9_direct"] is not None
                  and row["top9_direct"] <= 2)
        for key, row in vina.items()
    }
    lines = [
        "# Resident CUDA Monte Carlo snapshot coverage and fixed-work deadline control", "",
        "The snapshot diagnostic used 73 previously observed-ingress misses and 73 frozen controls from the same"
        " development panel. Valid traces record eligible current and best chain states at each synchronized proposal boundary,"
        " alongside the unchanged coarse stream and selector. The timing control used all 24 development targets"
        " and seeds 42–51, 240 planned attempts per arm. Held-out cases were untouched.", "",
        "## Snapshot coverage", "",
        "| Cohort | Parity-verified traces / planned | Fine near-native / planned | Fine near-native / verified | Missing | Other unusable |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, group in (("Previously absent from exposed ingress", cases), ("All controls", controls),
                         ("Same-target controls", [r for r in controls if r["cohort"] == "control_same_target"]),
                         ("Same-seed controls", [r for r in controls if r["cohort"] == "control_same_seed"]),
                         ("Unmatched fallback controls", [r for r in controls if r["cohort"] == "control_fallback"])):
        usable = sum(row["eligible"] for row in group)
        hits = sum(row["recovered"] is True for row in group)
        missing = sum(row["status"] == "missing" for row in group)
        lines.append(f"| {label} | {usable}/{len(group)} | {hits}/{len(group)} | {hits}/{usable} | {missing} | "
                     f"{len(group) - missing - usable} |" if usable else
                     f"| {label} | 0/{len(group)} | 0/{len(group)} | n/a | {missing} | {len(group) - missing} |")
    status = Counter(row["status"] for row in snapshots)
    case_status = Counter(row["status"] for row in cases)
    control_status = Counter(row["status"] for row in controls)
    steps = Counter(step for row in cases if row["eligible"] for step in row["near_native_steps"])
    common_steps = sorted(steps.items(), key=lambda item: (-item[1], item[0]))[:5]
    recovered = sum(row["recovered"] is True for row in cases)
    newer = sum(bool(row.get("near_native_new_boundaries")) for row in cases)
    existing = sum(bool(row.get("near_native_original_boundaries")) for row in cases)
    final = [row for row in cases if row.get("final_boundary_observations")]
    audited_roles = [row["final_boundary_near_native_roles"] for row in final if "final_boundary_near_native_roles" in row]
    current_only = sum(set(roles) == {"current"} for roles in audited_roles)
    unresolved = sum(row["eligible"] and not row["recovered"] for row in cases)
    unusable = len(cases) - recovered - unresolved
    control_categories = Counter(row["coarse_bottleneck"] for row in controls)
    paired_controls = {(row["target"], row["seed"]): row for row in controls}
    paired_counts = Counter()
    for row in cases:
        peer = paired_controls[row["paired_target"], row["paired_seed"]]
        if row["eligible"] and peer["eligible"]:
            paired_counts[row["recovered"], peer["recovered"]] += 1
    lines.extend([
        "", "Receipt statuses: " + ", ".join(f"{k} {v}" for k, v in sorted(status.items())) + ".",
        "Case statuses: " + ", ".join(f"{k} {v}" for k, v in sorted(case_status.items())) + ".",
        "Control statuses: " + ", ".join(f"{k} {v}" for k, v in sorted(control_status.items())) + ".",
        ("Most common near-native boundaries among verified prior misses, counted once per attempt and boundary: "
         + ", ".join(f"step {step}: {count}" for step, count in common_steps)
         + ". A single attempt may contribute at multiple boundaries." if common_steps else
         "Verified prior misses supplied no near-native observation boundaries."),
        f"Of {recovered} recovered cases, {newer} had a hit outside the original boundaries at steps 1, 2 and 30,"
        f" and {existing} had a hit at an original boundary. These groups overlap in {newer + existing - recovered}"
        f" cases. {recovered - newer} cases were observed only at original boundaries, including"
        f" {sum(row['near_native_steps'] == [30] for row in final)} seen only at step 30.",
        f"Step 30 had {len(final)} recovered cases. The fine observer also exposes eligible current states"
        " at existing boundaries. The observed recoveries cannot all be attributed to narrower chunks.",
        (f"Raw final-boundary role audit verified {len(audited_roles)}/{len(final)} cases with a step-30 hit."
         f" The raw events contained {sum(roles.get('current', 0) for roles in audited_roles)} current-state and"
         f" {sum(roles.get('best', 0) for roles in audited_roles)} best-state near-native observations."
         f" In {current_only} verified cases, every step-30 near-native observation was a current state."
         if audited_roles else "No raw final-boundary role attribution was available for this report."),
        f"{sum(paired_counts.values())}/73 case–control pairs had both traces verified."
        f" Fine hits in both: {paired_counts[True, True]}, case only: {paired_counts[True, False]},"
        f" control only: {paired_counts[False, True]}, neither: {paired_counts[False, False]}.",
        "The control selection is target-matched where possible, then seed-matched where possible. The controls mix"
        " prior ingress and selection outcomes and serve as a coverage check. The counts do not estimate prevalence.",
        "Archived control outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(control_categories.items())) + ".",
        "Exposure claims require exact archived ranked-coordinate SHA and effort, native RMSD parity and unchanged"
        " coarse ingress. Distances use receptor-frame direct heavy-atom RMSD ≤ 2 Å. A rejected proposal can still"
        " appear as an updated chain best. Rejected non-best trials and intermediate local minimizer poses remain"
        " unobserved. Timing parity was outside the snapshot comparison, and the deadline runs had tracing off.",
        "", "## Fixed-work outcomes at the Vina e8 command deadline", "",
        f"The deadline is {DEADLINE:.3f} s, the exact archived Vina 1.2.7 exhaustiveness-8 median over all 240"
        " observed command durations including timeouts. The monotonic command boundary is child launch through"
        " observed exit or kill, including grid preparation and native output, and excludes offline RMSD verification."
        " CUDA runs use 3,840 requested proposals, nine modes and a 128-evaluation local cap. The work counts are"
        " native completed proposal receipts, separate from initialization and local evaluation totals.", "",
        "| Arm | Valid by deadline / 240 | Timeout | Late | Failed or invalid | Missing | Top-1 / 240 [95% CI %] | Top-9 / 240 [95% CI %] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for preset in (*PRESETS, VINA):
        records = bins[preset]
        states = Counter(row["status"] for row in records.values())
        columns = []
        for metric in ("top1_hit", "top9_hit"):
            groups = cluster_rows(targets, records, None, metric)
            columns.append(f"{sum(k for k, _ in groups)}/240 {interval(groups, draws)}")
        lines.append(f"| {preset} | {states['success']}/240 | {states['timeout']} | {states['late']} | "
                     f"{states['failure'] + states['invalid_receipt']} | {states['missing']} | {' | '.join(columns)} |")
    lines.extend([
        "", "All failures, late commands and missing records contribute zero hits to the planned denominator."
        " Intervals resample whole development targets with all ten seed keys using 10,000 percentile bootstrap draws"
        " and seed 20261209. The same draws are used for paired differences in percentage points.", "",
        "| CUDA arm | Actual count known / 240 | Actual median [min, max] | Within ±5% of nominal / known | Within ±5% of paired c128-s30 / comparable |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for preset in PRESETS:
        records = tuple(bins[preset].values())
        counts = [r["proposals_completed"] for r in records if r["proposals_completed"] is not None]
        comparable = sum(r["proposals_reference_match"] is not None for r in records)
        spread = f"{statistics.median(counts):g} [{min(counts)}, {max(counts)}]" if counts else "n/a"
        lines.append(f"| {preset} | {len(counts)}/240 | {spread} | "
                     f"{sum(r['proposals_nominal_match'] is True for r in records)}/{len(counts)} | "
                     f"{sum(r['proposals_reference_match'] is True for r in records)}/{comparable} |")
    def med(values, fmt):
        return f"{statistics.median(values):{fmt}} (n={len(values)})" if values else "n/a"

    lines.extend([
        "", "| CUDA arm | Total objective evaluations median [min, max] | Command median for timely results (s) |"
        " Native search median for timely results (s) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for preset in PRESETS:
        records = tuple(bins[preset].values())
        evaluations = [row["evaluations"] for row in records if row["evaluations"] is not None]
        timely = [row for row in records if row["status"] == "success"]
        commands = [row["wall_seconds"] for row in timely]
        search = [row["search_ms"] / 1000 for row in timely if row["search_ms"] is not None]
        work = (f"{statistics.median(evaluations):g} [{min(evaluations)}, {max(evaluations)}]"
                f" (n={len(evaluations)})") if evaluations else "n/a"
        lines.append(f"| {preset} | {work} | {med(commands, '.3f')} | {med(search, '.3f')} |")
    base = tuple(bins[BASE].values())
    three_known = sum(row["three_way_timely_proposal_match"] is not None for row in base)
    three_equal = sum(row["three_way_timely_proposal_match"] is True for row in base)
    lines.extend([
        "", "Objective evaluation totals include initialization and local search when a manifest attests them."
        " Search time is the native manifest's search stage. Command timing includes the rest of the process.",
        f"The strict three-way check matched {three_equal}/240 planned keys ({three_equal}/{three_known} keys with"
        " all three timely results). It requires the highest and lowest actual proposal counts to differ by at most"
        " 5% of the lowest count.", "",
        "| Contrast | Top-1 Δ pp [95% CI] | Top-9 Δ pp [95% CI] |",
        "| --- | ---: | ---: |",
    ])
    contrasts = [(PRESETS[0], PRESETS[1], (None, "all_three"))]
    contrasts.extend((preset, BASE, (None, "reference")) for preset in PRESETS if preset != BASE)
    contrasts.extend((preset, VINA, (None,)) for preset in PRESETS)
    for preset, baseline, scopes in contrasts:
        for scope in scopes:
            columns = []
            for metric in ("top1_hit", "top9_hit"):
                groups = cluster_rows(targets, bins[preset], bins[baseline], metric, scope)
                n, den = (sum(group[i] for group in groups) for i in (0, 1))
                columns.append(f"{100*n/den:+.1f} {interval(groups, draws)}" if den else "n/a")
            label = f"all {den} pairs"
            if scope == "reference":
                label = f"reference-matched timely subset, {den} pairs"
            elif scope == "all_three":
                label = f"strict three-way timely subset, {den} pairs"
            lines.append(f"| {preset} − {baseline} ({label}) | {' | '.join(columns)} |")
    rank_match = sum(row["archive_ranked_match"] is True for row in base)
    rank_compared = sum(row["archive_ranked_match"] is not None for row in base)
    effort_match = sum(row["archive_effort_match"] is True for row in base)
    effort_compared = sum(row["archive_effort_match"] is not None for row in base)
    both = sum(row["archive_ranked_match"] is True and row["archive_effort_match"] is True for row in base)
    deadline_counts = ", ".join(f"{preset} {sum(row['top9_hit'] for row in bins[preset].values())}/240"
                               for preset in (*PRESETS, VINA))
    lines.extend([
        "", f"Against original #152 c128-s30, {rank_match}/{rank_compared} available ranked heavy-coordinate"
        f" hashes and {effort_match}/{effort_compared} available full effort ledgers matched. Both matched for"
        f" {both}/240 planned pairs. Missing or invalid receipts cannot establish parity.",
        "The matched subset is conditioned on timely valid outputs in both arms and actual effort within ±5% of the"
        " paired c128-s30 count. It is a sensitivity analysis. The Vina comparison uses a historical time landmark"
        " with distinct compute and search work. It does not establish matched-quality speedup. The natural commands"
        " have fixed proposal settings and an external deadline. They do not adapt their search to consume the deadline.",
        "", "## Conclusion", "",
        f"1. Fine snapshots found an eligible near-native in {recovered} of 73 prior misses."
        f" Another {unresolved} had verified fine observations without a hit, and {unusable} were unusable.",
        "2. A verified recovered state establishes an observation limitation for that attempt. An absent fine"
        " state leaves rejected non-best trials and unsampled minimizer trajectories unresolved.",
        "3. The separate #154 replay attributed five observed misses to rolling merges and 15 to rank beyond nine."
        " This diagnostic kept that selector unchanged.",
        f"4. Top-nine hits by the deadline were {deadline_counts}. See the paired intervals and actual proposal"
        " counts for the scope of these comparisons.",
        ("5. First test feasible current-state candidates from the already-returned final snapshot in an opt-in"
         " second bank, with default selection unchanged and no additional kernel launch. An extra step-12"
         " checkpoint is a secondary coverage experiment."
         if recovered else "5. Keep default search and selection unchanged while usable observation evidence is limited."),
        "", "## Reproduction", "",
        "Both launchers use one pinned host CPU and one assigned RTX 5070 Ti per shard, with up to two concurrent"
        " shards per launch. Actual CPU allocation and GPU model, driver and binding are retained per available shard"
        " in [environment.json](environment.json). The cohort is deterministic and its checksummed input and generated"
        f" selection are recorded there. The generated cohort SHA-256 is `{cohort_sha}`.",
        "[Snapshot launcher](snapshot.sbatch) · [Fixed-deadline launcher](fixed-time.sbatch) ·"
        " [Analyzer](analyze.py) · [Scalar attempts](attempts.jsonl.xz) · [Checksums](SHA256SUMS)", "",
        "```sh",
        "SUITE=benchmarks/results/snapshot_coverage_fixed_time_2026-12-09",
        'python3 -B "$SUITE/prepare.py" --out "$COHORT"',
        'sbatch "$SUITE/snapshot.sbatch" "$PANEL" "$BUILD" "$SNAPSHOT_RAW" "$SOURCE_SEAL" "$COHORT" "$BUILD_SEAL"',
        'sbatch "$SUITE/fixed-time.sbatch" "$PANEL" "$BINARY" "$FIXED_RAW" "$SOURCE_SEAL" "$BINARY_SEAL"',
        '# After both arrays finish:',
        'python3 -B "$SUITE/analyze.py" --snapshot-private "$SNAPSHOT_RAW" --fixed-private "$FIXED_RAW" --panel-root "$PANEL" --out-dir "$OUT"',
        "```", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot-private", "fixed-private", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, help="audit step-30 near-native roles from private events")
    args = parser.parse_args()
    selection = cohort()
    cohort_sha = hashlib.sha256((json.dumps(selection, sort_keys=True, indent=2) + "\n").encode()).hexdigest()
    targets = selection["target_order"]
    expected = {(target, seed) for target in targets for seed in SEEDS}
    if len(selection["attempts"]) != 146 or len(expected) != 240:
        raise ValueError("invalid frozen experiment size")
    sweep_path = HERE.parent / "cuda_budget_sweep_2026-12-09" / "attempts.jsonl.xz"
    if digest(sweep_path) != SWEEP_SHA:
        raise ValueError("#152 archive checksum mismatch")
    historic = selected((row for row in jsonl(sweep_path) if row["engine"] == "fd-cuda" and row["preset"] == BASE), expected)
    coarse = selected(jsonl(PRIOR / "live_attempts.jsonl.xz"), expected)
    archived_deadline(targets)
    vina = selected((row for row in jsonl(sweep.prior.STAGE / "measure-cpu/runs.jsonl.xz")
                     if row["engine"] == "vina" and row["preset"] == "high"), expected)
    snapshots = snapshot_summary(args.snapshot_private, selection, historic, coarse)
    if args.panel_root is not None:
        audit_final_roles(args.snapshot_private, args.panel_root, snapshots)
    fixed = fixed_summary(args.fixed_private, targets, historic)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    evidence = args.out_dir / "attempts.jsonl.xz"
    with lzma.open(evidence, "wt", encoding="utf-8", newline="\n", preset=6) as stream:
        for row in snapshots + fixed:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    environment = dict(schema="fd-snapshot-and-deadline-v1", targets=targets, seeds=SEEDS, arms=PRESETS,
                       deadline_seconds=DEADLINE, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=DRAWS,
                       vina_archive_sha256=VINA_SHA256, cuda_sweep_archive_sha256=SWEEP_SHA,
                       candidate_audit_archive_sha256=selection["source_sha256"], cohort_sha256=cohort_sha,
                       snapshot=aggregate_environment(args.snapshot_private),
                       fixed_deadline=aggregate_environment(args.fixed_private))
    (args.out_dir / "environment.json").write_text(json.dumps(environment, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "RESULTS.md").write_text(report(targets, snapshots, fixed, vina, cohort_sha), encoding="utf-8")
    names = ("RESULTS.md", "attempts.jsonl.xz", "environment.json")
    (args.out_dir / "SHA256SUMS").write_text(
        "".join(f"{digest(args.out_dir / name)}  {name}\n" for name in names), encoding="ascii")


if __name__ == "__main__":
    main()
