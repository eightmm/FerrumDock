#!/usr/bin/env python3
"""Audit archived resident-MC candidate lists and paired final selection."""

import argparse
from collections import Counter
import importlib.util
import itertools
import json
import math
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
SWEEP = HERE.parent / "cuda_budget_sweep_2026-12-09"
RERANK = HERE.parent / "frozen_candidate_rerank_2026-12-09"
spec = importlib.util.spec_from_file_location("frozen_rerank", RERANK / "analyze.py")
rerank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rerank)
full = rerank.full
LIMIT = rerank.LIMIT
SEEDS = rerank.SEEDS
BOOTSTRAP_SEED = 20261209
DRAWS = 10000
SETTING = "c128-s30"
METRICS = ("top1", "top3", "top9")


def hits(ranks):
    return {metric: bool(ranks and min(ranks[:width]) <= LIMIT)
            for metric, width in zip(METRICS, (1, 3, 9))}


def frozen_rows():
    native, native_sha = rerank.checksummed_rows(SWEEP, "attempts.jsonl.xz")
    frozen, frozen_sha = rerank.checksummed_rows(RERANK, "attempts.jsonl.xz")
    targets = full.diagnostic.frozen_targets()
    expected = set(itertools.product(targets, SEEDS))

    def subset(rows, arm_field):
        selected = {}
        for row in rows:
            if row[arm_field] == SETTING:
                key = row["target"], row["seed"]
                if key in selected:
                    raise ValueError(f"duplicate archived key {key}")
                selected[key] = row
        if set(selected) != expected:
            raise ValueError("incomplete archived 128 × 30 development cohort")
        return selected

    baseline = subset(native, "preset")
    verified = subset(frozen, "arm")
    output = []
    for target, seed in sorted(expected):
        source = baseline[target, seed]
        audit = verified[target, seed]
        direct = rerank.geometry(source, f"{target}/{seed}")
        if (
            source["pose_file_sha256"] != audit["pose_file_sha256"]
            or source["observed_coordinate_payload_sha256"] != audit["observed_coordinate_payload_sha256"]
            or direct != audit["original_ranked_direct_rmsd"]
            or source["status"] != audit["archived_dock_status"]
        ):
            raise ValueError(f"{target}/{seed}: sweep and frozen-rank evidence differ")
        measured = hits(direct)
        if list(measured.values()) != [audit[field] for field in rerank.ORACLE_METRICS]:
            raise ValueError(f"{target}/{seed}: archived oracle counts do not reproduce")
        output.append({
            "target": target, "seed": seed, "status": source["status"],
            "retained_rmsd_by_rank_angstrom": direct,
            "retained_count": len(direct),
            "first_near_native_rank": next((i for i, rmsd in enumerate(direct, 1) if rmsd <= LIMIT), None),
            "best_retained_rmsd_angstrom": min(direct, default=None),
            "classification": source.get("classification"),
            "pose_file_sha256": source["pose_file_sha256"],
            "observed_coordinate_payload_sha256": source["observed_coordinate_payload_sha256"],
            "effort": source.get("effort"),
            "inputs": source["input_sha256"],
            "returned": measured,
        })
    return output, targets, {"#152": native_sha, "#153": frozen_sha}


def confidence(groups, targets, pairs=()):
    rng = random.Random(BOOTSTRAP_SEED)
    keys = {(label, metric): [] for label in groups for metric in METRICS}
    for treatment, control in pairs:
        for metric in METRICS:
            keys[(f"{treatment} minus {control}", metric)] = []
    counts = {}
    for label, rows in groups.items():
        counts[label] = Counter((row["target"], metric) for row in rows for metric in METRICS if row[metric])
    denominator = len(targets) * len(SEEDS)
    for _ in range(DRAWS):
        draw = rng.choices(targets, k=len(targets))
        rates = {(label, metric): sum(counts[label][target, metric] for target in draw) / denominator
                 for label in groups for metric in METRICS}
        for key, rate in rates.items():
            keys[key].append(rate)
        for treatment, control in pairs:
            for metric in METRICS:
                delta = rates[treatment, metric] - rates[control, metric]
                keys[f"{treatment} minus {control}", metric].append(delta)
    return {key: full.percentile_interval(values) for key, values in keys.items()}


def counts(rows, field):
    return Counter(metric for row in rows for metric in METRICS if row[field][metric])


def direct_rmsd(left, right):
    if not left or len(left) != len(right):
        raise ValueError("inconsistent direct RMSD coordinate span")
    squared = 0.0
    for (x, y, z), (a, b, c) in zip(left, right, strict=True):
        dx, dy, dz = x - a, y - b, z - c
        squared += dx * dx + dy * dy + dz * dz
    return math.sqrt(squared / len(left))


def select_ids(pool, candidates, limit, cutoff, distance):
    kept, decisions = [], {}
    for identifier in sorted(pool, key=lambda i: (
        candidates[i]["objective"], candidates[i]["chain_id"], candidates[i]["proposal_index"], i
    )):
        if len(kept) == limit:
            decisions[identifier] = "cap"
        elif any(distance(identifier, previous) < cutoff for previous in kept):
            decisions[identifier] = "merge"
        else:
            kept.append(identifier)
    return kept, decisions


def replay(events, reference):
    header, *events = events
    serials = header["heavy_serials"]
    if (
        header["kind"] != "header" or header["version"] != 1
        or len(serials) != len(reference) or set(serials) != set(reference)
    ):
        raise ValueError("trace header differs from frozen heavy-atom reference")
    crystal = [reference[serial] for serial in serials]
    candidates, distances, rmsds = {}, {}, {}
    default, rolling, wider = [], [], []
    chunk_steps, first_drop, ingress_chunks = [], {}, {}

    def distance(left, right):
        pair = (min(left, right), max(left, right))
        if pair not in distances:
            distances[pair] = direct_rmsd(candidates[left]["heavy_coords"], candidates[right]["heavy_coords"])
        return distances[pair]

    if not events or events[-1]["kind"] != "final":
        raise ValueError("trace missing terminal final selector")
    for event in events[:-1]:
        kind = event["kind"]
        if kind == "candidate":
            identifier = event["id"]
            if identifier in candidates or (candidates and identifier <= next(reversed(candidates))):
                raise ValueError("resident candidate IDs must be unique and advance")
            full.scalar(event["objective"], identifier)
            coordinates = event["heavy_coords"]
            if len(coordinates) != len(crystal):
                raise ValueError("candidate heavy atom count differs from reference")
            for position in coordinates:
                if len(position) != 3:
                    raise ValueError("invalid coordinate span")
                for value in position:
                    full.scalar(value, identifier)
            # Match the production PDBQT coordinate precision for oracle metrics.
            rounded = [tuple(round(value, 3) for value in position) for position in coordinates]
            rmsds[identifier] = direct_rmsd(rounded, crystal)
            candidates[identifier] = event
            ingress_chunks[identifier] = len(chunk_steps) + 1
            default.append(identifier)
            rolling.append(identifier)
            wider.append(identifier)
        elif kind == "chunk":
            chunk_steps.append(event["steps"])
            if len(default) > 64:
                default, dropped = select_ids(default, candidates, 64, 2.0, distance)
                first_drop.update({identifier: (f"rolling_{reason}", len(chunk_steps))
                                   for identifier, reason in dropped.items()})
            if default != event["kept_ids"]:
                raise ValueError("default rolling archive IDs differ from native trace")
            if len(rolling) > 64:
                rolling, _ = select_ids(rolling, candidates, 64, 1.0, distance)
            if len(wider) > 128:
                wider, _ = select_ids(wider, candidates, 128, 2.0, distance)
        else:
            raise ValueError(f"unexpected resident event {kind}")
    if chunk_steps != [1, 1, 28]:
        raise ValueError(f"unexpected resident chunk sequence {chunk_steps}")
    final = events[-1]
    if (final["cutoff"], final["capacity"], final["energy_window"], final["max_modes"]) != (2.0, 64, None, 9):
        raise ValueError("native final selection differs from 128×30 sweep policy")
    original, dropped = select_ids(default, candidates, 9, 2.0, distance)
    if original != final["kept_ids"]:
        raise ValueError("default final selector IDs differ from native trace")
    first_drop.update({identifier: (f"final_{reason}", None) for identifier, reason in dropped.items()})
    alternative, _ = select_ids(default, candidates, 9, 1.0, distance)
    rolling_final, _ = select_ids(rolling, candidates, 9, 1.0, distance)
    depth, _ = select_ids(default, candidates, max(9, len(default)), 2.0, distance)
    wide_final, _ = select_ids(wider, candidates, 9, 2.0, distance)
    if original[:1] != alternative[:1] or original != depth[:9]:
        raise ValueError("final-only cutoff or depth altered the fixed lowest objective")
    resident_near = [identifier for identifier, rmsd in rmsds.items() if rmsd <= LIMIT]
    observed_lineage = []
    for identifier in resident_near:
        candidate = candidates[identifier]
        loss, chunk = first_drop.get(identifier, ("retained", None))
        observed_lineage.append({
            "id": identifier, "chain_id": candidate["chain_id"], "proposal_index": candidate["proposal_index"],
            "ingress_chunk": ingress_chunks[identifier], "crystal_rmsd_angstrom": rmsds[identifier],
            "first_loss": loss, "rolling_loss_chunk": chunk,
            "native_final_rank": original.index(identifier) + 1 if identifier in original else None,
        })
    stage_losses = Counter(row["first_loss"] for row in observed_lineage)
    bank_near = sum(rmsds[identifier] <= LIMIT for identifier in default)
    depth_near = any(rmsds[identifier] <= LIMIT for identifier in depth)
    if any(rmsds[identifier] <= LIMIT for identifier in original):
        bottleneck = "retained"
    elif not resident_near:
        bottleneck = "absent_exposed_ingress"
    elif not bank_near:
        rolling_losses = {field for field in stage_losses if field.startswith("rolling_")}
        bottleneck = next(iter(rolling_losses)) if len(rolling_losses) == 1 else "rolling_both"
    elif not depth_near:
        bottleneck = "final_merge"
    else:
        bottleneck = "final_depth"
    bank_evidence = {}
    for policy, bank in (("default_ids", default), ("final1_ids", default),
                         ("rolling1_final1_ids", rolling), ("rolling128_ids", wider)):
        bank_evidence[policy] = {
            "preselection_bank_sha256": full.identity_hash(full.encoded([candidates[identifier] for identifier in bank])),
            "preselection_count": len(bank),
            "preselection_near_native_count": sum(rmsds[identifier] <= LIMIT for identifier in bank),
        }
    ingress_hash = full.identity_hash(full.encoded(list(candidates.values())))
    return {
        "header_serials": serials, "default_ids": original, "candidates": candidates, "rmsds": rmsds,
        "ingress_count": len(candidates), "ingress_near_native_count": len(resident_near),
        "shared_ingress_sha256": ingress_hash,
        "attempt_bottleneck": bottleneck,
        "near_native_lineage": observed_lineage,
        "default_preselection_bank_sha256": bank_evidence["default_ids"]["preselection_bank_sha256"],
        "bank_evidence": bank_evidence,
        "default_preselection_count": len(default),
        "default_preselection_near_native_count": bank_near,
        "near_native_candidate_first_losses": dict(stage_losses),
        "final1_ids": alternative, "rolling1_final1_ids": rolling_final, "rolling128_ids": wide_final, "depth2_ids": depth,
    }


POLICIES = {
    "Default 2 Å, cap 64": "default_ids",
    "Final-only 1 Å": "final1_ids",
    "Rolling and final 1 Å": "rolling1_final1_ids",
    "Rolling cap 128": "rolling128_ids",
}
CONTROL = next(iter(POLICIES))


def verify_native_matches_trace(path, case, row, result):
    full.audit_current_poses(path, case, row)
    poses = full.comparator.parse_poses(path)
    if len(poses) != len(result["default_ids"]):
        raise ValueError(f"{path}: native selected pose count differs from trace")
    for (atoms, _), identifier in zip(poses, result["default_ids"], strict=True):
        positions = result["candidates"][identifier]["heavy_coords"]
        for serial, raw_position in zip(result["header_serials"], positions, strict=True):
            if max(abs(value - written) for value, written in zip(raw_position, atoms[serial][1], strict=True)) > 0.000501:
                raise ValueError(f"{path}: serialized native geometry differs from selected ID")
    for identifier, rmsd in zip(result["default_ids"], row["direct_rmsd_by_rank"], strict=True):
        if not math.isclose(rmsd, result["rmsds"][identifier], abs_tol=1e-8, rel_tol=1e-10):
            raise ValueError(f"{path}: native and replay RMSD at PDBQT precision differ")


def live_rows(private, panel, archived, digests):
    keys = {(row["target"], row["seed"]): row for row in archived}
    found = {(path.parents[1].name, int(path.parent.name)) for path in private.glob("*/*/receipt.json")}
    if set(keys) != found:
        raise ValueError(f"expected {len(keys)} terminal live receipts, found {len(found)}")
    inputs = {}
    output = []
    for (target, seed), baseline in sorted(keys.items()):
        folder = private / target / str(seed)
        path = folder / "receipt.json"
        row = full.read(path)
        if (
            row["schema"] != "fd-resident-mc-candidate-audit-v1" or row["target"] != target
            or row["seed"] != seed or row["preset"] != SETTING or row["engine"] != "fd-cuda"
            or (row["chains"], row["steps"]) != (128, 30)
            or row["status"] not in {"success", "failure", "timeout"}
            or row["source_archive_sha256"] != digests["#152"]
            or row["input_sha256"] != baseline["inputs"]
            or row["archived"]["observed_coordinate_payload_sha256"] != baseline["observed_coordinate_payload_sha256"]
            or row["archived"]["direct_rmsd_by_rank"] != baseline["retained_rmsd_by_rank_angstrom"]
            or row["archived"]["effort"] != baseline["effort"]
        ):
            raise ValueError(f"{path}: unexpected live or archived key and provenance")
        attempt = {
            "target": target, "seed": seed, "status": row["status"], "reason": row["reason"],
            "wall_seconds": row["wall_seconds"], "events_sha256": row["events_sha256"],
            "receipt_sha256": full.diagnostic.sha256(path), "pose_file_sha256": row["pose_file_sha256"],
            "historical_parity": row["parity"], "effort": row.get("effort"),
            "live_native_ranked_rmsd": row["direct_rmsd_by_rank"],
            "archived_ranked_rmsd": baseline["retained_rmsd_by_rank_angstrom"],
            "archive_ordered_pose_sha256": baseline["observed_coordinate_payload_sha256"],
            "live_ordered_pose_sha256": row.get("observed_coordinate_payload_sha256"),
        }
        if row["status"] != "success":
            attempt.update(policies={label: hits([]) for label in POLICIES},
                           attempt_bottleneck="unavailable_trace")
            output.append(attempt)
            continue
        if target not in inputs:
            case = full.comparator.load_case(panel / "targets" / target)
            actual = {source.name: full.diagnostic.sha256(source) for source in case[0].values()}
            if actual != baseline["inputs"]:
                raise ValueError(f"{target}: replay inputs differ from frozen archive")
            inputs[target] = case
        case = inputs[target]
        events_path = folder / "events.jsonl"
        if full.diagnostic.sha256(events_path) != row["events_sha256"]:
            raise ValueError(f"{events_path}: event digest differs")
        events = list(full.diagnostic.read_jsonl(events_path))
        if len(events) != row["trace_event_count"]:
            raise ValueError(f"{events_path}: event count differs")
        result = replay(events, case[4])
        verify_native_matches_trace(folder / "poses.pdbqt", case, row, result)
        observed_parity = {
            "heavy_coordinates": row["observed_coordinate_payload_sha256"] == baseline["observed_coordinate_payload_sha256"],
            "rmsd": len(row["direct_rmsd_by_rank"]) == len(baseline["retained_rmsd_by_rank_angstrom"]) and all(
                math.isclose(x, y, rel_tol=0, abs_tol=1e-10)
                for x, y in zip(row["direct_rmsd_by_rank"], baseline["retained_rmsd_by_rank_angstrom"])
            ),
            "effort": row["effort"] == baseline["effort"],
        }
        observed_parity["exact"] = all(observed_parity.values())
        if observed_parity != row["parity"]:
            raise ValueError(f"{path}: recorded historical replay parity differs")
        variants = {}
        for label, field in POLICIES.items():
            identifiers = result[field]
            ranks = [result["rmsds"][identifier] for identifier in identifiers]
            variants[label] = ({"candidate_ids": identifiers, "ranked_rmsd_angstrom": ranks}
                               | result["bank_evidence"][field] | hits(ranks))
        if any(variants[CONTROL][metric] != outcome for metric, outcome in hits(row["direct_rmsd_by_rank"]).items()):
            raise ValueError(f"{path}: native score outcome differs from replayed default")
        attempt.update(policies=variants, **{field: result[field] for field in (
            "attempt_bottleneck", "ingress_count", "ingress_near_native_count", "shared_ingress_sha256",
            "default_preselection_bank_sha256", "default_preselection_count",
            "default_preselection_near_native_count", "near_native_candidate_first_losses", "near_native_lineage",
        )})
        attempt.update(
            depth_kept_count=len(result["depth2_ids"]),
            depth_first_near_native_rank=next((rank for rank, identifier in enumerate(result["depth2_ids"], 1)
                                               if result["rmsds"][identifier] <= LIMIT), None),
        )
        output.append(attempt)
    return output


def count_ci(count, n, interval):
    return f"{count}/{n} ({100 * count / n:.1f}%) [{100 * interval[0]:.1f}, {100 * interval[1]:.1f}]"


def render(archived, live, targets, digests):
    n = len(archived)
    by_rank = Counter(row["first_near_native_rank"] for row in archived)
    archived_results = counts(archived, "returned")
    groups = {"Archived": [{"target": row["target"]} | row["returned"] for row in archived]}
    pairs = []
    for label in POLICIES:
        groups[label] = [{"target": row["target"]} | row["policies"][label] for row in live]
        if label != CONTROL:
            pairs.append((label, CONTROL))
    intervals = confidence(groups, targets, pairs)
    archive_absent = n - archived_results["top9"]
    completed = sum(row["status"] == "success" for row in live)
    parity = Counter(field for row in live if row["status"] == "success"
                     for field, ok in row["historical_parity"].items() if ok)
    outcomes = {label: Counter(metric for row in rows for metric in METRICS if row[metric])
                for label, rows in groups.items()}
    lost = Counter(row["attempt_bottleneck"] for row in live)
    lines = [
        "# Candidate diversity at fixed resident-MC search work", "",
        f"The cohort has {n} planned attempts on 24 frozen development targets and seeds 42–51, "
        "with 128 resident CUDA MC chains, 30 proposals per chain and an opt00 cap of 128 local evaluations per minimization. "
        "One RTX 5070 Ti run per key recorded the native candidate stream. Offline comparisons reuse "
        "that stream and perform selection only. The archived result and the new audit keep "
        "their own denominators. [CUDA sweep](../cuda_budget_sweep_2026-12-09/RESULTS.md) · "
        "[Frozen reranking](../frozen_candidate_rerank_2026-12-09/RESULTS.md)",
        "",
        f"The archive shows {archived_results['top1']}/{n} top-1, {archived_results['top3']}/{n} "
        f"oracle top-3 and {archived_results['top9']}/{n} oracle top-9. Each of the {archive_absent} "
        "attempts without a returned near-native filled nine slots. The original files identify "
        "returned geometry and aggregate work. Their rank and effort receipts leave preselection "
        "candidate identities and causes of loss unobserved.",
        "",
        f"The audit replayed {completed}/{n} attempts with the new hidden, unsupported "
        "`--audit-resident-mc-candidates` diagnostic, which wrote a private stderr trace. "
        f"Ranked heavy-coordinate identity agreed with #152 for {parity['heavy_coordinates']}/{completed}, "
        f"direct RMSDs for {parity['rmsd']}/{completed}, and the full effort ledger for "
        f"{parity['effort']}/{completed}. Ingress and final trace serialization and stderr I/O "
        "are inside the reported `resident_candidate_time` span when stage profiling is enabled. "
        "Trace serialization and I/O also add command wall time. "
        "Command and stage timing parity were outside the comparison. "
        "Default rolling and final IDs were independently "
        "replayed and checked against every usable native trace. The final-only comparison "
        "uses one identical preselection bank. Other variants consume the same recorded ingress "
        "and effort while allowing their rolling banks to differ.",
        "",
        "## Policy in the pinned CUDA resident-MC path", "",
        "The device keeps per-chain best and current states. With nine requested modes and 128 "
        "chains, the host uses two one-proposal snapshots and a 28-proposal suffix. It extracts "
        "changed chain bests and the eligible current pose during a one-step acceptance. The "
        "host filters decoded candidates by finite coordinates and energy and the combined "
        "device and host box-feasibility checks. This is a feasibility-filtered host archive "
        "fed by device snapshots. Intermediate poses in the long suffix can escape observation.",
        "[Snapshot schedule](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/dock.rs#L338-L390) · "
        "[Ingress and archive](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/dock.rs#L8373-L8534)",
        "",
        "The CLI sets the rolling cap to the larger of 64 and the requested modes, a 2 Å "
        "direct RMSD cutoff and energy_window=None. These are command settings. SearchConfig "
        "has a separate library default energy window of 3 kcal/mol. The host compacts when "
        "the pool exceeds the cap, then selects at most nine output modes with the same cutoff. "
        "Ordering is ascending search objective with chain, proposal and candidate ID as the "
        "tie key. Greedy selection skips candidates strictly within the cutoff of a kept pose "
        "and stops once the cap is filled. [CLI settings](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/cpu_runtime.rs#L70-L89) · "
        "[Objective and tie key](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-optim/src/mc_search.rs#L769-L782) · "
        "[Greedy selector](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-optim/src/rmsd.rs#L1666-L1730) · "
        "[Final selection](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/dock.rs#L5824-L5833)",
        "",
        "## Paired final selection", "",
        "Oracle top-3 and top-9 use the best receptor-frame direct heavy-atom RMSD among up "
        "to the first three and nine ranked poses. Every hit uses RMSD ≤2 Å at PDBQT precision. "
        "The dedup comparator uses full trace precision. Failed or incomplete audited "
        "attempts contribute zero hits to every live policy. Confidence intervals resample the "
        f"24 targets with their ten seeds in {DRAWS:,} deterministic draws, seed {BOOTSTRAP_SEED}. "
        "Deltas subtract the paired default count within every draw.",
        "",
        "| Setting | Top-1 [95% CI, %] | Oracle top-3 [95% CI, %] | Oracle top-9 [95% CI, %] |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, tally in outcomes.items():
        text = " | ".join(count_ci(tally[metric], n, intervals[label, metric]) for metric in METRICS)
        lines.append(f"| {label} | {text} |")
    lines.extend([
        "",
        "| Replay variant | Top-1 paired delta, hits / pp [95% CI] | Top-3 paired delta | Top-9 paired delta | Top-9 gains / losses |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for label, _ in pairs:
        columns = []
        for metric in METRICS:
            delta = outcomes[label][metric] - outcomes[CONTROL][metric]
            lo, hi = intervals[f"{label} minus {CONTROL}", metric]
            columns.append(f"{delta:+d} / {100 * delta / n:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        gain = sum(row["policies"][label]["top9"] and not row["policies"][CONTROL]["top9"] for row in live)
        loss = sum(row["policies"][CONTROL]["top9"] and not row["policies"][label]["top9"] for row in live)
        lines.append(f"| {label} | {' | '.join(columns)} | {gain} / {loss} |")
    rank_changes = {
        label: sum(row["status"] == "success"
                   and row["policies"][label]["candidate_ids"][:1] != row["policies"][CONTROL]["candidate_ids"][:1]
                   for row in live) for label, _ in pairs
    }
    lines.extend([
        "",
        "Changing the final cutoff on a fixed bank keeps the lowest-objective first pose. "
        "Observed first-pose identity changes were "
        + ", ".join(f"{label} {count}" for label, count in rank_changes.items()) + ".",
        "",
        "## Where observable near-native candidates leave the archive", "",
        "Attempt categories are mutually exclusive. Returned hits are assigned first. For "
        "remaining attempts, the earliest observable boundary is absent exposed ingress, "
        "then absence from the rolling final bank. Rolling loss is split into merge, cap, "
        "or a mixture of those decisions across near-native candidate IDs. If the bank "
        "still contains a near-native, replaying final 2 Å selection through the whole "
        "bank separates final merging from presence beyond rank nine. An unavailable "
        "trace keeps its own category.",
        "",
        "| Earliest observable boundary | Attempts |",
        "| --- | ---: |",
    ])
    categories = (
        ("retained", "Near-native returned"), ("absent_exposed_ingress", "Absent from exposed feasible ingress"),
        ("rolling_merge", "Rolling merge only"), ("rolling_cap", "Rolling cap only"),
        ("rolling_both", "Both rolling decisions"), ("final_merge", "Final merge in depth replay"),
        ("final_depth", "Final rank beyond nine"), ("unavailable_trace", "Unavailable trace"),
    )
    for code, label in categories:
        lines.append(f"| {label} | {lost[code]} |")
    occ = Counter()
    for row in live:
        occ.update(row.get("near_native_candidate_first_losses", {}))
    lines.extend([
        "",
        "The occurrence ledger counts candidate IDs, including repeated observations of similar "
        "geometry. Its entries retain the first recorded departure of each near-native ID. A "
        "cap decision stops the native scan and leaves the later candidate's merge outcome "
        "unmeasured at that boundary. The attempt-level depth replay tests that distinction "
        "at final selection.",
        "",
        "| Near-native ingress ID fate | IDs |", "| --- | ---: |",
    ])
    for key in ("rolling_merge", "rolling_cap", "final_merge", "final_cap", "retained"):
        lines.append(f"| {key} | {occ[key]} |")
    lines.extend([
        "",
        f"At the original final 2 Å cutoff, the same-bank depth diagnostic found {lost['final_depth']} "
        "additional near-natives beyond rank nine. The frozen first-hit rank counts were "
        + ", ".join(f"{rank}→{number}" for rank, number in sorted((rank, number) for rank, number in by_rank.items() if rank is not None))
        + f", and {by_rank[None]} had none.",
    ])
    depth_ranks = [row["depth_first_near_native_rank"] for row in live
                   if row.get("depth_first_near_native_rank")]
    last_needed = max((rank for rank in depth_ranks if rank > 9), default=None)
    depths = [("9", 9), ("16", 16), ("32", 32), ("All selected", None)]
    if last_needed and last_needed not in (16, 32):
        depths.insert(2 if last_needed < 32 else 3, (str(last_needed), last_needed))
    depth_groups = {
        label: [{"target": row["target"], "top1": False, "top3": False, "top9": (
            row.get("depth_first_near_native_rank") is not None
            and (limit is None or row["depth_first_near_native_rank"] <= limit)
        )} for row in live]
        for label, limit in depths
    }
    contrasts = [(label, "9") for label in depth_groups if label != "9"]
    depth_ci = confidence(depth_groups, targets, contrasts)
    base_depth_hits = sum(row["top9"] for row in depth_groups["9"])
    lines.extend([
        "",
        "### Oracle at deeper output on the default bank",
        "",
        "| Output depth | Near-native available [95% CI, %] | Added hits vs nine | Paired delta, pp [95% CI] |",
        "| --- | ---: | ---: | ---: |",
    ])
    for label in depth_groups:
        count = sum(row["top9"] for row in depth_groups[label])
        interval = depth_ci[label, "top9"]
        lo, hi = depth_ci.get((f"{label} minus 9", "top9"), (0.0, 0.0))
        delta = count - base_depth_hits
        lines.append(f"| {label} | {count_ci(count, n, interval)} | {delta:+d} "
                     f"| {100 * delta / n:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    if last_needed:
        lines.extend([
            "",
            f"Depth {last_needed} was the smallest common depth that recovered all "
            f"{lost['final_depth']} additional near-natives in the observed banks. "
            "At 128 chains and 30 proposals per chain, the existing opt-in --num-modes setting "
            "can expose these alternatives. Positive depths through 64 keep the rolling "
            "capacity at 64 and the snapshot schedule at [1, 1, 28]. The depth replay "
            "supports testing a deeper downstream pool at this setting while retaining "
            "the default output and the top-nine comparison. These counts use the RMSD "
            "oracle at the stated depth. [Archive sizing](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/cpu_runtime.rs#L70-L89) · "
            "[Snapshot sizing](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/dock.rs#L348-L390)",
        ])
    if lost["absent_exposed_ingress"] > max(lost["final_depth"], lost["final_merge"],
                                           lost["rolling_merge"] + lost["rolling_cap"] + lost["rolling_both"]):
        lines.extend([
            "",
            "Prioritize a fixed-work comparison of trajectory snapshot coverage or candidate "
            "generation. Final selection can act only on the observed bank. The absence of a "
            "near-native among exposed feasible candidates leaves its presence between "
            "snapshots unresolved.",
        ])
    else:
        lines.extend([
            "",
            "Test the smallest selector change supported by the paired counts, with candidate "
            "coverage measured on the same exposed stream. The device's unsampled states "
            "leave earlier search coverage unresolved.",
        ])
    lines.extend([
        "", "## Reproduction and evidence", "",
        "The opt-in build (3304) supplied audit array 3306. Run the candidate trace with "
        "the verified frozen development panel and collect its private terminal receipts. "
        "The flag is diagnostic-only and may be removed without notice. Its CLI guard pins "
        "single-seed CUDA resident MC with direct RMSD, Vina opt00, random starts, no direct "
        "refinement, no preconditioning or restraints, and device diversity disabled. It "
        "requires 128 chains, 30 proposals per chain, a cap of 128 local evaluations per minimization "
        "and nine modes. "
        "The archived baseline and live scalar "
        "artifacts carry the source and trace digests, selector outcomes and near-native lineage. "
        "[CLI audit entry](../../../docs/cli-and-artifacts.md#private-resident-mc-audit) · "
        "[Build](build.sbatch) · [Audit](audit.sbatch) · [Measurement worker](measure.py) · "
        "[Archived scalars](archived_attempts.jsonl.xz) · [Live scalars](live_attempts.jsonl.xz) · "
        "[Environment](environment.json) · [Checksums](SHA256SUMS)",
        "",
        "~~~sh",
        "DIAG=benchmarks/results/candidate_diversity_audit_2026-12-09",
        'OUT=$(mktemp -d target/candidate-diversity-audit/analysis.XXXXXX)',
        'PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --private "$PRIVATE" --panel-root "$PANEL" --out-dir "$OUT"',
        "~~~",
        "",
    ])
    lines.extend(f"- {source} attempt archive SHA-256 {value}." for source, value in digests.items())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.out_dir / name for name in ("archived_attempts.jsonl.xz", "live_attempts.jsonl.xz", "RESULTS.md")]
    if any(path.exists() for path in paths):
        parser.error("an output already exists")
    archived, targets, digests = frozen_rows()
    live = live_rows(args.private, args.panel_root, archived, digests)
    report = render(archived, live, targets, digests)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    full.write_xz(paths[0], archived)
    full.write_xz(paths[1], live)
    with paths[2].open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
