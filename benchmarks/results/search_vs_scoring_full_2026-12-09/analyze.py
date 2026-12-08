#!/usr/bin/env python3
"""Join #146, native replay, and shared-objective receipts for the full development panel."""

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
import sys

HERE = Path(__file__).resolve().parent
SENTINEL = HERE.parent / "search_vs_scoring_diagnostic_2026-12-09"
BENCHMARKS = HERE.parents[1]
sys.path.insert(0, str(BENCHMARKS))
import compare_engines as comparator

spec = importlib.util.spec_from_file_location("sentinel_analysis", SENTINEL / "analyze.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)
from collect_stage1 import encoded, identity_hash, select

ARMS = (("vina", "high"), ("fd-cpu", "low"), ("fd-cpu", "high"),
        ("fd-cuda", "low"), ("fd-cuda", "high"))
FD_ENGINES = ("fd-cpu", "fd-cuda")
PRESET_STARTS = {"low": 4, "high": 16}
SEEDS = diagnostic.SEEDS
RMSD_LIMIT = diagnostic.THRESHOLD
ENERGY_BAND = diagnostic.ENERGY_TOLERANCE_KCAL_MOL
BOOTSTRAP_SEED = 20261209
BOOTSTRAP_DRAWS = 10000
COMMON_SCORE_TOLERANCE = 1e-8
RECOVERY_TIMEOUT_SECONDS = 210
RECOVERY_KEYS = {("1hsg", "vina", "high", 43)} | {
    ("1hpx", "vina", "high", seed) for seed in (43, 44, 47, 50, 51)
}
RECOVERY_RETRY_KEY = ("1hpx", "vina", "high", 44)
EVALUABLE = ("search", "scoring_or_ranking", "local_rescue", "ranking_rescue", "ambiguous")
CATEGORIES = ("hit", "replay_timeout", "replay_failure", "probe_failure", *EVALUABLE)
OUTCOMES = ("hit", "miss", "failure")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def outcome(success, rmsd):
    if not success:
        return "failure"
    return "hit" if rmsd <= RMSD_LIMIT else "miss"


def scalar(value, label):
    return diagnostic.objective(value, label)


def audit_current_poses(path, case, dock):
    _, _, template, heavy, reference = case
    ranks = comparator.parse_poses(path)
    if len(ranks) != dock["pose_count"] or not 1 <= len(ranks) <= 9:
        raise ValueError(f"{path}: expected one to nine ranked poses")
    if diagnostic.sha256(path) != dock["pose_file_sha256"]:
        raise ValueError(f"{path}: rank file digest disagrees with dock receipt")
    all_atoms_verified = True
    vectors = []
    values = []
    heavy_set = set(heavy)
    for atoms, _ in ranks:
        pose_heavy = {serial for serial, (identity, _) in atoms.items() if identity[1] not in ("H", "HD")}
        if pose_heavy != heavy_set or any(atoms[serial][0] != template[serial][0] for serial in heavy):
            raise ValueError(f"{path}: heavy atom identities differ from frozen ligand")
        all_atoms_verified &= atoms.keys() == template.keys() and all(
            atoms[serial][0] == template[serial][0] for serial in atoms
        )
        coords = [atoms[serial][1] for serial in heavy]
        vectors.append(coords)
        values.append(math.sqrt(math.fsum(math.dist(atoms[i][1], reference[i]) ** 2 for i in heavy) / len(heavy)))
    observed_digest = identity_hash(encoded(vectors))
    if observed_digest != dock["observed_coordinate_payload_sha256"]:
        raise ValueError(f"{path}: independent heavy-coordinate digest disagrees with worker")
    if all_atoms_verified != dock["full_atom_identity_verified"]:
        raise ValueError(f"{path}: full atom identity receipt disagrees with independent check")
    if all_atoms_verified:
        atom_ids = sorted(template)
        full_payload = [[[serial, *atoms[serial][0], *atoms[serial][1]] for serial in atom_ids]
                        for atoms, _ in ranks]
        if (
            identity_hash(encoded(full_payload)) != dock["full_atom_payload_sha256"]
            or dock["retained_atom_count"] != len(template)
            or dock["retained_hydrogen_count"] != len(template) - len(heavy)
        ):
            raise ValueError(f"{path}: full pose and hydrogen receipt differs from independent check")
    archived_ranks = dock["direct_rmsd_by_rank"]
    if len(archived_ranks) != len(values) or any(
        not math.isclose(diagnostic.nonnegative(a, path), b, abs_tol=1e-8, rel_tol=1e-10)
        for a, b in zip(archived_ranks, values)
    ):
        raise ValueError(f"{path}: independent RMSD disagrees with dock receipt")
    if (dock["top1_direct"], dock["top9_direct"]) != (archived_ranks[0], min(archived_ranks)):
        raise ValueError(f"{path}: worker top-1/top-9 fields disagree with ranks")
    return values


def classify_current(dock, probe, crystal):
    status = dock["status"]
    if status != "success":
        return {"classification": "replay_timeout" if status == "timeout" else "replay_failure"}
    hit = dock["top1_direct"] <= RMSD_LIMIT
    if probe["status"] != "measured":
        return {"classification": "hit" if hit else "probe_failure"}
    if probe["objective_sha256"] != crystal["objective_sha256"]:
        raise ValueError(f"{diagnostic.run_key(dock)}: probe and prepared crystal objectives disagree")
    rank_records = probe["ranks"]
    expected_ranks = [1] if hit else list(range(1, dock["pose_count"] + 1))
    if [item["rank"] for item in rank_records] != expected_ranks:
        raise ValueError(f"{diagnostic.run_key(dock)}: probe ranked coverage differs from requested ranks")
    for record in rank_records:
        rank = record["rank"]
        if not math.isclose(record["direct_rmsd"], dock["direct_rmsd_by_rank"][rank - 1],
                            abs_tol=1e-8, rel_tol=1e-10):
            raise ValueError(f"{diagnostic.run_key(dock)}: probe initial RMSD disagrees with dock rank")
    top1_common = scalar(rank_records[0]["initial_score"]["search_objective"], "top1 common score")
    common = {"top1_common_objective_kcal_mol": top1_common}
    if hit:
        return common | {"classification": "hit"}
    prospective = dock | {
        "success": True,
        "pose_verification": {"coordinate_payload_sha256": dock["observed_coordinate_payload_sha256"]},
    }
    winner = min(rank_records, key=lambda pose: (
        scalar(pose["final_score"]["search_objective"], "probe score"), pose["rank"]
    ))
    target_crystal = crystal["measurement"]
    measured = probe | {
        "status": "matched",
        "archived_coordinate_payload_sha256": dock["observed_coordinate_payload_sha256"],
        "observed_coordinate_payload_sha256": dock["observed_coordinate_payload_sha256"],
        "crystal_minimized": target_crystal["final_score"]["search_objective"],
        "crystal_minimized_direct_rmsd": target_crystal["minimized_direct_rmsd"],
        "found_minimized": winner["final_score"]["search_objective"],
        "found_best_rank": winner["rank"],
    }
    classified = diagnostic.classify(prospective, measured, crystal)
    classified.pop("measurement_status", None)
    classified.pop("archived_coordinate_payload_sha256", None)
    classified.pop("observed_coordinate_payload_sha256", None)
    return common | classified


def check_key(receipt, key, kind, path):
    if receipt.get("type") != kind or diagnostic.run_key(receipt) != key:
        raise ValueError(f"{path}: receipt key or type does not match planned attempt")


def audit_crystals(receipts, targets, original):
    crystals = {}
    for target in targets:
        path = receipts / "crystal" / f"{target}.json"
        crystal = read(path)
        if crystal["type"] != "crystal" or crystal["target"] != target:
            raise ValueError(f"{path}: invalid crystal receipt")
        if crystal["status"] == "measured":
            policy = crystal["policy"]
            expected = {"scoring": "vina", "backend": "cpu", "precision": "fp64", "mode": "direct",
                        "optimizer": "opt00", "objective": "search_objective", "local_evals": 128}
            inputs = original[target, "fd-cpu", "high", SEEDS[0]]["inputs"]
            if (
                policy["inputs"] != inputs or any(policy[k] != v for k, v in expected.items())
                or identity_hash(encoded(policy)) != crystal["objective_sha256"]
            ):
                raise ValueError(f"{path}: common objective or frozen input receipt differs")
            measurement = crystal["measurement"]
            diagnostic.nonnegative(measurement["minimized_direct_rmsd"], path)
            scalar(measurement["final_score"]["search_objective"], path)
        elif crystal["status"] not in {"failure", "timeout"} or not crystal["reason"]:
            raise ValueError(f"{path}: invalid terminal crystal status")
        crystals[target] = crystal
    if len({row["policy"]["binary_sha256"] for row in crystals.values()
            if row["status"] == "measured"}) > 1:
        raise ValueError("common crystal objectives used different binaries")
    return crystals


def audit_attempt(receipts, case, original, crystal, recovery=False):
    key = diagnostic.run_key(original)
    target, engine, preset, seed = key
    dock_path = receipts / "dock" / target / engine / f"{seed}.json"
    probe_path = receipts / "probe" / target / engine / f"{seed}.json"
    pose_path = receipts / "poses" / target / engine / f"{seed}.pdbqt"
    dock, probe = read(dock_path), read(probe_path)
    check_key(dock, key, "dock", dock_path)
    check_key(probe, key, "probe", probe_path)
    archive_sha = original["pose_verification"]["coordinate_payload_sha256"]
    if (
        dock["archived_success"] != original["success"]
        or dock["archived_coordinate_payload_sha256"] != archive_sha
        or dock.get("archived_native_top1_reported_score") is not None
    ):
        raise ValueError(f"{dock_path}: original archive linkage differs")
    if (
        dock["status"] not in {"success", "timeout", "failure"}
        or probe["status"] not in {"measured", "no_pose", "timeout", "failure"}
    ):
        raise ValueError(f"{dock_path}: invalid terminal status")
    timeout = RECOVERY_TIMEOUT_SECONDS if recovery else original["timeout_seconds"]
    if dock.get("timeout_seconds") != timeout:
        raise ValueError(f"{dock_path}: unexpected command timeout policy")
    if dock.get("input_sha256", original["inputs"]) != original["inputs"]:
        raise ValueError(f"{dock_path}: measured input hashes differ")
    if dock.get("original_binary_sha256", original["tools"][engine]["sha256"]) != original["tools"][engine]["sha256"]:
        raise ValueError(f"{dock_path}: wrong original engine binary digest")
    if dock["status"] != "success" and (dock["pose_count"] or dock["pose_file_sha256"] or pose_path.exists()):
        raise ValueError(f"{dock_path}: failed dock contains terminal ranked poses")
    if (
        (dock["status"] == "success" and probe["status"] == "no_pose")
        or (dock["status"] != "success" and probe["status"] == "measured")
        or (probe.get("pose_file_sha256") is not None and probe["pose_file_sha256"] != dock["pose_file_sha256"])
        or (probe["status"] == "measured" and not probe.get("pose_file_sha256"))
    ):
        raise ValueError(f"{probe_path}: prospective probe and dock evidence are inconsistent")

    current_success = dock["status"] == "success"
    if current_success:
        audit_current_poses(pose_path, case, dock)
        native = dock["native_reported_score_by_rank"]
        if (
            len(native) != dock["pose_count"] or native[0] != dock["native_top1_reported_score"]
            or any(not math.isfinite(v) for v in native)
        ):
            raise ValueError(f"{dock_path}: native score receipt is inconsistent")
        if not dock.get("input_sha256") or not dock.get("binary_sha256"):
            raise ValueError(f"{dock_path}: complete native provenance required")
        expected_config = {"num_modes": 9}
        if engine == "vina":
            expected_config.update(exhaustiveness=8, cpu=1)
        else:
            backend = engine.split("-")[1]
            expected_config.update(
                backend=backend, search_execution="host-mc" if backend == "cpu" else "resident-mc",
                seed=seed, exhaustiveness=PRESET_STARTS[preset], mc_steps_per_chain=15,
                local_max_evaluations=128, optimizer="opt00", search_strategy="mc-chains@1",
            )
            if backend == "cpu":
                expected_config["cpu_threads"] = 1
            else:
                expected_config.update(cuda_kernels="rust", cuda_mapping="warp-per-chain")
        if any(dock["configuration"].get(field) != value for field, value in expected_config.items()):
            raise ValueError(f"{dock_path}: native configuration differs from scheduled arm")

    archive_match = "unavailable"
    if archive_sha and current_success:
        if dock["observed_coordinate_payload_sha256"] == archive_sha:
            archive_match = "exact"
            if len(original["direct_rmsd_by_rank"]) != dock["pose_count"] or any(
                not math.isclose(old, new, abs_tol=1e-8, rel_tol=1e-10)
                for old, new in zip(original["direct_rmsd_by_rank"], dock["direct_rmsd_by_rank"])
            ):
                raise ValueError(f"{dock_path}: exact pose replay has different receptor-frame RMSD")
        else:
            archive_match = "different"
    original_label = outcome(original["success"], original["top1_direct"])
    current_label = outcome(current_success, dock["top1_direct"])
    result = dict(zip(diagnostic.KEYS, key)) | {
        "original_outcome": original_label,
        "original_failure_stage": original["failure_stage"],
        "original_top1_direct": original["top1_direct"],
        "original_top9_direct": original["top9_direct"],
        "replay_outcome": current_label,
        "archive_heavy_pose_match": archive_match,
        "original_rmsd_delta": dock["top1_direct"] - original["top1_direct"]
        if current_success and original["success"] else None,
        "dock_receipt_sha256": diagnostic.sha256(dock_path),
        "probe_receipt_sha256": diagnostic.sha256(probe_path),
        "probe_status": probe["status"],
        "probe_reason": probe.get("reason"),
    }
    result.update(select(dock, (
        "status", "reason", "wall_seconds", "timeout_seconds", "binary_sha256", "original_binary_sha256",
        "input_sha256", "configuration", "effort", "cuda_execution", "version", "pose_count",
        "top1_direct", "top9_direct", "direct_rmsd_by_rank", "native_score_source", "pose_file_sha256",
        "native_top1_reported_score", "native_reported_score_by_rank", "archived_coordinate_payload_sha256",
        "observed_coordinate_payload_sha256", "full_atom_identity_verified", "full_atom_payload_sha256",
        "retained_atom_count", "retained_hydrogen_count",
    )))
    if current_label == "miss" and crystal["status"] != "measured":
        result["classification"] = "probe_failure"
        result["classification_reason"] = "crystal_probe_unavailable"
    elif crystal["status"] == "measured":
        result.update(classify_current(dock, probe, crystal))
    else:
        result["classification"] = "hit" if current_label == "hit" else (
            "replay_timeout" if dock["status"] == "timeout" else "replay_failure"
        )
    return result


def audit_recovery(receipts, primary_root, panel, primary_rows, crystals, original, retry=False):
    keys = {RECOVERY_RETRY_KEY} if retry else RECOVERY_KEYS
    eligible = {
        diagnostic.run_key(row): row for row in primary_rows
        if diagnostic.run_key(row) in keys and row["original_outcome"] != "failure"
        and row["classification"] == "replay_timeout"
    }
    observed = {
        (path.parents[1].name, "vina", "high", int(path.stem))
        for path in (receipts / "dock").glob("*/vina/*.json")
    }
    if set(eligible) != keys or observed != keys:
        raise ValueError("recovery receipt set differs from the approved primary Vina timeouts")
    cases = {}
    for key, row in sorted(eligible.items()):
        target, engine, _, seed = key
        expected = {
            "primary_dock_sha256": row["dock_receipt_sha256"], "primary_status": "timeout",
            "primary_timeout_seconds": row["timeout_seconds"],
            "archived_timeout_seconds": original[key]["timeout_seconds"],
            "recovery_timeout_seconds": RECOVERY_TIMEOUT_SECONDS,
        }
        for stage in ("dock", "probe"):
            recovered = read(receipts / stage / target / engine / f"{seed}.json")
            if any(recovered.get(field) != value for field, value in expected.items()):
                raise ValueError(f"{key}: {stage} recovery does not link to the original 150s timeout")
        primary = read(primary_root / "dock" / target / engine / f"{seed}.json")
        replay = read(receipts / "dock" / target / engine / f"{seed}.json")
        if primary["argv"] != replay.get("argv"):
            raise ValueError(f"{key}: recovery changed native command arguments")
        if target not in cases:
            cases[target] = comparator.load_case(panel / "targets" / target)
        recovery = audit_attempt(receipts, cases[target], original[key], crystals[target], recovery=True)
        if recovery["binary_sha256"] != row["binary_sha256"]:
            raise ValueError(f"{key}: recovery changed the Vina binary")
        if recovery["archive_heavy_pose_match"] != "exact":
            reconstruction = "unverified_recovery"
        elif recovery["original_outcome"] == "hit":
            reconstruction = "original_hit_recovered"
        elif recovery["classification"] in EVALUABLE:
            reconstruction = "original_miss_diagnosed"
        else:
            reconstruction = "original_miss_unresolved"
        field = "longer_timeout_recovery"
        if retry:
            first = row.get(field)
            if first is None or first["classification"] != "replay_timeout":
                raise ValueError(f"{key}: the isolated retry requires a terminal first recovery timeout")
            expected["previous_recovery_dock_sha256"] = first["dock_receipt_sha256"]
            field = "longer_timeout_retry"
        row[field] = recovery | expected | {"reconstruction": reconstruction}


def assemble(receipts, low_receipts, panel, recovery=None, recovery_retry=None):
    original, hashes = diagnostic.baseline()
    targets = sorted({key[0] for key in original})
    crystals = audit_crystals(receipts, targets, original)
    output = []
    for target in targets:
        case = comparator.load_case(panel / "targets" / target)
        expected = original[target, "fd-cpu", "high", SEEDS[0]]["inputs"]
        if {path.name: diagnostic.sha256(path) for path in case[0].values()} != expected:
            raise ValueError(f"{target}: local audit inputs differ from #146")
        for (engine, preset), seed in itertools.product(ARMS, SEEDS):
            key = (target, engine, preset, seed)
            root = low_receipts if preset == "low" else receipts
            output.append(audit_attempt(root, case, original[key], crystals[target]))
    if recovery is not None:
        audit_recovery(recovery, receipts, panel, output, crystals, original)
    if recovery_retry is not None:
        audit_recovery(recovery_retry, receipts, panel, output, crystals, original, retry=True)
    return output, list(crystals.values()), hashes


def percentile_interval(values):
    if not values:
        return None
    ordered = sorted(values)
    return [ordered[math.floor(q * (len(ordered) - 1))] for q in (0.025, 0.975)]


def bootstrap(target_counts, targets):
    rng = random.Random(BOOTSTRAP_SEED)
    counts = [[target_counts[target, arm] for target in targets] for arm in ARMS]
    dists = {(arm, category, domain): [] for arm in ARMS
             for domain, labels in (("planned", CATEGORIES), ("evaluable_miss", EVALUABLE))
             for category in (*labels, "search_minus_scoring")}
    paired_hit_dists = {engine: [] for engine in FD_ENGINES}
    for _ in range(BOOTSTRAP_DRAWS):
        chosen = rng.choices(range(len(targets)), k=len(targets))
        hits = {}
        for arm, target_rows in zip(ARMS, counts):
            tally = Counter()
            for index in chosen:
                tally.update(target_rows[index])
            tally["search_minus_scoring"] = tally["search"] - tally["scoring_or_ranking"]
            total = len(chosen) * len(SEEDS)
            evaluable = sum(tally[label] for label in EVALUABLE)
            for domain, denominator, labels in (("planned", total, CATEGORIES),
                                                 ("evaluable_miss", evaluable, EVALUABLE)):
                if denominator:
                    for category in (*labels, "search_minus_scoring"):
                        dists[arm, category, domain].append(tally[category] / denominator)
            hits[arm] = tally["hit"] / total
        for engine in FD_ENGINES:
            paired_hit_dists[engine].append(hits[engine, "high"] - hits[engine, "low"])
    return {key: percentile_interval(values) for key, values in dists.items()}, {
        key: percentile_interval(values) for key, values in paired_hit_dists.items()
    }


def legacy_evidence(rows):
    archive = SENTINEL / "attempts.jsonl.xz"
    checksums = {
        filename: digest for digest, filename in (
            line.split(maxsplit=1) for line in (SENTINEL / "SHA256SUMS").read_text().splitlines()
        )
    }
    if diagnostic.sha256(archive) != checksums[archive.name]:
        raise ValueError("merged #150 evidence digest differs")
    previous = list(diagnostic.read_jsonl(archive))
    previous_summary = diagnostic.summarize(previous)
    exact_pairs = previous_summary[3]
    by_key = {diagnostic.run_key(row): row for row in rows}
    audit = []
    metric_keys = ("best_found_minimized_objective_kcal_mol", "crystal_minimized_objective_kcal_mol",
                   "best_found_minus_crystal_kcal_mol")
    for old in previous:
        key = diagnostic.run_key(old)
        if old.get("measurement_status") != "matched" or key not in by_key:
            continue
        new = by_key[key]
        record = dict(zip(diagnostic.KEYS, key))
        if new["replay_outcome"] == "failure":
            record["status"] = "no_replay_pose"
        elif (new["archive_heavy_pose_match"] != "exact"
              or old["archived_coordinate_payload_sha256"] != new["observed_coordinate_payload_sha256"]):
            record["status"] = "different_heavy_payload"
        elif any(field not in old or field not in new for field in metric_keys):
            record["status"] = "missing_minimized_endpoints"
        else:
            values = {field: {
                "prior": old[field], "replay": new[field], "delta": new[field] - old[field]
            } for field in metric_keys}
            passed = all(abs(values[field]["delta"]) <= COMMON_SCORE_TOLERANCE for field in metric_keys[:2])
            record.update(status="matched" if passed else "energy_difference", endpoints=values,
                          best_rank_agrees=old["best_found_source_rank"] == new["best_found_source_rank"])
            if old.get("ranks") and "top1_common_objective_kcal_mol" in new:
                prior_initial = old["ranks"][0]["initial_score"]["search_objective"]
                replay_initial = new["top1_common_objective_kcal_mol"]
                record["initial_common_top1"] = {
                    "prior": prior_initial, "replay": replay_initial,
                    "delta": replay_initial - prior_initial,
                    "within_tolerance": abs(replay_initial - prior_initial) <= COMMON_SCORE_TOLERANCE,
                }
        audit.append(record)
    if Counter(item["preset"] for item in audit) != {"high": 10, "low": 5}:
        raise ValueError("merged #150 must provide ten high- and five low-setting overlap rows")
    return exact_pairs, audit


def summarize(rows):
    targets = sorted({row["target"] for row in rows})
    expected = {(target, engine, preset, seed)
                for target, (engine, preset), seed in itertools.product(targets, ARMS, SEEDS)}
    if len(targets) != 24 or len(rows) != len(expected) or {diagnostic.run_key(row) for row in rows} != expected:
        raise ValueError("denominator or key coverage differs from the frozen five-arm cohort")
    target_counts = {(target, arm): Counter() for target, arm in itertools.product(targets, ARMS)}
    arms = {arm: [] for arm in ARMS}
    for row in rows:
        arm = row["engine"], row["preset"]
        if row["classification"] not in CATEGORIES:
            raise ValueError(f"unexpected prospective classification {row['classification']}")
        arms[arm].append(row)
        target_counts[row["target"], arm][row["classification"]] += 1
    counts = {engine: Counter(row["classification"] for row in arm) for engine, arm in arms.items()}
    transitions = {
        engine: Counter((row["original_outcome"], row["replay_outcome"]) for row in arm)
        for engine, arm in arms.items()
    }
    intervals, paired_hit_intervals = bootstrap(target_counts, targets)
    return targets, arms, target_counts, counts, transitions, intervals, paired_hit_intervals


def rate_text(number, denominator, interval):
    if not denominator or interval is None:
        return "Unavailable"
    lo, hi = (100 * value for value in interval)
    return f"{100 * number / denominator:.1f}% [{lo:.1f}, {hi:.1f}]"


def distribution_text(numbers):
    stats = diagnostic.distribution(numbers)
    if not stats["observed"]:
        return "0 | Unavailable | Unavailable | Unavailable | Unavailable"
    return f"{stats['observed']} | " + " | ".join(f"{stats[key]:.4f}" for key in ("min", "median", "p90", "max"))


def setting_name(arm):
    engine, preset = arm
    value = 8 if engine == "vina" else PRESET_STARTS[preset]
    return f"{engine} / {value}"


def paired_comparisons(rows, targets):
    indexed = {diagnostic.run_key(row): row for row in rows}
    pairs = tuple(itertools.product(targets, SEEDS))

    def aligned(left, right):
        return [(indexed[(t, *left, seed)], indexed[(t, *right, seed)]) for t, seed in pairs]

    return ({engine: aligned((engine, "low"), (engine, "high")) for engine in FD_ENGINES},
            {preset: aligned(("fd-cpu", preset), ("fd-cuda", preset)) for preset in PRESET_STARTS})


def eligible_gap_pair(low, high):
    gap = "best_found_minus_crystal_kcal_mol"
    return (
        all(row["replay_outcome"] == "miss" and row["archive_heavy_pose_match"] == "exact"
            and gap in row and row["crystal_minimized_direct_rmsd"] <= RMSD_LIMIT for row in (low, high))
        and low["objective_sha256"] == high["objective_sha256"]
    )


def render(rows, crystals, archive_hashes, prior_pairs, prior_audit):
    targets, arms, target_counts, counts, transitions, intervals, paired_hit_intervals = summarize(rows)
    budgets, same_budget = paired_comparisons(rows, targets)
    n = len(targets) * len(SEEDS)
    exact = {engine: sum(row["archive_heavy_pose_match"] == "exact" for row in arm)
             for engine, arm in arms.items()}
    evaluated = {engine: sum(tally[label] for label in EVALUABLE) for engine, tally in counts.items()}
    by_reason = Counter(((row["engine"], row["preset"]), row["status"], row["reason"]) for row in rows
                        if row["status"] != "success")
    both_dock = sum(row["original_outcome"] != "failure" and row["replay_outcome"] != "failure" for row in rows)
    full_identity = sum(row["full_atom_identity_verified"] for row in rows)
    crystal_retained = sum(row["status"] == "measured" and row["measurement"]["feasible"]
                           and row["measurement"]["minimized_direct_rmsd"] <= RMSD_LIMIT for row in crystals)
    result_lines = [
        "# Full development search versus scoring diagnostic", "",
        f"The study replayed five settings from #146 for {len(targets)} frozen development "
        f"targets and seeds {SEEDS[0]}–{SEEDS[-1]}, giving {len(rows):,} planned attempts. "
        "FerrumDock CPU and resident CUDA used four and sixteen starts. "
        "Vina 1.2.7 used exhaustiveness 8. "
        "New poses are diagnosed prospectively under one common objective. Historical pose identity "
        "is audited separately. No held-out cases were used. "
        "[Original comparator](../external_comparator_2026-12-08/RESULTS.md) · "
        "[Sentinel diagnostic](../search_vs_scoring_diagnostic_2026-12-09/RESULTS.md)",
        "",
        "| Arm | Planned | Replay top-1 hits | Replay misses | Replay failures | Diagnosed misses | Search | Scoring/ranking |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for engine, arm in arms.items():
        tally = counts[engine]
        misses = sum(row["replay_outcome"] == "miss" for row in arm)
        failures = tally["replay_timeout"] + tally["replay_failure"]
        result_lines.append(f"| {setting_name(engine)} | {n} | {tally['hit']} | {misses} | {failures} "
                            f"| {evaluated[engine]} | {tally['search']} | {tally['scoring_or_ranking']} |")

    low_ci, high_ci = intervals[("fd-cuda", "high"), "search_minus_scoring", "planned"]
    unknown_cuda = sum(counts["fd-cuda", "high"][key] for key in
                       ("replay_timeout", "replay_failure", "probe_failure", "ambiguous")) / n
    if low_ci > unknown_cuda:
        next_step = (
            "Prioritize a fixed-wall-time resident CUDA search-budget sweep on the same scoring model. "
            "Maintain a separate returned-pose reranking check for scoring/ranking misses."
        )
    elif high_ci < -unknown_cuda:
        next_step = (
            "Prioritize a frozen-pose scoring and reranking comparison before increasing resident CUDA effort. "
            "Keep a fixed-time search-budget control for the search-consistent cases."
        )
    elif paired_hit_intervals["fd-cuda"][0] > 0 and (
        counts["fd-cuda", "high"]["search"] > counts["fd-cuda", "high"]["scoring_or_ranking"]
    ):
        next_step = (
            "Prioritize a fixed-wall-time resident CUDA search-budget sweep. The paired start-count "
            "increase improved top-1 recovery, and search-consistent labels outnumbered scoring/ranking "
            "labels at sixteen starts. A separate frozen-pose reranking check should cover the remaining "
            "scoring/ranking cases. The lower target-interval margin at sixteen starts is small enough "
            "that unresolved cases still matter."
        )
    else:
        next_step = (
            "Run a fixed-wall-time resident CUDA search-budget sweep and a separate frozen-pose "
            "reranking comparison. The observed labels and unresolved outcomes leave the "
            "dominant CUDA failure mode uncertain."
        )
    result_lines.extend([
        "", next_step,
        "",
        "## Historical replay audit",
        "",
        f"Both executions had ranked poses for {both_dock:,} attempts. Of these, "
        f"{sum(exact.values()):,} reproduced the full ranked heavy-atom coordinate payload byte for byte "
        "under #146's canonical encoding. Rank files and RMSD were independently checked. "
        f"All-atom serial, name and AutoDock-type identity with the frozen prepared ligand was "
        f"verified across the retained poses of {full_identity:,} replay attempts, including explicit "
        "H/HD records. The #146 archive contains only heavy-coordinate hashes for this comparison. "
        "A different hash can reflect a change in any returned rank. The outcome transitions separately "
        "show when top-1 hit or miss status changed.",
        "",
        "| Arm | Exact heavy payload | Different heavy payload | No two pose payloads | Top-1 RMSD differences >1e-8 Å | Max absolute RMSD difference (Å) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for engine, arm in arms.items():
        hashes = Counter(row["archive_heavy_pose_match"] for row in arm)
        absolute_rmsd = [abs(row["original_rmsd_delta"]) for row in arm if row.get("original_rmsd_delta") is not None]
        differences = sum(value > 1e-8 for value in absolute_rmsd)
        maximum = f"{max(absolute_rmsd):.6g}" if absolute_rmsd else "Unavailable"
        result_lines.append(f"| {setting_name(engine)} | {hashes['exact']} | {hashes['different']} "
                            f"| {hashes['unavailable']} | {differences} | {maximum} |")
    result_lines.extend([
        "", "| Arm | #146 outcome | Replay hit | Replay miss | Replay failure |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for engine, tally in transitions.items():
        for before in OUTCOMES:
            counts_line = " | ".join(str(tally[before, after]) for after in OUTCOMES)
            result_lines.append(f"| {setting_name(engine)} | {before} | {counts_line} |")
    result_lines.extend([
        "",
        "The #146 scalar archives contain no native top-1 energies, so historical engine-native "
        "energy reproduction is unavailable. The new per-rank reported scores are retained with their "
        "native source and precision. Vina scores come from three-decimal PDBQT headers. "
        "FerrumDock scores come from its six-decimal score table. Cross-engine comparisons "
        "use the common objective and RMSD.",
    ])
    recovery = [row["longer_timeout_recovery"] for row in rows if "longer_timeout_recovery" in row]
    recovery_retry = [row["longer_timeout_retry"] for row in rows if "longer_timeout_retry" in row]
    if recovery:
        result_lines.extend([
            "", "### Separate Vina recovery at a longer timeout", "",
            f"The {len(recovery)} attempts below had completed in #146 and timed out in the "
            f"primary 150-second replay. They were retried with a {RECOVERY_TIMEOUT_SECONDS}-second "
            "command cap. Each primary timeout remains in every main table and interval. "
            "A recovery can diagnose an original miss only when its full ranked heavy payload "
            "matches #146 and the shared-objective probe succeeds.",
            "",
            "| Target | Seed | Stage | #146 outcome | Recovery outcome | Archive pose identity | Original-case result |",
            "| --- | ---: | --- | --- | --- | --- | --- |",
        ])
        for stage, group in (("Initial recovery", recovery), ("Isolated retry", recovery_retry)):
            for row in sorted(group, key=diagnostic.run_key):
                label = row["classification"] if row["reconstruction"] == "original_miss_diagnosed" else row["reconstruction"]
                label = label.replace("scoring_or_ranking", "scoring/ranking").replace("_", " ")
                recovery_outcome = "timeout" if row["status"] == "timeout" else row["replay_outcome"]
                result_lines.append(
                    f"| {row['target']} | {row['seed']} | {stage} | {row['original_outcome']} "
                    f"| {recovery_outcome} | {row['archive_heavy_pose_match']} | {label} |"
                )
        if recovery_retry:
            result_lines.extend(["", "The single isolated retry retained the 210-second cap and "
                                 "ran after the first recovery for that key timed out."])
        restored = {diagnostic.run_key(row): row for row in recovery + recovery_retry
                    if row["reconstruction"] in {"original_miss_diagnosed", "original_hit_recovered"}}
        recovered_misses = Counter(row["classification"] for row in restored.values()
                                   if row["reconstruction"] == "original_miss_diagnosed")
        recovered_hits = sum(row["reconstruction"] == "original_hit_recovered" for row in restored.values())
        labels = ", ".join(
            f"{count} {label.replace('scoring_or_ranking', 'scoring/ranking-consistent').replace('_', ' ')}"
            for label, count in sorted(recovered_misses.items())
        )
        recovered_miss_total = sum(recovered_misses.values())
        recovered_hit_word = "hit" if recovered_hits == 1 else "hits"
        result_lines.extend([
            "", f"Archive-exact recovery diagnosed {recovered_miss_total} original misses"
            f"{f' ({labels})' if labels else ''} and recovered {recovered_hits} original top-1 {recovered_hit_word}.",
        ])
    original_misses = [row for row in rows if row["original_outcome"] == "miss"]
    original_evaluated = sum(
        (row["archive_heavy_pose_match"] == "exact" and row["classification"] in EVALUABLE)
        or any(row.get(field, {}).get("reconstruction") == "original_miss_diagnosed"
               for field in ("longer_timeout_recovery", "longer_timeout_retry"))
        for row in original_misses
    )
    pose_free = sum(row["original_failure_stage"] == "timeout" and row["replay_outcome"] == "failure"
                    for row in rows)
    result_lines.extend([
        "", f"The primary and supplemental probes evaluated {original_evaluated}/{len(original_misses)} "
        f"historically completed top-1 misses in these five settings. The {pose_free} historical "
        "Vina timeouts remained pose-free.",
    ])
    comparable = [item for item in prior_audit if "endpoints" in item]
    if comparable:
        passed = sum(item["status"] == "matched" for item in comparable)
        fields = ("best_found_minimized_objective_kcal_mol", "crystal_minimized_objective_kcal_mol")
        maximum = [max(abs(item["endpoints"][field]["delta"]) for item in comparable) for field in fields]
        result_lines.extend([
            "",
            f"The #150 minimized-objective check covered {len(comparable)}/15 sentinel overlaps "
            f"({sum(item['preset'] == 'low' for item in comparable)}/5 at four starts and "
            f"{sum(item['preset'] == 'high' for item in comparable)}/10 at the high settings). Both endpoints agreed within {COMMON_SCORE_TOLERANCE:g} kcal/mol for "
            f"{passed}/{len(comparable)} comparisons. Maximum absolute changes were "
            f"{maximum[0]:.9g} kcal/mol for best found and {maximum[1]:.9g} kcal/mol for crystal. "
            "These are shared-objective checks.",
        ])
        initial = [item["initial_common_top1"] for item in comparable if "initial_common_top1" in item]
        if initial:
            initial_passed = sum(item["within_tolerance"] for item in initial)
            max_initial = max(abs(item["delta"]) for item in initial)
            result_lines.append(
                f"The separate #150 fixed initial top-1 common-objective check agreed in "
                f"{initial_passed}/{len(initial)} cases, with maximum absolute difference {max_initial:.9g} kcal/mol."
            )
    else:
        result_lines.extend([
            "",
            "No coordinate-identical minimized-objective checks were available among the 15 "
            "sentinel overlaps with #150.",
        ])
    exceptions = Counter(item["status"] for item in prior_audit if item["status"] != "matched")
    if exceptions:
        detail = ", ".join(f"{reason} {count}" for reason, count in sorted(exceptions.items()))
        result_lines.append(f"Unavailable or differing #150 comparisons were {detail}.")
    result_lines.extend([
        "",
        "## Prospective diagnosis and uncertainty",
        "",
        f"The common endpoint uses FerrumDock CPU FP64 direct Vina-form scoring with opt00 and "
        f"128 local evaluations, as in #150. The objective includes intermolecular, variable "
        f"intramolecular and box terms. The minimized crystal remained feasible and within {RMSD_LIMIT:g} Å "
        f"for {crystal_retained}/{len(crystals)} targets. A feasible, wrong lowest-objective returned "
        f"pose above the minimized crystal by more than {ENERGY_BAND:g} kcal/mol is search-consistent. "
        "A wrong pose below that band is scoring/ranking-consistent under the shared model, even "
        "when a different retained rank reached near-native geometry. That rule takes precedence "
        "over rescue labels. Local rescue, ranking rescue, crystal escape, infeasible endpoints, "
        "and near ties retain separate labels. The procedure diagnoses the retained candidate set and finite local minima. "
        "Vina and FerrumDock can differ in their native scoring grids, local refinement and ranking.",
        "",
        f"Intervals are 95% percentile target-cluster bootstrap intervals from {BOOTSTRAP_DRAWS:,} "
        f"deterministic replicates with seed {BOOTSTRAP_SEED}. Resamples select entire targets and "
        "retain all ten seeds and the same target draws across arms. The planned denominator "
        "keeps failures and hits. The diagnosed-miss denominator conditions on a replay miss "
        "with the shared probe and includes ambiguous diagnoses. Intervals describe variation "
        "across this development panel.",
        "",
        "| Arm | Classification | Count | % of planned [95% CI] | % of diagnosed misses [95% CI] |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for engine, tally in counts.items():
        for label in CATEGORIES:
            planned = rate_text(tally[label], n, intervals[engine, label, "planned"])
            subset = (rate_text(tally[label], evaluated[engine], intervals[engine, label, "evaluable_miss"])
                      if label in EVALUABLE else "—")
            result_lines.append(f"| {setting_name(engine)} | {label} | {tally[label]} | {planned} | {subset} |")
        value = tally["search"] - tally["scoring_or_ranking"]
        planned = rate_text(value, n, intervals[engine, "search_minus_scoring", "planned"])
        subset = rate_text(value, evaluated[engine], intervals[engine, "search_minus_scoring", "evaluable_miss"])
        result_lines.append(f"| {setting_name(engine)} | Search minus scoring/ranking | {value} | {planned} | {subset} |")
    if by_reason:
        result_lines.extend([
            "", "| Arm | Replay terminal failure | Cause | Count |", "| --- | --- | --- | ---: |",
        ])
        for (engine, stage, reason), count in sorted(by_reason.items()):
            result_lines.append(f"| {setting_name(engine)} | {stage} | {reason} | {count} |")
    result_lines.extend([
        "", "## Per-target replay classification", "",
        "| Target | Arm | #146 hits | Replay hits | Timeouts | Other failures | Probe failures | Search | Scoring/ranking | Local rescue | Ranking rescue | Ambiguous |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for target in targets:
        for engine, arm in arms.items():
            old_hits = sum(row["target"] == target and row["original_outcome"] == "hit" for row in arm)
            cells = " | ".join(str(target_counts[target, engine][label]) for label in CATEGORIES)
            result_lines.append(f"| {target} | {setting_name(engine)} | {old_hits} | {cells} |")
    result_lines.extend([
        "", "## Shared objective gaps", "",
        "The gap is the lowest-objective returned endpoint minus the minimized crystal objective "
        "in kcal/mol. The gap comparison requires the winning endpoint and the crystal endpoint "
        "to both be feasible. Original archive matching is a separate "
        "restriction on pose identity. Negative and positive values remain available even when "
        "the categorical result is a rescue or tie.",
        "",
        "| Arm | Included endpoints | Count | Min | Median | P90 | Max |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    gap_field = "best_found_minus_crystal_kcal_mol"
    for engine, arm in arms.items():
        for name, subset in (
            ("All prospective signed gaps", arm),
            ("Archive-exact signed gaps", [row for row in arm if row["archive_heavy_pose_match"] == "exact"]),
            ("Search-consistent gaps", [row for row in arm if row["classification"] == "search"]),
        ):
            stats = distribution_text([row[gap_field] for row in subset if gap_field in row])
            result_lines.append(f"| {setting_name(engine)} | {name} | {stats} |")
    result_lines.extend([
        "", "## Paired outcomes at four and sixteen FerrumDock starts", "",
        "Every target/seed pair remains in the transition tables. The CPU-to-CUDA rows pair "
        "identical nominal start counts and optimizer controls. Equal seed labels identify "
        "paired cases. Trajectories, realized evaluations and hardware time can vary by engine. "
        "Vina exhaustiveness and FerrumDock start count describe engine-specific settings.",
        "",
        "| Comparison | First-setting outcome | Second hit | Second miss | Second failure |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    pair_groups = [(f"{engine} 4 → 16", group) for engine, group in budgets.items()]
    pair_groups.extend((f"CPU → CUDA at {PRESET_STARTS[preset]}", group) for preset, group in same_budget.items())
    for name, group in pair_groups:
        joint = Counter((left["replay_outcome"], right["replay_outcome"]) for left, right in group)
        for before in OUTCOMES:
            cells = " | ".join(str(joint[before, after]) for after in OUTCOMES)
            result_lines.append(f"| {name} | {before} | {cells} |")
    result_lines.extend([
        "", "| Engine | Hit-count change (16 minus 4) | Percentage-point change [95% CI] |",
        "| --- | ---: | ---: |",
    ])
    for engine, group in budgets.items():
        change = sum((right["replay_outcome"] == "hit") - (left["replay_outcome"] == "hit")
                     for left, right in group)
        lo, hi = (100 * value for value in paired_hit_intervals[engine])
        result_lines.append(f"| {engine} | {change:+d} | {100 * change / len(group):+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    result_lines.extend([
        "", "Gap changes below use repeated top-1 misses with exact archived heavy-coordinate identity "
        "at both start counts, the same objective fingerprint, feasible endpoints and a minimized "
        "crystal that stays within 2 Å. The miss groups differ as hits change. These gap "
        "distributions describe selected repeated misses. The budget needed to match Vina "
        "remains unmeasured.",
        "",
        "| Engine | Repeated misses | Exact shared endpoint pairs | Gap shrank | Gap unchanged | Gap widened |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    exact_gaps = {}
    for engine, group in budgets.items():
        repeated = sum(left["replay_outcome"] == right["replay_outcome"] == "miss" for left, right in group)
        exact_gaps[engine] = [(left[gap_field], right[gap_field]) for left, right in group
                              if eligible_gap_pair(left, right)]
        changes = [right - left for left, right in exact_gaps[engine]]
        shrink = sum(value < -COMMON_SCORE_TOLERANCE for value in changes)
        widen = sum(value > COMMON_SCORE_TOLERANCE for value in changes)
        result_lines.append(f"| {engine} | {repeated} | {len(changes)} | {shrink} "
                            f"| {len(changes) - shrink - widen} | {widen} |")
    result_lines.extend([
        "", "| Engine | Exact repeated-miss gap | Count | Min | Median | P90 | Max |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for engine, group in exact_gaps.items():
        for name, values in (
            ("4 starts", [left for left, _ in group]),
            ("16 starts", [right for _, right in group]),
            ("16 minus 4", [right - left for left, right in group]),
        ):
            result_lines.append(f"| {engine} | {name} | {distribution_text(values)} |")
    if prior_pairs:
        delta = statistics.median(row["high_minus_low"] for row in prior_pairs)
        result_lines.extend([
            "",
            f"The earlier #150 result used {len(prior_pairs)} selected CPU sentinel pairs "
            f"and gave a median gap change of {delta:.4f} kcal/mol. "
            "[Paired sentinel evidence](../search_vs_scoring_diagnostic_2026-12-09/RESULTS.md#objective-gaps-in-the-exact-subset)",
        ])
    result_lines.extend([
        "", "## Reproduction and receipts", "",
        "Use the pinned historical build and frozen prepared panel. Generate the 48 Vina shards "
        "with the included planner, then lint the build, dock and probe scripts with "
        "`oms slurm-lint`. The docking arrays used one bound CPU per worker. CUDA used one "
        "RTX 5070 Ti per active shard. Probes depended on completion of their docking arms. "
        "The environment records worker CPU allocation, runtime hashes and Slurm accounting "
        "for every stage. [Historical build](../search_vs_scoring_diagnostic_2026-12-09/build.sbatch) · "
        "[Shard planner](plan.py) · [Docking arrays](dock.sbatch) · [CPU probes](probe.sbatch) · "
        "[Four-start companion arrays](companion.sbatch) · [Environment](environment.json)",
        "",
        "Collect the stage evidence using `collect_environment.py` with the build receipt and "
        "each completed array’s ID and task count. The ranked coordinates and raw receipts are "
        "retained in a private bundle whose digest is recorded in the environment. The tracked "
        "archives contain scalar measurements and hashes. Use the private common worker root "
        "and frozen prepared panel path for the scalar analysis.",
        "",
        "```sh",
        "DIAG=benchmarks/results/search_vs_scoring_full_2026-12-09",
        'OUT=$(mktemp -d target/search-vs-scoring-full/analysis.XXXXXX)',
        'PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --receipts "$PRIVATE" --low-receipts "$PRIVATE_FOUR" --panel-root "$PANEL" --out-dir "$OUT"',
        "```",
        "",
        "Pass `--vina-recovery` with the separate recovery root and "
        "`--vina-recovery-retry` with the isolated retry root to reproduce the supplemental table. "
        "[Recovery array](recover-vina.sbatch)",
        "",
        "[Attempt archive](attempts.jsonl.xz) · [Crystal probes](crystal_baselines.jsonl.xz) · "
        "[Environment collector](collect_environment.py) · [Checksums](SHA256SUMS)",
        "",
        "Original comparator scalar archive SHA-256 values",
        "",
    ])
    result_lines.extend(f"- `{name}` `{digest}`" for name, digest in archive_hashes.items())
    return "\n".join(result_lines) + "\n"


def write_xz(path, records):
    with lzma.open(path, "xt", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True, help="private common worker root")
    parser.add_argument("--low-receipts", type=Path, required=True, help="private four-chain worker root")
    parser.add_argument("--vina-recovery", type=Path, help="optional private 210-second Vina recovery evidence")
    parser.add_argument("--vina-recovery-retry", type=Path, help="optional private isolated Vina retry evidence")
    parser.add_argument("--panel-root", type=Path, required=True, help="frozen panel root containing targets/")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    expected_outputs = [args.out_dir / name for name in
                        ("attempts.jsonl.xz", "crystal_baselines.jsonl.xz", "RESULTS.md")]
    if any(path.exists() for path in expected_outputs):
        parser.error("an analyzer output already exists")
    if args.vina_recovery_retry and not args.vina_recovery:
        parser.error("--vina-recovery-retry requires --vina-recovery")
    rows, crystals, archive_hashes = assemble(args.receipts, args.low_receipts, args.panel_root,
                                             args.vina_recovery, args.vina_recovery_retry)
    pairs, prior_audit = legacy_evidence(rows)
    previous_scores = {diagnostic.run_key(row): row for row in prior_audit}
    for row in rows:
        key = diagnostic.run_key(row)
        if key in previous_scores:
            row["sentinel_objective_reproduction"] = previous_scores[key]
    report = render(rows, crystals, archive_hashes, pairs, prior_audit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_xz(expected_outputs[0], rows)
    write_xz(expected_outputs[1], crystals)
    with expected_outputs[2].open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
