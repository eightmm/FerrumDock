#!/usr/bin/env python3
"""Fail-closed audit and descriptive aggregation of search_policy_bench JSONL.

No third-party packages are required. This program never runs docking. Example:
    python3 benchmarks/search_policy_comparison.py runs.jsonl.xz \
        --summary-json summary.json --markdown summary.md

Outputs are created exclusively: existing evidence is never overwritten. The
embedded acceptance tests run with --self-test. Equal-evaluation repetitions
must have identical outcomes before they are collapsed for quality. Deadline
repetitions can differ and remain explicitly labelled repeated observations.
"""

from __future__ import annotations

import argparse
from array import array
import collections
import copy
import gzip
import hashlib
import itertools
import json
import lzma
import math
import random
from pathlib import Path
from operator import itemgetter
import statistics
import struct
import sys
import unittest


ARMS = ("mc-chains-v1", "lga-v1", "csa-v1")
ARM_NAMES = dict(zip(ARMS, ("MC", "LGA", "CSA")))
REPLICA_ARMS = ("rebh_noswap", "rebh_swap")
ARM_NAMES.update(zip(REPLICA_ARMS, ("RE-BH no swap", "RE-BH swap")))
STERIC_ARMS = ("rebh_r2_noswap", "rebh_r2_swap")
CSA_TRAJECTORY_ARMS = ("csa-indep4-v1", "csa-short-mc4-v1")
FACTORIAL_ARMS = (
    "factorial-h0-hard-fresh",
    "factorial-h1-hard-bank",
    "factorial-s0-steric-fresh",
    "factorial-s1-steric-bank",
)
COOPERATIVE = "steric-cooperative-v1"
COOP_RE = {f'coop_re{n}': n for n in (8, 16, 32)}
STALLED_RE = 'coop_stalled_re8'
COOP_RE[STALLED_RE] = 8
# Explicit independent receipt expectations; never infer a condition from measured quality.
RE_LADDERS = {
    'coop_re8_weak': [1., .9, .8, .7],
    'coop_re8_strong': [1., .7, .4, .2],
    'coop_re8_nonlinear': [1., .9, .65, .3],
}
RE_TEMPERATURES = {'coop_re8_cold': .6, 'coop_re8_hot': 2.4}
CROSSOVER_RE = 'coop_csa_re8'
FRAGMENT_RE = 'coop_fragment_re8'
RESTART_RE = 'coop_restart_re8'
HEAVY_FRAGMENT_RE = 'coop_heavy_fragment_re8'
PARTIAL_RE = 'coop_partial_re8'
CSA_VARIANTS = (FRAGMENT_RE, RESTART_RE, HEAVY_FRAGMENT_RE, PARTIAL_RE)
RE_SWEEP = {**dict.fromkeys(CSA_VARIANTS,8), CROSSOVER_RE: 8, 'coop_re2': 2, 'coop_re4': 4, **dict.fromkeys((*RE_LADDERS, *RE_TEMPERATURES), 8)}
FEEDBACK_RE = 'coop_feedback_re8'
RE_SWEEP[FEEDBACK_RE] = 8
COOP_RE.update(RE_SWEEP)
COOPERATIVE_ARMS = (COOPERATIVE, *COOP_RE)
ISLANDS = ('island-continue-v1','island-donate-v1','island-stalled-v1',
           'island-novel-v1','island-early-v1','island-early-novel-v1','island-adaptive-v1')
EARLY_ISLANDS = ISLANDS[4:6]
ISLAND_CONTROLS = (FACTORIAL_ARMS[3], ISLANDS[0], ISLANDS[1], ISLANDS[1], ISLANDS[1], ISLANDS[4], ISLANDS[0])
BANK_ARMS = FACTORIAL_ARMS + COOPERATIVE_ARMS + ISLANDS
ARM_NAMES.update(zip(ISLANDS, ('Continue islands','Hard bank donation','Stalled bank donation',
                              'Novel donor','Early promotion','Early promotion + novel donor','Adaptive hard quota')))
ARM_NAMES.update({arm: f'Steric cooperative RE/{n}' for arm, n in COOP_RE.items()})
MULTI_EPOCH_ARMS = ("mc-multi-epoch-e3-csa", "mc-multi-epoch-e4-csa")
E4_ANNEAL = 'mc-multi-epoch-e4-anneal'
LEGACY_PROPOSALS = {'mc-lever-v1':'scaled_torsions', 'mc-parent-pair-v1':'adjacent_pairs',
                    'mc-stale-depth-v1':'shortened_solves', 'mc-rigid-first-v1':'rigid_phase_proposals'}
ADAPTIVE_BFGS = 'mc-adaptive-bfgs-v1'
PROPOSALS = {**LEGACY_PROPOSALS, ADAPTIVE_BFGS:'adaptive_shortened_solves'}
CUSTOM_ARMS = CSA_TRAJECTORY_ARMS + ("mc-adaptive-v1", E4_ANNEAL, *PROPOSALS) + MULTI_EPOCH_ARMS + BANK_ARMS
ARM_NAMES[COOPERATIVE] = "Steric cooperative v1"
ARM_NAMES[STALLED_RE] = 'Steric cooperative stalled RE/8'
ARM_NAMES[FEEDBACK_RE] = 'Steric cooperative acceptance feedback RE/8'
ARM_NAMES[CROSSOVER_RE] = 'Steric cooperative CSA crossover RE/8'
ARM_NAMES[FRAGMENT_RE] = 'Steric cooperative fragment crossover RE/8'
ARM_NAMES[HEAVY_FRAGMENT_RE] = 'Heavy-balanced fragment crossover RE/8'
ARM_NAMES[PARTIAL_RE] = 'Partial subtree restart RE/8'
ARM_NAMES[RESTART_RE] = 'Steric cooperative selective restart RE/8'
for _arm in (*RE_LADDERS, *RE_TEMPERATURES):
    ARM_NAMES[_arm] += ' ' + _arm.rsplit('_', 1)[1]
ALL_REPLICA_ARMS = REPLICA_ARMS + STERIC_ARMS
ARM_NAMES.update(zip(STERIC_ARMS, ("Steric RE-BH no swap", "Steric RE-BH swap")))
ARM_NAMES.update(zip(CSA_TRAJECTORY_ARMS, ("CSA indep4", "CSA short-MC4")))
ARM_NAMES["mc-adaptive-v1"] = "MC adaptive"
ARM_NAMES.update(
    zip(
        FACTORIAL_ARMS,
        ("H0 Hard/Fresh", "H1 Hard/Bank", "S0 Steric/Fresh", "S1 Steric/Bank"),
    )
)
ARM_NAMES.update(zip(MULTI_EPOCH_ARMS, ("MC multi-epoch E3", "MC multi-epoch E4")))
ARM_NAMES[E4_ANNEAL] = 'MC multi-epoch E4 annealed bank'
ARM_NAMES.update({arm:arm.replace('-', ' ') for arm in PROPOSALS})
CHECKPOINT_ARMS = tuple("mc_checkpoint_" + policy for policy in ("continue", "fresh", "energy", "csa"))
ARM_NAMES.update(zip(CHECKPOINT_ARMS, ("Continue MC", "Fresh starts", "Energy bank", "CSA bank")))
CHECKPOINT_SCHEMA = "fd-search-policy-cpu-checkpoint-v1"
SELECTIONS = ("common", "native")
SCHEMA = "fd-search-policy-cpu-v1"
REPLICA_SCHEMA = "fd-search-policy-cpu-v2"
STERIC_SCHEMA = "fd-search-policy-cpu-v3"
STERIC_CONFIG = {
    "strategy_id": "replica-bh@2",
    "temperature_kcal_mol": 1.2,
    "lambdas": [1.0, 0.8, 0.6, 0.4],
    "promotion_reserve_percent": 15,
    "promotion_candidates_per_slot_epoch": 2,
    "walkers": "reference_to_softest_to_reference",
}
REPLICA_CONFIG = {
    "schema": "fd-replica-bh-diagnostics-v1",
    "strategy_id": "replica-bh@1",
    "temperatures_kcal_mol": [0.6, 1.2, 2.4, 4.8],
    "ladders": 4,
    "rounds_between_exchanges": 8,
    "slot_layout": "contiguous_ladders_cold_to_hot",
    "exchange_pair_schedule": "ladder_local_alternating_even_odd_adjacent",
    "slot_quota": "quotient_plus_remainder_in_flat_slot_order_no_redistribution",
    "walker_round_trip": "cold_to_hot_to_cold",
}
SKIP_REASONS = ("exhausted", "failed", "cancelled", "partial_round", "invalid")
COMPLETE_STATUSES = {"ok", "no_common_candidate"}
STATUSES = COMPLETE_STATUSES | {"search_error", "initialization_deadline_exhausted"}
TIME_FIELDS = (
    "search_ms", "local_optimization_ms", "common_selection_ms",
    "search_plus_selection_ms", "metric_and_candidate_serialization_ms",
    "amortized_prepared_task_ms", "standalone_prepared_task_estimate_ms",
)
COUNT_FIELDS = (
    "measured_joint_evaluations", "unused_evaluation_cap",
    "measured_energy_only_evaluations", "unknown_evaluation_work",
    "backend_evaluation_errors", "prevented_calls_at_cap", "local_solves",
    "local_errors", "measured_calls_in_failed_solves", "common_pool_count",
)
REQUIRED_INPUTS = {
    "receptor.fdmol", "ligand.fdmol", "receptor.pdbqt", "ligand.pdbqt",
    "box.json", "crystal_ligand_heavy.json",
}


class ValidationError(ValueError):
    """The artifact cannot support the advertised paired comparison."""


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f"{label}: expected integer >= {minimum}")
    return value


def number(value, label, minimum=None):
    require(type(value) in (int, float) and math.isfinite(value), f"{label}: expected finite number")
    require(minimum is None or value >= minimum, f"{label}: below {minimum}")
    return value


def boolean(value, label):
    require(type(value) is bool, f"{label}: expected boolean")
    return value


def digest(value, label):
    require(isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value), f"{label}: invalid SHA-256")
    return value


def close(actual, expected, label):
    if expected is None:
        require(actual is None, f"{label}: expected null")
    else:
        number(actual, label)
        require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9),
                f"{label}: {actual!r} disagrees with recomputed {expected!r}")


def unique(values, label):
    require(isinstance(values, list) and values, f"{label}: expected nonempty list")
    require(len(set(values)) == len(values), f"{label}: duplicate values")
    return values


def coords(value, length, label):
    require(isinstance(value, list) and len(value) == length, f"{label}: wrong coordinate count")
    for point in value:
        require(isinstance(point, list) and len(point) == 3, f"{label}: expected xyz coordinates")
        for component in point:
            number(component, label)


def pose(value, torsions, label):
    require(isinstance(value, dict), f"{label}: expected pose object")
    for key, size in (("translation_angstrom", 3), ("quaternion_wxyz", 4), ("torsions_rad", torsions)):
        require(isinstance(value.get(key), list) and len(value[key]) == size, f"{label}.{key}: wrong size")
        for component in value[key]:
            number(component, f"{label}.{key}")


def cohort_digest(input_hashes, raw_starts):
    """Reproduce the Rust typed, length-delimited cohort digest, including +0."""
    h = hashlib.sha256(b"fd-search-cohort-v1\0")
    h.update(json.dumps(input_hashes, ensure_ascii=False, separators=(",", ":")).encode())
    h.update(struct.pack("<Q", len(raw_starts)))
    for start in raw_starts:
        p = start["pose"]
        h.update(struct.pack("<Q", len(p["torsions_rad"])))
        for value in p["translation_angstrom"] + p["quaternion_wxyz"] + p["torsions_rad"]:
            h.update(struct.pack("<d", value + 0.0))
    return h.hexdigest()


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValidationError(f"nonfinite JSON value: {value}")


def load_records(path):
    opener = {".gz": gzip.open, ".xz": lzma.open}.get(path.suffix, open)
    records = []
    decoded_hash = hashlib.sha256()
    with opener(path, "rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            decoded_hash.update(raw)
            try:
                row = json.loads(raw, object_pairs_hook=no_duplicate_keys, parse_constant=reject_constant)
                require(isinstance(row, dict), "record must be an object")
            except (ValueError, UnicodeError) as error:
                raise ValidationError(f"line {line_number}: {error}") from error
            records.append(row)
    return records, decoded_hash.hexdigest()


def rmsd(a, b, permutation=None):
    if permutation is None:
        permutation = range(len(a))
    return math.sqrt(sum(sum((x - y) ** 2 for x, y in zip(point, b[j]))
                         for point, j in zip(a, permutation)) / len(a))


def validate_fixture(f):
    label = f"fixture {f['complex']}"
    n = integer(f.get("atom_count"), label + ".atom_count", 1)
    heavy_count = integer(f.get("heavy_atom_count"), label + ".heavy_atom_count", 1)
    integer(f.get("active_torsions"), label + ".active_torsions")
    hashes = f.get("input_sha256")
    require(isinstance(hashes, dict) and set(hashes) == REQUIRED_INPUTS, label + ": incomplete input hashes")
    for key, value in hashes.items():
        digest(value, label + "." + key)
    heavy = unique(f.get("heavy_atom_indices"), label + ".heavy_atom_indices")
    require(len(heavy) == heavy_count and all(type(i) is int and 0 <= i < n for i in heavy),
            label + ": invalid heavy-atom index map")
    serials = unique(f.get("atom_serials"), label + ".atom_serials")
    require(len(serials) == n, label + ": atom serial count mismatch")
    coords(f.get("reference_heavy_coords_angstrom"), heavy_count, label + ".reference")
    coords(f.get("prepared_atom_coords_angstrom"), n, label + ".prepared")
    permutations = f.get("graph_automorphisms")
    require(isinstance(permutations, list) and permutations, label + ": missing graph permutations")
    require(len(permutations) == f.get("graph_automorphism_count"), label + ": permutation count mismatch")
    for permutation in permutations:
        require(isinstance(permutation, list) and all(type(i) is int for i in permutation)
                and sorted(permutation) == list(range(heavy_count)), label + ": invalid permutation")
    require(list(range(heavy_count)) in permutations, label + ": identity permutation missing")
    boolean(f.get("retained_graph_automorphisms_exact"), label + ".automorphisms_exact")
    for key in ("load_graph_and_reference_ms", "grid_build_ms", "total_shared_setup_ms"):
        number(f.get(key), label + "." + key, 0)


def validate_pool(run, fixture, protocol, common):
    schema = protocol.get('pool_schema')
    tag = run['run_id'] + '.hard_pool'
    fields = {'hard_pool', 'post_search_direct_calls', 'pool_direct_and_serialization_ms'}
    require('pool_schema' not in protocol or schema == 'fd-hard-pool-v1', tag + ': unsupported schema')
    if not schema or run['strategy'] not in (*BANK_ARMS, 'mc-chains-v1'):
        require(not fields.intersection(run), tag + ': unexpected diagnostics')
        return
    pool = run.get('hard_pool')
    require(isinstance(pool, list) and len(pool) == run['common_pool_count'] and
            integer(run.get('post_search_direct_calls'), tag) == len(pool), tag + ': count mismatch')
    number(run.get('pool_direct_and_serialization_ms'), tag, 0)
    by_id = {}
    for row in pool:
        require(isinstance(row, dict), tag + ': expected candidate object')
        for key in ('candidate_id', 'chain_id', 'proposal_index'):
            integer(row.get(key), tag + '.' + key)
        require(row['candidate_id'] not in by_id, tag + ': duplicate candidate')
        by_id[row['candidate_id']] = row
        for key in ('grid_objective', 'direct_objective', 'direct_inter'):
            number(row.get(key), tag + '.' + key)
        require(number(row.get('direct_replay_max_shift_angstrom'), tag, 0) <= 1e-9, tag + ': coordinates changed')
        boolean(row.get('geometry_valid'), tag)
        pose(row.get('pose'), fixture['active_torsions'], tag)
        coords(row.get('atom_coords_angstrom'), fixture['atom_count'], tag)
    for candidate in common:
        row = by_id.get(candidate['candidate_id'])
        require(row is not None and candidate['search_objective_kcal_mol'] == row['grid_objective'] and
                all(candidate[key] == row[key] for key in ('pose', 'atom_coords_angstrom', 'chain_id', 'proposal_index', 'geometry_valid')),
                tag + ': selected candidate differs from pool')


def validate_candidates(run, selection, candidates, fixture, protocol):
    label = run["run_id"] + "." + selection
    quality = run.get(selection + "_output")
    require(isinstance(quality, dict), label + ": missing quality object")
    count = integer(quality.get("returned_count"), label + ".returned_count")
    require(count <= protocol["top_k"] and len(candidates) == count, label + ": candidate count mismatch")
    require([c.get("rank") for c in candidates] == list(range(1, count + 1)), label + ": ranks are not 1..K")
    direct, graph, valid = [], [], []
    prior_objective = -math.inf
    for candidate in candidates:
        tag = label + f".rank{candidate['rank']}"
        for key in ("rank", "candidate_id", "chain_id", "proposal_index", "local_joint_evaluations", "geometry_violations"):
            integer(candidate.get(key), tag + "." + key)
        pose(candidate.get("pose"), fixture["active_torsions"], tag)
        coords(candidate.get("atom_coords_angstrom"), fixture["atom_count"], tag)
        points = [candidate["atom_coords_angstrom"][i] for i in fixture["heavy_atom_indices"]]
        reference = fixture["reference_heavy_coords_angstrom"]
        d = rmsd(points, reference)
        g = min(rmsd(points, reference, p) for p in fixture["graph_automorphisms"])
        close(candidate.get("direct_rmsd_angstrom"), d, tag + ".direct_rmsd")
        close(candidate.get("retained_graph_rmsd_angstrom"), g, tag + ".graph_rmsd")
        objective = number(candidate.get("search_objective_kcal_mol"), tag + ".objective")
        require(objective >= prior_objective, label + ": candidates are not objective sorted")
        prior_objective = objective
        components = [number(candidate.get(k), tag + "." + k) for k in (
            "intermolecular_kcal_mol", "intramolecular_kcal_mol", "box_penalty_kcal_mol", "constraint_penalty_kcal_mol")]
        close(objective, sum(components), tag + ".objective_components")
        number(candidate.get("reported_vina_score_kcal_mol"), tag + ".reported_score")
        number(candidate.get("intramolecular_reference_kcal_mol"), tag + ".intra_reference")
        is_valid = boolean(candidate.get("geometry_valid"), tag + ".geometry_valid")
        require(is_valid == (candidate["geometry_violations"] == 0), tag + ": inconsistent geometry validity")
        for key, bound in (("max_bond_deviation_angstrom", 1e-4), ("max_all_atom_box_violation_angstrom", 1e-3)):
            value = number(candidate.get(key), tag + "." + key, 0)
            require(not is_valid or value <= bound + 1e-12, tag + ": valid geometry exceeds tolerance")
        require(candidate.get("local_termination") != "LineSearchFailed", tag + ": ineligible local result retained")
        direct.append(d)
        graph.append(g)
        valid.append(is_valid)
    threshold = protocol["success_rmsd_angstrom"]
    for key, expected in (
        ("top1_objective_kcal_mol", candidates[0]["search_objective_kcal_mol"] if count else None),
        ("top1_reported_vina_score_kcal_mol", candidates[0]["reported_vina_score_kcal_mol"] if count else None),
        ("top1_direct_rmsd_angstrom", direct[0] if count else None),
        ("top1_retained_graph_rmsd_angstrom", graph[0] if count else None),
        ("topk_best_direct_rmsd_angstrom", min(direct) if count else None),
        ("topk_best_retained_graph_rmsd_angstrom", min(graph) if count else None),
    ):
        close(quality.get(key), expected, label + "." + key)
    expected_flags = {
        "top1_success_2a": bool(count and graph[0] <= threshold),
        "topk_success_2a": any(v <= threshold for v in graph),
        "top1_geometry_valid": bool(count and valid[0]),
        "top1_valid_success_2a": bool(count and valid[0] and graph[0] <= threshold),
        "topk_valid_success_2a": any(v and g <= threshold for v, g in zip(valid, graph)),
    }
    for key, expected in expected_flags.items():
        require(boolean(quality.get(key), label + "." + key) == expected, label + "." + key + ": inconsistent flag")
    require(integer(quality.get("geometry_valid_count"), label + ".geometry_valid_count") == sum(valid),
            label + ": geometry count mismatch")


def budget_value(run, mode):
    return run["evaluation_cap"] if mode == "evaluations" else run["time_budget_ms"]


def validate_reference_diagnostics(run, protocol):
    label = run["run_id"] + ".reference_diagnostics"
    d = run.get("reference_diagnostics")
    require(isinstance(d, dict), label + ": missing reference diagnostics")
    basins = integer(d.get("unique_reference_basins"), label + ".unique_reference_basins")
    common = run["common_output"]
    require(basins <= run["common_pool_count"] and min(basins, protocol["top_k"]) == common["returned_count"],
            label + ": inconsistent full-pool basin count")
    spent = run["measured_joint_evaluations"]
    initial = d.get("initial_joint_evaluations")
    if run["initial_starts_observed"] == protocol["starts"]:
        require(integer(initial, label + ".initial_joint_evaluations") <= spent, label + ": excess initial work")
        number(run.get("initial_local_phase_ms"), label + ".initial_local_phase_ms", 0)
    else:
        require(initial is None, label + ": a partial initialization has no phase completion work")
    baseline = d.get("initial_best_objective_kcal_mol")
    if baseline is not None:
        number(baseline, label + ".initial_best_objective_kcal_mol")
        require(run["initial_starts_observed"] > 0 and basins > 0, label + ": initial best has no captured outcome")
    first, last = d.get("first_new_best"), d.get("last_new_best")
    require((first is None) == (last is None), label + ": incomplete first/last improvement pair")
    for event in (first, last):
        if event is None:
            continue
        require(isinstance(event, dict) and baseline is not None and initial is not None,
                label + ": improvement lacks a completed initialization baseline")
        objective = number(event.get("reference_objective_kcal_mol"), label + ".improvement.objective")
        require(objective < baseline, label + ": event does not improve on initialization")
        ordinal = integer(event.get("observer_ordinal"), label + ".improvement.ordinal", protocol["starts"])
        require(ordinal < run["local_solves"], label + ": improvement ordinal exceeds local solves")
        work = integer(event.get("joint_evaluations"), label + ".improvement.joint_evaluations", initial + 1)
        time = number(event.get("search_elapsed_ms"), label + ".improvement.search_elapsed_ms", run["initial_local_phase_ms"])
        require(work <= spent and time <= run["search_ms"], label + ": improvement exceeds observed work or time")
    if last is not None:
        require(first == last or (
            first["observer_ordinal"] < last["observer_ordinal"]
            and first["joint_evaluations"] < last["joint_evaluations"]
            and first["search_elapsed_ms"] <= last["search_elapsed_ms"]
            and first["reference_objective_kcal_mol"] > last["reference_objective_kcal_mol"]
        ), label + ": first and last improvement order is inconsistent")
        close(last["reference_objective_kcal_mol"], common["top1_objective_kcal_mol"], label + ".last_new_best")
        origin_work, origin_time = last["joint_evaluations"], last["search_elapsed_ms"]
    elif baseline is not None and initial is not None:
        close(baseline, common["top1_objective_kcal_mol"], label + ".initial_best")
        origin_work, origin_time = initial, run["initial_local_phase_ms"]
    else:
        origin_work, origin_time = None, None
    stagnant = d.get("stagnation_joint_evaluations")
    if origin_work is None:
        require(stagnant is None, label + ": stagnation has no baseline")
    else:
        require(integer(stagnant, label + ".stagnation_joint_evaluations") == spent - origin_work,
                label + ": incorrect stagnation work")
    close(d.get("stagnation_ms"), None if origin_time is None else run["search_ms"] - origin_time,
          label + ".stagnation_ms")
    cost = number(d.get("post_search_diagnostics_ms"), label + ".post_search_diagnostics_ms", 0)
    require(cost <= run["metric_and_candidate_serialization_ms"], label + ": diagnostic time exceeds metric time")


def validate_factorial_failure_work(run):
    label = run["run_id"] + ".factorial_failure_work"
    work = run.get("factorial_failure_work")
    require(isinstance(work, dict), label + ": missing counted failure receipt")
    joint, energy_only, other, unresolved = (
        integer(work.get(key), label + "." + key)
        for key in ("known_joint_evaluations", "known_energy_only_evaluations",
                    "known_other_evaluations", "unresolved_evaluations")
    )
    indeterminate = boolean(work.get("indeterminate"), label + ".indeterminate")
    require(not indeterminate and unresolved == run["unknown_evaluation_work"] == 0,
            label + ": equal-work comparison requires a determinate receipt")
    require(joint == run["measured_joint_evaluations"] and energy_only == other == 0,
            label + ": counted failure work disagrees with measured calls")


def checkpoint_group(run):
    """Different soft objectives can fail initialization on different slots.

    Isolate only partial starts on a changed ladder; full starts and the
    original factorial controls retain the exact checkpoint equality test.
    """
    arm = run['strategy']
    if arm not in RE_LADDERS or run.get('initial_slots_failed', 0) == 0:
        return arm in BANK_ARMS[2:]
    failed = integer(run['initial_slots_failed'], 'initial_slots_failed', 1)
    bank = run['factorial_bank']
    budget = run['evaluation_cap'] - bank['promotion_budget']
    base, rem = divmod(budget, 16)
    quotas = [base + (i < rem) for i in range(16)]
    prefixes = [q * 2 // 3 for q in quotas]
    suffixes = sorted(q - p for q, p in zip(quotas, prefixes))
    prefix_gap = sum(prefixes) - bank['checkpoint_evals']
    suffix_gap = budget - bank['search_joint_evaluations'] - prefix_gap
    require(failed <= 16 and run.get('initial_slots_initialized') == 16 - failed
            and run.get('initial_attempts') == 16
            and 0 <= prefix_gap <= sum(prefixes[:failed]) - failed
            and sum(suffixes[:failed]) <= suffix_gap <= sum(suffixes[-failed:]),
            run['run_id'] + ': inconsistent unused quota after partial initialization')
    return tuple(RE_LADDERS[arm])


def validate_proposals(run, torsions):
    arm = run['strategy']
    work = run.get('proposal_work')
    if arm not in PROPOSALS or run['status'] not in COMPLETE_STATUSES:
        require(work is None, 'unexpected proposal receipt')
        return
    allowed_keys = ((set(PROPOSALS.values()),) if arm == ADAPTIVE_BFGS
                    else (set(LEGACY_PROPOSALS.values()), set(PROPOSALS.values())))
    require(run.get('resolved_native_policy')==arm and isinstance(work,dict) and
            set(work) in allowed_keys, 'invalid proposal policy or counters')
    for key, raw in work.items():
        count = integer(raw,key)
        require(count <= run['proposals_attempted'] and (not count or key==PROPOSALS[arm]),
                'inconsistent proposal counts')
    require((torsions or not work['scaled_torsions']) and (torsions>1 or not work['adjacent_pairs']),
            'impossible torsion proposal')


def validate_epoch_pair(run):
    label = run['run_id'] + '.multi_epoch_mc'
    d = run.get('multi_epoch_mc')
    require(isinstance(d,dict) and d.get('config_num_epochs') == 4, label + ': missing E4 receipt')
    if run['strategy'] == E4_ANNEAL:
        require(d.get('scheduled_cutoffs_angstrom') == [3.,2.5,2.], label + ': annealing schedule drift')
    else:
        require('scheduled_cutoffs_angstrom' not in d, label + ': unexpected annealing')
    count = integer(d.get('triggered_epochs'), label + '.triggered_epochs')
    indices, work = d.get('checkpoint_indices'), d.get('checkpoint_evaluations')
    require(isinstance(indices,list) and isinstance(work,list) and len(indices)==len(work)==count<=3,
            label + ': invalid checkpoint lengths')
    prior = 0
    for index, used in zip(indices,work):
        require(prior < integer(index,label+'.index') < 4 and
                integer(used,label+'.used') <= run['measured_joint_evaluations'] and
                index == sum(used >= run['evaluation_cap']*i//4 for i in (1,2,3)),
                label + ': checkpoint budget drift')
        prior = index
    for field in ('total_bank_installed','total_fresh_attempts'):
        require(integer(d.get(field),label+'.'+field) <= count*2, label + ': restart overflow')
    require(integer(d.get('total_fresh_installed'),label+'.installed') <= d['total_fresh_attempts'] and
            integer(d.get('final_bank_size'),label+'.final_bank_size')<=16, label + ': invalid installation count')


def validate_factorial_bank(run, require_conditions=False, torsions=None):
    label = run["run_id"] + ".factorial_bank"
    bank = run.get("factorial_bank")
    require(isinstance(bank, dict) and bank.get("cell") == run["strategy"],
            label + ": missing receipt or incorrect cell")
    for field in ("checkpoint_evals", "bank_size_at_checkpoint", "bank_restarts_applied", "bank_underfill",
                  "fresh_restarts_applied", "soft_promotions_attempted", "soft_promotions_qualified",
                  "exchange_attempts", "exchange_accepts", "promotion_budget",
                  "search_joint_evaluations", "promotion_joint_evaluations"):
        integer(bank.get(field), label + "." + field)
    stage = run["reference_stage"]
    require(bank["promotion_budget"] == stage["reference_evaluation_reserve"]
            and bank["promotion_joint_evaluations"] == stage["reference_joint_evaluations"]
            and bank["search_joint_evaluations"] == stage["search_joint_evaluations"],
            label + ": factorial work disagrees with measured stage decomposition")
    bank_slots = 2 if run["strategy"] in (*FACTORIAL_ARMS[1::2], *COOPERATIVE_ARMS, *ISLANDS[1:6]) else 0
    if run['strategy']==ISLANDS[6] and run['status'] in COMPLETE_STATUSES:
        base,rem = divmod(run['evaluation_cap']-bank['promotion_budget'],16)
        quotas = [(base+int(i<rem)+2)//3 for i in (0,4,8,12)]
        actual = bank.get('hard_suffix')
        require(isinstance(actual,list) and len(actual)==4 and all(type(x) is int for x in actual)
                and sum(actual)==sum(quotas) and all(q-q//2<=x<=q+max(quotas)//2 for q,x in zip(quotas,actual)),
                label+': invalid adaptive hard suffix')
        debits = [q-x for q,x in zip(quotas,actual) if q>x]
        credits = [x-q for q,x in zip(quotas,actual) if q<x]
        require(sorted(debits)==sorted(credits) and all(x>=q or q-x==q//2 for q,x in zip(quotas,actual)),
                label+': invalid adaptive transfer')
    elif run['strategy']!=ISLANDS[6]:
        require('hard_suffix' not in bank,label+': unexpected quota redistribution')
    if run['strategy'] in ISLANDS:
        require(bank['fresh_restarts_applied']==0, label + ': unexpected island fresh restart')
        if 'island_second_rank' in bank or run['strategy'] in ISLANDS[3:]:
            rank = integer(bank.get('island_second_rank'), label + '.island_second_rank')
            limit = 4 if run['strategy'] in (ISLANDS[3],ISLANDS[5]) else 2
            require((rank==0 and bank['bank_restarts_applied']<=1) or
                    (bank['bank_restarts_applied'] and 2<=rank<=min(limit,bank['bank_size_at_checkpoint'])),
                    label + ': inconsistent island donor rank')
    else:
        require('island_second_rank' not in bank, label + ': unexpected island donor')
    require(bank["checkpoint_evals"] <= bank["search_joint_evaluations"]
            and bank["bank_size_at_checkpoint"] <= 16
            and bank["bank_restarts_applied"] <= bank["bank_size_at_checkpoint"]
            and bank["bank_restarts_applied"] + bank["bank_underfill"] <= bank_slots
            and bank["bank_restarts_applied"] + bank["fresh_restarts_applied"] <= 4,
            label + ": inconsistent checkpoint or restart counts")
    require(bank["soft_promotions_qualified"] <= bank["soft_promotions_attempted"]
            and (run["strategy"] in BANK_ARMS[2:] or bank["soft_promotions_attempted"] == 0),
            label + ": inconsistent promotion counts")
    child_fields = ('crossover_attempted', 'crossover_installed', 'crossover_evaluations')
    if run['strategy'] in (CROSSOVER_RE, *CSA_VARIANTS):
        attempted, installed, spent = (integer(bank.get(k), label + '.' + k) for k in child_fields)
        require(installed <= attempted <= min(2, bank['fresh_restarts_applied'])
                and (not attempted or bank['bank_size_at_checkpoint'] >= (1 if run['strategy']==PARTIAL_RE else 2))
                and installed <= spent <= bank['search_joint_evaluations'] - bank['checkpoint_evals']
                and (attempted or not spent), label + ': inconsistent crossover work')
    else:
        require(not any(k in bank for k in child_fields), label + ': unexpected crossover work')
    if run['strategy'] in (FRAGMENT_RE,HEAVY_FRAGMENT_RE,PARTIAL_RE):
        mask = bank.get('fragment_mask')
        require(isinstance(mask,str) and len(mask)==16 and all(c in '0123456789abcdef' for c in mask),
                label + ': malformed fragment mask')
        bits = int(mask,16)
        require(torsions is not None and 0 <= torsions <= 64 and
                (0 < bits < (1 << torsions)-1 if torsions > 1 else not bits and not attempted),
                label + ': invalid fragment mask')
    else:
        require('fragment_mask' not in bank, label + ': unexpected fragment mask')
    if run['strategy'] == RESTART_RE:
        skips = integer(bank.get('restart_skips'), label + '.restart_skips')
        require(skips + bank['bank_restarts_applied'] + bank['fresh_restarts_applied'] <= 4,
                label + ': inconsistent restart skips')
    else:
        require('restart_skips' not in bank, label + ': unexpected restart skips')
    if run['strategy'] == ISLANDS[2]:
        skips = integer(bank.get('progress_skips'), label + '.progress_skips')
        require(skips + bank['bank_restarts_applied'] + bank['bank_underfill'] <= 2,
                label + ': island interventions exceed recipients')
    elif run['strategy'] == STALLED_RE:
        skips = integer(bank.get('progress_skips'), label + '.progress_skips')
        require(skips <= bank['search_joint_evaluations'], label + ': impossible progress_skips')
    else:
        require('progress_skips' not in bank, label + ': unexpected progress_skips')
    cross_fields = ('exchange_interval', 'cross_joint_evaluations', 'cross_invalid_outcomes')
    arm = run['strategy']
    if arm==FEEDBACK_RE:
        gaps = bank.get('feedback_sweeps')
        require(isinstance(gaps,list) and len(gaps)==3 and all(type(n) is int and n>=0 for n in gaps)
                and (not sum(gaps) or gaps[1]>0) and bank['exchange_attempts']<=8*sum(gaps)
                and sum(n*gap for n,gap in zip(gaps,(4,8,16)))<=bank['search_joint_evaluations'],
                label+': invalid feedback sweep counts')
    else:
        require('feedback_sweeps' not in bank,label+': unexpected feedback receipt')
    has_conditions = 'lambdas' in bank or 'temperature_energy' in bank
    if arm not in COOP_RE:
        require(not has_conditions, label + ': unexpected exchange conditions')
    elif has_conditions or require_conditions or arm in RE_SWEEP:
        levels = bank.get('lambdas')
        require(isinstance(levels, list) and all(type(v) in (int, float) for v in levels)
                and levels == RE_LADDERS.get(arm, STERIC_CONFIG['lambdas'])
                and bank.get('temperature_energy') == RE_TEMPERATURES.get(arm, 1.2),
                label + ': incorrect exchange conditions')
    if arm in COOP_RE:
        interval, calls, invalid = (integer(bank.get(k), label + '.' + k) for k in cross_fields)
        require(interval == COOP_RE[run['strategy']]
                and calls == 2 * bank['exchange_attempts'] <= bank['search_joint_evaluations']
                and 2 * bank['exchange_accepts'] + invalid <= calls,
                label + ': inconsistent exchange counts')
    else:
        require(bank['exchange_accepts'] == bank['exchange_attempts'] == 0
                and not any(k in bank for k in cross_fields), label + ': unexpected exchange')
    checkpoint_fields = ("checkpoint_promotion_joint_evaluations", "checkpoint_promotions_attempted",
                         "checkpoint_promotions_qualified", "hard_archive_entries")
    if run["strategy"] not in (*COOPERATIVE_ARMS, *EARLY_ISLANDS):
        require(not any(key in bank for key in checkpoint_fields),
                label + ": unexpected cooperative receipt in terminal-only cell")
        return
    work, attempted, qualified, entries = (
        integer(bank.get(key), label + "." + key) for key in checkpoint_fields
    )
    remaining_work = bank["promotion_joint_evaluations"] - work
    remaining_attempts = bank["soft_promotions_attempted"] - attempted
    remaining_qualified = bank["soft_promotions_qualified"] - qualified
    require(work <= bank["promotion_budget"] // 2 and qualified <= min(work, attempted)
            and (not work or attempted)
            and 0 <= remaining_qualified <= min(remaining_work, remaining_attempts)
            and (not remaining_work or remaining_attempts)
            and bank["soft_promotions_attempted"] <= run["local_solves"],
            label + ": inconsistent checkpoint and terminal promotions")
    require(bank["soft_promotions_qualified"] <= entries == run["common_pool_count"] <= run["local_solves"],
            label + ": hard archive and captured pool disagree")


def validate_replica_diagnostics(run):
    label = run["run_id"] + ".replica_bh"
    d = run.get("replica_bh")
    require(isinstance(d, dict), label + ": missing replica diagnostics")
    enabled = boolean(d.get("exchange_enabled"), label + ".exchange_enabled")
    require(enabled == (run["strategy"] in (REPLICA_ARMS[1], STERIC_ARMS[1])),
            label + ": exchange setting disagrees with arm")
    version = 2 if run["strategy"] in STERIC_ARMS else 1
    require(run.get("resolved_native_policy") == f"replica-bh@{version} exchange_enabled={str(enabled).lower()}",
            label + ": resolved strategy ID disagrees with the configured controller")
    work = d.get("work")
    require(isinstance(work, dict), label + ": missing counted work receipt")
    joint, energy_only, other, unresolved = (
        integer(work.get(key), label + ".work." + key)
        for key in ("known_joint_evaluations", "known_energy_only_evaluations",
                    "known_other_evaluations", "unresolved_evaluations")
    )
    indeterminate = boolean(work.get("indeterminate"), label + ".work.indeterminate")
    exact = boolean(work.get("exact"), label + ".work.exact")
    require(exact == (not indeterminate and unresolved == 0), label + ": invalid work exactness")
    require(joint + energy_only + other + unresolved <= run["evaluation_cap"],
            label + ": controller work and unresolved reservation exceed cap")
    actual = run["measured_joint_evaluations"]
    agreement = energy_only == other == 0 and (joint == actual if exact else joint <= actual)
    require(agreement or run["status"] == "search_error", label + ": counter disagreement reported as successful")
    exchange = d.get("exchange")
    require(isinstance(exchange, dict), label + ": missing exchange counters")
    if run.get("controller_joint_evaluations") is None:
        require(run["status"] == "search_error" and exchange.get("scope") == "before_fatal_error",
                label + ": fatal error must retain exchange counters from before failure")
    else:
        require(exact and exchange.get("scope") == "through_search_return",
                label + ": returned controller lacks resolved diagnostics")
        require(run.get("controller_matches_measured") or run["status"] == "search_error",
                label + ": incomplete accounting reported as successful")
    ladders = REPLICA_CONFIG["ladders"]
    slots = len(REPLICA_CONFIG["temperatures_kcal_mol"])
    for key in ("edge_attempts", "edge_accepts"):
        matrix = exchange.get(key)
        require(isinstance(matrix, list) and len(matrix) == ladders, label + "." + key + ": wrong ladder count")
        for row in matrix:
            require(isinstance(row, list) and len(row) == slots - 1, label + "." + key + ": wrong edge count")
            for count in row:
                integer(count, label + "." + key)
    trips = exchange.get("walker_round_trips")
    require(isinstance(trips, list) and len(trips) == ladders * slots, label + ": wrong walker count")
    for count in trips:
        integer(count, label + ".walker_round_trips")
    for ladder, (attempts, accepts) in enumerate(zip(exchange["edge_attempts"], exchange["edge_accepts"])):
        require(all(a <= n for a, n in zip(accepts, attempts)), label + ": edge accepts exceed attempts")
        require(sum(trips[ladder * slots:(ladder + 1) * slots]) <= min(accepts),
                label + ": round trips exceed available accepted exchanges")
    skipped = exchange.get("skipped_pairs")
    require(isinstance(skipped, dict) and set(skipped) == set(SKIP_REASONS), label + ": missing exchange skip reasons")
    for reason, count in skipped.items():
        integer(count, label + ".skipped_pairs." + reason)
    require(enabled or not (any(map(sum, exchange["edge_attempts"])) or any(trips) or any(skipped.values())),
            label + ": no-swap control reports exchange activity")

    if version == 2 and "steric" not in d and run["status"] == "search_error":
        return
    if version == 2:
        s = d.get("steric")
        require(isinstance(s, dict), label + ": missing steric work receipt")
        dlabel = label + ".steric"
        for key in ("cross_joint_evaluations", "cross_invalid_outcomes", "promotion_budget",
                    "promotion_joint_evaluations", "promotion_unresolved_evaluations",
                    "soft_queued", "soft_infeasible"):
            integer(s.get(key), dlabel + "." + key)
        cross = s["cross_joint_evaluations"]
        require(2 * sum(map(sum, exchange["edge_attempts"])) <= cross
                <= run["reference_stage"]["search_joint_evaluations"],
                dlabel + ": cross-work differs from the actual search calls")
        require(s["cross_invalid_outcomes"] <= cross and (enabled or cross == 0),
                dlabel + ": inconsistent failed cross-work or no-swap receipt")
        require(s["promotion_budget"] == run["reference_stage"]["reference_evaluation_reserve"]
                and s["promotion_joint_evaluations"] == run["reference_stage"]["reference_joint_evaluations"]
                and s["promotion_joint_evaluations"] + s["promotion_unresolved_evaluations"] <= s["promotion_budget"],
                dlabel + ": promotion work differs from actual or reserved work")
        for key in ("promotion_attempts_by_slot", "promotion_accepts_by_slot", "promotion_joint_work_by_slot"):
            values = s.get(key)
            require(isinstance(values, list) and len(values) == ladders * slots, dlabel + ": wrong slot count")
            for slot, count in enumerate(values):
                require(integer(count, dlabel + "." + key) == 0 or slot % slots != 0,
                        dlabel + ": reference slot cannot supply a soft candidate")
        require(all(accepted <= attempted for accepted, attempted in zip(s["promotion_accepts_by_slot"], s["promotion_attempts_by_slot"]))
                and sum(s["promotion_attempts_by_slot"]) <= s["soft_queued"]
                and sum(s["promotion_joint_work_by_slot"]) == s["promotion_joint_evaluations"],
                dlabel + ": promotion slot receipts are inconsistent")



def outcome_signature(run, selections):
    # Times and execution order can differ; accounting, poses and quality cannot
    # differ when only an equal-evaluation timing repetition changes.
    fields = COUNT_FIELDS + (
        "status", "error", "stop_reason", "local_terminations", "initial_starts_observed",
        "initial_starts_match", "observed_initial_sha256", "controller_joint_evaluations",
        "controller_energy_only_evaluations", "controller_matches_measured", "initial_slots_initialized",
        "initial_slots_failed", "initial_attempts", "proposals_attempted", "proposals_local_failure",
        "proposals_infeasible", "common_output", "native_output", "resolved_native_policy",
    )
    signature = {"run": {k: run.get(k) for k in fields}, "candidates": selections}
    if "checkpoint_mc" in run:
        signature["checkpoint_mc"] = {k: v for k, v in run["checkpoint_mc"].items() if k != "elapsed_ms_at_checkpoint"}
    if "reference_stage" in run:
        signature["reference_stage"] = {k: v for k, v in run["reference_stage"].items() if not k.endswith("_ms")}
    for receipt in ("factorial_bank", "factorial_failure_work"):
        if receipt in run:
            signature[receipt] = run[receipt]
    if "replica_bh" in run:
        signature["replica_bh"] = run["replica_bh"]
    if "reference_diagnostics" in run:
        diagnostics = run["reference_diagnostics"]
        reference = {k: diagnostics[k] for k in (
            "unique_reference_basins", "initial_best_objective_kcal_mol",
            "initial_joint_evaluations", "stagnation_joint_evaluations",
        )}
        for name in ("first_new_best", "last_new_best"):
            event = diagnostics.get(name)
            reference[name] = None if event is None else {k: v for k, v in event.items() if k != "search_elapsed_ms"}
        signature["reference_diagnostics"] = reference
    return signature


def validate_checkpoint(run):
    label = run["run_id"] + ".checkpoint_mc"
    d = run.get("checkpoint_mc")
    require(isinstance(d, dict), label + ": missing checkpoint receipt")
    fields = ("checkpoint_before_proposal", "joint_evaluations_at_checkpoint", "measured_joint_evaluations_at_checkpoint",
              "elapsed_ms_at_checkpoint",
              "joint_evaluations_after_checkpoint", "observer_candidates_at_checkpoint", "observer_prefix_sha256")
    require(all(k in d for k in fields), label + ": incomplete boundary receipt")
    known = integer(d.get("known_joint_evaluations"), label + ".known_joint")
    other = [integer(d.get(k), label + "." + k) for k in (
        "known_energy_only_evaluations", "known_other_evaluations", "unresolved_evaluations")]
    indeterminate = boolean(d.get("indeterminate"), label + ".indeterminate")
    require(known <= run["measured_joint_evaluations"], label + ": claimed work exceeds actual calls")
    if run["status"] in COMPLETE_STATUSES:
        require(known == run["measured_joint_evaluations"] and not any(other) and not indeterminate,
                label + ": completed run lacks exact work")
    strategy = run["strategy"]
    max_parents = 2 if strategy in CHECKPOINT_ARMS[2:] else 0
    max_fresh = {CHECKPOINT_ARMS[0]: 0, CHECKPOINT_ARMS[1]: 4}.get(strategy, 2)
    eligible = integer(d.get("eligible_candidates"), label + ".eligible")
    size = integer(d.get("bank_size"), label + ".bank_size")
    require(size <= min(16, eligible) and (max_parents or size == 0), label + ": invalid bank size")
    parents = d.get("parent_ids")
    require(isinstance(parents, list), label + ": missing parent IDs")
    for parent in parents:
        integer(parent, label + ".parent")
    installed = integer(d.get("bank_installed"), label + ".bank_installed")
    require(len(set(parents)) == len(parents) == installed <= min(max_parents, size),
            label + ": inconsistent bank restart count")
    attempts = integer(d.get("fresh_attempts"), label + ".fresh_attempts")
    accepted = integer(d.get("fresh_installed"), label + ".fresh_installed")
    skipped = integer(d.get("skipped_slots"), label + ".skipped_slots")
    require(accepted <= attempts <= max_fresh and attempts + installed + skipped <= max_fresh + max_parents,
            label + ": inconsistent restart slot counts")
    if d["joint_evaluations_at_checkpoint"] is None:
        require(attempts == installed == skipped == 0, label + ": intervention without checkpoint")
        require(all(d[k] is None for k in fields), label + ": partial checkpoint boundary")
        return
    before = integer(d["joint_evaluations_at_checkpoint"], label + ".before")
    require(before == integer(d["measured_joint_evaluations_at_checkpoint"], label + ".measured_before"),
            label + ": controller disagrees with measured prefix")
    after = integer(d["joint_evaluations_after_checkpoint"], label + ".after")
    elapsed = number(d["elapsed_ms_at_checkpoint"], label + ".elapsed", 0)
    integer(d["checkpoint_before_proposal"], label + ".proposal")
    require(before + after == run["measured_joint_evaluations"] and elapsed <= run["search_ms"],
            label + ": inconsistent work or time split")
    if run["budget_mode"] == "evaluations":
        require(3 * before >= 2 * run["evaluation_cap"], label + ": early evaluation checkpoint")
    else:
        require(3 * elapsed + 1e-6 >= 2 * run["time_budget_ms"], label + ": early time checkpoint")
    captured = integer(d["observer_candidates_at_checkpoint"], label + ".captured")
    require(eligible == captured <= run["common_pool_count"], label + ": invalid eligible prefix count")
    digest(d["observer_prefix_sha256"], label + ".prefix")


def checkpoint_target_differences(contrasts):
    """Average within targets and use the same paired resamples for every contrast."""
    metrics = ("direct_top1_success", "direct_topk_success", "graph_top1_success", "graph_topk_success")
    results = []
    columns = []
    for pairs in contrasts:
        effects = {}
        for metric in metrics:
            by_target = collections.defaultdict(list)
            for control, treatment in pairs:
                a = control["quality"]["common"]["success"][metric]["rate"]
                b = treatment["quality"]["common"]["success"][metric]["rate"]
                by_target[control["complex"]].append(b - a)
            targets = {key: statistics.mean(values) for key, values in sorted(by_target.items())}
            values = list(targets.values())
            effect = {"by_target": targets, "mean": statistics.mean(values), "ci95": None}
            effects[metric] = effect
            if len(values) > 1:
                columns.append((values, array("d"), effect))
        results.append(effects)
    if columns:
        # All contrasts belong to one validated budget and identical ordered targets.
        count = len(columns[0][0])
        population = range(count)
        rng = random.Random(42)
        for _ in range(10000):
            draw = itemgetter(*rng.choices(population, k=count))
            for values, samples, _effect in columns:
                samples.append(sum(draw(values)))
        for _values, samples, effect in columns:
            ordered = sorted(samples)
            effect["ci95"] = [ordered[249] / count, ordered[9749] / count]
    return results


def validate_records(records):
    require(len(records) >= 2, "empty or truncated artifact")
    require(records[0].get("record") == "protocol", "protocol must be first")
    require(records[-1].get("record") == "completion" and records[-1].get("completed") is True,
            "artifact has no successful final completion record")
    counts = collections.Counter(r.get("record") for r in records)
    require(set(counts) <= {"protocol", "fixture", "cohort", "run", "candidate", "completion"}, "unknown record type")
    require(counts["protocol"] == counts["completion"] == 1, "duplicate protocol or completion")
    p = records[0]
    require(p.get("schema") in (SCHEMA, REPLICA_SCHEMA, STERIC_SCHEMA, CHECKPOINT_SCHEMA), "unsupported schema")
    replica_protocol = p["schema"] in (REPLICA_SCHEMA, STERIC_SCHEMA)
    steric_protocol = p["schema"] == STERIC_SCHEMA
    arms = ARMS
    if "arms" in p or replica_protocol or p["schema"] == CHECKPOINT_SCHEMA:
        arms = tuple(unique(p.get("arms"), "protocol.arms"))
        if set(arms).intersection(BANK_ARMS):
            require(set(arms) <= set(BANK_ARMS), "factorial arms require a standalone panel")
            require(ISLANDS[5] not in arms or set(ISLANDS[3:5])<=set(arms),'missing early novelty controls')
            require(not set(arms).intersection(ISLANDS) or {FACTORIAL_ARMS[3], *ISLANDS[:2]}<=set(arms),
                    'islands require S1, continuation and donation controls')
            require(not set(arms).intersection(COOP_RE) or COOPERATIVE in arms, 'RE requires v1 control')
            require(not set(arms).intersection(CSA_VARIANTS) or CROSSOVER_RE in arms,
                    'CSA ablations require whole-vector control')
            require(not set(arms).intersection((*RE_SWEEP, STALLED_RE)) or 'coop_re8' in arms,
                    'RE ablations require fixed RE/8 control')
            require(COOPERATIVE not in arms or FACTORIAL_ARMS[3] in arms,
                    "cooperative comparison requires the S1 control")
    if p["schema"] == CHECKPOINT_SCHEMA:
        require(set(arms) <= set(CHECKPOINT_ARMS), "unknown checkpoint arm")
        require(p.get("starts") == 16 and p.get("backend") == "single_thread_cpu_fp64_vina_grid",
                "unexpected checkpoint cohort or objective")
    elif replica_protocol:
        selectable = ALL_REPLICA_ARMS if steric_protocol else REPLICA_ARMS
        require(all(arm in ARMS + selectable for arm in arms) and any(arm in selectable for arm in arms),
                "replica protocol requires at least one declared replica arm")
        require(any(arm in STERIC_ARMS for arm in arms) == steric_protocol,
                "steric protocol requires at least one declared steric arm")
        require(p.get("replica_bh") == REPLICA_CONFIG, "unsupported replica controller configuration")
        refinement = "floor_15_percent_of_total_joint_cap_hard_refinement" if steric_protocol else "none_search_only_smoke"
        require(p.get("reference_refinement") == refinement, "unsupported reference refinement protocol")
        if steric_protocol:
            require(p.get("steric_exchange") == STERIC_CONFIG, "unsupported steric controller configuration")
    elif "arms" in p:
        require(all(arm in ARMS + CUSTOM_ARMS for arm in arms), "unsupported custom CPU search arm")
        require(E4_ANNEAL not in arms or MULTI_EPOCH_ARMS[1] in arms, 'missing fixed E4 control')
        if set(arms).intersection(PROPOSALS):
            require(ARMS[0] in arms and set(arms)<=set(PROPOSALS)|{ARMS[0]} and p['budget_mode']=='evaluations',
                    'proposal panel needs standalone fixed-cap MC control')
    require(isinstance(p.get("source_revision"), str) and p["source_revision"], "missing source revision")
    digest(p.get("harness_source_sha256"), "protocol.harness_source_sha256")
    complexes = unique(p.get("complexes"), "protocol.complexes")
    require(all(isinstance(c, str) and c for c in complexes), "invalid complex identifier")
    seeds = unique(p.get("seeds"), "protocol.seeds")
    for seed in seeds:
        integer(seed, "seed")
    for key in ("starts", "local_evaluations", "local_max_iterations", "repeats", "top_k", "grid_threads"):
        integer(p.get(key), "protocol." + key, 1)
    if set(arms).intersection(BANK_ARMS):
        require(p["starts"] == 16, "factorial arms require 16 starts")
    if replica_protocol:
        require(p["starts"] == REPLICA_CONFIG["ladders"] * len(REPLICA_CONFIG["temperatures_kcal_mol"]),
                "replica slot count disagrees with protocol")
        close(p.get("cluster_cutoff_angstrom"), 2.0, "protocol.cluster_cutoff_angstrom")
    close(p.get("success_rmsd_angstrom"), 2.0, "protocol.success_rmsd_angstrom")
    require(p.get("max_init_retries") == 0, "initial retries would invalidate shared-start comparison")
    mode = p.get("budget_mode", "evaluations")
    require(mode in ("evaluations", "search_time"), "unsupported budget mode")
    caps = unique(p.get("evaluation_caps"), "protocol.evaluation_caps")
    for cap in caps:
        integer(cap, "evaluation cap", 1)
    budgets = caps if mode == "evaluations" else unique(p.get("time_budgets_ms"), "protocol.time_budgets_ms")
    if mode == "search_time":
        require(not set(arms).intersection(BANK_ARMS), "factorial arms require fixed evaluation budgets")
        for deadline in budgets:
            require(number(deadline, "time budget", 0) > 0, "time budget must be positive")
        require(caps == [p.get("time_evaluation_cap")], "time mode must have one declared safety evaluation cap")
    expected = set(itertools.product(complexes, seeds, budgets, range(p["repeats"]), arms))
    require(integer(p.get("expected_runs"), "protocol.expected_runs") == len(expected), "declared expected_runs is inconsistent")
    fixtures, cohorts, runs = {}, {}, {}
    candidates = collections.defaultdict(lambda: {s: [] for s in SELECTIONS})
    for record in records[1:-1]:
        kind = record["record"]
        if kind == "fixture":
            name = record.get("complex")
            require(name in complexes and name not in fixtures, "unexpected or duplicate fixture")
            validate_fixture(record)
            if steric_protocol or set(arms).intersection(BANK_ARMS[2:]):
                number(record.get("repulsion_grid_build_ms"), name + ".repulsion_grid_build_ms", 0)
                integer(record.get("repulsion_grid_bytes"), name + ".repulsion_grid_bytes", 1)
            fixtures[name] = record
        elif kind == "cohort":
            key = (record.get("complex"), record.get("seed"))
            require(key in set(itertools.product(complexes, seeds)) and key not in cohorts, "unexpected or duplicate cohort")
            cohorts[key] = record
        elif kind == "run":
            run_id = record.get("run_id")
            require(isinstance(run_id, str) and run_id not in runs, "missing or duplicate run_id")
            runs[run_id] = record
        elif kind == "candidate":
            run_id, selection = record.get("run_id"), record.get("selection")
            require(run_id in runs and selection in SELECTIONS, "candidate has no preceding run or invalid selection")
            scope = ("observer_capture_ordinal_not_native_lineage" if selection == "common"
                     and runs[run_id]["strategy"] not in BANK_ARMS else "native_strategy_candidate_lineage")
            require(record.get("identity_scope") == scope, "candidate identity scope mismatch")
            require(isinstance(record.get("candidate"), dict), "missing candidate object")
            candidates[run_id][selection].append(record["candidate"])
    require(set(fixtures) == set(complexes), "missing fixture records")
    require(set(cohorts) == set(itertools.product(complexes, seeds)), "missing cohort records")
    prepared = 0
    if 'prepared_ladders' in p:
        prepared = integer(p['prepared_ladders'], 'prepared_ladders')
        require(prepared in (2,4) and p['starts']==16 and mode=='evaluations' and
                p.get('pool_schema')=='fd-hard-pool-v1' and set(arms)<=set(BANK_ARMS) and
                p.get('backend')=='single_thread_cpu_fp64_vina_grid','invalid prepared ladder scope')
    if 'elite_frames_sha256' in p:
        require(prepared and len(complexes)==1, 'invalid elite frame scope')
        digest(p['elite_frames_sha256'],'elite frame digest')
    for (name, seed), cohort in cohorts.items():
        if 'elite_frames_sha256' in p:
            slots = cohort.get('elite_slots')
            require(cohort.get('elite_frames_sha256')==p['elite_frames_sha256'] and
                    slots in ([],[0],[4],[0,4]) and all(type(i) is int for i in slots), 'elite frame receipt mismatch')
        else:
            require('elite_slots' not in cohort and 'elite_frames_sha256' not in cohort,'unexpected elite frames')
        raw = cohort.get("raw_starts")
        suffix = f'; reset first {prepared} complete four-slot ladders to zero torsion offsets'
        rng = cohort.get('rng','')
        require(isinstance(rng,str) and (rng.endswith(suffix) if prepared else '; reset first ' not in rng),
                'prepared ladder receipt mismatch')
        require(isinstance(raw, list) and len(raw) == p["starts"], f"{name}/{seed}: wrong raw start count")
        for slot, start in enumerate(raw):
            require(integer(start.get("slot"), "cohort slot") == slot, "cohort start slot order mismatch")
            pose(start.get("pose"), fixtures[name]["active_torsions"], "cohort pose")
            if slot < 4*prepared:
                require(not any(start['pose']['torsions_rad']), 'prepared torsion offset drift')
            coords(start.get("atom_coords_angstrom"), fixtures[name]["atom_count"], "cohort coordinates")
        require(digest(cohort.get("cohort_sha256"), "cohort digest") == cohort_digest(fixtures[name]["input_sha256"], raw),
                f"{name}/{seed}: raw starts do not reproduce cohort hash")
    actual, units = set(), collections.defaultdict(list)
    factorial_checkpoints = {}
    for run_id, run in runs.items():
        require(run.get("budget_mode", "evaluations") == mode, run_id + ": budget mode mismatch")
        cap = integer(run.get("evaluation_cap"), run_id + ".evaluation_cap", 1)
        value = budget_value(run, mode)
        key = (run.get("complex"), run.get("seed"), value, run.get("repeat"), run.get("strategy"))
        require(key in expected and key not in actual, run_id + ": duplicate or unexpected planned run")
        actual.add(key)
        name, seed, _, repeat, arm = key
        integer(seed, run_id + ".seed")
        integer(repeat, run_id + ".repeat")
        prefix, suffix = f"{name}-{seed}-", f"-{repeat}-{arm}"
        require(run_id.startswith(prefix) and run_id.endswith(suffix), run_id + ": inconsistent run identity")
        middle = run_id[len(prefix):-len(suffix)]
        if mode == "evaluations":
            require(middle == str(cap) and run.get("time_budget_ms") is None, run_id + ": invalid evaluation-budget identity")
        else:
            require(cap == p["time_evaluation_cap"] and middle.startswith("time") and middle.endswith("ms"),
                    run_id + ": invalid deadline identity or cap")
            try:
                close(float(middle[4:-2]), value, run_id + ".identity_deadline")
            except ValueError as error:
                raise ValidationError(run_id + ": invalid deadline in run_id") from error
        order = integer(run.get("execution_order"), run_id + ".execution_order")
        expected_arm = arms[(seeds.index(seed) + budgets.index(value) + repeat + order) % len(arms)]
        require(order < len(arms) and expected_arm == arm, run_id + ": arm rotation does not match protocol")
        require(run.get("status") in STATUSES, run_id + ": missing terminal status")
        cohort = cohorts[name, seed]
        require(run.get("cohort_sha256") == cohort["cohort_sha256"], run_id + ": cohort mismatch")
        observed = integer(run.get("initial_starts_observed"), run_id + ".initial_starts_observed")
        require(observed <= p["starts"], run_id + ": too many initial starts")
        observed_hash = cohort_digest(fixtures[name]["input_sha256"], cohort["raw_starts"][:observed])
        require(run.get("observed_initial_sha256") == observed_hash, run_id + ": observed starts are not the shared cohort prefix")
        require(boolean(run.get("initial_starts_match"), run_id + ".initial_starts_match") == (observed == p["starts"]),
                run_id + ": incorrect full-cohort match flag")
        require(observed == p["starts"] or run["status"] not in COMPLETE_STATUSES,
                run_id + ": successful search did not observe the common initial cohort")
        for field in COUNT_FIELDS:
            integer(run.get(field), run_id + "." + field)
        calls = run["measured_joint_evaluations"]
        require(calls <= cap and run["unused_evaluation_cap"] == cap - calls, run_id + ": hard evaluation cap violated")
        validate_proposals(run, fixtures[name]['active_torsions'])
        if E4_ANNEAL in arms and arm in (E4_ANNEAL, MULTI_EPOCH_ARMS[1]):
            validate_epoch_pair(run)
        if arm in BANK_ARMS and (arm in COOPERATIVE_ARMS or "resolved_native_policy" in run):
            require(run.get("resolved_native_policy") == arm, run_id + ": inconsistent bank policy identity")
        if arm in BANK_ARMS and run["status"] == "search_error" and run.get("controller_joint_evaluations") is None:
            validate_factorial_failure_work(run)
        require(run["measured_energy_only_evaluations"] == run["unknown_evaluation_work"] == 0,
                run_id + ": unaccounted or incompatible evaluation work")
        require(run["backend_evaluation_errors"] <= calls and run["measured_calls_in_failed_solves"] <= calls,
                run_id + ": failure accounting exceeds actual calls")
        require(run["local_errors"] <= run["local_solves"], run_id + ": too many local errors")
        require(observed <= run["local_solves"], run_id + ": observed initial starts exceed local solves")
        require(isinstance(run.get("local_terminations"), dict), run_id + ": missing local terminations")
        for term_count in run["local_terminations"].values():
            integer(term_count, run_id + ".termination_count")
        require(sum(run["local_terminations"].values()) + run["local_errors"] == run["local_solves"],
                run_id + ": local solve outcomes are missing")
        for field in TIME_FIELDS + ("shared_fixture_setup_ms",):
            number(run.get(field), run_id + "." + field, 0)
        close(run["search_plus_selection_ms"], run["search_ms"] + run["common_selection_ms"], run_id + ".total_search_time")
        close(run["shared_fixture_setup_ms"], fixtures[name]["total_shared_setup_ms"], run_id + ".shared_setup")
        if mode == "search_time":
            prevented = integer(run.get("prevented_calls_at_deadline"), run_id + ".prevented_calls_at_deadline")
            guarded = boolean(run.get("deadline_guard_triggered"), run_id + ".deadline_guard_triggered")
            require(guarded == (prevented > 0), run_id + ": inconsistent deadline guard flag")
            initial_interrupted = boolean(run.get("initialization_interrupted_by_deadline"), run_id + ".initialization_interrupted_by_deadline")
            require(not initial_interrupted or (guarded and run["status"] not in COMPLETE_STATUSES),
                    run_id + ": interrupted initialization reported as complete")
            require(run["status"] != "initialization_deadline_exhausted" or initial_interrupted,
                    run_id + ": initialization deadline status lacks an interruption")
            close(run.get("deadline_overshoot_ms"), max(0.0, run["search_ms"] - value), run_id + ".overshoot")
            if guarded:
                number(run.get("first_deadline_guard_elapsed_ms"), run_id + ".first_deadline_guard_elapsed_ms", value)
                close(run.get("deadline_guard_to_search_return_ms"),
                      max(0.0, run["search_ms"] - run["first_deadline_guard_elapsed_ms"]),
                      run_id + ".guard_to_return")
            else:
                require(run.get("first_deadline_guard_elapsed_ms") is None
                        and run.get("deadline_guard_to_search_return_ms") is None,
                        run_id + ": guard time exists without a deadline guard")
            for field in ("initial_solves_with_backend_work", "initial_solves_completed", "initial_local_errors"):
                require(integer(run.get(field), run_id + "." + field) <= p["starts"], run_id + ": initial outcome count exceeds starts")
            require(run["initial_solves_completed"] + run["initial_local_errors"] == observed,
                    run_id + ": initial local outcomes are missing")
            require(run["initial_local_errors"] <= run["local_errors"], run_id + ": initial errors exceed all local errors")
            require(run["initial_solves_with_backend_work"] <= min(observed, calls), run_id + ": impossible initial work count")
            phase_ms = run.get("initial_local_phase_ms")
            if phase_ms is not None:
                number(phase_ms, run_id + ".initial_local_phase_ms", 0)
            require(observed < p["starts"] or phase_ms is not None, run_id + ": missing completed initial phase time")
            phase_complete = run["initial_solves_completed"] == p["starts"] and phase_ms is not None and phase_ms <= value
            require(boolean(run.get("initialization_completed_before_deadline"), run_id + ".initialization_completed_before_deadline") == phase_complete,
                    run_id + ": incorrect initial phase completion flag")
            interrupted_solves = integer(run.get("deadline_interrupted_local_solves"), run_id + ".deadline_interrupted_local_solves")
            require(interrupted_solves <= run["local_solves"], run_id + ": too many interrupted solves")
            expected_termination = ("search_time_deadline" if guarded else "evaluation_safety_cap" if calls >= cap
                                    else "time_elapsed_during_native_finalization" if run["search_ms"] >= value else "native_termination")
            require(run.get("budget_termination") == expected_termination, run_id + ": inconsistent budget termination")
        controller = run.get("controller_joint_evaluations")
        if controller is not None:
            integer(controller, run_id + ".controller_joint_evaluations")
            matches = controller == calls and run.get("controller_energy_only_evaluations") == 0
            require(boolean(run.get("controller_matches_measured"), run_id + ".controller_matches_measured") == matches,
                    run_id + ": controller agreement flag is wrong")
        else:
            require(run["status"] in {"search_error", "initialization_deadline_exhausted"}
                    and run.get("controller_matches_measured") is None,
                    run_id + ": controller accounting missing without an explicit error")
        for selection in SELECTIONS:
            validate_candidates(run, selection, candidates[run_id][selection], fixtures[name], p)
        require(run["common_output"]["returned_count"] <= run["common_pool_count"], run_id + ": output exceeds captured pool")
        if run["status"] in COMPLETE_STATUSES:
            require((run["status"] == "ok") == (run["common_output"]["returned_count"] > 0), run_id + ": incorrect output status")
        if steric_protocol or arm in BANK_ARMS:
            stage = run.get("reference_stage")
            label = run_id + ".reference_stage"
            require(isinstance(stage, dict), label + ": missing stage receipt")
            reserve = integer(stage.get("reference_evaluation_reserve"), label + ".reference_evaluation_reserve")
            promotion = integer(stage.get("reference_joint_evaluations"), label + ".reference_joint_evaluations")
            search = integer(stage.get("search_joint_evaluations"), label + ".search_joint_evaluations")
            require(reserve == cap * 15 // 100 and promotion <= reserve
                    and search <= cap - reserve and search + promotion == calls,
                    label + ": work exceeds reserved stage cap or disagrees with actual calls")
            for field in ("reference_local_stage_ms", "search_and_controller_ms", "repulsion_grid_setup_ms"):
                number(stage.get(field), label + "." + field, 0)
            close(stage["reference_local_stage_ms"] + stage["search_and_controller_ms"],
                  run["search_ms"], label + ".total_search_and_reference")
            close(stage["repulsion_grid_setup_ms"],
                  fixtures[name]["repulsion_grid_build_ms"] if arm in STERIC_ARMS + BANK_ARMS[2:] else 0,
                  label + ".grid_setup")
        if arm in BANK_ARMS:
            if controller is None:
                require(run.get("counter_accounting_status") == "factorial_failure_work_recorded"
                        and run.get("factorial_bank") is None,
                        run_id + ": inconsistent factorial failure receipt")
            else:
                validate_factorial_bank(run, bool(set(arms).intersection(RE_SWEEP)), fixtures[name]['active_torsions'])
                if run["status"] in COMPLETE_STATUSES:
                    require(run["controller_matches_measured"],
                            run_id + ": factorial controller disagrees with measured calls")
                    pair_key = (name, seed, value, repeat, checkpoint_group(run))
                    checkpoint = run["factorial_bank"]["checkpoint_evals"]
                    require(factorial_checkpoints.setdefault(pair_key, checkpoint) == checkpoint,
                            run_id + ": factorial bank and fresh arms disagree on checkpoint_evals")
        if replica_protocol:
            validate_reference_diagnostics(run, p)
            if arm in ALL_REPLICA_ARMS:
                validate_replica_diagnostics(run)
            else:
                require("replica_bh" not in run, run_id + ": unexpected replica diagnostics on a legacy arm")
        if p["schema"] == CHECKPOINT_SCHEMA:
            validate_reference_diagnostics(run, p)
            require(run["status"] not in COMPLETE_STATUSES or run["controller_matches_measured"],
                    run_id + ": checkpoint controller disagrees with independent evaluation count")
            validate_checkpoint(run)
        validate_pool(run, fixtures[name], p, candidates[run_id]['common'])
        units[name, seed, value, arm].append(run)
    require(actual == expected, f"missing planned runs: {len(expected - actual)} (present {len(actual)}/{len(expected)})")
    if p["schema"] == CHECKPOINT_SCHEMA and mode == "evaluations":
        # At fixed work, every variant follows identical trajectories up to the intervention.
        prefixes = {}
        for run in runs.values():
            if run["status"] not in COMPLETE_STATUSES:
                continue
            d = run["checkpoint_mc"]
            key = (run["complex"], run["seed"], run["evaluation_cap"], run["repeat"])
            prefix = tuple(d[k] for k in ("checkpoint_before_proposal", "joint_evaluations_at_checkpoint",
                                          "observer_candidates_at_checkpoint", "observer_prefix_sha256"))
            require(prefix == prefixes.setdefault(key, prefix), run["run_id"] + ": unmatched pre-checkpoint prefix")
    for key, repeats in units.items():
        repeats.sort(key=lambda r: r["repeat"])
        require(len(repeats) == p["repeats"], f"{key}: missing timing repetitions")
        if mode == "evaluations":
            signature = outcome_signature(repeats[0], candidates[repeats[0]["run_id"]])
            for repeated in repeats[1:]:
                require(outcome_signature(repeated, candidates[repeated["run_id"]]) == signature,
                        f"{key}: equal-evaluation repeat changed quality, coordinates or accounting")
    return {"protocol": p, "mode": mode, "budgets": budgets, "arms": arms, "fixtures": fixtures,
            "cohorts": cohorts, "runs": runs, "candidates": candidates, "units": units,
            "record_counts": dict(counts)}


def stats(values):
    values = list(values)
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def rate(values):
    values = list(values)
    return {"count": sum(values), "denominator": len(values),
            "rate": sum(values) / len(values) if values else None}


def quality_summary(observations, selection, audit):
    p, candidates = audit["protocol"], audit["candidates"]
    threshold = p["success_rmsd_angstrom"]
    flags = collections.defaultdict(list)
    returned = []
    metrics = {f"observed_{scope}_{rank}_rmsd_angstrom": []
               for scope in ("direct", "graph") for rank in ("top1", "topk")}
    metrics["observed_top1_objective_kcal_mol"] = []
    partial = 0
    for run in observations:
        cs = candidates[run["run_id"]][selection]
        completed = run["status"] in COMPLETE_STATUSES
        returned.append(len(cs))
        partial += bool(cs) and not completed
        flags["returned_any"].append(bool(cs))
        flags["top1_limited_geometry_valid"].append(bool(completed and cs and cs[0]["geometry_valid"]))
        for scope, field in (("direct", "direct_rmsd_angstrom"), ("graph", "retained_graph_rmsd_angstrom")):
            for rank, pool in (("top1", cs[:1]), ("topk", cs)):
                found = any(c[field] <= threshold for c in pool)
                valid_found = any(c[field] <= threshold and c["geometry_valid"] for c in pool)
                flags[f"{scope}_{rank}_success"].append(completed and found)
                flags[f"{scope}_{rank}_limited_valid_success"].append(completed and valid_found)
                flags[f"observed_{scope}_{rank}_success_including_partial"].append(found)
                if pool:
                    metrics[f"observed_{scope}_{rank}_rmsd_angstrom"].append(min(c[field] for c in pool))
        if cs:
            metrics["observed_top1_objective_kcal_mol"].append(cs[0]["search_objective_kcal_mol"])
    return {"quality_observations": len(observations), "partial_output_observations": partial,
            "returned_count": stats(returned), "success": {k: rate(v) for k, v in flags.items()},
            "metrics": {k: stats(v) for k, v in metrics.items()}}


LIMITATIONS = [
    "Equal-evaluation mode matches configured hard caps, not necessarily actual calls, wall time or achieved quality; actual usage is reported.",
    "Search-time mode matches search deadlines with a separate hard evaluation safety cap; boundary checks and native finalization can overshoot. Common output selection, metrics, setup and output I/O are outside that deadline.",
    "Timing repetitions in equal-evaluation mode are collapsed only after identical outcomes, poses and accounting are verified. Deadline repetitions may change outcomes and are repeated observations of the same complex/seed, not independent structures.",
    "All planned runs remain in success denominators. Search errors and initialization-deadline failures count as unsuccessful; observed partial candidates and their metrics are reported separately without hiding failures.",
    "RMSD is recomputed from serialized retained heavy-atom coordinates in the receptor frame without alignment. Input hashes and cohort hashes bind the declared prepared fixtures; this audit does not independently establish chemical correctness or external dataset provenance.",
    "Retained-graph permutations are audited as bijections and used as emitted; the artifact lacks a complete stereochemical graph proof. Direct RMSD is reported alongside graph RMSD, and truncated automorphism sets are disclosed.",
    "Limited geometry checks are the harness's retained-atom bond/overlap/box checks, not PoseBusters or complete chemical/stereochemical validation. This script checks their consistency, not all chemistry from first principles.",
    "Common selection uses every captured eligible local outcome; native selection preserves each policy's retention. These are untuned complete MC/LGA/CSA policies, not isolated proposal operators.",
    "Reported Vina scores have output-specific intramolecular references; cross-arm energy summaries use the search objective rather than treating reported-score offsets as identical.",
    "Prepared CPU grid/search measurements exclude raw preparation, process startup and output I/O. Shared-setup amortization is experiment-specific; standalone prepared time is an estimate, not end-to-end measured latency. No GPU conclusion follows.",
    "Small fixture and seed counts support descriptive pilot comparisons only; no optimizer promotion, general docking winner or independent timing-repeat confidence interval is inferred.",
]


def summarize_reference(runs):
    observations = [r["reference_diagnostics"] for r in runs]
    first = [d["first_new_best"] for d in observations if d["first_new_best"] is not None]
    return {
        "observations": len(observations),
        "unique_reference_basins": stats(d["unique_reference_basins"] for d in observations),
        "first_new_best_search_elapsed_ms": stats(d["search_elapsed_ms"] for d in first),
        "first_new_best_joint_evaluations": stats(d["joint_evaluations"] for d in first),
        "stagnation_ms": stats(d["stagnation_ms"] for d in observations if d["stagnation_ms"] is not None),
        "stagnation_joint_evaluations": stats(d["stagnation_joint_evaluations"] for d in observations
                                             if d["stagnation_joint_evaluations"] is not None),
        "post_search_diagnostics_ms": stats(d["post_search_diagnostics_ms"] for d in observations),
    }


def summarize_exchanges(exchanges):
    if not exchanges:
        return {"exchange_observations": 0}
    ladders = REPLICA_CONFIG["ladders"]
    slots = len(REPLICA_CONFIG["temperatures_kcal_mol"])
    summary = {
        "exchange_observations": len(exchanges),
        "skipped_pairs": {reason: sum(d["skipped_pairs"][reason] for d in exchanges) for reason in SKIP_REASONS},
        "walker_round_trips": [sum(d["walker_round_trips"][walker] for d in exchanges)
                               for walker in range(ladders * slots)],
    }
    for key in ("edge_attempts", "edge_accepts"):
        summary[key] = [[sum(d[key][ladder][edge] for d in exchanges) for edge in range(slots - 1)]
                        for ladder in range(ladders)]
    return summary


def summarize_replica(runs):
    observations = [r["replica_bh"] for r in runs]
    exchanges = collections.defaultdict(list)
    for diagnostic in observations:
        exchange = diagnostic["exchange"]
        exchanges[exchange["scope"]].append(exchange)
    summary = summarize_exchanges(exchanges["through_search_return"])
    summary.update(
        exchange_before_fatal_error=summarize_exchanges(exchanges["before_fatal_error"]),
        indeterminate_work_observations=sum(d["work"]["indeterminate"] for d in observations),
        inexact_work_observations=sum(not d["work"]["exact"] for d in observations),
        unresolved_evaluations=sum(d["work"]["unresolved_evaluations"] for d in observations),
    )
    return summary


def aggregate(audit):
    p, mode = audit["protocol"], audit["mode"]
    arms = audit["arms"]
    replica_protocol = p["schema"] in (REPLICA_SCHEMA, STERIC_SCHEMA)
    unit_records, groups = [], []
    for (name, seed, budget, arm), repeats in sorted(audit["units"].items()):
        observations = repeats[:1] if mode == "evaluations" else repeats
        unit_records.append({
            "complex": name, "seed": seed, "budget_value": budget, "strategy": arm,
            "run_ids": [r["run_id"] for r in repeats],
            "quality_observation_run_ids": [r["run_id"] for r in observations],
            "quality": {s: quality_summary(observations, s, audit) for s in SELECTIONS},
            "status_counts": dict(collections.Counter(r["status"] for r in observations)),
            "time_ms": {key: stats(r[key] for r in repeats) for key in TIME_FIELDS},
            "actual_joint_evaluations": stats(r["measured_joint_evaluations"] for r in repeats),
        })
        if replica_protocol:
            unit_records[-1]["reference_diagnostics"] = summarize_reference(repeats)
            if arm in ALL_REPLICA_ARMS:
                unit_records[-1]["replica_bh"] = summarize_replica(observations)
    for budget in audit["budgets"]:
        for arm in arms:
            units = [u for u in unit_records if u["budget_value"] == budget and u["strategy"] == arm]
            all_runs = [audit["runs"][rid] for u in units for rid in u["run_ids"]]
            observations = [audit["runs"][rid] for u in units for rid in u["quality_observation_run_ids"]]
            group = {
                "budget_mode": mode, "budget_value": budget, "strategy": arm,
                "evaluation_cap": all_runs[0]["evaluation_cap"],
                "time_budget_ms": budget if mode == "search_time" else None,
                "paired_seed_units": len(units), "structure_count": len(p["complexes"]),
                "measured_runs": len(all_runs), "quality_observations": len(observations),
                "quality": {s: quality_summary(observations, s, audit) for s in SELECTIONS},
                "time_ms_of_unit_medians": {key: stats(u["time_ms"][key]["median"] for u in units) for key in TIME_FIELDS},
                "actual_joint_evaluations": stats(r["measured_joint_evaluations"] for r in observations),
                "cap_utilization": stats(r["measured_joint_evaluations"] / r["evaluation_cap"] for r in observations),
                "status_counts_all_runs": dict(collections.Counter(r["status"] for r in all_runs)),
                "status_counts_quality_observations": dict(collections.Counter(r["status"] for r in observations)),
                "stop_reason_counts_all_runs": dict(collections.Counter(r.get("stop_reason", "search_error") for r in all_runs)),
                "counter_totals_quality_observations": {k: sum(r[k] for r in observations) for k in COUNT_FIELDS},
                "controller_counter_mismatches_all_runs": sum(r.get("controller_matches_measured") is False for r in all_runs),
                "controller_accounting_unavailable_all_runs": sum(r.get("controller_matches_measured") is None for r in all_runs),
                "incomplete_observed_initial_cohorts_all_runs": sum(not r["initial_starts_match"] for r in all_runs),
            }
            if replica_protocol:
                group["reference_diagnostics"] = summarize_reference(all_runs)
                if arm in ALL_REPLICA_ARMS:
                    group["replica_bh"] = summarize_replica(observations)
            if p["schema"] == CHECKPOINT_SCHEMA:
                receipts = [row["checkpoint_mc"] for row in observations]
                reached = [r for r in receipts if r["checkpoint_before_proposal"] is not None]
                group["checkpoint_mc"] = {
                    "quality_observations": len(receipts), "reached": len(reached),
                    "post_checkpoint_joint_evaluations": stats(r["joint_evaluations_after_checkpoint"] for r in reached),
                    "bank_installed": sum(r["bank_installed"] for r in receipts),
                    "fresh_installed": sum(r["fresh_installed"] for r in receipts),
                    "fresh_attempts": sum(r["fresh_attempts"] for r in receipts),
                    "skipped_slots": sum(r["skipped_slots"] for r in receipts),
                }
            if p["schema"] == STERIC_SCHEMA or arm in BANK_ARMS:
                group["reference_stage"] = {
                    key: stats(r["reference_stage"][key] for r in all_runs)
                    for key in ("search_joint_evaluations", "reference_joint_evaluations",
                                "reference_local_stage_ms", "search_and_controller_ms", "repulsion_grid_setup_ms")
                }
                if arm in COOP_RE:
                    group['reference_stage']['cross_joint_evaluations'] = stats(
                        r['factorial_bank']['cross_joint_evaluations'] for r in observations if 'factorial_bank' in r)
                if arm in BANK_ARMS:
                    group["reference_stage"]["qualified_promotions"] = sum(
                        r["factorial_bank"]["soft_promotions_qualified"] for r in observations if "factorial_bank" in r)
                if arm in STERIC_ARMS:
                    steric_receipts = [r["replica_bh"].get("steric", {}) for r in observations]
                    group["reference_stage"]["cross_joint_evaluations"] = stats(
                        r.get("cross_joint_evaluations", 0) for r in steric_receipts)
                    group["reference_stage"]["qualified_promotions"] = sum(
                        sum(r.get("promotion_accepts_by_slot", ())) for r in steric_receipts)
            if mode == "search_time":
                group["deadline"] = {
                    "overshoot_ms": stats(r["deadline_overshoot_ms"] for r in all_runs),
                    "guard_triggered_runs": sum(r["deadline_guard_triggered"] for r in all_runs),
                    "initialization_interrupted_runs": sum(r["initialization_interrupted_by_deadline"] for r in all_runs),
                    "evaluation_safety_cap_reached_runs": sum(r["measured_joint_evaluations"] == r["evaluation_cap"] for r in all_runs),
                    "initial_solves_with_backend_work": stats(r["initial_solves_with_backend_work"] for r in all_runs),
                    "initial_solves_completed": stats(r["initial_solves_completed"] for r in all_runs),
                    "interrupted_local_solves": sum(r["deadline_interrupted_local_solves"] for r in all_runs),
                    "budget_termination_counts": dict(collections.Counter(r["budget_termination"] for r in all_runs)),
                }
            groups.append(group)
    paired = []
    index = {(u["complex"], u["seed"], u["budget_value"], u["strategy"]): u for u in unit_records}
    references = [(arm, ARMS[0]) for arm in arms if arm != ARMS[0]] if ARMS[0] in arms else []
    for no_swap, swap in (REPLICA_ARMS, STERIC_ARMS, CSA_TRAJECTORY_ARMS, MULTI_EPOCH_ARMS):
        if no_swap in arms and swap in arms:
            references.append((swap, no_swap))
    if E4_ANNEAL in arms:
        references.append((E4_ANNEAL, MULTI_EPOCH_ARMS[1]))
    h0, h1, s0, s1 = FACTORIAL_ARMS
    references.extend((arm, COOPERATIVE) for arm in COOP_RE if arm in arms)
    references.extend((arm, ref) for arm,ref in zip(ISLANDS,ISLAND_CONTROLS) if arm in arms)
    if ISLANDS[5] in arms:
        references.append((ISLANDS[5],ISLANDS[3]))
    references.extend((arm, 'coop_re8') for arm in (*RE_SWEEP, STALLED_RE) if arm in arms)
    references.extend((arm, CROSSOVER_RE) for arm in CSA_VARIANTS if arm in arms)
    for arm_a, arm_b in ((h1, h0), (s1, s0), (s0, h0), (s1, h1), (COOPERATIVE, s1)):
        if arm_a in arms and arm_b in arms:
            references.append((arm_a, arm_b))
    if p["schema"] == CHECKPOINT_SCHEMA:
        # A is continuation, B random-only, C energy-only, D CSA-diverse.
        a, b, c, d = CHECKPOINT_ARMS
        references = [(x, y) for x, y in ((b, a), (c, b), (d, a), (d, b), (d, c)) if x in arms and y in arms]
    for budget in audit["budgets"]:
        contrasts = [[(index[c, s, budget, reference], index[c, s, budget, arm])
                      for c in p["complexes"] for s in p["seeds"]]
                     for arm, reference in references]
        effects = checkpoint_target_differences(contrasts) if p["schema"] == CHECKPOINT_SCHEMA else None
        for i, ((arm, reference), pairs) in enumerate(zip(references, contrasts)):
            ratios = [b["time_ms"]["search_plus_selection_ms"]["median"] / a["time_ms"]["search_plus_selection_ms"]["median"]
                      for a, b in pairs if a["time_ms"]["search_plus_selection_ms"]["median"] > 0]
            ratio_key = "search_plus_selection_time_ratio_to_mc" if reference == ARMS[0] else "search_plus_selection_time_ratio"
            paired.append({
                "budget_value": budget, "strategy": arm, "reference_strategy": reference,
                "paired_seed_units": len(pairs), ratio_key: stats(ratios),
                "common_graph_top1_success_rate_difference": statistics.mean(
                    b["quality"]["common"]["success"]["graph_top1_success"]["rate"]
                    - a["quality"]["common"]["success"]["graph_top1_success"]["rate"] for a, b in pairs),
                "pairs_with_any_noncomplete_quality_observation": sum(
                    any(status not in COMPLETE_STATUSES for u in (a, b) for status in u["status_counts"]) for a, b in pairs),
            })
            if (arm, reference) in ((h1, h0), (s1, s0), (COOPERATIVE, s1)):
                paired[-1]["pairs_without_verified_checkpoint_equality"] = paired[-1]["pairs_with_any_noncomplete_quality_observation"]
            if effects is not None:
                paired[-1]["target_paired_common_success"] = effects[i]
    limitations = LIMITATIONS
    if p["schema"] == CHECKPOINT_SCHEMA:
        limitations = [note for note in LIMITATIONS if not note.startswith("Common selection uses")]
        limitations.append(
            "All checkpoint arms share geometry-qualified hard output selection. The two-thirds rule is checked "
            "at batch boundaries. Compare the actual remaining work and number of installed restarts."
        )
    if replica_protocol:
        refinement_scope = (
            "The steric comparison reserves 15% of the joint-call cap for hard refinement on every arm. The optional time deadline covers both stages and can leave reserved work unused."
            if p["schema"] == STERIC_SCHEMA else
            "The replica arms are search-only and have no terminal hard-refinement reserve."
        )
        limitations = LIMITATIONS + [
            refinement_scope,
            "Basin counts use objective-ordered greedy clustering over the entire captured pool and depend on the retained-graph RMSD threshold. The audit checks count bounds against the saved common output.",
            "Reference diagnostics describe observed progress, including partial runs. Times and basin summaries include timing repeats. Exchange totals use the quality observations for each budget mode.",
            "Exchange counters collected before a fatal error remain available in a separate subtotal. The failed run remains in the quality denominator.",
        ]
    if set(arms).intersection(BANK_ARMS):
        limitations = [note for note in limitations if not note.startswith("Common selection uses")]
        limitations.append(
            "Factorial cells capture eligible hard minima from the four position-zero slots. Candidates from "
            "the other 12 slots require a qualified hard promotion from the 15% reserve or, in RE arms, "
            "subsequent hard search. Common selection clusters by retained-graph RMSD in objective order."
        )
        if COOPERATIVE in arms:
            limitations.append(
                "Steric cooperative v1 also promotes soft candidates before restarting. It can spend up to half "
                "the same reserve at the checkpoint. The paired S1 comparison measures quality at a fixed cap. "
                "v1 includes lineage bookkeeping; RE arms do not. Exchange calls debit exploration, not promotions."
            )
    return {
        "summary_schema": ("fd-search-policy-checkpoint-comparison-v1" if p["schema"] == CHECKPOINT_SCHEMA else
                           "fd-search-policy-comparison-v2" if replica_protocol else "fd-search-policy-comparison-v1"),
        "protocol": p,
        "validation": {"complete": True, "record_counts": audit["record_counts"],
                       "expected_runs": p["expected_runs"], "validated_runs": len(audit["runs"]),
                       "paired_seed_arm_units": len(unit_records), "candidate_rmsd_recomputed": True,
                       "equal_evaluation_repeat_outcomes_verified": mode == "evaluations",
                       "retained_graph_automorphisms_exact_by_complex": {
                           c: f["retained_graph_automorphisms_exact"] for c, f in audit["fixtures"].items()}},
        "quality_repeat_policy": "one verified deterministic outcome per complex/seed/budget/arm" if mode == "evaluations"
        else "all deadline repetitions retained; same complex/seed repetitions are dependent observations",
        "success_denominator_policy": "all planned quality observations; noncomplete terminal statuses count as failures",
        "groups": groups, "paired_comparisons": paired, "units": unit_records, "limitations": limitations,
    }


def format_rate(value):
    return f"{value['count']}/{value['denominator']} ({100 * value['rate']:.1f}%)"


def markdown(summary):
    p = summary["protocol"]
    mode = p.get("budget_mode", "evaluations")
    replica_protocol = p["schema"] in (REPLICA_SCHEMA, STERIC_SCHEMA)
    title = " / ".join(ARM_NAMES[arm] for arm in p["arms"]) if "arms" in p else "MC / LGA / CSA"
    lines = [f"# {title} CPU search comparison", "",
             f"Validated **{p['expected_runs']} / {p['expected_runs']} planned runs**, "
             f"{len(p['complexes'])} structures, {len(p['seeds'])} seeds, {p['repeats']} repetitions.", "",
             f"Source revision: {p['source_revision']}. Harness SHA-256: {p['harness_source_sha256']}.", "",
             f"Quality repetition policy: {summary['quality_repeat_policy']}.", "",
             "Time entries are medians across complex/seed units after taking each unit's median over repetitions. "
             "Success denominators include every planned quality observation; errors and incomplete initialization count as failures.", ""]
    budgets = list(dict.fromkeys(g["budget_value"] for g in summary["groups"]))
    for budget in budgets:
        label = f"{budget:g} joint-evaluation cap" if mode == "evaluations" else f"{budget:g} ms search deadline"
        lines += [f"## {label}", "", "### Common output policy", "",
                  "| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |",
                  "| --- | ---: | --- | --- | --- | ---: | ---: |"]
        selected = [g for g in summary["groups"] if g["budget_value"] == budget]
        for group in selected:
            q = group["quality"]["common"]["success"]
            times = group["time_ms_of_unit_medians"]
            lines.append(f"| {ARM_NAMES[group['strategy']]} | {group['paired_seed_units']} | "
                         f"{format_rate(q['direct_top1_success'])} / {format_rate(q['direct_topk_success'])} | "
                         f"{format_rate(q['graph_top1_success'])} / {format_rate(q['graph_topk_success'])} | "
                         f"{format_rate(q['graph_top1_limited_valid_success'])} / {format_rate(q['graph_topk_limited_valid_success'])} | "
                         f"{times['search_ms']['median']:.3f} / {times['search_plus_selection_ms']['median']:.3f} | "
                         f"{group['actual_joint_evaluations']['mean']:.1f} / {group['evaluation_cap']} |")
        lines += ["", "### Native output and failures", "",
                  "| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |",
                  "| --- | --- | --- | --- | ---: |"]
        for group in selected:
            q = group["quality"]["native"]["success"]
            counters = group["counter_totals_quality_observations"]
            statuses = ", ".join(f"{key}: {value}" for key, value in sorted(group["status_counts_all_runs"].items()))
            lines.append(f"| {ARM_NAMES[group['strategy']]} | {format_rate(q['graph_top1_success'])} / {format_rate(q['graph_topk_success'])} | "
                         f"{format_rate(q['graph_top1_limited_valid_success'])} / {format_rate(q['graph_topk_limited_valid_success'])} | "
                         f"{statuses} | {counters['local_errors']} / {counters['backend_evaluation_errors']} |")
        if mode == "search_time":
            lines += ["", "| Arm | Deadline overshoot median / max ms | Interrupted initialization | Safety cap reached |",
                      "| --- | ---: | ---: | ---: |"]
            for group in selected:
                d = group["deadline"]
                lines.append(f"| {ARM_NAMES[group['strategy']]} | {d['overshoot_ms']['median']:.3f} / {d['overshoot_ms']['max']:.3f} | "
                             f"{d['initialization_interrupted_runs']} | {d['evaluation_safety_cap_reached_runs']} |")
        if replica_protocol:
            lines += ["", "| Arm | Median distinct basins | First improvement runs | Median first improvement ms | Median stagnation calls | Exchange accepts / attempts through return | Round trips through return | Accepts / attempts before fatal errors |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for group in selected:
                d = group["reference_diagnostics"]
                first = d["first_new_best_search_elapsed_ms"]
                first_ms = f"{first['median']:.3f}" if first["n"] else "—"
                stagnation = d["stagnation_joint_evaluations"]["median"]
                exchange = group.get("replica_bh")
                pairs, trips, prior_pairs = "—", "—", "—"
                if exchange and exchange["exchange_observations"]:
                    pairs = f"{sum(map(sum, exchange['edge_accepts']))} / {sum(map(sum, exchange['edge_attempts']))}"
                    trips = str(sum(exchange["walker_round_trips"]))
                if exchange and (prior := exchange["exchange_before_fatal_error"])["exchange_observations"]:
                    prior_pairs = f"{sum(map(sum, prior['edge_accepts']))} / {sum(map(sum, prior['edge_attempts']))}"
                lines.append(f"| {ARM_NAMES[group['strategy']]} | {d['unique_reference_basins']['median']:g} | "
                             f"{first['n']}/{d['observations']} | {first_ms} | "
                             f"{stagnation if stagnation is not None else '—'} | {pairs} | {trips} | {prior_pairs} |")
        stage_groups = [group for group in selected if "reference_stage" in group]
        if stage_groups:
            lines += ["", "| Arm | Mean search calls | Mean cross calls | Mean reference calls | Qualified soft promotions | Median search/controller ms | Median reference stage ms |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for group in stage_groups:
                d = group["reference_stage"]
                cross = d.get("cross_joint_evaluations", {}).get("mean", 0)
                lines.append(f"| {ARM_NAMES[group['strategy']]} | {d['search_joint_evaluations']['mean']:.1f} | "
                             f"{cross:.1f} | {d['reference_joint_evaluations']['mean']:.1f} | "
                             f"{d.get('qualified_promotions', 0)} | {d['search_and_controller_ms']['median']:.3f} | "
                             f"{d['reference_local_stage_ms']['median']:.3f} |")
        if p["schema"] == CHECKPOINT_SCHEMA:
            lines += ["", "| Arm | Reached checkpoint | Parents installed | Fresh installed / attempted | Median calls after checkpoint |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            for group in selected:
                d = group["checkpoint_mc"]
                work = d["post_checkpoint_joint_evaluations"]["median"]
                lines.append(f"| {ARM_NAMES[group['strategy']]} | {d['reached']}/{d['quality_observations']} | "
                             f"{d['bank_installed']} | {d['fresh_installed']}/{d['fresh_attempts']} | "
                             f"{work if work is not None else '—'} |")
            lines += ["", "| Paired comparison | Targets | Direct Top-1 difference (95% target bootstrap) | Direct Top-9 difference |",
                      "| --- | ---: | ---: | ---: |"]
            for contrast in summary["paired_comparisons"]:
                if contrast["budget_value"] != budget:
                    continue
                effects = contrast["target_paired_common_success"]
                def effect(metric):
                    item = effects[metric]
                    estimate = 100 * item["mean"]
                    ci = item["ci95"]
                    return f"{estimate:+.2f} pp" if ci is None else f"{estimate:+.2f} pp [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]"
                lines.append(f"| {ARM_NAMES[contrast['strategy']]} − {ARM_NAMES[contrast['reference_strategy']]} | "
                             f"{len(effects['direct_top1_success']['by_target'])} | "
                             f"{effect('direct_top1_success')} | {effect('direct_topk_success')} |")
        for contrast in summary["paired_comparisons"]:
            if contrast["budget_value"] == budget and contrast.get("pairs_without_verified_checkpoint_equality"):
                lines += ["", f"{ARM_NAMES[contrast['strategy']]} versus {ARM_NAMES[contrast['reference_strategy']]} "
                          f"has {contrast['pairs_without_verified_checkpoint_equality']} incomplete pairs without "
                          "verified checkpoint equality. They remain in the success denominators."]
        lines.append("")
    lines += ["## Interpretation limits", ""] + [f"- {note}" for note in summary["limitations"]]
    return "\n".join(lines) + "\n"


def write_new_outputs(outputs):
    require(len({path.resolve() for path, _ in outputs}) == len(outputs), "output paths must be different")
    opened = []
    try:
        for path, text in outputs:
            stream = path.open("x", encoding="utf-8", newline="\n")
            opened.append((path, stream, text))
        for _, stream, text in opened:
            stream.write(text)
            stream.flush()
    except BaseException:
        for path, stream, _ in opened:
            stream.close()
            path.unlink()
        raise
    finally:
        for _, stream, _ in opened:
            stream.close()


def self_test():
    """Exercise missing/duplicate/failure denominators using a small synthetic log."""
    class AcceptanceTests(unittest.TestCase):
        def setUp(self):
            # A zero-candidate search error is a valid observation, never dropped.
            p = {"record": "protocol", "schema": SCHEMA, "source_revision": "synthetic-test",
                 "harness_source_sha256": "0" * 64, "complexes": ["tiny"], "seeds": [42],
                 "evaluation_caps": [64], "starts": 1, "local_evaluations": 1,
                 "local_max_iterations": 1, "repeats": 2, "top_k": 9, "grid_threads": 1,
                 "max_init_retries": 0, "success_rmsd_angstrom": 2, "expected_runs": 6}
            point = [[0.0, 0.0, 0.0]]
            f = {"record": "fixture", "complex": "tiny", "atom_count": 1, "heavy_atom_count": 1,
                 "active_torsions": 0, "input_sha256": {k: "0" * 64 for k in sorted(REQUIRED_INPUTS)},
                 "heavy_atom_indices": [0], "atom_serials": [1], "reference_heavy_coords_angstrom": point,
                 "prepared_atom_coords_angstrom": point, "graph_automorphisms": [[0]], "graph_automorphism_count": 1,
                 "retained_graph_automorphisms_exact": True, "load_graph_and_reference_ms": 1,
                 "grid_build_ms": 1, "total_shared_setup_ms": 2}
            starts = [{"slot": 0, "pose": {"translation_angstrom": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0],
                                          "torsions_rad": []}, "atom_coords_angstrom": point}]
            c = {"record": "cohort", "complex": "tiny", "seed": 42, "raw_starts": starts,
                 "cohort_sha256": cohort_digest(f["input_sha256"], starts)}
            q = {"returned_count": 0, "geometry_valid_count": 0}
            q.update({k: None for k in ("top1_objective_kcal_mol", "top1_reported_vina_score_kcal_mol",
                                       "top1_direct_rmsd_angstrom", "top1_retained_graph_rmsd_angstrom",
                                       "topk_best_direct_rmsd_angstrom", "topk_best_retained_graph_rmsd_angstrom")})
            q.update({k: False for k in ("top1_success_2a", "topk_success_2a", "top1_geometry_valid",
                                        "top1_valid_success_2a", "topk_valid_success_2a")})
            self.rows = [p, f, c]
            for repeat in range(2):
                for order in range(3):
                    arm = ARMS[(repeat + order) % 3]
                    r = {"record": "run", "run_id": f"tiny-42-64-{repeat}-{arm}", "complex": "tiny", "seed": 42,
                         "repeat": repeat, "execution_order": order, "strategy": arm, "evaluation_cap": 64,
                         "cohort_sha256": c["cohort_sha256"], "observed_initial_sha256": c["cohort_sha256"],
                         "initial_starts_observed": 1, "initial_starts_match": True, "status": "search_error",
                         "error": "synthetic backend failure", "controller_joint_evaluations": None,
                         "controller_matches_measured": None, "local_terminations": {}, "shared_fixture_setup_ms": 2,
                         "common_output": copy.deepcopy(q), "native_output": copy.deepcopy(q)}
                    r.update({k: 0 for k in COUNT_FIELDS})
                    r.update(measured_joint_evaluations=1, unused_evaluation_cap=63, backend_evaluation_errors=1,
                             local_solves=1, local_errors=1, measured_calls_in_failed_solves=1)
                    r.update({k: 1.0 for k in TIME_FIELDS})
                    r["search_plus_selection_ms"] = 2.0
                    self.rows.append(r)
            self.rows.append({"record": "completion", "completed": True})

        def factorial_panel(self, arms=FACTORIAL_ARMS):
            p, fixture, cohort = copy.deepcopy(self.rows[:3])
            p.update(arms=list(arms), starts=16, repeats=1, expected_runs=len(arms))
            fixture.update(repulsion_grid_build_ms=1, repulsion_grid_bytes=64)
            cohort["raw_starts"] = [dict(cohort["raw_starts"][0], slot=i) for i in range(16)]
            cohort["cohort_sha256"] = cohort_digest(fixture["input_sha256"], cohort["raw_starts"])
            records = [p, fixture, cohort]
            for i, arm in enumerate(arms):
                run = copy.deepcopy(self.rows[3])
                run.update(strategy=arm, execution_order=i, run_id=f"tiny-42-64-0-{arm}",
                           initial_starts_observed=16, local_solves=16, local_errors=0,
                           local_terminations={"completed": 16}, status="no_common_candidate", error=None,
                           cohort_sha256=cohort["cohort_sha256"], observed_initial_sha256=cohort["cohort_sha256"],
                           measured_joint_evaluations=24, unused_evaluation_cap=40,
                           measured_calls_in_failed_solves=0, backend_evaluation_errors=0,
                           controller_joint_evaluations=24, controller_energy_only_evaluations=0,
                           controller_matches_measured=True)
                run["reference_stage"] = dict(reference_evaluation_reserve=9, reference_joint_evaluations=4,
                                              search_joint_evaluations=20, reference_local_stage_ms=0.25,
                                              search_and_controller_ms=0.75, repulsion_grid_setup_ms=int(arm in BANK_ARMS[2:]))
                run["factorial_bank"] = dict(cell=arm, checkpoint_evals=17, bank_size_at_checkpoint=2,
                                             bank_restarts_applied=0, bank_underfill=0, fresh_restarts_applied=0,
                                             soft_promotions_attempted=0, soft_promotions_qualified=0,
                                             exchange_attempts=0, exchange_accepts=0, promotion_budget=9,
                                             search_joint_evaluations=20, promotion_joint_evaluations=4)
                if arm in (FRAGMENT_RE,HEAVY_FRAGMENT_RE,PARTIAL_RE):
                    run['factorial_bank'].update(crossover_attempted=0, crossover_installed=0,
                                                 crossover_evaluations=0, fragment_mask='0'*16)
                if arm == RESTART_RE:
                    run['factorial_bank']['restart_skips'] = 1
                if arm in (CROSSOVER_RE, RESTART_RE):
                    run['factorial_bank'].update(crossover_attempted=1, crossover_installed=1,
                                                 crossover_evaluations=2, fresh_restarts_applied=1)
                if arm==FEEDBACK_RE:
                    run['factorial_bank']['feedback_sweeps']=[0,1,0]
                if arm in (STALLED_RE,ISLANDS[2]):
                    run['factorial_bank']['progress_skips'] = 0
                if arm in COOP_RE:
                    run['factorial_bank'].update(lambdas=RE_LADDERS.get(arm, STERIC_CONFIG['lambdas']),
                                                 temperature_energy=RE_TEMPERATURES.get(arm, 1.2),
                                                 exchange_interval=COOP_RE[arm], exchange_attempts=1,
                                                 exchange_accepts=1, cross_joint_evaluations=2, cross_invalid_outcomes=0)
                if arm in ISLANDS:
                    run['factorial_bank']['island_second_rank']=0
                if arm==ISLANDS[6]:
                    run['factorial_bank']['hard_suffix']=[2,2,1,1]
                if arm in (*COOPERATIVE_ARMS,*EARLY_ISLANDS):
                    run["resolved_native_policy"] = arm
                    run["factorial_bank"].update(checkpoint_promotion_joint_evaluations=2,
                                                 checkpoint_promotions_attempted=1,
                                                 checkpoint_promotions_qualified=0, hard_archive_entries=0,
                                                 soft_promotions_attempted=2)
                records.append(run)
            return records + [self.rows[-1]]

        def test_elite_frames_bind_digest_and_recipient_slots(self):
            rows = self.factorial_panel()
            rows[0].update(prepared_ladders=2, pool_schema='fd-hard-pool-v1',elite_frames_sha256='a'*64,
                           backend='single_thread_cpu_fp64_vina_grid')
            rows[2].update(elite_frames_sha256='a'*64,elite_slots=[0,4],
                           rng='uniform; reset first 2 complete four-slot ladders to zero torsion offsets')
            for r in rows[3:-1]:
                r.update(hard_pool=[],post_search_direct_calls=0,pool_direct_and_serialization_ms=0)
            validate_records(rows)
            for update in (dict(elite_frames_sha256='b'*64),dict(elite_slots=[0,0]),
                           dict(elite_slots=[False]),dict(elite_slots=[8])):
                bad = copy.deepcopy(rows)
                bad[2].update(update)
                with self.assertRaisesRegex(ValidationError,'elite frame receipt'):
                    validate_records(bad)

        def test_island_controls_forbid_fresh_and_excess_restarts(self):
            arms=(FACTORIAL_ARMS[3],*ISLANDS)
            validate_records(self.factorial_panel(arms))
            for field in ['fresh_restarts_applied','progress_skips']:
                rows=self.factorial_panel(arms)
                row = next(r for r in rows if r.get('strategy')==ISLANDS[2])
                row['factorial_bank'][field]=3
                with self.assertRaisesRegex(ValueError,'island'):
                    validate_records(rows)

        def test_adaptive_quota_is_conserved_and_nonadaptive_arms_reject_it(self):
            arms=(FACTORIAL_ARMS[3],*ISLANDS[:2],ISLANDS[6])
            for arm,quotas in [(ISLANDS[6],[2,2,2,1]),(ISLANDS[6],[2,2,1,True]),
                               (ISLANDS[0],[2,2,1,1]),(ISLANDS[6],None)]:
                rows=self.factorial_panel(arms)
                row=next(r for r in rows if r.get('strategy')==arm)
                row['factorial_bank']['hard_suffix']=quotas
                with self.assertRaisesRegex(ValueError,'suffix|quota redistribution'):
                    validate_records(rows)

        def test_proposal_receipt_enforces_layout_policy_and_work(self):
            legacy = dict.fromkeys(LEGACY_PROPOSALS.values(),0)
            legacy['adjacent_pairs']=2
            row = dict(strategy='mc-parent-pair-v1',resolved_native_policy='mc-parent-pair-v1',
                       status='ok',proposal_work=legacy,proposals_attempted=2)
            validate_proposals(row,2)
            for change,n in [({},1),({'proposals_attempted':1},2),({'proposal_work':None},2),
                             ({'proposal_work':dict(legacy,scaled_torsions=1)},2),
                             ({'proposal_work':dict(legacy,adaptive_shortened_solves=1)},2)]:
                with self.assertRaises(ValueError):
                    validate_proposals(dict(row,**change),n)

            adaptive = dict.fromkeys(PROPOSALS.values(),0)
            adaptive['adaptive_shortened_solves']=2
            arow = dict(strategy=ADAPTIVE_BFGS,resolved_native_policy=ADAPTIVE_BFGS,
                        status='ok',proposal_work=adaptive,proposals_attempted=2)
            validate_proposals(arow,0)
            for change in [{'proposals_attempted':1},{'proposal_work':None},
                           {'proposal_work':dict.fromkeys(LEGACY_PROPOSALS.values(),0)},
                           {'proposal_work':dict(adaptive,shortened_solves=1)}]:
                with self.assertRaises(ValueError):
                    validate_proposals(dict(arow,**change),2)

        def test_annealing_schedule_and_skipped_boundaries(self):
            d = dict(config_num_epochs=4,scheduled_cutoffs_angstrom=[3.,2.5,2.],triggered_epochs=2,
                     checkpoint_indices=[1,3],checkpoint_evaluations=[26,80],total_bank_installed=4,
                     total_fresh_attempts=3,total_fresh_installed=2,final_bank_size=16)
            r = dict(run_id='e4',strategy=E4_ANNEAL,evaluation_cap=100,measured_joint_evaluations=92,multi_epoch_mc=d)
            validate_epoch_pair(r)
            for k,v in [('scheduled_cutoffs_angstrom',[2.,2.,2.]),('checkpoint_indices',[1,2]),
                        ('checkpoint_evaluations',[20,80]),('total_bank_installed',5)]:
                with self.assertRaises(ValueError):
                    validate_epoch_pair(dict(r,multi_epoch_mc={**d,k:v}))

        def test_csa_variations_require_receipts_and_whole_control(self):
            arms = (FACTORIAL_ARMS[3], COOPERATIVE, 'coop_re8')
            for arm,key,value in [(FRAGMENT_RE,'fragment_mask','0'*15+'1'),
                                  (HEAVY_FRAGMENT_RE,'fragment_mask','0'*15+'1'),
                                  (PARTIAL_RE,'fragment_mask','0'*15+'1'), (RESTART_RE,'restart_skips',4)]:
                with self.assertRaisesRegex(ValueError, 'whole-vector'):
                    validate_records(self.factorial_panel((*arms,arm)))
                records = self.factorial_panel((*arms,CROSSOVER_RE,arm))
                records[-2]['factorial_bank'][key] = value
                with self.assertRaisesRegex(ValueError, 'fragment mask|restart skips'):
                    validate_records(records)

        def test_feedback_requires_initial_interval_and_bounded_counts(self):
            arms=(FACTORIAL_ARMS[3],COOPERATIVE,'coop_re8',FEEDBACK_RE)
            validate_records(self.factorial_panel(arms))
            for gaps in ([1,0,0],[1,1,1],[0,True,0],[0,0,0],None):
                rows=self.factorial_panel(arms)
                row=next(x for x in rows if x.get('strategy')==FEEDBACK_RE)
                row['factorial_bank']['feedback_sweeps']=gaps
                with self.assertRaisesRegex(ValueError,'feedback'):
                    validate_records(rows)

        def test_crossover_is_charged_inside_suffix_only(self):
            arms = (FACTORIAL_ARMS[3], COOPERATIVE, 'coop_re8', CROSSOVER_RE)
            for k, value in [('crossover_evaluations', 4), ('bank_size_at_checkpoint', 1),
                             ('crossover_attempted', 0), ('crossover_installed', 2)]:
                records = self.factorial_panel(arms)
                records[-2]['factorial_bank'][k] = value
                with self.assertRaisesRegex(ValueError, 'crossover'):
                    validate_records(records)

        def test_exchange_requires_control_and_two_charged_calls(self):
            with self.assertRaisesRegex(ValueError, 'v1 control'):
                validate_records(self.factorial_panel((FACTORIAL_ARMS[3], 'coop_re8')))
            with self.assertRaisesRegex(ValueError, 'fixed RE/8 control'):
                validate_records(self.factorial_panel((FACTORIAL_ARMS[3], COOPERATIVE, STALLED_RE)))
            records = self.factorial_panel((FACTORIAL_ARMS[3], *COOPERATIVE_ARMS))
            validate_records(records)
            bad_gate = copy.deepcopy(records)
            gate = next(r for r in bad_gate if r.get('strategy') == STALLED_RE)
            del gate['factorial_bank']['progress_skips']
            with self.assertRaisesRegex(ValueError, 'progress_skips'):
                validate_records(bad_gate)
            for key, bad in [('exchange_interval', 16), ('cross_joint_evaluations', 1),
                             ('cross_invalid_outcomes', 1), ('exchange_accepts', 2)]:
                broken = copy.deepcopy(records)
                broken[-2]['factorial_bank'][key] = bad
                with self.assertRaisesRegex(ValueError, 'exchange counts'):
                    validate_records(broken)

        def test_partial_ladder_requires_matching_unused_suffix_quota(self):
            r = dict(strategy='coop_re8_nonlinear', evaluation_cap=32768, run_id='partial',
                     initial_slots_failed=1, initial_slots_initialized=15, initial_attempts=16,
                     factorial_bank=dict(promotion_budget=4915, checkpoint_evals=17419,
                                         search_joint_evaluations=26131))
            self.assertEqual(checkpoint_group(r), tuple(RE_LADDERS[r['strategy']]))
            r['factorial_bank']['checkpoint_evals'] += 2
            with self.assertRaisesRegex(ValueError, 'unused quota'):
                checkpoint_group(r)
            r.update(initial_slots_initialized=16, initial_slots_failed=0)
            self.assertIs(checkpoint_group(r), True)

        def test_sweep_binds_actual_ladders_temperature_and_control(self):
            arms = (FACTORIAL_ARMS[3], COOPERATIVE, 'coop_re8', 'coop_re8_strong', 'coop_re8_hot')
            with self.assertRaisesRegex(ValueError, 'fixed RE/8 control'):
                validate_records(self.factorial_panel((*arms[:2], arms[-1])))
            for i, key, value in [(-2, 'temperature_energy', 1.2), (-3, 'lambdas', [1., .8, .6, .4]),
                                  (-4, 'lambdas', [True, .8, .6, .4])]:
                records = self.factorial_panel(arms)
                records[i]['factorial_bank'][key] = value
                with self.assertRaisesRegex(ValueError, 'exchange conditions'):
                    validate_records(records)

        def test_mixed_factorial_protocol_rejected(self):
            for schema, companion in ((SCHEMA, ARMS[0]), (SCHEMA, MULTI_EPOCH_ARMS[0]),
                                      (REPLICA_SCHEMA, REPLICA_ARMS[0]), (STERIC_SCHEMA, STERIC_ARMS[0])):
                records = self.factorial_panel()
                records[0].update(schema=schema, arms=[FACTORIAL_ARMS[0], companion])
                with self.subTest(schema=schema, companion=companion):
                    with self.assertRaisesRegex(ValueError, "factorial arms require a standalone panel"):
                        validate_records(records)

        def test_factorial_generated_report(self):
            summary = aggregate(validate_records(self.factorial_panel()))
            report = markdown(summary)
            self.assertEqual(len(summary["paired_comparisons"]), 4)
            self.assertIn("the 15% reserve", report)
            self.assertIn("other 12 slots", report)
            self.assertNotIn("Common selection uses every", report)
            self.assertNotIn("complete MC/LGA/CSA", report)

        def test_factorial_receipt_and_matched_checkpoint_required(self):
            for row, section, field, bad in (
                (3, "factorial_bank", "promotion_budget", 12),
                (3, "factorial_bank", "promotion_joint_evaluations", 10),
                (3, "factorial_bank", "search_joint_evaluations", 19),
                (3, "factorial_bank", "bank_underfill", True),
                (3, "factorial_bank", "bank_restarts_applied", 1),
                (4, "factorial_bank", "checkpoint_evals", 18),
                (6, "factorial_bank", "checkpoint_evals", 18),
                (3, "reference_stage", "reference_evaluation_reserve", 8),
                (3, "reference_stage", "search_joint_evaluations", 19),
            ):
                records = self.factorial_panel()
                records[row][section][field] = bad
                with self.subTest(row=row, field=field), self.assertRaises(ValidationError):
                    validate_records(records)
            for field in ("reference_stage", "factorial_bank"):
                records = self.factorial_panel()
                del records[3][field]
                with self.subTest(field=field), self.assertRaises(ValidationError):
                    validate_records(records)
            records = self.factorial_panel()
            records[0]["starts"] = 15
            with self.assertRaisesRegex(ValidationError, "16 starts"):
                validate_records(records)

        def test_cooperative_checkpoint_comparison(self):
            with self.assertRaisesRegex(ValidationError, "S1 control"):
                validate_records(self.factorial_panel((COOPERATIVE,)))
            records = self.factorial_panel((*FACTORIAL_ARMS, COOPERATIVE))
            summary = aggregate(validate_records(records))
            self.assertEqual(len(summary["paired_comparisons"]), 5)
            pair = summary["paired_comparisons"][-1]
            self.assertEqual((pair["strategy"], pair["reference_strategy"]), (COOPERATIVE, FACTORIAL_ARMS[3]))
            self.assertEqual(pair["pairs_without_verified_checkpoint_equality"], 0)
            self.assertIn("Steric cooperative v1", markdown(summary))
            for key, value in (("checkpoint_evals", 16), ("cell", FACTORIAL_ARMS[3]),
                               ("checkpoint_promotions_attempted", True), ("checkpoint_promotions_attempted", 2),
                               ("checkpoint_promotions_qualified", 1), ("hard_archive_entries", 1),
                               ("checkpoint_promotion_joint_evaluations", 5)):
                bad = copy.deepcopy(records)
                bad[-2]["factorial_bank"][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValidationError):
                    validate_records(bad)
            records[-2]["resolved_native_policy"] = FACTORIAL_ARMS[3]
            with self.assertRaisesRegex(ValidationError, "policy identity"):
                validate_records(records)

        def test_factorial_failure_retains_checkpoint_gap(self):
            records = self.factorial_panel()
            run = records[3]
            del run["factorial_bank"]
            run.update(status="search_error", error="failed after counted calls",
                       controller_joint_evaluations=None, controller_matches_measured=None,
                       counter_accounting_status="factorial_failure_work_recorded",
                       factorial_failure_work=dict(known_joint_evaluations=24, known_energy_only_evaluations=0,
                                                   known_other_evaluations=0, unresolved_evaluations=0, indeterminate=False))
            summary = aggregate(validate_records(records))
            contrast = summary["paired_comparisons"][0]
            self.assertEqual(contrast["paired_seed_units"], 1)
            self.assertEqual(contrast["pairs_without_verified_checkpoint_equality"], 1)
            self.assertIn("without verified checkpoint equality", markdown(summary))

        def test_factorial_uncertain_failure_blocks_equal_work(self):
            work = dict(known_joint_evaluations=5, known_energy_only_evaluations=0,
                        known_other_evaluations=0, unresolved_evaluations=0, indeterminate=False)
            row = dict(run_id="test", factorial_failure_work=work,
                       measured_joint_evaluations=5, unknown_evaluation_work=0)
            validate_factorial_failure_work(row)
            for unresolved in (0, 3):
                with self.assertRaisesRegex(ValueError, "equal-work comparison requires"):
                    validate_factorial_failure_work(dict(row, unknown_evaluation_work=unresolved,
                        factorial_failure_work=dict(work, unresolved_evaluations=unresolved, indeterminate=True)))

        def test_checkpoint_work_and_parent_audit(self):
            receipt = dict(checkpoint_before_proposal=5, joint_evaluations_at_checkpoint=70,
                           measured_joint_evaluations_at_checkpoint=70, elapsed_ms_at_checkpoint=1,
                           joint_evaluations_after_checkpoint=29, observer_candidates_at_checkpoint=17,
                           observer_prefix_sha256="a" * 64, eligible_candidates=17, bank_size=12,
                           parent_ids=[2, 3], bank_installed=2, fresh_attempts=2, fresh_installed=1, skipped_slots=0,
                           known_joint_evaluations=99, known_energy_only_evaluations=0, known_other_evaluations=0,
                           unresolved_evaluations=0, indeterminate=False)
            row = dict(run_id="test", status="ok", strategy=CHECKPOINT_ARMS[3], checkpoint_mc=receipt, evaluation_cap=100,
                       budget_mode="evaluations", measured_joint_evaluations=99, search_ms=2, common_pool_count=20)
            validate_checkpoint(row)
            for key, bad in (("measured_joint_evaluations_at_checkpoint", 69), ("parent_ids", [2, 2]),
                             ("bank_size", 17), ("joint_evaluations_after_checkpoint", 30)):
                with self.subTest(key=key), self.assertRaises(ValidationError):
                    validate_checkpoint(dict(row, checkpoint_mc=dict(receipt, **{key: bad})))

        def test_checkpoint_target_is_unit_of_inference(self):
            def observation(target, success):
                rates = {m: {"rate": success} for m in ("direct_top1_success", "direct_topk_success",
                                                        "graph_top1_success", "graph_topk_success")}
                return {"complex": target, "quality": {"common": {"success": rates}}}
            win = observation("x", 0), observation("x", 1)
            loss = observation("y", 1), observation("y", 0)
            metric = checkpoint_target_differences([[win, win, loss]])[0]["direct_top1_success"]
            self.assertEqual(metric["by_target"], {"x": 1, "y": -1})
            self.assertEqual(metric["mean"], 0)
            self.assertEqual(metric["ci95"], [-1, 1])
            self.assertIsNone(checkpoint_target_differences([[win]])[0]["direct_top1_success"]["ci95"])

        def test_shared_bootstrap_matches_seeded_scalar_draws(self):
            rng = random.Random(71)
            metrics = ("direct_top1_success", "direct_topk_success", "graph_top1_success", "graph_topk_success")
            def observation(target):
                success = {metric: {"rate": rng.randrange(4) / 3} for metric in metrics}
                return {"complex": target, "quality": {"common": {"success": success}}}
            # Vary seed counts and target order, and make the two contrasts distinct.
            contrasts = [[(observation(target), observation(target))
                          for target in (3, 0, 6, 2, 5, 4, 1) for _ in range(1 + target % 3)]
                         for _ in range(2)]
            for pairs, result in zip(contrasts, checkpoint_target_differences(contrasts)):
                for metric in metrics:
                    differences = collections.defaultdict(list)
                    for a, b in pairs:
                        differences[a["complex"]].append(b["quality"]["common"]["success"][metric]["rate"]
                                                        - a["quality"]["common"]["success"][metric]["rate"])
                    means = {key: statistics.mean(differences[key]) for key in sorted(differences)}
                    values = list(means.values())
                    draws = random.Random(42)
                    samples = sorted(sum(draws.choices(values, k=len(values))) / len(values)
                                     for _ in range(10000))
                    self.assertEqual(result[metric], {"by_target": means, "mean": statistics.mean(values),
                                                      "ci95": [samples[249], samples[9749]]})
            self.assertEqual(checkpoint_target_differences([]), [])

        def test_all_failures_remain_in_denominator(self):
            summary = aggregate(validate_records(self.rows))
            self.assertEqual(len(summary["groups"]), 3)
            for group in summary["groups"]:
                self.assertEqual(group["measured_runs"], 2)
                self.assertEqual(group["quality_observations"], 1)
                self.assertEqual(group["quality"]["common"]["success"]["graph_top1_success"],
                                 {"count": 0, "denominator": 1, "rate": 0.0})

        def test_completion_does_not_hide_missing_run(self):
            del self.rows[3]
            with self.assertRaisesRegex(ValidationError, "missing planned runs"):
                validate_records(self.rows)

        def test_duplicate_run_is_rejected(self):
            self.rows.insert(-1, copy.deepcopy(self.rows[3]))
            with self.assertRaisesRegex(ValidationError, "duplicate run_id"):
                validate_records(self.rows)

        def test_incomplete_file_is_rejected(self):
            with self.assertRaisesRegex(ValidationError, "completion"):
                validate_records(self.rows[:-1])

        def test_cohort_hash_is_verified(self):
            self.rows[2]["raw_starts"][0]["pose"]["translation_angstrom"][0] = 1.0
            with self.assertRaisesRegex(ValidationError, "cohort hash"):
                validate_records(self.rows)

        def test_repeated_outcome_change_is_rejected(self):
            self.rows[6]["error"] = "different failure"
            with self.assertRaisesRegex(ValidationError, "repeat changed"):
                validate_records(self.rows)

        def test_missing_candidate_is_rejected(self):
            self.rows[3]["common_output"]["returned_count"] = 1
            with self.assertRaisesRegex(ValidationError, "candidate count mismatch"):
                validate_records(self.rows)

        def test_deadline_repeats_are_not_required_to_be_deterministic(self):
            self.rows[0].update(budget_mode="search_time", time_budgets_ms=[2], time_evaluation_cap=64)
            for r in self.rows[3:-1]:
                r.update(budget_mode="search_time", time_budget_ms=2, prevented_calls_at_deadline=0,
                         deadline_guard_triggered=False, first_deadline_guard_elapsed_ms=None,
                         deadline_overshoot_ms=0, initialization_interrupted_by_deadline=False,
                         initial_solves_with_backend_work=1, initial_solves_completed=0, initial_local_errors=1,
                         initial_local_phase_ms=0.5, initialization_completed_before_deadline=False,
                         deadline_guard_to_search_return_ms=None, deadline_interrupted_local_solves=0,
                         budget_termination="native_termination")
                r["run_id"] = r["run_id"].replace("-64-", "-time2ms-")
            self.rows[6]["error"] = "different deadline observation"
            summary = aggregate(validate_records(self.rows))
            for group in summary["groups"]:
                self.assertEqual(group["quality_observations"], 2)
                self.assertEqual(group["quality"]["common"]["success"]["graph_top1_success"]["denominator"], 2)

        def test_fatal_replica_work_is_a_lower_bound_and_retains_prior_exchange(self):
            run = self.rows[3]
            work = {"known_joint_evaluations": 148, "known_energy_only_evaluations": 0,
                    "known_other_evaluations": 0, "unresolved_evaluations": 8,
                    "indeterminate": True, "exact": False}
            exchange = {"scope": "before_fatal_error",
                        "edge_attempts": [[1, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                        "edge_accepts": [[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                        "walker_round_trips": [0] * 16, "skipped_pairs": dict.fromkeys(SKIP_REASONS, 0)}
            exchange["skipped_pairs"]["partial_round"] = 6
            run.update(strategy="rebh_swap", evaluation_cap=256, measured_joint_evaluations=153,
                       resolved_native_policy="replica-bh@1 exchange_enabled=true",
                       replica_bh={"exchange_enabled": True, "work": work, "exchange": exchange})
            validate_replica_diagnostics(run)
            summary = summarize_replica([run])
            self.assertEqual(summary["exchange_observations"], 0)
            self.assertNotIn("edge_attempts", summary)
            self.assertEqual(summary["exchange_before_fatal_error"]["edge_attempts"][0], [1, 0, 1])
            self.assertEqual(summary["exchange_before_fatal_error"]["edge_accepts"][0], [1, 0, 0])
            self.assertEqual(summary["exchange_before_fatal_error"]["skipped_pairs"]["partial_round"], 6)
            audit = {"protocol": self.rows[0], "candidates": {run["run_id"]: {"common": []}}}
            quality = quality_summary([run], "common", audit)
            self.assertEqual(quality["success"]["graph_top1_success"],
                             {"count": 0, "denominator": 1, "rate": 0.0})
            exchange["scope"] = "through_search_return"
            with self.assertRaisesRegex(ValidationError, "retain exchange counters from before failure"):
                validate_replica_diagnostics(run)
            exchange["scope"] = "before_fatal_error"
            work["exact"] = True
            with self.assertRaisesRegex(ValidationError, "invalid work exactness"):
                validate_replica_diagnostics(run)

        def test_no_swap_cannot_report_exchange_activity(self):
            run = self.rows[3]
            work = {"known_joint_evaluations": 1, "known_energy_only_evaluations": 0,
                    "known_other_evaluations": 0, "unresolved_evaluations": 0,
                    "indeterminate": False, "exact": True}
            exchange = {"scope": "through_search_return",
                        "edge_attempts": [[0, 0, 0] for _ in range(4)],
                        "edge_accepts": [[0, 0, 0] for _ in range(4)], "walker_round_trips": [0] * 16,
                        "skipped_pairs": dict.fromkeys(SKIP_REASONS, 0)}
            run.update(strategy="rebh_noswap", status="ok", controller_joint_evaluations=1,
                       controller_matches_measured=True, resolved_native_policy="replica-bh@1 exchange_enabled=false",
                       replica_bh={"exchange_enabled": False, "work": work, "exchange": exchange})
            validate_replica_diagnostics(run)
            exchange["edge_attempts"][0][0] = 1
            with self.assertRaisesRegex(ValidationError, "no-swap control reports exchange activity"):
                validate_replica_diagnostics(run)

        def test_reference_diagnostic_repeat_signature_excludes_clock_times(self):
            diagnostic = {"unique_reference_basins": 10, "initial_best_objective_kcal_mol": -2,
                          "initial_joint_evaluations": 16, "stagnation_joint_evaluations": 15,
                          "first_new_best": {"reference_objective_kcal_mol": -3, "observer_ordinal": 16,
                                             "joint_evaluations": 17, "search_elapsed_ms": 0.4}}
            diagnostic["last_new_best"] = copy.deepcopy(diagnostic["first_new_best"])
            first = dict(self.rows[3], reference_diagnostics=diagnostic)
            other = copy.deepcopy(first)
            other["reference_diagnostics"]["first_new_best"]["search_elapsed_ms"] = 0.5
            self.assertEqual(outcome_signature(first, {}), outcome_signature(other, {}))
            other["reference_diagnostics"]["unique_reference_basins"] += 1
            self.assertNotEqual(outcome_signature(first, {}), outcome_signature(other, {}))

    return unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(AcceptanceTests)).wasSuccessful()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, nargs="?", help="complete JSONL, JSONL.gz or JSONL.xz artifact")
    parser.add_argument("--summary-json", type=Path, help="create a machine-readable summary; never overwrite")
    parser.add_argument("--markdown", type=Path, help="create concise Markdown tables; never overwrite")
    parser.add_argument("--self-test", action="store_true", help="run small embedded acceptance tests without docking")
    args = parser.parse_args(argv)
    if args.self_test:
        return 0 if self_test() else 1
    if args.input is None:
        parser.error("input is required unless --self-test is used")
    try:
        records, decoded_hash = load_records(args.input)
        summary = aggregate(validate_records(records))
        summary["artifact"] = {"input_name": args.input.name, "decoded_jsonl_sha256": decoded_hash,
                               "validator_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        rendered_json = json.dumps(summary, indent=2, allow_nan=False, sort_keys=True) + "\n"
        outputs = []
        for path, content in ((args.summary_json, rendered_json), (args.markdown, markdown(summary))):
            if path is not None:
                require(path.resolve() != args.input.resolve(), "output cannot replace input")
                outputs.append((path, content))
        write_new_outputs(outputs)
        if not outputs:
            sys.stdout.write(rendered_json)
        else:
            print(f"Validated {summary['validation']['validated_runs']} planned runs; "
                  f"created {len(outputs)} summary file(s).")
        return 0
    except (ValidationError, OSError, EOFError, lzma.LZMAError, KeyError, TypeError, OverflowError) as error:
        print(f"search_policy_comparison: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
