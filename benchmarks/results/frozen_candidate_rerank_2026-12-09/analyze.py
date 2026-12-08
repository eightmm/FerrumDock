#!/usr/bin/env python3
"""Diagnose frozen returned poses using common minimized intermolecular energies."""

import argparse
from collections import Counter
import importlib.util
import itertools
import json
import math
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "search_vs_scoring_full_2026-12-09"
SWEEP = HERE.parent / "cuda_budget_sweep_2026-12-09"
spec = importlib.util.spec_from_file_location("full_classification", FULL / "analyze.py")
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)

SHARED_PROBE_TOLERANCE = 1e-8
TIE_BAND = 0.05
LIMIT = full.RMSD_LIMIT
SEEDS = full.SEEDS
DRAWS = 10000
BOOTSTRAP_SEED = 20261209
ARMS = (
    ("151", "vina-e8", "vina", "high"), ("151", "fd-cpu-c4", "fd-cpu", "low"),
    ("151", "fd-cpu-c16", "fd-cpu", "high"), ("151", "fd-cuda-c4", "fd-cuda", "low"),
    ("151", "fd-cuda-c16", "fd-cuda", "high"), ("152", "c32-s15", "fd-cuda", "c32-s15"),
    ("152", "c64-s15", "fd-cuda", "c64-s15"), ("152", "c128-s15", "fd-cuda", "c128-s15"),
    ("152", "c128-s30", "fd-cuda", "c128-s30"),
)
ORACLE_METRICS = ("original_top1", "oracle_top3", "oracle_top9")
RERANK_METRICS = ("reranked_top1", "gained_hit", "lost_hit", "rank_flip", "minimized_geometry_hit")


def checksummed_rows(directory, filename):
    entries = {
        name: digest for digest, name in (
            line.split(maxsplit=1) for line in (directory / "SHA256SUMS").read_text().splitlines()
        )
    }
    path = directory / filename
    digest = full.diagnostic.sha256(path)
    if digest != entries[filename]:
        raise ValueError(f"{path}: SHA-256 differs from the merged receipt")
    return list(full.diagnostic.read_jsonl(path)), digest


def load_archives():
    targets = full.diagnostic.frozen_targets()
    originals, digest151 = checksummed_rows(FULL, "attempts.jsonl.xz")
    sweep, digest152 = checksummed_rows(SWEEP, "attempts.jsonl.xz")
    settings = {("151", engine, preset): arm for source, arm, engine, preset in ARMS if source == "151"}
    settings.update({("152", engine, preset): arm for source, arm, engine, preset in ARMS if source == "152"})
    expected = {(source, arm, target, seed)
                for (source, arm, _, _), target, seed in itertools.product(ARMS, targets, SEEDS)}
    origins, recovered, overlap = {}, {}, {}
    for source, rows in (("151", originals), ("152", sweep)):
        for row in rows:
            target, engine, preset, seed = full.diagnostic.run_key(row)
            if source == "152" and (engine, preset) == ("fd-cuda", "c16-s15"):
                if (target, seed) in overlap:
                    raise ValueError("duplicate #152 archival CUDA16 row")
                overlap[target, seed] = row
                continue
            arm = settings[source, engine, preset]
            key = source, arm, target, seed
            if key not in expected or key in origins:
                raise ValueError(f"unexpected or duplicate archive attempt {key}")
            origins[key] = row
            recovered_row = row.get("longer_timeout_retry") or row.get("longer_timeout_recovery")
            if recovered_row:
                if (source, arm) != ("151", "vina-e8") or row["status"] != "timeout" or not (
                    recovered_row["status"] == "success" and recovered_row["archive_heavy_pose_match"] == "exact"
                ):
                    raise ValueError(f"{key}: unexpected recovery identity")
                recovered["recovery", arm, target, seed] = recovered_row
    if set(origins) != expected or set(overlap) != set(itertools.product(targets, SEEDS)):
        raise ValueError("incomplete archived cohort or CUDA16 overlap")
    if len(recovered) != 6:
        raise ValueError("incomplete #151 longer-timeout sensitivity")
    for (target, seed), row in overlap.items():
        old = origins["151", "fd-cuda-c16", target, seed]
        for field in ("top1_direct", "top9_direct", "observed_coordinate_payload_sha256"):
            if old[field] != row[field]:
                raise ValueError(f"{target}/{seed}: overlapping CUDA16 evidence disagrees")
    return origins, recovered, targets, {"#151": digest151, "#152": digest152}


def geometry(row, label):
    ranks = row.get("direct_rmsd_by_rank") or []
    if row["status"] == "success":
        if (
            len(ranks) != row["pose_count"] or not 1 <= len(ranks) <= 9
            or (ranks[0], min(ranks)) != (row["top1_direct"], row["top9_direct"])
        ):
            raise ValueError(f"{label}: archived ranked RMSDs disagree")
        for value in ranks:
            full.diagnostic.nonnegative(value, label)
    elif ranks or row.get("pose_count") or row.get("top1_direct") is not None:
        raise ValueError(f"{label}: failed native attempt has ranked poses")
    return ranks


def near_rank(rmsds):
    return min(range(len(rmsds)), key=lambda i: (rmsds[i], i)) + 1


def endpoint_ranking(ranks, rmsds, label):
    energies = {row["rank"]: full.scalar(row["final_score"]["intermolecular"], label) for row in ranks}
    winner = min(ranks, key=lambda row: (energies[row["rank"]], row["rank"]))
    rank = winner["rank"]
    feasible = [row for row in ranks if row["feasible"]]
    feasible_winner = min(feasible, key=lambda row: (energies[row["rank"]], row["rank"]), default=None)
    best_rmsd_rank = near_rank(rmsds)
    any_native = [i for i, rmsd in enumerate(rmsds, 1) if rmsd <= LIMIT]
    best_energy_native = min(any_native, key=lambda i: (energies[i], i), default=None)
    original_hit = rmsds[0] <= LIMIT
    ranked_hit = rmsds[rank - 1] <= LIMIT
    gap = energies[best_rmsd_rank] - energies[1]
    return {
        "rerank_winner_original_rank": rank,
        "rerank_winner_feasible": winner["feasible"],
        "rerank_winner_original_rmsd": rmsds[rank - 1],
        "rerank_winner_minimized_rmsd": winner["minimized_direct_rmsd"],
        "rerank_winner_minimized_inter": energies[rank],
        "native_rank1_minimized_inter": energies[1],
        "reranked_top1": ranked_hit,
        "gained_hit": ranked_hit and not original_hit,
        "lost_hit": original_hit and not ranked_hit,
        "rank_flip": rank != 1,
        "minimized_geometry_hit": winner["minimized_direct_rmsd"] <= LIMIT,
        "feasible_only_winner_rank": feasible_winner["rank"] if feasible_winner else None,
        "feasible_only_top1": rmsds[feasible_winner["rank"] - 1] <= LIMIT if feasible_winner else None,
        "best_original_rmsd_rank": best_rmsd_rank,
        "best_original_rmsd": rmsds[best_rmsd_rank - 1],
        "best_rmsd_minus_native_inter_gap": gap if not original_hit else None,
        "best_energy_near_native_rank": best_energy_native,
        "best_near_native_inter_minus_native_gap": (
            energies[best_energy_native] - energies[1] if best_energy_native is not None and not original_hit else None
        ),
    }


def frozen_root(frozen, source, original):
    if source == "152":
        return frozen / "sweep" / original["preset"]
    if source == "recovery":
        suffix = "raw-vina-retry" if original.get("previous_recovery_dock_sha256") else "raw-vina-recovery"
    else:
        suffix = "raw-four" if original["preset"] == "low" else "raw"
    return frozen / "full" / suffix


def audit_attempt(receipts, frozen, case, key, original):
    source, arm, target, seed = key
    engine = original["engine"]
    path = receipts / source / arm / target / f"{seed}.json"
    row = full.read(path)
    if (
        (row["source"], row["arm"], row["target"], row["seed"]) != key
        or row["engine"] != engine or row["preset"] != original["preset"]
        or row["source_dock_status"] != original["status"]
        or row["status"] not in {"measured", "no_pose", "failure", "timeout"}
    ):
        raise ValueError(f"{path}: measurement key or terminal status disagrees with frozen attempt")
    for field in ("pose_file_sha256", "observed_coordinate_payload_sha256", "full_atom_payload_sha256",
                  "dock_receipt_sha256", "probe_receipt_sha256"):
        if row.get(field) != original.get(field):
            raise ValueError(f"{path}: {field} differs from archived evidence")
    rmsds = geometry(original, path)
    if row["pose_count"] != len(rmsds):
        raise ValueError(f"{path}: ranked pose count differs from archive")

    summary = {
        "source": source, "arm": arm, "target": target, "seed": seed, "engine": engine,
        "preset": row["preset"], "archived_dock_status": original["status"],
        "archived_classification": original.get("classification"), "probe_status": row["status"],
        "probe_reason": row.get("reason"), "receipt_sha256": full.diagnostic.sha256(path),
        "pose_file_sha256": row["pose_file_sha256"], "full_atom_payload_sha256": row.get("full_atom_payload_sha256"),
        "observed_coordinate_payload_sha256": row.get("observed_coordinate_payload_sha256"),
        "original_ranked_direct_rmsd": rmsds,
        "original_top1": bool(rmsds and rmsds[0] <= LIMIT),
        "oracle_top3": bool(rmsds and min(rmsds[:3]) <= LIMIT),
        "oracle_top9": bool(rmsds and min(rmsds) <= LIMIT),
    }
    if rmsds:
        old_root = frozen_root(frozen, source, original)
        original_pose = old_root / "poses" / target / engine / f"{seed}.pdbqt"
        full.audit_current_poses(original_pose, case, original)
    elif row["status"] != "no_pose" or row["ranks"]:
        raise ValueError(f"{path}: archived no-pose attempt produced ranks")
    if row["status"] != "measured":
        if row["status"] == "no_pose" and rmsds:
            raise ValueError(f"{path}: no-pose status contradicts retained rank file")
        return summary
    if not rmsds:
        raise ValueError(f"{path}: measured attempt has no frozen poses")
    rank_ids = list(range(1, len(rmsds) + 1))
    ranks = row["ranks"]
    reused = row["reused_ranks"]
    remeasured = row["remeasured_ranks"]
    if (
        [record["rank"] for record in ranks] != rank_ids or sorted(reused + remeasured) != rank_ids
        or (reused and remeasured)
    ):
        raise ValueError(f"{path}: exclusive reused/remeasured sets do not cover frozen ranks")
    policy = dict(scoring="vina", backend="cpu", precision="fp64", mode="direct", optimizer="opt00",
                  objective="search_objective", local_evals=128, binary_sha256=row["scoring_binary_sha256"],
                  inputs=original["input_sha256"])
    if not row["scoring_binary_sha256"] or full.identity_hash(full.encoded(policy)) != row["objective_sha256"]:
        raise ValueError(f"{path}: scoring objective fingerprint disagrees with frozen inputs")
    for rank, initial_rmsd in zip(ranks, rmsds):
        if not math.isclose(rank["direct_rmsd"], initial_rmsd, abs_tol=1e-8, rel_tol=1e-10):
            raise ValueError(f"{path}: rank changed geometry before minimization")
        full.diagnostic.nonnegative(rank["minimized_direct_rmsd"], path)
    old_rank = {record["rank"]: record for record in original.get("ranks", [])}
    for rank in ranks:
        rank_id = rank["rank"]
        if rank_id in old_rank:
            before = old_rank[rank_id]["final_score"]["intermolecular"]
            after = rank["final_score"]["intermolecular"]
            if abs(before - after) > SHARED_PROBE_TOLERANCE:
                raise ValueError(f"{path}: shared energy changed against merged rank receipt")
    return summary | {
        "objective_sha256": row["objective_sha256"], "scoring_binary_sha256": row["scoring_binary_sha256"],
        "reused_ranks": reused, "remeasured_ranks": remeasured, "ranks": ranks,
    } | endpoint_ranking(ranks, rmsds, path)


def analyze(receipts, frozen, panel):
    origins, recovered, targets, digests = load_archives()
    paths = {tuple(path.relative_to(receipts).parts[:3]) + (int(path.stem),)
             for path in receipts.glob("*/*/*/*.json")}
    expected = set(origins) | set(recovered)
    if paths != expected:
        raise ValueError(f"expected {len(expected)} terminal receipts, got {len(paths)}")
    cases = {}
    for target in targets:
        case = full.comparator.load_case(panel / "targets" / target)
        inputs = {path.name: full.diagnostic.sha256(path) for path in case[0].values()}
        if inputs != origins["151", "fd-cuda-c16", target, SEEDS[0]]["input_sha256"]:
            raise ValueError(f"{target}: panel audit inputs differ from frozen source")
        cases[target] = case
    output = [
        [audit_attempt(receipts, frozen, cases[key[2]], key, row) for key, row in sorted(dataset.items())]
        for dataset in (origins, recovered)
    ]
    return *output, targets, digests


def key_counts(rows):
    counts = Counter()
    counts["planned"] = len(rows)
    counts["pose"] = sum(bool(row["original_ranked_direct_rmsd"]) for row in rows)
    counts["measured"] = sum(row["probe_status"] == "measured" for row in rows)
    for metric in ORACLE_METRICS + RERANK_METRICS:
        counts[metric] = sum(row.get(metric, False) for row in rows)
    counts["rerank_delta"] = counts["gained_hit"] - counts["lost_hit"]
    counts["feasible_only_top1"] = sum(row.get("feasible_only_top1") is True for row in rows)
    counts["feasible_only_unavailable"] = sum(
        row["probe_status"] == "measured" and row["feasible_only_top1"] is None for row in rows
    )
    counts["infeasible_winner"] = sum(
        row["probe_status"] == "measured" and not row["rerank_winner_feasible"] for row in rows
    )
    return counts


def bootstrap(groups, targets):
    rng = random.Random(BOOTSTRAP_SEED)
    per_target = {
        arm: [key_counts([row for row in rows if row["target"] == target]) for target in targets]
        for arm, rows in groups.items()
    }
    metrics = (*ORACLE_METRICS, *RERANK_METRICS, "rerank_delta", "oracle3_headroom", "oracle9_headroom")
    distributions = {(arm, metric): [] for arm in groups for metric in metrics}
    for _ in range(DRAWS):
        indices = rng.choices(range(len(targets)), k=len(targets))
        for arm, counts in per_target.items():
            tally = Counter()
            for index in indices:
                tally.update(counts[index])
            tally["oracle3_headroom"] = tally["oracle_top3"] - tally["original_top1"]
            tally["oracle9_headroom"] = tally["oracle_top9"] - tally["original_top1"]
            for metric in metrics:
                distributions[arm, metric].append(tally[metric] / tally["planned"])
    return {key: full.percentile_interval(values) for key, values in distributions.items()}


def count_ci(count, total, interval):
    return f"{count}/{total} ({100 * count / total:.1f}%) [{100 * interval[0]:.1f}%, {100 * interval[1]:.1f}%]"


def delta_ci(count, total, interval):
    return f"{count:+d} ({100 * count / total:+.1f} pp) [{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}]"


def describe_gaps(rows, field):
    selected = [row for row in rows if row.get(field) is not None]
    gaps = [row[field] for row in selected]
    tally = Counter(
        "near" if abs(value) <= TIE_BAND else "positive" if value > TIE_BAND else "negative"
        for value in gaps
    )
    stats = full.diagnostic.distribution(gaps)
    values = [f"{stats[key]:.4f}" if stats["observed"] else "Unavailable"
              for key in ("min", "median", "p90", "max")]
    return " | ".join(map(str, (len(gaps), tally["negative"], tally["near"],
                                tally["positive"], *values)))


def render(rows, recovery, targets, digests):
    groups = {arm: [row for row in rows if row["arm"] == arm] for _, arm, _, _ in ARMS}
    counts = {arm: key_counts(budget) for arm, budget in groups.items()}
    intervals = bootstrap(groups, targets)
    probe_failures = sum(tally["pose"] - tally["measured"] for tally in counts.values())
    largest = groups["c128-s30"]
    most = counts["c128-s30"]
    residual = [row for row in largest if row["archived_classification"] == "scoring_or_ranking"
                and not row["original_top1"]]
    near = sum(row["oracle_top9"] for row in residual)
    misses = most["planned"] - most["original_top1"]
    near_misses = most["oracle_top9"] - most["original_top1"]
    lines = [
        "# Frozen-candidate reranking diagnostic", "",
        f"The nine settings contribute {len(rows):,} planned attempts over 24 frozen development targets "
        "and ten seeds. CUDA16 appears once, from #151. The cohort covers development targets only. "
        "The top-1 and oracle results use the "
        "original ranked PDBQT poses. The reranker minimizes each retained candidate under the same "
        "CPU FP64 direct Vina-form objective and ranks by minimized intermolecular energy alone. "
        "The primary rerank result evaluates the selected pose at its original coordinates. "
        "[Frozen full-classification source](../search_vs_scoring_full_2026-12-09/RESULTS.md) · "
        "[Frozen CUDA-sweep source](../cuda_budget_sweep_2026-12-09/RESULTS.md)",
        "",
        f"At 128 chains × 30 proposals, original top-1 was {most['original_top1']}/{most['planned']} "
        f"and oracle top-9 was {most['oracle_top9']}/{most['planned']}. A near-native candidate "
        f"was present in {near_misses}/{misses} original misses and {near}/{len(residual)} misses "
        f"previously labelled scoring/ranking-consistent. The other {misses - near_misses}/{misses} "
        "original misses lacked a retained near-native under the 2 Å criterion. The returned "
        "lists leave search coverage and archive truncation unresolved for those misses.",
        "",
        f"The intermolecular-only reranker at 128 × 30 recorded {most['reranked_top1']}/{most['planned']} "
        f"top-1 hits on frozen coordinates, gaining {most['gained_hit']} and losing {most['lost_hit']}.",
    ]
    if most["rerank_delta"] <= 0:
        lines.extend([
            "",
            "Prioritize a candidate-generation and diversity control at fixed search work. "
            "Use the retained-hit subset to test ranking or scoring changes on frozen poses, "
            "including the cases with a large energy preference for a wrong pose.",
        ])
    else:
        lines.extend([
            "",
            "Test reranking on an independently frozen cohort and keep candidate-retention checks "
            "for misses that lack a near-native among returned poses.",
        ])
    lines.extend([
        "", "## Oracle headroom in the original rank lists", "",
        "A hit requires direct receptor-frame heavy-atom RMSD ≤2 Å. Oracle top-3 uses the first "
        "up to three original ranks. Oracle top-9 uses the first up to nine. Native failed or "
        "timed-out commands remain in every denominator. Independent PDBQT checks cover source "
        "hash, original rank order, coordinates and atom identities including explicit H/HD.",
        "",
        f"Intervals are 95% percentile target-cluster bootstrap intervals from {DRAWS:,} "
        f"draws with seed {BOOTSTRAP_SEED}. Each resample draws whole targets, preserving the ten "
        "seeds and their pairing. The headroom interval uses paired oracle minus original top-1.",
        "",
        "| Setting | Retained pose sets / planned | Original top-1 [95% CI] | Oracle top-3 [95% CI] | Oracle top-9 [95% CI] | Top-9 headroom, hits and paired pp [95% CI] |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, tally in counts.items():
        n = tally["planned"]
        metrics = " | ".join(count_ci(tally[metric], n, intervals[arm, metric]) for metric in ORACLE_METRICS)
        headroom = delta_ci(tally["oracle_top9"] - tally["original_top1"], n, intervals[arm, "oracle9_headroom"])
        lines.append(f"| {arm} | {tally['pose']}/{n} | {metrics} | {headroom} |")

    lines.extend([
        "", "## Reranking the original geometries", "",
        "Local minimization used opt00 with a 128-evaluation cap and the same Vina-form search "
        "objective as the frozen probes, including intermolecular, variable intramolecular and box "
        "terms. The ordering key uses only the final intermolecular component. Exact ties retain "
        "the earlier native rank. Vina-reported, FerrumDock-reported, AD4 and FerrumScore values "
        "stay outside this comparison.",
        "",
        f"There were {probe_failures} retained pose sets lacking a completed rerank probe. "
        "Gains and losses use completed paired comparisons. Reported rerank hits and bootstrap "
        "net changes use all planned attempts.",
        "",
        "| Setting | Evaluated / retained | Reranked top-1 [95% CI] | Rank flips [95% CI] | Hits gained [95% CI] | Hits lost [95% CI] | Net change, hits and paired pp [95% CI] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, tally in counts.items():
        n = tally["planned"]
        metrics = " | ".join(count_ci(tally[metric], n, intervals[arm, metric])
                             for metric in ("reranked_top1", "rank_flip", "gained_hit", "lost_hit"))
        net = delta_ci(tally["rerank_delta"], n, intervals[arm, "rerank_delta"])
        lines.append(f"| {arm} | {tally['measured']}/{tally['pose']} | {metrics} | {net} |")
    lines.extend([
        "",
        "The primary order uses every finite measured intermolecular endpoint. The sensitivity "
        "restricts eligibility to feasible minimized endpoints and still evaluates original "
        "geometry. The minimized-geometry column instead measures the selected minimized pose "
        "and therefore combines geometry change with ranking.",
        "",
        "| Setting | Primary winner infeasible after minimization | Feasible-only winner unavailable | Feasible-only top-1 on original coordinates | Selected minimized geometry top-1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for arm, tally in counts.items():
        n = tally["planned"]
        lines.append(f"| {arm} | {tally['infeasible_winner']} | {tally['feasible_only_unavailable']} "
                     f"| {tally['feasible_only_top1']}/{n} | {tally['minimized_geometry_hit']}/{n} |")
    lines.extend([
        "", "## Intermolecular preferences within original misses", "",
        "The signed gap subtracts the minimized intermolecular energy of the original wrong "
        "rank-one pose from that of the candidate with best original RMSD. Positive values favor "
        "the original wrong winner. Negative values favor the best-RMSD candidate. The near-tie "
        f"band is ±{TIE_BAND:g} kcal/mol. Self comparisons, where native rank one already has the "
        "best RMSD in a miss, create zero gaps. The table retains them in the all-miss group and "
        "separates distinct alternatives. The near-native rows restrict interpretation to misses "
        "with an actionable retained hit. An energy-first near-native sensitivity selects the "
        "lowest-intermolecular-energy candidate among all original RMSD hits.",
        "",
        "| Setting | Frozen original miss subset | Gaps | < −0.05 | Within band | > +0.05 | Min | Median | P90 | Max |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    strongest_gaps = [row["best_rmsd_minus_native_inter_gap"] for row in largest
                      if not row["original_top1"] and row["oracle_top9"]
                      and row.get("best_rmsd_minus_native_inter_gap") is not None]
    for arm, budget in groups.items():
        misses_in_arm = [row for row in budget if not row["original_top1"] and row["probe_status"] == "measured"]
        distinct = [row for row in misses_in_arm if row["best_original_rmsd_rank"] != 1]
        near_native = [row for row in misses_in_arm if row["oracle_top9"]]
        for label, subset, field in (
            ("All pose-bearing measured misses", misses_in_arm, "best_rmsd_minus_native_inter_gap"),
            ("Best RMSD at a distinct rank", distinct, "best_rmsd_minus_native_inter_gap"),
            ("Near-native present, best RMSD", near_native, "best_rmsd_minus_native_inter_gap"),
            ("Near-native present, best energy", near_native, "best_near_native_inter_minus_native_gap"),
        ):
            lines.append(f"| {arm} | {label} | {describe_gaps(subset, field)} |")
    if strongest_gaps:
        beyond = sum(value > TIE_BAND for value in strongest_gaps)
        near_tie = sum(abs(value) <= TIE_BAND for value in strongest_gaps)
        median = full.diagnostic.distribution(strongest_gaps)["median"]
        lines.extend([
            "", f"At 128 × 30, {beyond}/{len(strongest_gaps)} near-native-containing misses favored "
            f"the native wrong winner by more than {TIE_BAND:g} kcal/mol, and {near_tie} fell "
            f"within the near-tie band. The median signed gap was {median:+.4f} kcal/mol. "
            "This preference is specific to the tested minimized-intermolecular rule.",
        ])
    extra = key_counts(recovery)
    reused = sum(len(row.get("reused_ranks", ())) for row in rows)
    fresh = sum(len(row.get("remeasured_ranks", ())) for row in rows)
    recovery_reused = sum(len(row.get("reused_ranks", ())) for row in recovery)
    recovery_fresh = sum(len(row.get("remeasured_ranks", ())) for row in recovery)
    lines.extend([
        "",
        "## Separate Vina recovery sensitivity",
        "",
        f"The six exact-pose longer-timeout recoveries contributed {extra['original_top1']}/6 "
        f"original top-1, {extra['oracle_top3']}/6 oracle top-3 and {extra['oracle_top9']}/6 oracle top-9. "
        f"Reranking returned {extra['reranked_top1']}/6 original-geometry hits, with "
        f"{extra['gained_hit']} gains and {extra['lost_hit']} losses. The primary Vina row retains "
        "all 27 original replay timeouts. The six recovered poses are a selected sensitivity.",
        "",
        "## Reproduction and evidence",
        "",
        "CPU build job 3267 supplied the pinned scorer. CPU array 3268 completed 24 development "
        f"target shards. The primary set reused {reused:,} rank minima and measured {fresh:,} fresh "
        f"ones. The separate recovery set reused {recovery_reused} and measured {recovery_fresh} fresh. "
        "Complete rank lists reuse their recorded build. For incomplete coverage, one build "
        "remeasures every candidate in the attempt and checks overlapping intermolecular "
        "energies within 1e-8 kcal/mol. "
        "[Attempt scalars](attempts.jsonl.xz) · [Recovery scalars](recovery.jsonl.xz) · "
        "[Environment](environment.json) · [Checksums](SHA256SUMS) · "
        "[Bundle preparation](prepare_bundles.py) · [Slurm script](rerank.sbatch) · [Worker](rerank_worker.py)",
        "",
        "Select a fresh output directory and supply the private terminal receipts, extracted frozen "
        "bundles and frozen development panel root.",
        "",
        "~~~sh",
        "DIAG=benchmarks/results/frozen_candidate_rerank_2026-12-09",
        'OUT=$(mktemp -d target/frozen-candidate-rerank/analysis.XXXXXX)',
        'PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --receipts "$RAW" --frozen "$FROZEN" --panel-root "$PANEL" --out-dir "$OUT"',
        "~~~",
        "",
    ])
    lines.extend(f"- {source} attempt archive SHA-256 {digest}." for source, digest in digests.items())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.out_dir / filename for filename in ("attempts.jsonl.xz", "recovery.jsonl.xz", "RESULTS.md")]
    if any(path.exists() for path in paths):
        parser.error("an output already exists")
    rows, recovered, targets, digests = analyze(args.receipts, args.frozen, args.panel_root)
    report = render(rows, recovered, targets, digests)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    full.write_xz(paths[0], rows)
    full.write_xz(paths[1], recovered)
    with paths[2].open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
