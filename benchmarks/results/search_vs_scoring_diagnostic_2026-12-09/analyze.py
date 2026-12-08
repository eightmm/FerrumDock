#!/usr/bin/env python3
"""Audit denominator-complete search versus scoring evidence from comparator #146."""

import argparse
from collections import Counter, defaultdict
import itertools
import json
import lzma
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / "external_comparator_2026-12-08"
sys.path.insert(0, str(STAGE))
from analyze_stage1 import SEEDS, THRESHOLD, distribution, frozen_targets, nonnegative, sha256
from collect_stage1 import encoded, identity_hash

ENGINES = {"vina": (2, 8), "fd-cpu": (4, 16), "fd-cuda": (4, 16)}
PRESETS = ("low", "high")
KEYS = ("target", "engine", "preset", "seed")
CLASSIFICATIONS = (
    "original_failure", "original_top1_hit", "missing_coordinates", "unverified_reconstruction",
    "measurement_failure", "local_rescue", "ranking_rescue", "search", "scoring_or_ranking", "ambiguous",
)
ENERGY_TOLERANCE_KCAL_MOL = 0.05


def run_key(row):
    return tuple(row[key] for key in KEYS)


def read_jsonl(path):
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def baseline():
    targets = frozen_targets()
    checksums = {
        name: digest for digest, name in (
            line.split(maxsplit=1) for line in (STAGE / "SHA256SUMS").read_text().splitlines()
        )
    }
    raw, digests = {}, {}
    for partition, engines in (("cpu", ("vina", "fd-cpu")), ("cuda", ("fd-cuda",))):
        relative = f"measure-{partition}/runs.jsonl.xz"
        path = STAGE / relative
        digest = sha256(path)
        if digest != checksums[relative]:
            raise ValueError(f"{relative}: archive is not the merged version")
        digests[relative] = digest
        expected = set(itertools.product(targets, engines, PRESETS, SEEDS))
        for row in read_jsonl(path):
            key = run_key(row)
            if key not in expected or not row["complete"] or row["smoke"]:
                raise ValueError(f"{relative}: invalid or duplicate original attempt {key}")
            expected.remove(key)
            if row["success"]:
                ranks = row["direct_rmsd_by_rank"]
                if (not 1 <= len(ranks) <= 9 or len(ranks) != row["pose_count"]
                    or ranks[0] != row["top1_direct"] or min(ranks) != row["top9_direct"]
                    or not row["reference_verified"] or not row["pose_verification"]["worker_checks_passed"]
                    or row["failure_stage"] is not None):
                    raise ValueError(f"{relative}: incomplete original pose verification {key}")
                for value in ranks:
                    nonnegative(value, key)
            elif row["top1_direct"] is not None or row["top9_direct"] is not None or not row["failure_stage"]:
                raise ValueError(f"{relative}: inconsistent original failure {key}")
            raw[key] = row
        if expected:
            raise ValueError(f"{relative}: {len(expected)} original attempts missing")
    return raw, digests


def sentinel_cohort(raw, target_limit=5):
    targets = sorted({key[0] for key in raw})
    arms = (("fd-cpu", "low"), ("fd-cpu", "high"), ("vina", "high"))

    def hit(row):
        return row["success"] and row["top1_direct"] <= THRESHOLD

    def priority(target):
        counts = [
            sum(hit(raw[target, engine, preset, seed]) for seed in SEEDS)
            for engine, preset in arms
        ]
        return counts[0] + counts[1], -counts[2], target

    planned = []
    for target in sorted(targets, key=priority):
        if len(planned) >= target_limit * len(arms):
            break
        seed = next((seed for seed in SEEDS if all(
            raw[target, engine, preset, seed]["success"] and not hit(raw[target, engine, preset, seed])
            for engine, preset in arms
        )), None)
        if seed is not None:
            planned.extend((target, engine, preset, seed) for engine, preset in arms)
    return planned



def objective(value, label):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{label}: invalid search objective")
    return value


def classify(original, measured, crystal):
    if not original["success"]:
        return {"classification": "original_failure"}
    if original["top1_direct"] <= THRESHOLD:
        return {"classification": "original_top1_hit"}
    if measured is None:
        return {"classification": "missing_coordinates"}

    status = measured["status"]
    audit = {"measurement_status": status}
    for key in ("reason", "observed_coordinate_payload_sha256", "archived_coordinate_payload_sha256",
                "replay_binary_sha256", "original_binary_sha256", "ranks"):
        if key in measured:
            audit[key] = measured[key]
    archive_sha = original["pose_verification"]["coordinate_payload_sha256"]
    if measured["archived_coordinate_payload_sha256"] != archive_sha:
        raise ValueError(f"{run_key(original)}: receipt references the wrong original coordinates")
    if status == "unavailable":
        label = "measurement_failure" if measured.get("observed_coordinate_payload_sha256") == archive_sha else "missing_coordinates"
        return audit | {"classification": label}
    if status == "hash_mismatch":
        return audit | {"classification": "unverified_reconstruction"}
    if status != "matched":
        return audit | {"classification": "measurement_failure"}
    if not archive_sha or measured["observed_coordinate_payload_sha256"] != archive_sha:
        raise ValueError(f"{run_key(original)}: matched status lacks exact coordinate identity")

    key = run_key(original)
    if crystal is None or measured["objective_sha256"] != crystal["objective_sha256"]:
        raise ValueError(f"{key}: missing or different crystal objective")
    crystal_pose = crystal["measurement"]
    ranks = measured["ranks"]
    if [pose["rank"] for pose in ranks] != list(range(1, original["pose_count"] + 1)):
        raise ValueError(f"{key}: measured ranks do not cover exactly the archived pose count")
    for pose, archived_rmsd in zip(ranks, original["direct_rmsd_by_rank"]):
        if not math.isclose(nonnegative(pose["direct_rmsd"], key), archived_rmsd,
                            abs_tol=1e-8, rel_tol=1e-10):
            raise ValueError(f"{key}: initial pose RMSD differs from the archive")
    for pose in ranks:
        nonnegative(pose["minimized_direct_rmsd"], key)
    winning = min(ranks, key=lambda pose: (
        objective(pose["final_score"]["search_objective"], key), pose["rank"]
    ))
    audit["infeasible_nonwinning_ranks"] = sum(not pose["feasible"] and pose is not winning for pose in ranks)
    if not crystal_pose["feasible"] or not winning["feasible"]:
        return audit | {"classification": "ambiguous", "reason": "infeasible_crystal_or_best_found"}
    found = winning["final_score"]["search_objective"]
    native = objective(crystal_pose["final_score"]["search_objective"], key)
    crystal_rmsd = nonnegative(crystal_pose["minimized_direct_rmsd"], key)
    if (
        (measured["found_best_rank"], measured["found_minimized"], measured["crystal_minimized"])
        != (winning["rank"], found, native)
        or measured["crystal_minimized_direct_rmsd"] != crystal_rmsd
    ):
        raise ValueError(f"{key}: receipt summaries disagree with rank or crystal measurements")
    gap = found - native
    lower_rank_rmsd = min(
        (pose["minimized_direct_rmsd"] for pose in ranks[1:] if pose["feasible"]), default=None
    )
    comparison = audit | {
        "objective_sha256": measured["objective_sha256"],
        "archived_coordinate_payload_sha256": archive_sha,
        "best_found_minimized_objective_kcal_mol": found,
        "crystal_minimized_objective_kcal_mol": native,
        "best_found_minus_crystal_kcal_mol": gap,
        "gap_sign": "positive" if gap > 0 else "negative" if gap < 0 else "zero",
        "best_found_source_rank": winning["rank"],
        "best_found_minimized_direct_rmsd": winning["minimized_direct_rmsd"],
        "best_lower_rank_minimized_direct_rmsd": lower_rank_rmsd,
        "crystal_minimized_direct_rmsd": crystal_rmsd,
    }
    if (
        winning["minimized_direct_rmsd"] > THRESHOLD
        and crystal_rmsd <= THRESHOLD and gap < -ENERGY_TOLERANCE_KCAL_MOL
    ):
        label = "scoring_or_ranking"
    elif ranks[0]["feasible"] and ranks[0]["minimized_direct_rmsd"] <= THRESHOLD:
        label = "local_rescue"
    elif original["top9_direct"] <= THRESHOLD or (
        lower_rank_rmsd is not None and lower_rank_rmsd <= THRESHOLD
    ):
        label = "ranking_rescue"
    elif crystal_rmsd > THRESHOLD or abs(gap) <= ENERGY_TOLERANCE_KCAL_MOL:
        label = "ambiguous"
    elif gap > ENERGY_TOLERANCE_KCAL_MOL:
        label = "search"
    else:
        label = "ambiguous"
    return comparison | {"classification": label}


def diagnostic_rows(raw, measurement_files):
    expected = set(sentinel_cohort(raw))
    attempts, crystals, anchors = {}, {}, {}
    targets = {key[0] for key in raw}
    for file in measurement_files:
        for row in read_jsonl(file):
            if row["type"] == "attempt":
                key = run_key(row)
                if key in attempts or key not in expected:
                    raise ValueError(f"{file}: unexpected or duplicate measured attempt {key}")
                attempts[key] = row
            elif row["type"] == "crystal":
                target = row["target"]
                if target in crystals or target not in targets:
                    raise ValueError(f"{file}: unexpected or duplicate crystal {target}")
                if row["status"] != "measured" or identity_hash(encoded(row["policy"])) != row["objective_sha256"]:
                    raise ValueError(f"{file}: invalid objective fingerprint for {target}")
                original = raw[target, "fd-cpu", "low", SEEDS[0]]
                expected_policy = {"scoring": "vina", "backend": "cpu", "precision": "fp64",
                                   "mode": "direct", "optimizer": "opt00", "objective": "search_objective",
                                   "local_evals": 128}
                if row["policy"]["inputs"] != original["inputs"] or any(
                    row["policy"][field] != value for field, value in expected_policy.items()
                ):
                    raise ValueError(f"{file}: different objective or prepared inputs for {target}")
                crystals[target] = row
            elif row["type"] == "anchor":
                target = row["target"]
                if target in anchors or target not in {"3ptb", "1stp", "1hsg", "10gs"}:
                    raise ValueError(f"{file}: unexpected or duplicate anchor {target}")
                anchors[target] = row
            else:
                raise ValueError(f"{file}: unexpected evidence type {row['type']}")
    if set(attempts) != expected:
        raise ValueError(f"missing terminal measurement receipts {sorted(expected - set(attempts))}")
    if set(crystals) != targets or len(anchors) != 4:
        raise ValueError("missing one or more of the 24 crystal or four anchor receipts")
    rows = [
        {key: value for key, value in zip(KEYS, run_key(original))}
        | {
            "budget": ENGINES[original["engine"]][PRESETS.index(original["preset"])],
            "original_failure_stage": original["failure_stage"],
            "original_top1_direct_rmsd": original["top1_direct"],
            "original_top9_direct_rmsd": original["top9_direct"],
            "selected_sentinel": key in expected,
        }
        | classify(original, attempts.get(key), crystals.get(key[0]))
        for key, original in sorted(raw.items())
    ]
    return rows, [*dict(sorted(crystals.items())).values(), *dict(sorted(anchors.items())).values()]


def summarize(rows):
    groups = defaultdict(list)
    target_rows = defaultdict(list)
    indexed = {}
    for row in rows:
        engine, preset, target = row["engine"], row["preset"], row["target"]
        groups[engine, preset].append(row)
        target_rows[engine, preset, target].append(row)
        indexed[run_key(row)] = row

    def counts(group):
        tally = Counter(row["classification"] for row in group)
        return {label: tally[label] for label in CLASSIFICATIONS}

    worst = {}
    for arm in groups:
        engines_targets = [key for key in target_rows if key[:2] == arm]
        chosen = sorted(engines_targets, key=lambda key: (
            sum(row["classification"] == "original_top1_hit" for row in target_rows[key]), key[2]
        ))[:5]
        worst[arm] = [(key[2], counts(target_rows[key])) for key in chosen]

    pairs = []
    for low in groups["fd-cpu", "low"]:
        high = indexed[low["target"], "fd-cpu", "high", low["seed"]]
        if (
            "best_found_minus_crystal_kcal_mol" in low and "best_found_minus_crystal_kcal_mol" in high
            and low["crystal_minimized_direct_rmsd"] <= THRESHOLD
            and high["crystal_minimized_direct_rmsd"] <= THRESHOLD
            and low["objective_sha256"] == high["objective_sha256"]
        ):
            left = low["best_found_minus_crystal_kcal_mol"]
            right = high["best_found_minus_crystal_kcal_mol"]
            pairs.append({"target": low["target"], "seed": low["seed"], "low": left,
                          "high": right, "high_minus_low": right - left})
    positive = {
        arm: distribution([row["best_found_minus_crystal_kcal_mol"] for row in group
                           if row.get("best_found_minus_crystal_kcal_mol", 0.0) > ENERGY_TOLERANCE_KCAL_MOL
                           and row["crystal_minimized_direct_rmsd"] <= THRESHOLD])
        for arm, group in groups.items()
    }
    return {arm: counts(group) for arm, group in groups.items()}, worst, positive, pairs


def render(rows, auxiliary, archive_digests):
    totals, worst, positive, pairs = summarize(rows)
    categories = Counter(row["classification"] for row in rows if row.get("measurement_status") == "matched")
    classified = sum(categories.values())
    missing = sum(tally["missing_coordinates"] for tally in totals.values())
    fd_labels = Counter(row["classification"] for row in rows
                        if row["engine"] == "fd-cpu" and row.get("measurement_status") == "matched")
    vina_labels = Counter(row["classification"] for row in rows
                          if row["engine"] == "vina" and row.get("measurement_status") == "matched")
    crystals = [row for row in auxiliary if row["type"] == "crystal"]
    anchors = [row for row in auxiliary if row["type"] == "anchor"]
    selected_targets = ", ".join(sorted({row["target"].upper() for row in rows if row["selected_sentinel"]}))
    retained = sum(row["measurement"]["feasible"] and row["measurement"]["minimized_direct_rmsd"] <= THRESHOLD
                   for row in crystals)
    anchor_max = {field: max(abs(row["fd_minus_vina"][field]) for row in anchors)
                  for field in ("intermolecular", "intramolecular", "reported_score")}
    lower_rank_scoring_hits = [
        f"{row['target'].upper()} {row['engine']}/{row['preset']} "
        f"({row['original_top9_direct_rmsd']:.3f} Å)"
        for row in rows if row["classification"] == "scoring_or_ranking"
        and row["original_top9_direct_rmsd"] <= THRESHOLD
    ]
    lines = [
        "# Search versus scoring diagnostic", "",
        "The original 24-target development comparison contributes all 1,440 attempts. "
        f"The selected CPU probe matched the archived heavy-atom coordinate hashes for {classified} "
        "original top-1 misses. "
        f"Of those, {categories['search']} were search-consistent, {categories['scoring_or_ranking']} "
        f"scoring/ranking-consistent, {categories['local_rescue']} local rescues, "
        f"{categories['ranking_rescue']} ranking rescues and {categories['ambiguous']} ambiguous. "
        f"The FerrumDock CPU subset had {fd_labels['search']}/{sum(fd_labels.values())} search-consistent "
        f"and {fd_labels['scoring_or_ranking']}/{sum(fd_labels.values())} scoring/ranking-consistent misses. "
        f"Vina high had {vina_labels['scoring_or_ranking']}/{sum(vina_labels.values())} "
        "scoring/ranking-consistent misses. Missing poses leave the dominant failure mode and "
        "required effort to match Vina unresolved across the full development cohort.",
        "",
        "The frozen sample takes the five lowest combined FerrumDock CPU low/high hit counts, "
        "breaking ties by higher Vina high hit count and then target identifier. It chooses the "
        "first shared seed where all three settings completed and missed at top-1. Each target "
        "contributes FerrumDock CPU 4 and 16 chains and Vina exhaustiveness 8. 1EPR was fifth "
        "before checking eligibility and had ten Vina-high timeouts, so 1H1P took its place. "
        f"The selected targets were {selected_targets}, each at seed 42. "
        "Original command failures and original top-1 hits retain their original labels. "
        f"The original scalar archives omit coordinates, leaving {missing} completed misses, including all "
        "CUDA misses, without comparable energies. "
        "[Original comparator](../external_comparator_2026-12-08/RESULTS.md)",
        "",
        "The probe rebuilt FerrumDock from the original source revision and used the original pinned "
        "Vina executable. It checked each ordered heavy-atom pose hash and reused the prepared ligand "
        "topology with coordinates for all retained atoms supplied by the replay. The original "
        "archives did not hash hydrogen coordinates, so their historical identity remains unverified. "
        "No held-out structures were evaluated.",
        "",
        "The common endpoint is the FerrumDock analytic direct Vina-form search objective, "
        "including intermolecular, variable intramolecular and box terms. Every retained pose "
        "and prepared crystal used CPU FP64 direct opt00 with a 128-evaluation local budget. "
        "This common minimization can move poses away from either engine’s original endpoint. "
        "The archive covers only the poses each engine returned. Prior direct "
        "crystal-pose evidence on four fixtures found maximum component differences of "
        "0.0105 kcal/mol intermolecular, 0.0008 kcal/mol intramolecular and 0.0055 kcal/mol "
        "in the reported total against Vina 1.2.7. It does not establish equivalent search "
        "grids, gradients, optimizers or ranking on these targets. "
        "[Crystal-pose comparison](../../../docs/compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison)",
        "",
        f"The repeated four-anchor probe observed maximum absolute differences of {anchor_max['intermolecular']:.4f}, "
        f"{anchor_max['intramolecular']:.4f} and {anchor_max['reported_score']:.4f} kcal/mol for inter, intra and "
        f"reported scores, respectively. The minimized prepared crystal pose was feasible and within 2 Å "
        f"for {retained}/{len(crystals)} development targets. "
        "[Crystal and anchor scalar receipts](crystal_and_anchor.jsonl.xz)",
        "",
        "Search-consistent misses require the minimized crystal pose to remain within 2 Å "
        "and have an objective more than 0.05 kcal/mol below that of the best minimized "
        "returned pose. If a wrong pose scores better by more than that band, the result is "
        "consistent with scoring or ranking under the common objective. This label takes precedence "
        "even when another returned pose is near-native. A top-1 local rescue means the original winner "
        "converges to within 2 Å. A ranking rescue is a remaining case with a lower-ranked hit before "
        "or after minimization. "
        "Crystal escape, numerical ties and infeasibility of the crystal or lowest-objective "
        "returned endpoint make the energy diagnosis ambiguous. Infeasible higher-objective "
        "ranks are recorded separately. Local minima "
        "under a finite common optimizer budget do not establish global minima. "
        "RMSD is direct receptor-frame heavy-atom RMSD.",
        "",
    ]
    if lower_rank_scoring_hits:
        lines.extend([
            "The scoring/ranking cases with an original lower-ranked hit were "
            + ", ".join(lower_rank_scoring_hits) + ".",
            "",
        ])
    lines.extend([
        "| Engine / preset | Attempts | Original failures | Top-1 hits | Missing coords | Hash mismatch | Probe failure | Local rescue | Ranking rescue | Search | Scoring/ranking | Ambiguous |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    def append_counts(label, tally):
        cells = " | ".join(str(tally[key]) for key in CLASSIFICATIONS)
        lines.append(f"| {label} | {sum(tally.values())} | {cells} |")

    for arm, tally in sorted(totals.items()):
        append_counts(" / ".join(arm), tally)
    lines.extend([
        "", "## Five lowest top-1 hit counts per setting", "",
        "Targets are ordered by the original hit count over all ten seeds, then by target identifier.",
        "",
        "| Engine / preset / target | Attempts | Original failures | Top-1 hits | Missing coords | Hash mismatch | Probe failure | Local rescue | Ranking rescue | Search | Scoring/ranking | Ambiguous |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, targets in sorted(worst.items()):
        for target, tally in targets:
            append_counts(" / ".join((*arm, target)), tally)
    lines.extend([
        "", "## Objective gaps in the exact subset", "",
        "Positive gaps above the 0.05 kcal/mol band use coordinate-verified feasible pairs "
        "whose minimized crystal remains within 2 Å. A positive gap can coexist with a "
        "returned near-native candidate, indicating a crystal energy gap even when search "
        "reached near-native geometry. The paired contrast uses shared "
        "target/seed, identical objective fingerprints, feasible endpoints and a minimized crystal "
        "within 2 Å at both FerrumDock CPU chain budgets.",
        "",
        "| Engine / preset | Positive gaps | Min | Median | P90 | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, values in sorted(positive.items()):
        stats = " | ".join(f"{values[k]:.4f}" if values["observed"] else "Unavailable"
                           for k in ("min", "median", "p90", "max"))
        lines.append(f"| {' / '.join(arm)} | {values['observed']} | {stats} |")
    signs = defaultdict(Counter)
    for row in rows:
        if "gap_sign" in row:
            signs[row["engine"], row["preset"]][row["gap_sign"]] += 1
    lines.extend([
        "", "Raw gap signs are retained independently of rescue categories and the ±0.05 kcal/mol band.",
        "", "| Engine / preset | Negative | Zero | Positive |",
        "| --- | ---: | ---: | ---: |",
    ])
    for arm, tally in sorted(signs.items()):
        lines.append(f"| {' / '.join(arm)} | {tally['negative']} | {tally['zero']} | {tally['positive']} |")
    if pairs:
        lines.extend([
            "", "| Target / seed | 4 chains gap | 16 chains gap | 16 minus 4 |",
            "| --- | ---: | ---: | ---: |",
        ])
        for row in pairs:
            lines.append(f"| {row['target']} / {row['seed']} | {row['low']:.4f} | "
                         f"{row['high']:.4f} | {row['high_minus_low']:.4f} |")
        lines.extend([
            "", "| Paired distribution (kcal/mol) | Min | Median | P90 | Max |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for name, field in (("4 chains", "low"), ("16 chains", "high"), ("16 minus 4", "high_minus_low")):
            stats = distribution([row[field] for row in pairs])
            values = " | ".join(f"{stats[key]:.4f}" for key in ("min", "median", "p90", "max"))
            lines.append(f"| {name} | {values} |")
        lines.extend(["", f"These {len(pairs)} pairs are a selected sentinel comparison."])
    else:
        lines.extend(["", "No exact comparable 4-versus-16-chain gap pairs were available."])
    lines.extend([
        "", "## Reproduction and evidence", "",
        "From the repository root, set `PANEL_DIR` to the verified frozen panel directory. "
        "Use the included Slurm scripts on a compatible allocation. Lint both before submission "
        "and wait for successful build and measurement accounting before analysis.",
        "",
        "```sh",
        "DIAG=benchmarks/results/search_vs_scoring_diagnostic_2026-12-09",
        "WORK=target/search-vs-scoring-diagnostic",
        'mkdir -p "$WORK/slurm"',
        'PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --cohort > "$WORK/cohort.tsv"',
        'oms slurm-lint "$DIAG/build.sbatch"',
        'oms slurm-lint "$DIAG/measure.sbatch"',
        'BUILD_JOB=$(sbatch --parsable "$DIAG/build.sbatch")',
        'MEASURE_JOB=$(sbatch --parsable --dependency=afterok:"$BUILD_JOB" "$DIAG/measure.sbatch" "$BUILD_JOB" "$PANEL_DIR" "$WORK/cohort.tsv")',
        'RAW="$WORK/measure-$MEASURE_JOB"',
        'REPRO=$(mktemp -d "$WORK/repro-XXXXXX")',
        'PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" '
        '--attempts-out "$REPRO/attempts.jsonl.xz" --results-out "$REPRO/RESULTS.md" "$RAW"/*.jsonl',
        "```",
        "",
        "Slurm array 2843 completed indices 0–2. Indices 3–4 stopped before docking when the "
        "launch evaluated a mutable analyzer during editing. Array 2848 ran those two indices "
        "using a precomputed cohort file. No measured attempts were repeated. The accounting "
        "and both source-stage receipts are recorded in the environment.",
        "",
        "The compressed attempt table preserves every original key. The environment and "
        "checksums identify the reconstruction inputs and artifacts. "
        "[Attempt table](attempts.jsonl.xz) · [Environment](environment.json) · [SHA-256 manifest](SHA256SUMS)",
        "",
    ])
    lines.extend(f"- Original `{name}` SHA-256 `{digest}`." for name, digest in archive_digests.items())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="store_true", help="print selected target and seed as TSV")
    parser.add_argument("--attempts-out", type=Path)
    parser.add_argument("--results-out", type=Path)
    parser.add_argument("measurements", nargs="*", type=Path)
    args = parser.parse_args()
    raw, digests = baseline()
    if args.cohort:
        for target, _, _, seed in sentinel_cohort(raw)[::3]:
            print(f"{target}\t{seed}")
        return
    if not args.attempts_out or not args.results_out or not args.measurements:
        parser.error("provide measurement files and both output paths")
    rows, auxiliary = diagnostic_rows(raw, args.measurements)
    report = render(rows, auxiliary, digests)
    crystal_out = args.attempts_out.with_name("crystal_and_anchor.jsonl.xz")
    with lzma.open(crystal_out, "xt", encoding="utf-8") as stream:
        for row in auxiliary:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    with lzma.open(args.attempts_out, "xt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    with args.results_out.open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
