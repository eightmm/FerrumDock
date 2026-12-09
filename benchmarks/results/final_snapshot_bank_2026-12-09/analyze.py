"""Audit paired final-snapshot bank attempts and publish scalar evidence."""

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

HERE = Path(__file__).resolve().parent
SEEDS = range(42, 52)
ARMS = ("baseline", "admit")
RANKS = (1, 3, 9)
DRAWS = 10_000
BOOT_SEED = 20261209
ARCHIVES = {
    "156": ("snapshot_coverage_fixed_time_2026-12-09",
            "8125e291d6ed8f74259ebcda3d2af2c76550174afa414d1e18968b68e6823509"),
    "152": ("cuda_budget_sweep_2026-12-09",
            "03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208"),
}
WORK = {"chains_requested", "chains_completed", "mc_proposals_requested", "mc_proposals_completed",
        "total_evaluations", "energy_only_evaluations", "total_local_solves", "converged_local_solves",
        "truncated_local_solves", "failed_local_solves", "feasible_candidates_observed",
        "num_modes_requested", "num_modes_written"}
SEARCH_WORK = WORK - {"num_modes_written"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signed_diff(left, right):
    return float(left) - float(right)


def sha(value):
    return value if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) else None


def finite(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def label(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9 ._():+-]{1,150}", value) else None


def read_receipt(path):
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        return {}, "missing"
    except (UnicodeError, OSError, ValueError):
        return {}, "invalid_receipt"
    return (value, None) if isinstance(value, dict) else ({}, "invalid_receipt")


def historical(expected):
    records = {}
    for pr, (directory, proof) in ARCHIVES.items():
        path = HERE.parent / directory / "attempts.jsonl.xz"
        if digest(path) != proof:
            raise ValueError(f"historical #{pr} digest mismatch")
        index = {}
        final_current_cases = set()
        with lzma.open(path, "rt") as stream:
            for row in map(json.loads, stream):
                if (pr == "156" and row.get("lane") == "snapshot" and row.get("cohort") == "case"
                        and row.get("eligible") is True
                        and set(row.get("final_boundary_near_native_roles", {})) == {"current"}):
                    final_current_cases.add((row["target"], row["seed"]))
                if row.get("preset") != "c128-s30" or pr == "156" and row.get("lane") != "fixed_deadline":
                    continue
                key = row["target"], row["seed"]
                if key in index or key not in expected:
                    raise ValueError(f"unexpected #{pr} key {key}")
                index[key] = row
        if set(index) != expected:
            raise ValueError(f"incomplete #{pr} reference")
        if pr == "156":
            if len(final_current_cases) != 9 or not final_current_cases <= expected:
                raise ValueError("unexpected #156 verified final-current cohort")
            for key in final_current_cases:
                index[key]["verified_final_current_case"] = True
        records[pr] = index
    for key in expected:
        canonical, original = records["156"][key], records["152"][key]
        work = original["effort"]
        if not (canonical["status"] == "success" and canonical["archive_effort_match"] is True
                and canonical["archive_ranked_match"] is True
                and canonical["ranked_sha256"] == original["observed_coordinate_payload_sha256"]
                and (canonical["proposals_requested"], canonical["proposals_completed"], canonical["evaluations"])
                == (work["mc_proposals_requested"], work["mc_proposals_completed"], work["total_evaluations"])):
            raise ValueError(f"historical archive parity mismatch for {key}")
    return records


def ledger(value):
    if isinstance(value, dict) and set(value) == WORK and all(type(x) is int and x >= 0 for x in value.values()):
        return value
    return None


def normalize(path, target, seed, arm, shard):
    payload, status = read_receipt(path)
    row = dict(target=target, seed=seed, arm=arm, status=status, wall_seconds=None, effort=None)
    if status:
        return row
    checks = {"schema": "fd-final-snapshot-bank-v1", "target": target, "seed": seed, "arm": arm, "shard": shard}
    status = payload.get("status")
    order = payload.get("order_in_pair")
    if any(payload.get(key) != value for key, value in checks.items()) or status not in ("success", "timeout", "failure"):
        row["status"] = "invalid_receipt"
        return row
    work = ledger(payload.get("effort"))
    row.update(status=status, reason=label(payload.get("reason")), wall_seconds=finite(payload.get("wall_seconds")),
               effort=work, order_in_pair=order if type(order) is int and order in (0, 1) else None,
               shard_first_command=payload.get("shard_first_command") is True,
               shard_first_pair=payload.get("shard_first_pair") is True, binary_sha256=sha(payload.get("binary_sha256")),
               source_seal_sha256=sha(payload.get("source_seal_sha256")),
               ranked_sha256=sha(payload.get("observed_coordinate_payload_sha256")),
               pose_file_sha256=sha(payload.get("pose_file_sha256")))
    if status != "success":
        return row
    rank_hashes = payload.get("rank_heavy_coordinate_sha256")
    rmsds = payload.get("direct_rmsd_by_rank")
    count = payload.get("pose_count")
    bank = payload.get("final_bank")
    ids = payload.get("rank_candidate_ids")
    cfg = payload.get("configuration")
    cuda = payload.get("cuda_execution")
    expected_order = int(ARMS[(shard + seed - 42) % len(ARMS)] != arm)
    valid = (type(count) is int and 1 <= count <= 9 and isinstance(rank_hashes, list) and isinstance(rmsds, list)
             and len(rank_hashes) == len(rmsds) == count and all(sha(value) for value in rank_hashes)
             and all(finite(value) is not None for value in rmsds) and row["ranked_sha256"] and row["binary_sha256"]
             and row["wall_seconds"] is not None and row["order_in_pair"] == expected_order and work
             and payload.get("shard_first_pair") is (seed == 42)
             and payload.get("shard_first_command") is (seed == 42 and expected_order == 0)
             and isinstance(cfg, dict) and cfg.get("rng_policy") == "pcg32-device-splitmix-v1"
             and cfg.get("rmsd_metric") == "direct" and cfg.get("rmsd_cutoff_angstrom") == 2
             and cfg.get("resident_mc_admit_final_current") is (arm == "admit")
             and sha(cfg.get("config_sha256")) and row["source_seal_sha256"]
             and payload.get("fixed_time_archive_sha256") == ARCHIVES["156"][1]
             and payload.get("source_archive_sha256") == ARCHIVES["152"][1]
             and isinstance(cuda, dict) and type(cuda.get("batches_executed")) is int
             and cuda["batches_executed"] >= 0 and sha(cuda.get("ptx_sha256"))
             and isinstance(ids, list) and len(ids) == count and all(type(value) is int and value >= 0 for value in ids)
             and len(set(ids)) == count and payload.get("exit_code") == 0
             and (work["chains_requested"], work["mc_proposals_requested"], work["num_modes_requested"],
                  work["num_modes_written"]) == (128, 3840, 9, count))
    if not valid:
        row["status"] = "invalid_receipt"
        return row
    row.update(rank_sha256=rank_hashes, direct_rmsd_by_rank=rmsds, candidate_ids=ids,
               rng_policy=cfg["rng_policy"], cuda_batches_executed=cuda["batches_executed"],
               ptx_sha256=cuda["ptx_sha256"], config_sha256=cfg["config_sha256"])
    if arm == "admit":
        if not isinstance(bank, dict):
            row["status"] = "invalid_receipt"
            return row
        row["final_bank"] = bank_record(bank, ids)
        if row["final_bank"] is None:
            row["status"] = "invalid_receipt"
    elif bank is not None:
        row["status"] = "invalid_receipt"
    return row


def bank_record(bank, ids):
    added = bank.get("added_candidates")
    first = bank.get("first_admitted_id")
    ranked = bank.get("ranked_admitted")
    if type(added) is not int or not 0 <= added <= 128:
        return None
    if not (first is None and added == 0 or type(first) is int and first >= 0):
        return None
    if bank.get("ranked_candidate_ids") != ids or not isinstance(ranked, list) or not all(type(x) is bool for x in ranked):
        return None
    expected = [first is not None and first <= candidate < first + added for candidate in ids]
    if ranked != expected:
        return None
    return {"added_candidates": added, "first_admitted_id": first,
            "ranked_admitted": [rank for rank, admitted in enumerate(ranked, 1) if admitted]}


def hits(row):
    return {str(k): row["status"] == "success" and min(row["direct_rmsd_by_rank"][:k]) <= 2 for k in RANKS}


def compare(target, seed, before, after, prior156, prior152):
    for row in (before, after):
        row["hits"] = hits(row)
    work, new_work = before["effort"], after["effort"]
    ok = before["status"] == after["status"] == "success"
    paired = (ok and before["binary_sha256"] == after["binary_sha256"] and before["ptx_sha256"] == after["ptx_sha256"]
              and before["source_seal_sha256"] == after["source_seal_sha256"]
              and before["order_in_pair"] != after["order_in_pair"])
    row = dict(target=target, seed=seed, baseline=before, admit=after, validated_pair=paired,
               historical_156_final_current_case=prior156.get("verified_final_current_case") is True,
               plain_full_effort_match=work == new_work if work is not None and new_work is not None else None,
               cuda_batch_count_match=(before["cuda_batches_executed"] == after["cuda_batches_executed"] if paired else None),
               counted_search_effort_match=(all(work[k] == new_work[k] for k in SEARCH_WORK)
                                            if work is not None and new_work is not None else None))
    if before["status"] == "success":
        row["historical_156_ranked_match"] = before["ranked_sha256"] == prior156["ranked_sha256"]
        row["historical_156_work_match"] = (
            work["mc_proposals_requested"], work["mc_proposals_completed"], work["total_evaluations"]
        ) == (prior156["proposals_requested"], prior156["proposals_completed"], prior156["evaluations"])
        row["historical_152_full_effort_match"] = work == prior152["effort"]
    if paired:
        old, new = before["rank_sha256"], after["rank_sha256"]
        changed = [i+1 for i in range(max(len(old), len(new))) if old[i:i+1] != new[i:i+1]]
        ranks = after["final_bank"]["ranked_admitted"]
        first = changed[0] if changed else None
        near_admitted = [rank for rank in ranks if after["direct_rmsd_by_rank"][rank - 1] <= 2]
        row.update(changed_ranks=changed, first_changed_rank=first, admitted_rank_one=1 in ranks,
                   near_native_admitted_ranks=near_admitted,
                   first_changed_rank_source=("admitted" if first in ranks else
                                              "retained_stream" if first and first <= len(new) else
                                              "vacated" if first else None),
                   baseline_winner_new_rank=new.index(old[0])+1 if old[0] in new else None,
                   baseline_winner_displaced=bool(changed and changed[0] == 1),
                   new_top1_rmsd_hit=after["hits"]["1"], old_top1_rmsd_hit=before["hits"]["1"],
                   wall_delta_seconds=signed_diff(after["wall_seconds"], before["wall_seconds"]))
    return row


def environment(raw):
    records = []
    for path in sorted((raw / "environment").glob("*.json")):
        row, status = read_receipt(path)
        if status:
            records.append({"status": status})
            continue
        record = {}
        fields = ("target", "python", "driver", "compute_capability", "binding_method", "gpu_name")
        gpu = row.get("gpu") if isinstance(row.get("gpu"), dict) else {}
        for key in fields:
            value = row.get(key, gpu.get("name" if key == "gpu_name" else key))
            if label(value) is not None:
                record[key] = value
        for key in ("binary_sha256", "ferrumdock_sha256", "source_seal_sha256", "panel_manifest_sha256", "ptx_sha256"):
            if sha(row.get(key)):
                record[key] = row[key]
        for key in ("allocated_logical_cpus", "shard"):
            if type(row.get(key)) is int:
                record[key] = row[key]
        if "allocated_logical_cpus" not in record and isinstance(row.get("affinity"), list):
            record["allocated_logical_cpus"] = len(row["affinity"])
        if isinstance(row.get("seeds"), list) and all(type(seed) is int and seed in SEEDS for seed in row["seeds"]):
            record["seeds"] = row["seeds"]
        records.append(record)
    return sorted(records, key=lambda row: (row.get("shard", -1), json.dumps(row, sort_keys=True)))


def build_environment(path, observed):
    source, status = read_receipt(path)
    revision = source.get("runtime_base_revision")
    binary = sha(source.get("ferrumdock_sha256"))
    source_seal = sha(source.get("source_manifest_sha256"))
    if status or not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision) or not binary or not source_seal:
        raise ValueError("invalid build environment receipt")
    if observed and observed != {binary}:
        raise ValueError("measured binary digest differs from build environment")
    safe = dict(runtime_base_revision=revision, ferrumdock_sha256=binary, source_manifest_sha256=source_seal)
    for command in ("rustc", "cargo"):
        value = source.get(command)
        if isinstance(value, str):
            first = value.partition("\n")[0]
            if re.fullmatch(rf"{command} [0-9]+\.[0-9]+\.[0-9]+ \([a-f0-9]{{7,40}} [0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}\)", first):
                safe[command] = first
    job = source.get("slurm_job_id")
    if isinstance(job, str) and re.fullmatch(r"[0-9]{1,20}", job):
        safe["slurm_job_id"] = job
    return safe


def percentile_interval(samples):
    samples = sorted(samples)
    return [samples[round((len(samples)-1)*p)] for p in (0.025, 0.975)]


def paired_effect(rows, targets, draws, rank):
    key = str(rank)
    by_target = {target: 0 for target in targets}
    gains = losses = 0
    for row in rows:
        before, after = (row[arm]["hits"][key] for arm in ARMS)
        by_target[row["target"]] += int(after) - int(before)
        gains += after and not before
        losses += before and not after
    effects = [100*sum(by_target[target] for target in draw)/len(rows) for draw in draws]
    return 100*(gains-losses)/len(rows), percentile_interval(effects), gains, losses


def latency(rows):
    if not rows:
        return "0 | n/a | n/a | n/a"
    baseline, admit = (statistics.median(row[arm]["wall_seconds"] for row in rows) for arm in ARMS)
    delta = statistics.median(row["wall_delta_seconds"] for row in rows)
    return f"{len(rows)} | {baseline:.4f} | {admit:.4f} | {delta:+.5f}"


def wall_interval(rows, targets, draws):
    blocks = {target: [] for target in targets}
    for row in rows:
        blocks[row["target"]].append(row["wall_delta_seconds"])
    medians = []
    for draw in draws:
        sample = [delta for target in draw for delta in blocks[target]]
        if sample:
            medians.append(statistics.median(sample))
    return percentile_interval(medians) if medians else None


def report(rows, targets):
    rng = random.Random(BOOT_SEED)
    draws = [rng.choices(targets, k=len(targets)) for _ in range(DRAWS)]
    paired = [row for row in rows if row["validated_pair"]]
    status = {arm: Counter(row[arm]["status"] for row in rows) for arm in ARMS}
    total = len(rows)
    effects = {rank: paired_effect(rows, targets, draws, rank) for rank in RANKS}
    changed = [row for row in paired if row["changed_ranks"]]
    rank_one = [row for row in paired if row["admitted_rank_one"]]
    replaces_top1 = [row for row in rank_one if row["baseline_winner_displaced"]]
    rank_one_hits = sum(row["new_top1_rmsd_hit"] for row in rank_one)
    rank_one_gains = sum(row["new_top1_rmsd_hit"] and not row["old_top1_rmsd_hit"] for row in rank_one)
    rank_one_losses = sum(row["old_top1_rmsd_hit"] and not row["new_top1_rmsd_hit"] for row in rank_one)
    full_compared = sum(row["plain_full_effort_match"] is not None for row in rows)
    full_ok = sum(row["plain_full_effort_match"] is True for row in rows)
    search_ok = sum(row["counted_search_effort_match"] is True for row in rows)
    final_current = [row for row in paired if row["historical_156_final_current_case"]]
    final_retained = sum(bool(row["near_native_admitted_ranks"]) for row in final_current)
    final_top1 = sum(1 in row["near_native_admitted_ranks"] for row in final_current)
    timing_ci = wall_interval(paired, targets, draws)
    batch_ok = sum(row["cuda_batch_count_match"] is True for row in paired)
    original_three = sum(row["baseline"]["cuda_batches_executed"] == row["admit"]["cuda_batches_executed"] == 3
                         for row in paired)
    lines = [
        "# Final-snapshot current-state bank admission", "",
        "Paired CUDA resident Monte Carlo runs used 24 frozen development targets and seeds 42–51."
        " Both arms requested 128 chains × 30 proposals, Vina, OPT00, 128 local evaluations and nine output modes."
        " The baseline used default admission. The experimental arm admitted feasible current states from the"
        " already-returned final snapshot. Held-out targets were untouched.", "",
        "## Quality and failures", "",
        f"| Arm | Success / {total} | Timeout | Failure | Invalid | Missing |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        s = status[arm]
        lines.append(f"| {arm} | {s['success']}/{total} | {s['timeout']} | {s['failure']} | "
                     f"{s['invalid_receipt']} | {s['missing']} |")
    lines.extend(["", "| Endpoint | Baseline hits | Admission hits | Gains / losses | Paired Δ pp [95% CI] |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for rank in RANKS:
        a, b = (sum(row[arm]["hits"][str(rank)] for row in rows) for arm in ARMS)
        diff, (low, high), gains, losses = effects[rank]
        lines.append(f"| Top-{rank} | {a}/{total} | {b}/{total} | {gains} / {losses} | "
                     f"{diff:+.2f} [{low:+.2f}, {high:+.2f}] |")
    lines.extend([
        "", "A hit means direct receptor-frame heavy-atom RMSD ≤ 2 Å among the first k returned poses."
        " All planned keys stay in the quality denominator, including command and receipt failures."
        f" Intervals resample the 24 targets with all ten paired seeds, with {DRAWS:,} draws and seed {BOOT_SEED}.",
        "", "## Rank and effort parity", "",
        f"Per-rank heavy-coordinate hashes differed in {len(changed)}/{len(paired)} valid same-binary pairs."
        f" The baseline rank-one hash changed rank or disappeared in"
        f" {sum(row['baseline_winner_displaced'] for row in paired)} pairs.",
        f"Final-snapshot admissions ranked first in {len(rank_one)}/{len(paired)} pairs, including"
        f" {len(replaces_top1)} with a changed rank-one coordinate hash. For those admitted rank-one"
        f" pairs, {rank_one_hits} were near-native, and Top-1 gained {rank_one_gains} hits and lost {rank_one_losses} hits."
        f" The baseline winner remained at a lower rank in"
        f" {sum(row['baseline_winner_new_rank'] not in (None, 1) for row in replaces_top1)}"
        f" and was absent in {sum(row['baseline_winner_new_rank'] is None for row in replaces_top1)}.",
        "First differences by rank and by selected source are recorded in the scalar archive. "
        f"First-difference sources: {', '.join(f'{k} {v}' for k, v in sorted(Counter(row['first_changed_rank_source'] for row in changed).items())) or 'none'}.",
        f"Unmodified manifest effort objects matched in {full_ok}/{full_compared} comparable pairs."
        f" Counted search fields matched in {search_ok}/{full_compared}. The second comparison excludes only"
        " the count of written modes."
        " Full-object mismatches are reported separately.",
        f"CUDA manifest batch counts matched in {batch_ok}/{len(paired)} valid pairs."
        f" Both arms reported the original three batches in {original_three}/{len(paired)} pairs.",
    ])
    for field, name in (("historical_156_ranked_match", "#156 ranked coordinate hashes"),
                        ("historical_156_work_match", "#156 requested/completed proposals and total evaluations"),
                        ("historical_152_full_effort_match", "#152 full historical baseline effort")):
        checked = [row[field] for row in rows if field in row]
        lines.append(f"Current baseline agreed with {name} in {sum(checked)}/{len(checked)} comparable"
                     f" attempts ({len(checked)}/{total} compared).")
    lines.extend([
        "", f"Among #156’s nine prior misses with a verified near-native final-current observation, {len(final_current)}/9"
        f" had a valid pair here. A near-native from the newly admitted candidates was retained in {final_retained}/9"
        f" and ranked first in {final_top1}/9. This subset links attempt keys. It does not establish exact pose identity"
        " with the individual observations in #156.",
        "", "## Command wall time", "",
        "Timing covers each plain docking command through observed process exit. It includes native output"
        " and excludes offline RMSD calculation. The timed admission command includes one scalar lineage receipt"
        " on stderr. The first pair in each shard includes exposure to cold OS or CUDA JIT caches."
        " No extra calibration commands ran. Deltas pair commands within the same target and seed."
        " Positive values mean admission took longer.", "",
        "| Paired subset | Pairs | Baseline median (s) | Admission median (s) | Median paired Δ (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| All valid timed pairs | {latency(paired)} |",
        f"| Baseline ran first | {latency([row for row in paired if row['baseline']['order_in_pair'] == 0])} |",
        f"| Admission ran first | {latency([row for row in paired if row['admit']['order_in_pair'] == 0])} |",
        f"| Excluding first pair per shard | {latency([row for row in paired if not any(row[arm]['shard_first_pair'] for arm in ARMS)])} |",
        "",
        (f"The median paired command delta has a target-clustered 95% interval of"
         f" [{timing_ci[0]:+.4f}, {timing_ci[1]:+.4f}] s over valid pairs. Each bootstrap draw"
         " carries the available paired deltas in each resampled target block."
         if timing_ci else "No valid pairs were available for a command delta interval."),
        "", "## Conclusion", "",
    ])
    delta, (low, high), gains, losses = effects[1]
    if len(paired) != total or full_ok != total or batch_ok != total:
        inference = "Incomplete pairs or unmatched manifest receipts limit the inference."
    elif low == high == 0 and all(not row["baseline_winner_displaced"] for row in paired):
        inference = "Rank-one coordinates matched on every paired attempt. Effects outside this development cohort remain unmeasured."
    elif low <= 0 <= high:
        inference = "The interval includes zero, leaving the direction of the Top-1 effect unresolved."
    else:
        inference = "The interval excludes zero on this development cohort."
    lines.extend([
        f"1. Admission changed Top-1 by {delta:+.2f} percentage points"
        f" [{low:+.2f}, {high:+.2f}], with {gains} gains and {losses} losses.",
        f"2. {inference}",
        f"3. Admitted current states ranked first in {len(rank_one)} valid pairs."
        " The rank and timing tables describe this development configuration.",
        "4. Keep the option diagnostic and preserve default admission pending sufficient independent validation.",
        "5. If deeper candidate recovery warrants follow-up, use a frozen held-out comparison with separate Top-1, Top-9 and timing gates.",
        "", "## Reproduction", "",
        "Use the sealed development inputs, paired runner receipts and environment records for the same binary."
        " [Paired launcher](final-bank.sbatch) · [Worker](final_bank_worker.py) · [Analyzer](analyze.py) · [Scalar attempts](attempts.jsonl.xz) · [Environment](environment.json) ·"
        " [Checksums](SHA256SUMS)", "", "```sh",
        "SUITE=benchmarks/results/final_snapshot_bank_2026-12-09",
        'sbatch "$SUITE/final-bank.sbatch" "$PANEL" "$BINARY" "$RAW" "$SOURCE_SEAL" "$BINARY_SEAL"',
        'build_args=()',
        'if [ -n "${BUILD_ENV:-}" ]; then build_args=(--build-environment "$BUILD_ENV"); fi',
        'python3 -B "$SUITE/analyze.py" --private "$RAW" --out-dir "$OUT" "${build_args[@]}"',
        "```", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--build-environment", type=Path, help="optional release build receipt")
    args = parser.parse_args()
    targets = (HERE.parent / "external_comparator_2026-12-08/targets.txt").read_text().split()
    expected = {(target, seed) for target in targets for seed in SEEDS}
    if len(targets) != 24 or len(expected) != 240:
        raise ValueError("unexpected frozen development panel")
    prior = historical(expected)
    rows = []
    for shard, target in enumerate(targets):
        for seed in SEEDS:
            arms = [normalize(args.private / target / str(seed) / arm / "receipt.json", target, seed, arm, shard)
                    for arm in ARMS]
            rows.append(compare(target, seed, *arms, prior["156"][target, seed], prior["152"][target, seed]))
    shards = environment(args.private)
    meta = dict(schema="fd-final-snapshot-bank-analysis-v1", targets=targets, seeds=list(SEEDS), arms=ARMS,
                analyzer_sha256=digest(Path(__file__)),
                bootstrap=dict(seed=BOOT_SEED, draws=DRAWS, unit="target"),
                reference_archives_sha256={key: value[1] for key, value in ARCHIVES.items()},
                shards=shards)
    if args.build_environment is not None:
        observed = {row[arm]["binary_sha256"] for row in rows for arm in ARMS if row[arm]["status"] == "success"}
        observed.update(row[key] for row in shards for key in ("binary_sha256", "ferrumdock_sha256") if key in row)
        meta["build"] = build_environment(args.build_environment, observed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with lzma.open(args.out_dir / "attempts.jsonl.xz", "wt", encoding="utf-8", newline="\n", preset=6) as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    (args.out_dir / "environment.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.out_dir / "RESULTS.md").write_text(report(rows, targets), encoding="utf-8")
    names = ("RESULTS.md", "attempts.jsonl.xz", "environment.json")
    (args.out_dir / "SHA256SUMS").write_text(
        "".join(f"{digest(args.out_dir / name)}  {name}\n" for name in names), encoding="ascii")


if __name__ == "__main__":
    main()
