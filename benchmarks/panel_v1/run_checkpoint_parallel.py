#!/usr/bin/env python3
"""Run the fixed-evaluation checkpoint panel in parallel across targets on Linux."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ARMS = tuple(f"mc_checkpoint_{policy}" for policy in ("continue", "fresh", "energy", "csa"))


def validate_shard_plan(header, target):
    seeds = header.get("seeds")
    caps = header.get("evaluation_caps")
    repeats = header.get("repeats")
    for values, minimum in ((seeds, 0), (caps, 1)):
        if (not isinstance(values, list) or not values or
                any(type(value) is not int or value < minimum for value in values) or
                len(set(values)) != len(values)):
            raise ValueError(f"{target}: invalid seeds or evaluation caps")
    if type(repeats) is not int or repeats < 1:
        raise ValueError(f"{target}: invalid repeat count")
    expected = len(seeds) * len(caps) * repeats * len(ARMS)
    if type(header.get("expected_runs")) is not int or header["expected_runs"] != expected:
        raise ValueError(f"{target}: declared run count differs from scientific plan")
    return set(seeds), set(caps), repeats


def copy_shard(src, dest, target, seeds, caps, repeats):
    fixture_seen = False
    cohorts = set()
    runs = {}
    complete = False
    for line in src:
        record = json.loads(line)
        kind = record["record"]
        if complete:
            raise ValueError(f"{target}: trailing data after completion")
        if kind == "completion":
            complete = record.get("completed") is True
            if not complete:
                raise ValueError(f"{target}: unsuccessful completion")
            continue
        if kind in ("fixture", "cohort", "run") and record.get("complex") != target:
            raise ValueError(f"{target}: unexpected target in {kind}")
        if kind == "fixture":
            if fixture_seen:
                raise ValueError(f"{target}: duplicate fixture")
            fixture_seen = True
        elif kind == "cohort":
            seed = record.get("seed")
            if type(seed) is not int or seed not in seeds or seed in cohorts:
                raise ValueError(f"{target}: unexpected or duplicate cohort")
            cohorts.add(seed)
        elif kind == "run":
            seed, cap, repeat = (record.get(k) for k in ("seed", "evaluation_cap", "repeat"))
            arm = record.get("strategy")
            run_id = record.get("run_id")
            if (type(seed) is not int or seed not in seeds or type(cap) is not int or cap not in caps or
                    type(repeat) is not int or not 0 <= repeat < repeats or arm not in ARMS or
                    run_id != f"{target}-{seed}-{cap}-{repeat}-{arm}" or run_id in runs):
                raise ValueError(f"{target}: duplicate or unplanned run {run_id}")
            counts = {}
            for selection in ("common", "native"):
                summary = record.get(selection + "_output")
                count = summary.get("returned_count") if isinstance(summary, dict) else None
                if type(count) is not int or count < 0:
                    raise ValueError(f"{run_id}: invalid {selection} output count")
                counts[selection] = (0, count)
            runs[run_id] = counts
        elif kind == "candidate":
            run_id = record.get("run_id")
            selection = record.get("selection")
            counts = runs.get(run_id) if isinstance(run_id, str) else None
            if counts is None or selection not in ("common", "native"):
                raise ValueError(f"{target}: unexpected candidate for {run_id}/{selection}")
            seen, expected = counts[selection]
            candidate = record.get("candidate")
            rank = candidate.get("rank") if isinstance(candidate, dict) else None
            if seen >= expected or type(rank) is not int or rank != seen + 1:
                raise ValueError(f"{run_id}: excess or out-of-order {selection} candidate")
            counts[selection] = (rank, expected)
        else:
            raise ValueError(f"{target}: unexpected record {kind}")
        dest.write(line)
    expected = len(seeds) * len(caps) * repeats * len(ARMS)
    if not complete or not fixture_seen or cohorts != seeds or len(runs) != expected:
        raise ValueError(f"{target}: incomplete shard ({len(runs)}/{expected} runs)")
    if any(seen != count for counts in runs.values() for seen, count in counts.values()):
        raise ValueError(f"{target}: missing candidate rows")


def merge_outputs(shards, output, workers):
    """Stream target results in request order and publish one complete JSONL."""
    temporary = shards[0][1].parent / "combined.jsonl"
    common = None
    with temporary.open("xb") as dest:
        for target, path in shards:
            with path.open("rb") as src:
                header = json.loads(src.readline())
                if (header.get("record") != "protocol" or header.get("complexes") != [target]
                        or header.get("schema") != "fd-search-policy-cpu-checkpoint-v1"
                        or header.get("budget_mode") != "evaluations" or header.get("arms") != list(ARMS)):
                    raise ValueError(f"{target}: unexpected benchmark protocol")
                seeds, caps, repeats = validate_shard_plan(header, target)
                del header["complexes"]
                expected = header.pop("expected_runs")
                if common is None:
                    common = (header, expected)
                    whole = dict(header, complexes=[name for name, _ in shards],
                                 expected_runs=expected * len(shards), parallel_target_workers=workers)
                    dest.write((json.dumps(whole, separators=(",", ":")) + "\n").encode())
                elif (header, expected) != common:
                    raise ValueError(f"{target}: mismatched shard configuration")

                # Candidate coordinates stay in their original byte representation.
                # The full scientific auditor independently checks the merged artifact.
                copy_shard(src, dest, target, seeds, caps, repeats)
        dest.write(b'{"record":"completion","completed":true}\n')
    # Both paths share a filesystem. A competing run cannot replace an existing result.
    os.link(temporary, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path, help="release search_policy_bench binary")
    parser.add_argument("--complexes", required=True, help="comma-separated target IDs in desired output order")
    parser.add_argument("--jobs", required=True, type=int, help="maximum concurrent single-threaded targets")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="-- followed by ordinary benchmark options")
    args = parser.parse_args()
    options = args.options[1:] if args.options[:1] == ["--"] else args.options
    reserved = {"--arms", "--complexes", "--output", "--grid-threads", "--time-budgets-ms",
                "--time-eval-cap", "--matched-lga", "--cuda-device-ordinal", "--help"}
    if reserved.intersection(options):
        parser.error("pass fixed-budget scientific options only; the launcher owns arms, targets, threads and outputs")
    targets = args.complexes.split(",")
    if not all(targets) or len(set(targets)) != len(targets) or args.jobs < 1:
        parser.error("positive --jobs and unique, nonempty target IDs required")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    workers = min(args.jobs, len(targets), len(os.sched_getaffinity(0)))
    bench = args.benchmark.resolve()
    with TemporaryDirectory(dir=args.output.parent) as temp:
        shards = [(target, Path(temp) / f"{index}.jsonl") for index, target in enumerate(targets)]

        def run(shard):
            target, path = shard
            subprocess.run([bench, "--arms", ",".join(ARMS), "--complexes", target,
                            "--grid-threads", "1", *options, "--output", path], check=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            submitted = [pool.submit(run, shard) for shard in shards]
            try:
                for future in as_completed(submitted):
                    future.result()
            except BaseException:
                for future in submitted:
                    future.cancel()
                raise
        merge_outputs(shards, args.output, workers)


if __name__ == "__main__":
    main()
