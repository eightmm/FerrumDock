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
                runs = 0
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
                    if kind in ("run", "fixture", "cohort"):
                        if record.get("complex") != target:
                            raise ValueError(f"{target}: unexpected target in {kind}")
                        runs += kind == "run"
                    elif kind != "candidate":
                        raise ValueError(f"{target}: unexpected record {kind}")
                    dest.write(line)
                if not complete or runs != expected:
                    raise ValueError(f"{target}: incomplete shard ({runs}/{expected} runs)")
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
