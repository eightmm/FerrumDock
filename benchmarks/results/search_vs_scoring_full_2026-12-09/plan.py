"""Partition the frozen 240 Vina replay attempts into bounded Slurm shards."""

import collections
import json
import lzma
from pathlib import Path


STAGE = Path(__file__).resolve().parents[1] / "external_comparator_2026-12-08"
SEEDS = tuple(range(42, 52))


def main():
    targets = (STAGE / "targets.txt").read_text().splitlines()
    if len(set(targets)) != 24 or len(targets) != 24:
        raise ValueError("expected 24 frozen development targets")
    expected = {(target, seed) for target in targets for seed in SEEDS}
    seconds = {}
    with lzma.open(STAGE / "measure-cpu/runs.jsonl.xz", "rt", encoding="utf-8") as archive:
        for line in archive:
            row = json.loads(line)
            if (row["engine"], row["preset"]) != ("vina", "high"):
                continue
            key = (row["target"], row["seed"])
            if key not in expected or key in seconds:
                raise ValueError(f"unexpected Vina replay key {key}")
            seconds[key] = row["wall_seconds"]
    if set(seconds) != expected:
        raise ValueError("missing frozen Vina measurements")
    shards = [(target, block) for target in targets for block in (SEEDS[:5], SEEDS[5:])]
    attempts = collections.Counter((target, seed) for target, block in shards for seed in block)
    if attempts != collections.Counter(expected):
        raise ValueError("shards must cover each original key once")
    for target, block in sorted(
        shards, key=lambda x: (-sum(seconds[x[0], seed] for seed in x[1]), x)
    ):
        print(target, *block)


if __name__ == "__main__":
    main()
