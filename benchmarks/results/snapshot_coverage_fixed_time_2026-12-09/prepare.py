#!/usr/bin/env python3
"""Freeze a target-matched control cohort from the checksummed #154 archive."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "candidate_diversity_audit_2026-12-09"
TARGETS = HERE.parent / "external_comparator_2026-12-08" / "targets.txt"
SEEDS = range(42, 52)
CONTROL_SEED = "snapshot-coverage-2026-12-09-v1"


def priority(key, phase):
    target, seed = key
    payload = f"{CONTROL_SEED}:{phase}:{target}:{seed}".encode("ascii")
    return hashlib.sha256(payload).digest(), key


def cohort():
    archive = PRIOR / "live_attempts.jsonl.xz"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksums = dict((name.removeprefix("*"), sha) for sha, name in
                     (line.split(maxsplit=1) for line in (PRIOR / "SHA256SUMS").read_text().splitlines()))
    if checksums.get(archive.name) != digest:
        raise ValueError("#154 audit archive checksum mismatch")
    targets = TARGETS.read_text().split()
    expected = {(target, seed) for target in targets for seed in SEEDS}
    rows = {}
    with lzma.open(archive, "rt") as source:
        for line in source:
            row = json.loads(line)
            key = row["target"], row["seed"]
            if key not in expected or key in rows or row["status"] != "success" or not row["historical_parity"]["exact"]:
                raise ValueError(f"unexpected #154 audit row {key}")
            rows[key] = row
    if len(targets) != 24 or len(set(targets)) != 24 or set(rows) != expected:
        raise ValueError("incomplete #154 audit archive")
    cases = {key for key, row in rows.items() if row["attempt_bottleneck"] == "absent_exposed_ingress"}
    if len(cases) != 73 or any(rows[key]["ingress_near_native_count"] != 0 or
                               min(rows[key]["archived_ranked_rmsd"]) <= 2 for key in cases):
        raise ValueError("expected 73 #154 misses with no exposed near-native")
    available = expected - cases
    unmatched = set(cases)
    matches = {}
    for label, predicate in (
        ("control_same_target", lambda case, control: case[0] == control[0]),
        ("control_same_seed", lambda case, control: case[1] == control[1]),
        ("control_fallback", lambda case, control: True),
    ):
        for case in sorted(unmatched, key=lambda key: priority(key, label + "-case")):
            pool = [key for key in available if predicate(case, key)]
            if pool:
                control = min(pool, key=lambda key: priority(key, label))
                matches[case] = label, control
                available.remove(control)
                unmatched.remove(case)
    if unmatched:
        raise ValueError("insufficient distinct eligible controls")
    attempts = []
    for (target, seed), (label, (peer_target, peer_seed)) in sorted(matches.items()):
        attempts.append(dict(target=target, seed=seed, cohort="case",
                             paired_target=peer_target, paired_seed=peer_seed))
        attempts.append(dict(target=peer_target, seed=peer_seed, cohort=label,
                             paired_target=target, paired_seed=seed))
    return dict(schema="fd-snapshot-cohort-v1", source_sha256=digest,
                control_seed=CONTROL_SEED, target_order=targets, attempts=attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x") as stream:
        json.dump(cohort(), stream, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
