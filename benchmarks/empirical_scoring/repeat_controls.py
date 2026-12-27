#!/usr/bin/env python3
"""Replay three stock and three diagnostic PR371 runs, retaining initial failures."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

from replay_wave import (REPO, actually_grouped, atomic_json, check, cuda_science,
                         digest, load, reduce_run)


def audit(roots, out, targets_dir=REPO/'data/local/panel_v2/targets'):
    runs, matrices, builds = {}, {}, {}
    baseline = None
    for index, folder in enumerate(roots):
        arm = 'stock' if index < 3 else 'probe'
        label = arm + str(index % 3 + 1)
        plan = load((folder/'plan.json').read_text())
        identity = {k: plan[k] for k in ('panel_sha256', 'targets', 'device_ordinal', 'cells',
                                         'seeds', 'modes', 'timeout', 'cuda_visible_devices')}
        if baseline is None:
            baseline = identity
        check(identity == baseline, 'inconsistent panel or controls')
        path = folder/'attempts.jsonl'
        before = digest(path)
        records, _, issues, ptx = reduce_run(folder, targets_dir)
        check(len(records) == 160 and len(ptx) == 1 and
              all(r['status'] == 'completed' for r in records), 'incomplete controls')
        build = (plan['binary_sha256'], ptx[0])
        check(builds.setdefault(arm, build) == build, 'build drift within arm')
        rows = {(r['target'], r['seed'], r['mode'], r['cap']): r
                for r in map(load, path.read_text().splitlines())}
        check(digest(path) == before and len(rows) == 160, 'attempts changed during replay')
        grouped = sum(actually_grouped(r['steric_cooperative']) for key, r in rows.items()
                      if key[2] == 'batch')
        runs[label] = dict(issues=issues, grouped=grouped, attempts_sha256=before,
                           plan_sha256=digest(folder/'plan.json'))
        matrices[label] = {key: cuda_science(row) for key, row in rows.items()}
    check(len(set(builds.values())) == 2, 'distinct builds required')
    out.mkdir()
    with (out/'paired.csv').open('x') as stream:
        writer = csv.writer(stream)
        writer.writerow(['left', 'right', 'target', 'seed', 'mode', 'cap', 'outputs_changed',
                         'effort_changed', 'steric_changed'])
        for a, b in combinations(matrices, 2):
            check(matrices[a].keys() == matrices[b].keys(), 'different case sets')
            for key, x in sorted(matrices[a].items()):
                writer.writerow([a, b, *key, *(int(p != q) for p, q in zip(x, matrices[b][key], strict=True))])
    atomic_json(out/'repeats.json', dict(builds=builds, runs=runs, pairs_sha256=digest(out/'paired.csv')))
    return any(r['issues'] or r['grouped'] != 48 for r in runs.values()) or any(
        matrices[f'{a}1'] != matrices[f'{a}{i}'] for a in builds for i in (2, 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('runs', nargs=6, type=Path, help='stock 1–3 followed by probe 1–3')
    parser.add_argument('--targets-dir', type=Path, default=REPO/'data/local/panel_v2/targets')
    args = parser.parse_args()
    raise SystemExit(3 if audit(args.runs, args.out, args.targets_dir.resolve()) else 0)
