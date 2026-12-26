"""Analyze ordered-by-step resident audit JSONL, not a change to the MC policy.

Usage: resident_basin_audit.py TRACE_ROOT > basins.csv
TRACE_ROOT/<target>/ contains trace.gz (candidate audit JSONL without prefix)
and manifest.json. Best-state geometry is a proxy, not proof of a shared minimum.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np


def leaders(states, cutoff):
    # Non-transitive greedy clustering: lower energy wins, then lower chain ID.
    order = sorted(states, key=lambda i: (states[i]['objective'], i))
    xyz = np.array([states[i]['heavy_coords'] for i in order])
    if xyz.ndim != 3 or xyz.shape[2] != 3 or not np.isfinite(xyz).all() or not np.isfinite(
            [states[i]['objective'] for i in order]).all():
        raise ValueError('invalid state')
    keep = []
    available = np.ones(len(order), dtype=bool)
    for j, chain in enumerate(order):
        if available[j]:
            keep.append(chain)
            available &= np.square(xyz - xyz[j]).sum(axis=2).mean(axis=1) >= cutoff**2
    return keep


def snapshots(records, chains, steps):
    current = {}
    result = []
    for row in records:
        if row['kind'] == 'observation' and row['role'] == 'best':
            i = row['chain_id']
            if row['step'] != len(result) or not 0 <= i < chains:
                raise ValueError('wrong snapshot identity')
            current[i] = row
        elif row['kind'] == 'observed_step':
            if row['step'] != len(result):
                raise ValueError('missing observation step')
            result.append(current.copy())
    if len(result) != steps + 1:
        raise ValueError('incomplete trajectory')
    return result


def analyze(path):
    manifest = json.loads(path.with_name('manifest.json').read_text())
    cfg = manifest['configuration']
    if (cfg['exhaustiveness'], cfg['mc_steps_per_chain'], cfg['local_max_evaluations'], cfg['seed']) != (128, 30, 128, 42):
        raise ValueError('unexpected schedule')
    with gzip.open(path, 'rt') as f:
        history = snapshots(map(json.loads, f), 128, 30)
    final = history[-1]
    for cutoff in (1., 2.):
        final_leaders = leaders(final, cutoff)
        for step in (0, 5, 10, 15, 20, 30):
            states = history[step]
            if not states:
                raise ValueError('no feasible chain bests')
            kept = leaders(states, cutoff)
            duplicates = states.keys() - set(kept)
            yield dict(target=path.parent.name, torsions=manifest['inputs']['ligand']['active_torsion_count'],
                       cutoff=cutoff, step=step, observed=len(states), representatives=len(kept),
                       duplicates=len(duplicates), duplicate_later_wins=int(final_leaders[0] in duplicates),
                       duplicates_later_top9=len(duplicates.intersection(final_leaders[:9])),
                       best_gain_remaining=states[kept[0]]['objective'] - final[final_leaders[0]]['objective'],
                       total_evaluations=manifest['effort']['total_evaluations'])


if __name__ == '__main__':
    paths = sorted(Path(sys.argv[1]).glob('*/trace.gz'))
    if not paths:
        raise SystemExit('no traces')
    writer = None
    for trace in paths:
        for row in analyze(trace):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, row.keys())
                writer.writeheader()
            writer.writerow(row)
