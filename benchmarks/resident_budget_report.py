"""Summarize matched ordered-MC panel or timing runs; failures stay in denominators."""
import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
from statistics import median

from run_external_panel import bootstrap_target_cluster_ci


def hit(row, metric):
    if row['status'] != 'completed':
        return 0
    value = float(row[metric])
    if not math.isfinite(value) or value < 0:
        raise ValueError('invalid RMSD')
    return int(value <= 2.0)


def pareto(rows):
    # Equal values do not dominate each other. Wall includes failed tasks.
    def objectives(r):
        return (-r['wall_s'], r['top1'], r['top9'])

    for r in rows:
        a = objectives(r)
        r['frontier'] = not any(a != (b := objectives(other)) and all(x <= y for x, y in zip(a, b))
                                for other in rows)


def summarize(rows, quality, draws=10000):
    groups = defaultdict(dict)
    fingerprints = set()
    for row in rows:
        policy = row.get('policy', 'fixed')
        cap = 'auto' if policy.startswith('complexity') else row['local']
        name = f"{policy}:{row['chains']}x{row['steps']}x{cap}"
        key = row['target'], row['seed'], row['repeat']
        if key in groups[name]:
            raise ValueError('duplicate trial')
        if row['status'] == 'completed':
            fingerprints.add(row['ptx'])
            if quality and row['method'] != 'rdkit_chiral_substruct':
                raise ValueError('incompatible symmetry method')
        groups[name][key] = row
    if len(fingerprints) != 1 or 'fixed:1024x15x128' not in groups:
        raise ValueError('one PTX identity and a fixed control required')
    control = groups['fixed:1024x15x128']
    result = []
    for arm, records in groups.items():
        if records.keys() != control.keys():
            raise ValueError('unpaired cohort')
        batches = defaultdict(set)
        for (target, seed, repeat), row in records.items():
            batches[seed, repeat].add((row['run'], float(row['batch_wall'])))
        if any(len(b) != 1 for b in batches.values()):
            raise ValueError('inconsistent batch timing')
        times = [next(iter(b))[1] for b in batches.values()]
        if any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError('invalid batch timing')
        n = len(records)
        completed = sum(r['status'] == 'completed' for r in records.values())
        out = dict(arm=arm, tasks=n, completed=completed, wall_s=round(sum(times), 5),
                   median_batch_s=round(median(times), 5), completed_per_s=round(completed/sum(times), 4))
        for field in ('total_evaluations', 'direct_calls', 'mc_proposals_completed', 'total_local_solves',
                      'truncated_local_solves', 'failed_local_solves', 'converged_local_solves'):
            values = [r.get(field, '0' if field == 'direct_calls' and not arm.split(':')[0].endswith('direct') else '')
                      for r in records.values()]
            out[field] = sum(map(int, values)) if all(v not in ('', None) for v in values) else None
        if quality:
            for k in ('top1', 'top9'):
                metric = k + '_sym_rmsd'
                out[k] = sum(hit(r, metric) for r in records.values())
                out[k + '_direct'] = sum(hit(r, k + '_direct_rmsd') for r in records.values())
                pairs = defaultdict(list)
                for key, row in records.items():
                    pairs[key[0]].append(hit(row, metric) - hit(control[key], metric))
                deltas = [(sum(v), len(v)) for v in pairs.values()]
                out[k + '_delta_pp'] = round(100 * sum(d for d, _ in deltas) / n, 2)
                out[k + '_lo_pp'], out[k + '_hi_pp'] = bootstrap_target_cluster_ci(deltas, draws)
        result.append(out)
    if quality:
        pareto(result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--quality', action='store_true')
    args = parser.parse_args()
    with args.results.open() as stream:
        table = summarize(csv.DictReader(stream), args.quality)
    with args.results.with_name('summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, table[0].keys())
        writer.writeheader()
        writer.writerows(table)
