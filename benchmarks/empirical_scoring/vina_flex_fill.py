"""Frozen two-G1 experiment: preserve the first three modes and tighten tail spacing to 1.5 Å."""
import argparse
from pathlib import Path

import numpy as np

from diversity_audit import centers
from ensemble64 import require
from pool34 import agreement
from vina_pool_gaps import replay, save, summarize
from vina_route_report import outcome


def tail_indices(distance, original):
    """Stable score order, no revisits, no labels. Distances are squared Å."""
    require(original and original == centers(distance.T)[:9], 'baseline center drift')
    if len(original) < 3:
        return original.copy()
    keep = original[:3]
    for i in range(keep[-1] + 1, len(distance)):
        if np.all(distance[i, keep] >= 1.5 ** 2):
            keep.append(i)
            if len(keep) == 9:
                break
    return keep


def compare(pool, chosen, perms, ref):
    ranked = sorted(pool, key=lambda p: p[0])
    index = {id(p): i for i, p in enumerate(ranked)}
    original = [index[id(p)] for p in chosen]
    _, distance = agreement(np.stack([p[1] for p in ranked]), np.asarray(perms))
    tail = tail_indices(distance, original)
    # The evaluation reference enters only after both ID lists are frozen.
    def hit(order):
        return outcome([ranked[i][1] for i in order], ref)[1]
    base, alt = hit(original), hit(tail)
    return dict(base=base, alt=alt, gain=int(alt > base), loss=int(alt < base),
                changed=int(original != tail), base_modes=len(original), tail_modes=len(tail),
                tail_unique_2a=len(centers(distance[np.ix_(tail, tail)].T)))


def report(local, raw, trials, out, dev=False):
    contrasts = {}
    def inspect(target, seed, *args):
        contrasts[target, seed] = compare(*args)
    rows = replay(local, raw, trials, dev, inspect=inspect)
    summaries = list(summarize(rows, dev=dev))
    require(len(contrasts) == len(rows), 'incomplete paired fill')
    for row in rows:
        result = contrasts[row['target'], row['seed']]
        require(row['top9'] == result['base'] and row['top1'] <= result['alt'] <= row['pool_hit'],
                'changed leader or candidate pool')
        row.update(result)
    review = []
    for record in summaries:
        label = record['stratum']
        group = [r for r in rows if label == 'all' or (r['torsions'] >= 8) == (label == '8+')]
        targets = sorted({r['target'] for r in group})
        delta = np.array([np.mean([r['alt'] - r['base'] for r in group if r['target'] == t])
                          for t in targets]) * 100
        draws = np.random.default_rng(20261226).choice(delta, (10000, len(targets)))
        lo, hi = np.percentile(draws.mean(axis=1), [2.5, 97.5])
        counts = {k: sum(r[k] for r in group) for k in next(iter(contrasts.values()))}
        review.append(dict(panel='dev' if dev else 'exposed_held', **record, **counts,
                           delta_pp=delta.mean(), low_pp=lo, high_pp=hi))
    out.mkdir()
    save(out/'summary.csv', review)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('local', 'raw', 'trials', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--dev', action='store_true')
    report(**vars(parser.parse_args()))
