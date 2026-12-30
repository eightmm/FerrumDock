"""Replay the pinned CH65/66 held table by prepared torsion count. No docking."""
import argparse
import csv
from pathlib import Path

from vina_held_routes import ARMS, SEEDS, prepared, require, save, sha, summarize

# Both independently verified reports (held1-check and held1-replay).
TRIALS = '0f1d8344a916aa494c7d40e8c0ad1e966a87acdd3da5f4816100f26c79253f2a'


def aggregate(rows, data):
    counts = {}
    for target, item in data.items():
        torsions = {item['selected'][i]['receipt']['torsions'] for i in item['arms']['diverse2']}
        require(len(torsions) == 1, 'prepared torsion count drift')
        count = torsions.pop()
        require(type(count) is int and count >= 0, 'invalid torsion count')
        counts[target] = count
    keys = {(r['target'], r['seed'], r['policy']): r for r in rows}
    expected = {(t, s, a) for t in counts for s in SEEDS for a in ARMS}
    require(len(keys) == len(rows) and keys.keys() == expected, 'incomplete or duplicate trial')
    for r in rows:
        require(0 <= r['top1'] <= r['top9'] <= 1 and r['calls'] > 0 and r['proposals'] > 0,
                'invalid outcome or work')
    for name in ('all', '0-7', '8+'):
        targets = sorted(t for t, n in counts.items() if name == 'all' or (n >= 8) == (name == '8+'))
        require(targets, 'empty stratum')
        subset = [keys[t,s,a] for t in targets for s in SEEDS for a in ARMS]
        for result in summarize(subset, targets):
            arm = result['policy']
            pairs = [(keys[t,s,'plain'], keys[t,s,arm]) for t in targets for s in SEEDS]
            for k in ('calls', 'proposals'):
                result['plain_'+k] = sum(a[k] for a,b in pairs)
                result[k] = sum(b[k] for a,b in pairs)
                result['unequal_'+k] = sum(a[k] != b[k] for a,b in pairs)
            yield dict(stratum=name, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'trials', 'output'):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    require(sha(args.trials) == TRIALS, 'held trial hash drift')
    with args.trials.open(newline='') as f:
        rows = [{k: v if k in ('target', 'policy') else int(v) for k,v in row.items()}
                for row in csv.DictReader(f)]
    result = list(aggregate(rows, prepared(args.root)))
    args.output.mkdir()
    save(args.output/'summary.csv', result)


if __name__ == '__main__':
    main()
