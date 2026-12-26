"""Frozen 820-task cooperative replay. Change separation only, not the hit threshold."""
import argparse
import csv
import json
from pathlib import Path

from run_frozen_ablation import REPO, SC05_RUNS, sc05_archive, sc05_bank
from run_p5_search_ablation import bootstrap_ci_pp, atomic_json, digest

CUTOFFS = (2.0, 1.0, 1.5, 2.5)
DEPTHS = (1, 3, 9, 20, 50)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--runs', type=Path, default=SC05_RUNS)
    p.add_argument('--targets', type=Path, default=REPO/'data/local/panel_v2/targets')
    args = p.parse_args()
    args.out.mkdir()
    archive, cases, pins, config = sc05_archive()
    source = archive.source
    sel = source.selection
    panel = source.panel()
    orders = args.out/'orders.jsonl'
    with orders.open('x') as stream:
        for (t, seed) in cases:
            bank = sc05_bank(source, config, pins, args.runs, args.targets/t, t, seed)
            by_cut = {str(c): sel._select(bank.candidates, config.modes, cutoff=c)[0]
                      if c != 2 else bank.published for c in CUTOFFS}
            print(json.dumps(dict(target=t, seed=seed, bank=pins[t,seed][0], orders=by_cut)), file=stream)
    seal = digest(orders)
    atomic_json(args.out/'seal.json', dict(orders=seal, script=digest(__file__), depths=DEPTHS, cutoffs=CUTOFFS))
    # References enter only after the full candidate-ID roster has been sealed.
    result = []
    with orders.open() as stream:
        for line, ((t, seed), expected) in zip(stream, cases.items(), strict=True):
            row = json.loads(line)
            source.require((row['target'], row['seed'], row['bank']) == (t, seed, pins[t,seed][0]), 'seal drift')
            d = args.targets/t
            bank = sc05_bank(source, config, pins, args.runs, d, t, seed)
            case = source.bench.load_case(d)
            source.check_files(case, panel[t])
            ref = sel._coordinates([case[-1][i] for i in bank.serials], len(bank.serials))
            hits = {cid for cid,r in bank.candidates.items() if sel._rmsd(r['heavy_coords'], ref) <= 2.0}
            source.require(len(hits) == int(expected['eligible_hits']), 'eligibility drift')
            ranks = {cut:archive.first(order, hits) for cut,order in row['orders'].items()}
            source.require(ranks['2.0'] == int(expected['first_hit']), 'baseline publication drift')
            result.append(dict(target=t, seed=seed, eligible=int(bool(hits)), **ranks))
    source.require(digest(orders) == seal and len(result) == 820, 'incomplete sealed replay')
    with (args.out/'ranks.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    summary = dict(n=len(result), eligible=sum(row['eligible'] for row in result), arms={})
    for cutoff in map(str, CUTOFFS):
        stats = {}
        for depth in DEPTHS:
            gains = losses = total = 0
            clusters = {}
            for r in result:
                hit = 0 < r[cutoff] <= depth
                delta = int(hit) - int(0 < r['2.0'] <= depth)
                total += hit
                gains += delta > 0
                losses += delta < 0
                clusters.setdefault(r['target'], []).append(delta)
            ci = bootstrap_ci_pp([(sum(d), len(d)) for d in clusters.values()], seed=20261226)
            stats[str(depth)] = dict(hits=total, gains=gains, losses=losses, ci95_pp=ci)
        summary['arms'][cutoff] = stats
        print(cutoff, [s['hits'] for s in stats.values()], stats['50'])
    atomic_json(args.out/'summary.json', summary)


if __name__ == '__main__':
    main()
