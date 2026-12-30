"""Attribute exposed CH65 two-G1 misses after selection, never using RMSD to select."""
import argparse
import csv
import json
from pathlib import Path

import vina_held_routes as held
from conf33 import read, save, sha
from ensemble64 import require
from vina_flex_report import TRIALS
from vina_route_report import decode_gpu, lib, outcome, references, symmetry

SEAL = '2486f401ee1c0a9c39b0a6b20bdf0bc5fd7f52dffa9cb1a3eb1c866758fbaab9'


def gaps(pool, chosen, ref, keys):
    # Stream-local candidate IDs can collide across streams.
    ids = {(p[3], p[4]) for p in pool}
    require(len(ids) == len(pool) and len(set(keys)) == 2 and {p[3] for p in pool} == set(keys),
            'invalid stream or candidate identity')
    require(0 < len(chosen) <= 9 and len({id(p) for p in chosen}) == len(chosen)
            and {id(p) for p in chosen} <= {id(p) for p in pool}, 'invalid selection')
    ranked = sorted(pool, key=lambda p: p[0])
    require(chosen[0] is ranked[0] and ref is not None, 'leader drift or missing reference')
    hits = {id(p) for p in pool if outcome([p[1]], ref)[0]}
    selected = any(id(p) in hits for p in chosen)
    raw = any(id(p) in hits for p in ranked[:9])
    streams = {p[3] for p in pool if id(p) in hits}
    # Greedy fill visits candidates in stable score order and stops at nine.
    # For a pool-only miss, was a hit visited and suppressed, or never reached?
    ranks = {id(p):i for i,p in enumerate(ranked)}
    chosen_ranks = [ranks[id(p)] for p in chosen]
    require(chosen_ranks == sorted(chosen_ranks), 'nonmonotone selection')
    visited = chosen_ranks[-1]+1 if len(chosen)==9 else len(ranked)
    pool_only = bool(hits) and not selected
    suppressed = pool_only and any(ranks[key] < visited for key in hits)
    return dict(top1=int(id(chosen[0]) in hits), top9=int(selected), pool_hit=int(bool(hits)),
                pool_only=int(pool_only), absent=int(not hits),
                hit_suppressed=int(suppressed), all_hits_beyond_cut=int(pool_only and not suppressed),
                fill_gain=int(selected and not raw), fill_loss=int(raw and not selected),
                first_only=int(streams == {keys[0]}), second_only=int(streams == {keys[1]}),
                both=int(len(streams) == 2), candidates=len(pool), selected=len(chosen))


def summarize(rows):
    require(len(rows) == 39*len(held.SEEDS) and len({r['target'] for r in rows}) == 39,
            'incomplete panel')
    for label in ('all', '0-7', '8+'):
        group = [r for r in rows if label == 'all' or (r['torsions'] >= 8) == (label == '8+')]
        targets = {r['target'] for r in group}
        require(group and len(group) == len(targets)*len(held.SEEDS) and
                {(r['target'],r['seed']) for r in group} == {(t,s) for t in targets for s in held.SEEDS},
                'incomplete target or inconsistent stratum')
        sums = {k:sum(r[k] for r in group) for k in group[0] if k not in ('target','seed','torsions')}
        missing = [sum(r['absent'] for r in group if r['target']==t) for t in targets]
        yield dict(stratum=label, targets=len(targets), trials=len(group), **sums,
                   targets_any_absent=sum(n>0 for n in missing),
                   targets_always_absent=sum(n==len(held.SEEDS) for n in missing))


def report(local, raw, trials, out):
    require(__debug__, 'assertions required')
    require(sha(trials) == TRIALS and sha(raw/'seal.json') == SEAL and
            read(raw/'seal.json') == {k:sha(raw/k) for k in ('plan.json','attempts.jsonl')}, 'receipt drift')
    plan = read(raw/'plan.json')
    require(plan['inputs'] == held.SOURCES and plan['source'] == sha(Path(held.__file__)) and
            plan['routes'] == sha(Path(held.routes.__file__)), 'producer drift')
    with trials.open(newline='') as f:
        expected = {(r['target'],int(r['seed']),r['policy']):r for r in csv.DictReader(f)}
    lib.pi.load_backend()
    data = held.prepared(local/'coop-csa-20261228')
    graphs = {t:symmetry(v['smiles']) for t,v in data.items()}
    refs = {t:references(local,'panel',t,v,*graphs[t]) for t,v in data.items()}
    rows = []
    attempts = map(json.loads,(raw/'attempts.jsonl').read_text().splitlines())
    for (seed,arm,build),record in zip(held.order(),attempts,strict=True):
        # The verified cross-build trial table counted only build 0. Do not pool repeats.
        if arm != 'two_g1' or build != 0:
            continue
        folder = raw/f'{arm}-{seed}-{build}'
        require((record['seed'],record['arm'],record['build'],record['exit']) == (seed,arm,build,0)
                and record['manifest']==sha(folder/'all.json') and record['batch']==sha(folder/'all/batch_manifest.json')
                and record['files']==held.hashes(folder), 'altered G1 run')
        observed = {}
        def observe(t,pool,chosen):
            picks = data[t]['arms']['diverse2'][:2]
            keys = [f'{t}_s{seed}_r{j}_c{c}' for j,c in enumerate(picks)]
            counts = {data[t]['selected'][c]['receipt']['torsions'] for c in picks}
            require(len(counts)==1 and t not in observed, 'torsion count drift or duplicate target')
            observed[t] = dict(target=t,seed=seed,torsions=counts.pop(),same_conformer=int(picks[0]==picks[1]),
                               **gaps(pool,chosen,refs[t],keys))
        for stat in decode_gpu(folder,arm,data,graphs,0,refs,seed=seed,observe_pool=observe):
            t = stat['target']
            row = observed[t]
            original = expected[t,seed,arm]
            plain9 = int(expected[t,seed,'plain']['top9'])
            require(all(stat[k] == int(original[k]) for k in ('top1','top9','calls','proposals')) and
                    all(row[k]==stat[k] for k in ('top1','top9')), 'held trial replay drift')
            rows.append(dict(**row,calls=stat['calls'],proposals=stat['proposals'],
                             plain9=plain9,plain9_when_absent=plain9*row['absent'],
                             plain9_when_pool_only=plain9*row['pool_only'],
                             new_top9=(1-plain9)*row['top9']))
    summary = list(summarize(rows))
    out.mkdir()
    save(out/'summary.csv',summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('local','raw','trials','out'):
        p.add_argument(key,type=Path)
    report(**vars(p.parse_args()))
