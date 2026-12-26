"""Predefined flexibility/energy diagnostics for Q33 native conformer pilots."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from screen32 import load,save
from frozen24 import read


def main(work,paired,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    conf = load(work/'verified.csv')
    table = load(paired/'trials.csv')
    assert len(conf)==4*len(set(r['target'] for r in conf))
    by_id = {(v['target'],int(v['conformer'])):v for v in conf}
    trials = {(r['target'],r['seed'],r['arm']):r for r in table}
    panel = read(Path('benchmarks/panel_v2/manifest.json'))['targets']
    details = []
    for r in table:
        if r['arm']!='multi':
            continue
        target = r['target']
        c = by_id[target,int(r['winner'])]
        s = trials[target,r['seed'],'single']
        details.append(dict(group=r['group'],target=target,seed=r['seed'],rotors=int(c['rotors']),
                            winner=int(r['winner']),energy_delta=float(c['delta']),
                            single_hit=int(s['top1']),multi_hit=int(r['top1']),
                            single_top9=int(s['top9']),multi_top9=int(r['top9']),
                            single_evals=int(s['total_evaluations']),multi_evals=int(r['total_evaluations'])))
    groups = []
    for name in ('panel','pb2'):
        rows = [r for r in details if r['group']==name]
        slices = {'all':rows,'rot0_5':[r for r in rows if r['rotors']<=5],
                  'rot6_12':[r for r in rows if 6<=r['rotors']<=12],
                  'rot13plus':[r for r in rows if r['rotors']>=13]}
        if name=='panel':
            slices['held_out'] = [r for r in rows if panel[r['target']]['split']=='held_out']
        for key,sub in slices.items():
            if not sub:
                continue
            totals = {k:sum(v[k] for v in sub) for k in ('single_hit','multi_hit','single_top9','multi_top9','single_evals','multi_evals')}
            wins = Counter(r['winner'] for r in sub)
            assert 5*len(set(r['target'] for r in sub))==len(sub)
            groups.append(dict(group=name,stratum=key,slots=len(sub),**totals,**{f'c{i}':wins[i] for i in range(4)},
                               median_delta=np.median([v['energy_delta'] for v in sub])))
            print(*groups[-1].values())
    save(out/'groups.csv',groups)
    save(out/'details.csv',details)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
