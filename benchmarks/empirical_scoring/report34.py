"""Paired target-level reports for frozen Q34 and newly sampled Q36 streams."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from frozen24 import read,sha
from screen32 import load,save

BASE = 'i0_e0_v0_d0'


def choose_arm(ring,rotors):
    if rotors>5:
        return 'multi'
    return 'two'+ring['alternative']


def pair(y,control,draws):
    d = (y-control).sum(axis=1)
    lo,hi = np.quantile(d[draws].mean(axis=1)*20,[.025,.975])
    return dict(hits=y.sum(),base=control.sum(),trials=y.size,gain=(y>control).sum(),loss=(y<control).sum(),
                improved=(d>0).sum(),worsened=(d<0).sum(),delta_pp=d.mean()*20,lo=lo,hi=hi)


def main(work,run,rings,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    verified = load(work/'verified.csv')
    rot = {v['target']:int(v['rotors']) for v in verified}
    assert all(int(v['rotors'])==rot[v['target']] for v in verified)
    ring = {r['target']:r for r in load(rings)}
    assert set(rot)==set(ring) and len(rot)==122
    assert sha(run/'trials.csv')==read(run/'seal.json')['trials.csv']
    trials = load(run/'trials.csv')
    joint = {(r['task'],r['candidate_id']):(int(r['valid']),int(r['joint'])) for r in load(run/'joint.csv')}
    fresh = any(r['arm']=='two1' for r in trials)
    groups = defaultdict(dict)
    for r in trials:
        t = r['target']
        assert ring[t]['block']==r['block']
        cohort = 'pb2' if r['block']=='pb1' else 'panel'
        if cohort=='pb2':
            r['valid'],r['joint'] = joint[r['task'],r['candidate_id']]
            assert r['joint']==int(r['top1'])*r['valid']
        key = t,int(r['seed'])
        arms = [r['arm']]
        if fresh:
            if r['arm']=='two'+ring[t]['alternative']:
                arms.append('ring_two')
            if r['arm']==choose_arm(ring[t],rot[t]):
                arms.append('adaptive')
        for arm in arms:
            g = groups[cohort,arm,r['policy']]
            assert key not in g
            g[key] = r
    summary,targets,strata = [],[],[]
    for cohort,n in [('panel',86),('pb2',36)]:
        ctrl = groups[cohort,'multi',BASE]
        ids = sorted(ctrl)
        unique = sorted({k[0] for k in ids})
        assert len(unique)==n and ids==[(t,s) for t in unique for s in range(42,47)]
        draws = np.random.default_rng(20261226).integers(n,size=(10000,n))
        for (panel,arm,policy),group in sorted(groups.items()):
            if panel!=cohort:
                continue
            assert sorted(group)==ids
            ref = ctrl if fresh else groups[cohort,arm,BASE]
            data = dict(group=cohort,arm=arm,policy=policy,control='multi' if fresh else arm)
            fields = ['top1','top3','top9','oracle']+(['valid','joint'] if cohort=='pb2' else [])
            for k in fields:
                y,base = [np.array([int(g[i][k]) for i in ids]).reshape(n,5) for g in (group,ref)]
                summary.append(dict(**data,metric=k,**pair(y,base,draws)))
                for t,a,b in zip(unique,y,base):
                    targets.append(dict(**data,target=t,metric=k,rotors=rot[t],distinct_ring=ring[t]['distinct_ring'],hits=a.sum(),base=b.sum()))
                if policy==BASE or policy=='i0_e0_v0_d1':
                    for name,sl in [('ring',[int(ring[t]['distinct_ring'])==1 for t in unique]),
                                    ('no_change',[int(ring[t]['distinct_ring'])==0 for t in unique]),
                                    ('rot0_5',[rot[t]<=5 for t in unique]),('rot6_12',[6<=rot[t]<=12 for t in unique]),
                                    ('rot13plus',[rot[t]>=13 for t in unique])]:
                        strata.append(dict(**data,metric=k,stratum=name,hits=y[sl].sum(),base=base[sl].sum(),trials=y[sl].size))
    save(out/'summary.csv',summary)
    save(out/'targets.csv',targets)
    save(out/'strata.csv',strata)
    for key in groups:
        if not fresh and key[2] not in (BASE,'i0_e0_v0_d1','i0_e0_v2_d1','i1_e0_v0_d0','i0_e1_v0_d0'):
            continue
        print(*key,*[r['hits'] for r in summary if (r['group'],r['arm'],r['policy'])==key])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
