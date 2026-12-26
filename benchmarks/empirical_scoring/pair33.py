"""Aggregate paired conformer library trials. No failed slots silently dropped."""
import sys
from pathlib import Path
import numpy as np
from screen32 import load, save
from frozen24 import read, sha


def main(work,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    metrics = ['top1','top3','top9']
    summary, targets, trials, roster = [],[],[],[]
    for name,folders,total in [('pilot',['pilot1'],32),('rest',['rest1'],89),('panel',['pilot1','rest1'],121),('pb2',['pb1'],48)]:
        labels = []
        ids = []
        for folder in folders:
            path = work/folder
            plan = read(path/'plan.json')
            seal = read(path/'all.seal.json')
            assert seal['plan']==sha(path/'plan.json')
            table = load(path/'roster.csv')
            eligible = [t['target'] for t in table if int(t['eligible'])]
            assert set(eligible)==set(plan['prepared']) and len(seal['hashes'])==35*len(eligible)
            if name in ('panel','pb2'):
                roster.extend(dict(group=name,**r) for r in table)
            ids.extend(t['target'] for t in table)
            entries = load(path/('joint.csv' if name=='pb2' else 'trials.csv'))
            assert len(entries)==10*len(eligible)
            assert {(r['target'],int(r['seed']),r['arm']) for r in entries}=={(t,s,a) for t in eligible for s in range(42,47) for a in ('single','multi')}
            assert all(int(r['mc_proposals_completed'])==30*int(r['chains_completed']) and 0<int(r['chains_completed'])<=1024 for r in entries)
            labels.extend(entries)
        assert len(set(ids))==len(ids)==total
        if name in ('panel','pb2'):
            trials.extend(dict(group=name,**r) for r in labels)
        names = sorted(set(t['target'] for t in labels))
        for key in metrics+(['valid','joint'] if name=='pb2' else []):
            ordered = sorted(labels,key=lambda r:(r['target'],r['seed']))
            a,b = [np.array([int(t[key]) for t in ordered if t['arm']==arm]).reshape(len(names),5) for arm in ('single','multi')]
            d = b.sum(axis=1)-a.sum(axis=1)
            lo,hi = np.quantile(np.random.default_rng(20261226).choice(d,(10000,len(names))).mean(axis=1)*20,[.025,.975])
            summary.append(dict(group=name,metric=key,eligible=len(names),total=total,trials=a.size,single=a.sum(),multi=b.sum(),gain=(a<b).sum(),loss=(a>b).sum(),positive=(d>0).sum(),negative=(d<0).sum(),delta_pp=d.mean()*20,low=lo,high=hi))
            print(*summary[-1].values())
            targets.extend(dict(group=name,target=t,metric=key,single=i,multi=j) for t,i,j in zip(names,a.sum(axis=1),b.sum(axis=1)))
    for r in trials:
        for key in ('valid','joint','failed'):
            r.setdefault(key,'')
    for name,table in [('summary',summary),('targets',targets),('roster',roster),('trials',trials)]:
        save(out/(name+'.csv'),table)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
