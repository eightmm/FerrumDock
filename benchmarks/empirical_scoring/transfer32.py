"""Post hoc cross-panel and target-held-out sensitivity, not a new external validation."""
import sys
from pathlib import Path
import numpy as np
from frozen24 import fold, read, sha
from screen32 import load, save, describe


def choose(hit, valid, train):
    counts = hit[:,train].sum(axis=1)
    if valid is not None:
        for table in valid:
            v = table[:,train].sum(axis=1)
            counts[v<v[0]] = -1
    return min(map(int,np.flatnonzero(counts==counts.max())),key=lambda i:(i.bit_count(),i))


def main(local,work,screen,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    for p,h in read(screen/'seal.json').items():
        assert sha(Path(p)) == h
    z = dict(np.load(local/'interaction26/run1/keys.npz'))
    pred = dict(np.load(screen/'predictions.npz'))
    assert np.array_equal(z['ids'],pred['ids']) and np.array_equal(z['names'],pred['targets'])
    p = pred['picks'][:4096]
    hits = np.take_along_axis((z['rms']<=2)[None],p[...,None],axis=-1)[...,0]
    labels = {(r['target'],int(r['seed']),int(r['index'])):int(r['valid']) for r in load(work/'pb3/labels.csv')}
    validity = np.array([[[labels[t,s,j] for j in range(3)] for s in range(42,47)] for t in z['names'][:308]],dtype=bool)
    valid = np.take_along_axis(validity[None],p[:,:308,...,None],axis=-1)[...,0]
    joint = valid & hits[:,:308]
    outcomes = [hits[:,:308].sum(axis=2),hits[:,308:].sum(axis=2)]
    checks = [(valid.sum(axis=2),joint.sum(axis=2)),None]
    folds = np.array([fold(t) for t in z['names']])
    names = ['pb2','panel']
    out.mkdir()
    results,details = [],[]
    for i,y in enumerate(outcomes):
        test = slice(308) if i==0 else slice(308,None)
        target = z['names'][test]
        f = folds[test]
        other = outcomes[1-i]
        transfer = choose(other,checks[1-i],np.ones(other.shape[1],dtype=bool))
        oof = np.array([choose(y,checks[i],f!=j) for j in range(5)])[f]
        for name,m in [('MS3',np.zeros(len(f),dtype=int)),('from_'+names[1-i],np.full(len(f),transfer)),('within_oof',oof)]:
            idx = (m,np.arange(len(m)))
            delta = y[idx]-y[0]
            lo,hi = np.quantile(np.random.default_rng(20261226).choice(delta,(10000,len(m))).mean(axis=1)*20,[.025,.975])
            row = dict(panel=names[i],method=name,masks=';'.join(map(str,sorted(set(m)))),hits=y[idx].sum(),
                       delta=delta.mean()*20,lo=lo,hi=hi,valid='',joint='')
            if i==0:
                row.update(valid=checks[0][0][idx].sum(),joint=checks[0][1][idx].sum())
            print(row)
            results.append(row)
            for k,t in enumerate(target):
                details.append(dict(panel=names[i],method=name,target=t,fold=f[k],mask=m[k],name=describe(int(m[k])),hits=y[m[k],k],base=y[0,k]))
    save(out/'summary.csv',results)
    save(out/'targets.csv',details)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
