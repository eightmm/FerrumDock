"""Compare blind MS3 strain policies, keeping failed and unsupported slots."""
import sys
from pathlib import Path
import numpy as np
from frozen24 import read, sha
from screen32 import load, save


def rank(core, frozen, relaxed):
    valid = np.isfinite(frozen).all(axis=-1) & np.isfinite(relaxed).all(axis=-1)
    strain = np.where(valid[...,None], np.maximum(frozen-relaxed,0.),0.)
    return valid, {'MS3':core.argmin(axis=-1),
                   'local_bounded':(core+.15*np.tanh(strain/5)).argmin(axis=-1),
                   'local_linear':(core+.03*strain).argmin(axis=-1),
                   'relative_bounded':(core+.15*np.tanh((strain-strain.min(axis=-1,keepdims=True))/5)).argmin(axis=-1)}


def main(local,root,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    seal = read(root/'seal.json')
    q = local/'interaction26/run1'
    assert sha(q/'keys.npz')==seal['source'] and sha(root/'energies.csv')==seal['energies']
    z = dict(np.load(q/'keys.npz'))
    rows = load(root/'energies.csv')
    assert len(rows)==6435
    for i,r in enumerate(rows):
        a,b,c = np.unravel_index(i,z['ids'].shape)
        assert (r['target'],int(r['seed']),int(r['rank']),int(r['id']))==(z['names'][a],b+42,c+1,z['ids'][a,b,c])
    def values(key):
        return np.array([float(r[key] or 'nan') for r in rows]).reshape(429,5,3)
    core = z['base'][...,0]+1.125*z['extras'][...,0]+.0625*z['base'][...,1]
    frozen, relaxed = values('frozen'),values('relaxed')
    valid, policies = rank(core,frozen,relaxed)
    assert np.array_equal(policies['MS3'],np.load(q/'picks.npy')[0])
    # Isolated conformer minimum versus absolute energy must not affect the
    # linear key in a single state. Do not substitute this for pose-local strain.
    ref = values('etkdg_min')
    eligible = valid & np.isfinite(ref).all(axis=-1)
    assert np.all(ref[eligible]==ref[eligible,:1])
    assert np.array_equal((core+.03*(frozen-ref))[eligible].argmin(axis=-1),
                          (core+.03*frozen)[eligible].argmin(axis=-1))
    print('reference slots',eligible.sum(),'reference candidates below sampled minimum',int((frozen[eligible]<ref[eligible]).sum()))
    labels = {(r['target'],int(r['seed']),int(r['index'])):int(r['valid']) for r in load(local/'quality27/pb3/labels.csv')}
    pb = np.array([[[labels[t,s,j] for j in range(3)] for s in range(42,47)] for t in z['names'][:308]],dtype=bool)
    direct = np.load(local/'quality27/fixed/direct.npz')
    assert np.array_equal(direct['ids'],z['ids'])
    stats,targets,choices = [],[],[]
    for name,sel in policies.items():
        idx = np.indices(sel.shape)
        hits = z['rms'][idx[0],idx[1],sel]<=2
        dh = direct['direct'][idx[0],idx[1],sel]<=2
        ok = np.take_along_axis(pb,sel[:308,:,None],axis=2)[...,0]
        if name=='MS3':
            baseline = hits
            assert (hits[:308].sum(),hits[308:].sum(),ok.sum(),(hits[:308]&ok).sum())==(890,371,1456,862)
        assert not np.any((sel!=policies['MS3']) & ~valid)
        for panel,sl in [('pb2',slice(308)),('panel',slice(308,None))]:
            h,b = hits[sl],baseline[sl]
            diff = (h.sum(axis=1)-b.sum(axis=1))*20
            ci = np.quantile(np.random.default_rng(20261226).choice(diff,(10000,len(diff))).mean(axis=1),[.025,.975])
            stats.append(dict(panel=panel,policy=name,eligible=valid[sl].sum(),slots=h.size,top1=h.sum(),direct=dh[sl].sum(),
                              pb1=ok.sum() if panel=='pb2' else '',joint1=(ok&h).sum() if panel=='pb2' else '',
                              changes=(sel[sl]!=policies['MS3'][sl]).sum(),gain=(h&~b).sum(),loss=(~h&b).sum(),delta_pp=diff.mean(),low=ci[0],high=ci[1]))
            print(*stats[-1].values())
        for i,t in enumerate(z['names']):
            targets.append(dict(target=t,policy=name,eligible=valid[i].sum(),base=baseline[i].sum(),hits=hits[i].sum(),
                                rotors=rows[i*15]['rotors'],pb1=ok[i].sum() if i<308 else '',joint1=(ok[i]&hits[i]).sum() if i<308 else ''))
            for k,j in enumerate(sel[i]):
                choices.append(dict(target=t,seed=k+42,policy=name,eligible=int(valid[i,k]),id=z['ids'][i,k,j],hit=int(hits[i,k])))
    save(out/'summary.csv',stats)
    save(out/'targets.csv',targets)
    save(out/'choices.csv',choices)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
