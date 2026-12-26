"""Q27–32 exploratory reranking. Score computation has no evaluation labels."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from frozen24 import read, sha


AXES = ('unsatisfied','desolvation','network','confidence','water','rise','width',
        'aromatic','screened','metal','consensus','return')


def keys(base, extra, raw, restricted, network, basin, returned):
    core = base[..., 0] + 1.125 * extra[..., 0] + .0625 * base[..., 1]
    aromatic = raw[..., 5:8].sum(axis=-1)
    elec = np.where(restricted[:, None, None], 0., raw[..., 12])
    disagreement = raw[..., 2:4].sum(axis=-1) - raw[..., :2].sum(axis=-1)
    disagreement -= disagreement[..., :1].copy()
    extras = [*np.moveaxis(network, -1, 0), np.tanh(basin[..., 1]), -basin[..., 3],
              np.tanh(aromatic), np.tanh(elec), np.zeros_like(elec), np.tanh(disagreement), -returned]
    increments = .15 * np.stack(extras, axis=0)
    increments[9] = 1.125 * (extra[..., 3]-extra[..., 0])
    assert increments.shape == (len(AXES), *core.shape) and np.isfinite(increments).all()
    return core, increments, [.15*aromatic,.15*elec]


def select(core, increments, raw):
    # Stable G1 order, never order ties by labels or reference coordinates.
    n = 1 << len(increments)
    result = np.empty((n+len(raw), *core.shape[:-1]),dtype=np.uint8)
    for mask in range(n):
        values = core.copy()
        for bit, inc in enumerate(increments):
            if mask & (1 << bit):
                values += inc
        result[mask] = values.argmin(axis=-1)
    for i, inc in enumerate(raw):
        result[n+i] = (core+inc).argmin(axis=-1)
    return result


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(mask):
    if mask>=4096:
        return ('aromatic_raw','screened_raw')[mask-4096]
    return '+'.join(name for i,name in enumerate(AXES) if (mask>>i)&1) or 'MS3'


def main(local, work, out):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    q26 = local/'interaction26/run1'
    for name,digest in read(q26/'seal.json').items():
        assert sha(q26/name)==digest
    z = dict(np.load(q26/'keys.npz'))
    net, basin, relax = [dict(np.load(work/(n+'.npz'))) for n in ('network','basin','relax')]
    for a in (net,basin,relax):
        for name in ('names','ids'):
            assert np.array_equal(z[name], a[name])
        for name in ('raw','restricted','hashes'):
            assert np.array_equal(net[name], a[name])
    assert net['f'].shape==(429,5,3,5) and net['restricted'].sum()==11
    assert np.all((0<=net['f']) & (net['f']<=1))
    returned = relax['f'][...,1]
    assert np.all((0<=returned) & (returned<=1))
    picks = select(*keys(z['base'],z['extras'],net['raw'],net['restricted'],net['f'],basin['f'],returned))
    assert np.array_equal(picks[0],np.load(q26/'picks.npy')[0])
    np.savez_compressed(out/'predictions.npz',picks=picks,ids=z['ids'],targets=z['names'])
    labels = {(r['target'],int(r['seed']),int(r['index'])):int(r['valid']) for r in load(work/'pb3/labels.csv')}
    assert len(labels)==4620 and set(labels.values())=={0,1}
    for r in load(local/'interaction26/pb1/labels.csv'):
        assert labels[r['target'],int(r['seed']),int(r['index'])]==int(r['valid'])
    valid = np.array([[[labels[t,s,j] for j in range(3)] for s in range(42,47)] for t in z['names'][:308]],dtype=bool)
    hit = np.take_along_axis((z['rms']<=2)[None],picks[...,None],axis=-1)[...,0]
    direct = dict(np.load(work/'direct.npz'))
    assert np.array_equal(direct['ids'],z['ids']) and np.array_equal(direct['names'],z['names'])
    direct_hit = np.take_along_axis((direct['direct']<=2)[None],picks[...,None],axis=-1)[...,0]
    assert direct_hit[0,308:].sum()==360
    pb = np.take_along_axis(valid[None],picks[:,:308,...,None],axis=-1)[...,0]
    joint = pb & hit[:,:308]
    assert [hit[0,:308].sum(),pb[0].sum(),joint[0].sum(),hit[0,308:].sum()]==[890,1456,862,371]
    panel = {r['target']:r for r in load(local/'panel-ms3/report1/targets.csv')}
    strata = {'held': 'split', 'low': 'low_overlap', 'metal_panel': 'metal'}
    slices = {k:np.array([panel[t][v]==('held_out' if k=='held' else '1') for t in z['names'][308:]]) for k,v in strata.items()}
    summary, details, targets = [], [], []
    groups = dict(pb2=hit[:,:308], valid=pb, joint=joint, panel=hit[:,308:],
                  direct_pb2=direct_hit[:,:308], direct_panel=direct_hit[:,308:])
    for k,sl in slices.items():
        groups[k] = hit[:,308:][:,sl]
    totals = {k:v.sum(axis=(1,2)) for k,v in groups.items()}
    for m in range(len(picks)):
        result = {k:int(v[m]) for k,v in totals.items()}
        gate = result['pb2']>=890 and result['valid']>=1456 and result['joint']>=862 and result['panel']>=375
        summary.append(dict(mask=m,name=describe(m),**result,gate=int(gate)))
    save(out/'summary.csv',summary)
    primary = [0,*[1<<i for i in range(12)],4095,4096,4097]
    # Descriptive post-hoc examples, not out-of-sample coefficient selection.
    passing = [r for r in summary if r['gate']]
    leaders = sorted(passing,key=lambda r:(-r['joint'],-r['pb2'],-r['panel'],r['mask'].bit_count(),r['mask']))[:5]
    shortlist = sorted(set(primary+[r['mask'] for r in leaders]))
    for k,v in groups.items():
        draws = np.random.default_rng(20261226).integers(v.shape[1],size=(10000,v.shape[1]))
        for m in shortlist:
            d = v[m].sum(axis=1)-v[0].sum(axis=1)
            lo,hi = np.quantile(20*d[draws].mean(axis=1),[.025,.975])
            details.append(dict(group=k,mask=m,targets=len(d),hits=int(v[m].sum()),gain=(v[m]&~v[0]).sum(),loss=(~v[m]&v[0]).sum(),positive=(d>0).sum(),negative=(d<0).sum(),delta_pp=d.mean()*20,lo=lo,hi=hi))
    for m in shortlist:
        for i,t in enumerate(z['names']):
            targets.append(dict(mask=m,target=t,group='pb2' if i<308 else 'panel',base=hit[0,i].sum(),hits=hit[m,i].sum(),valid=pb[m,i].sum() if i<308 else '',joint=joint[m,i].sum() if i<308 else ''))
    save(out/'paired.csv',details)
    save(out/'targets.csv',targets)
    files = [q26/'keys.npz',work/'pb3/labels.csv',*(work/(key+'.npz') for key in ('network','basin','relax','direct')),Path(__file__),*sorted(out.iterdir())]
    (out/'seal.json').write_text(json.dumps({str(p):sha(p) for p in files},indent=2))
    for m in primary:
        r = summary[m]
        print(m,r['name'],*[r[k] for k in groups])
    print('passing',len(passing),'unique selection vectors',np.unique(picks.reshape(len(picks),-1),axis=0).shape[0],leaders)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
