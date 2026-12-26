"""Q34 retrospective first-hit diagnosis, never an inference input."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from frozen24 import read,sha,features,CORE,TERMS
from pool34 import BLOCKS,agreement,graph,references,stream
from screen32 import load,save


def trace(score, distance, hit):
    order = np.argsort(score,kind='stable')
    kept, suppressor = [], {}
    for i in order:
        clash = next((k for k in kept if distance[i,k]<4.),None)
        if clash is None:
            kept.append(i)
        else:
            suppressor[i] = clash
    raw = next((i for i in order if hit[i]),None)
    retained = next((i for i in kept if hit[i]),None)
    rank = kept.index(retained)+1 if retained is not None else 0
    reason = ('absent' if raw is None else 'suppressed' if not rank else
              'below9' if rank>9 else 'rank2_9' if rank>1 else 'winner')
    return kept,raw,suppressor.get(raw),rank,reason


def main(local,dest):
    if not __debug__:
        raise RuntimeError('assertions required')
    rows = []
    for block in BLOCKS:
        root = local/'quality33'/block
        prior = {(r['target'],int(r['seed']),r['arm']):r for r in load(root/'coverage.csv')}
        seal = read(root/'all.seal.json')
        assert sha(root/'plan.json')==seal['plan']
        for t,meta in read(root/'plan.json')['prepared'].items():
            mol = graph(meta['smiles'])
            perms = mol.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=4097)
            assert 0<len(perms)<=4096
            refs = references(local,block,t,meta,mol,perms)
            for seed in range(42,47):
                for arm in ('single','multi'):
                    keys,parts,terms = [],[],[]
                    for j in range(4):
                        c = j if arm=='multi' else 0
                        k = f'{t}_s{seed}_r{j}_c{c}'
                        keys.append(k)
                        parts.append(stream(root,seal,k,meta['selected'][c],seed+1000*j))
                        terms.append(features(read(root/'all/tasks'/k/'empirical_pool.json')['candidates'])[0])
                    x = np.concatenate(terms)
                    xyz,score = [np.concatenate([p[i] for p in parts]) for i in (0,1)]
                    d,_ = agreement(xyz,())
                    rms = cdist(xyz.reshape(80,-1),refs.reshape(len(refs),-1),'sqeuclidean').min(axis=1)
                    rms = np.sqrt(rms/xyz.shape[1])
                    kept,raw,blocker,rank,reason = trace(score,d,rms<=2.)
                    best = kept[0]
                    old = prior[t,seed,arm]
                    assert old['task']==keys[best//20] and int(old['candidate_id'])==parts[best//20][3][best%20]
                    assert int(old['oracle'])==int(raw is not None) and int(old['top9'])==int(1<=rank<=9)
                    assert int(old['top1'])==int(rank==1)
                    delta = {} if raw is None else {k:v for k,v,w in zip(TERMS,(x[raw]-x[best])*CORE,CORE) if w}
                    if delta:
                        assert np.isclose(sum(delta.values()),score[raw]-score[best],atol=1e-9,rtol=0)
                    rows.append(dict(group='pb2' if block=='pb1' else 'panel',target=t,seed=seed,arm=arm,reason=reason,
                                     hit_rank=rank or '',winner_stream=best//20,winning_stream_in_top9=sum(i//20==best//20 for i in kept[:9]),
                                     raw_hit_stream='' if raw is None else raw//20,
                                     raw_hit_rank='' if raw is None else int(np.flatnonzero(np.argsort(score,kind='stable')==raw)[0])+1,
                                     blocker_rmsd='' if blocker is None else rms[blocker],
                                     gap='' if raw is None else score[raw]-score[best],
                                     **{k:delta.get(k,'') for k,w in zip(TERMS,CORE) if w}))
    assert len(rows)==1220
    save(dest,rows)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
