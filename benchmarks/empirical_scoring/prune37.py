"""Q37 sensitivity of final pooling only; not a per-task archive experiment."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from pool34 import BLOCKS,agreement,graph,greedy,read,references,sha,stream
from report34 import load,pair,save


def variants(score,distances,conformers):
    same = conformers[:,None]==conformers[None,:]
    for name,d in zip(('direct','symmetric'),distances,strict=True):
        for cut in (1.,1.5,2.,2.5,'hybrid'):
            threshold = np.where(same,4.,2.25) if cut=='hybrid' else cut**2
            # greedy() suppresses values below four. Use exactly the cutoff
            # predicate, not an extra multiplicative rescaling near a tie.
            mask = np.where(d<threshold,0.,4.)
            yield f'{name}_{cut}',greedy(score,mask)


def main(local,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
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
                for arm,indices in [('single',[0]*4),('multi',list(range(4)))]:
                    keys = [f'{t}_s{seed}_r{j}_c{c}' for j,c in enumerate(indices)]
                    parts = [stream(root,seal,k,meta['selected'][indices[j]],seed+1000*j) for j,k in enumerate(keys)]
                    xyz,score = [np.concatenate([p[i] for p in parts]) for i in (0,1)]
                    picks = dict(variants(score,agreement(xyz,perms),np.repeat(indices,20)))
                    hit = cdist(xyz.reshape(80,-1),refs.reshape(len(refs),-1),'sqeuclidean').min(axis=1)<=4.*xyz.shape[1]
                    old = prior[t,seed,arm]
                    for policy,chosen in picks.items():
                        j,i = divmod(chosen[0],20)
                        assert keys[j]==old['task'] and parts[j][3][i]==int(old['candidate_id'])
                        metrics = {f'top{n}':int(hit[chosen[:n]].any()) for n in (1,3,9)}
                        assert metrics['top1']==int(old['top1'])
                        if policy=='direct_2.0':
                            assert all(v==int(old[k]) for k,v in metrics.items())
                        rows.append(dict(group='pb2' if block=='pb1' else 'panel',target=t,seed=seed,arm=arm,
                                         policy=policy,modes=len(chosen),**metrics))
    assert len(rows)==12200
    save(out/'trials.csv',rows)
    summary = []
    for cohort,n in [('pb2',36),('panel',86)]:
        draws = np.random.default_rng(20261226).integers(n,size=(10000,n))
        for arm in ('single','multi'):
            sub = [r for r in rows if r['group']==cohort and r['arm']==arm]
            for metric in ('top3','top9'):
                values = {p:np.array([r[metric] for r in sub if r['policy']==p]).reshape(n,5) for p in picks}
                for p,y in values.items():
                    summary.append(dict(group=cohort,arm=arm,policy=p,metric=metric,**pair(y,values['direct_2.0'],draws)))
    save(out/'summary.csv',summary)
    for p in picks:
        print(p,*[r['hits'] for r in summary if r['policy']==p and r['metric']=='top9'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
