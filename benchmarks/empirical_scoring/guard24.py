"""Post-hoc sensitivity: change only ordering within the existing G1 top K."""
import argparse
import json
from pathlib import Path
import numpy as np
from frozen24 import require, sha
from sweep24 import csvfile


def main(root,fit,out):
    out.mkdir()
    z=np.load(root/'x20.npz')
    meta=json.loads((fit/'summary.json').read_text())
    require(meta['data_sha']==sha(root/'x20.npz'),'fit mismatch')
    ids,targets,seeds=z['ids'],z['targets'],z['seeds']
    n=len(ids)
    row=np.arange(n)[:,None]
    rmsd=z['rmsd']
    x=z['x']
    base=np.argsort(np.add.accumulate(x*np.array(meta['report']['G1']['weights'][0]),axis=2)[:,:,-1],axis=1,kind='stable')
    require((z['ids']>=0).all(),'incomplete pool')
    from frozen24 import fold
    f=np.array([fold(t) for t in z['targets']])
    base_hits=rmsd[row,base[:,:9]]<=2
    rng=np.random.default_rng(20261226)
    draws=rng.integers(308,size=(10000,308))
    summary=[]
    cases=[]
    for name,fit_info in meta['report'].items():
        weights=np.array(fit_info['weights'])[f]
        score=np.add.accumulate(x*weights[:,None,:],axis=2)[:,:,-1]
        for keep in (3,9,20):
            rank=base.copy()
            rank[:,:keep]=np.take_along_axis(base[:,:keep],np.argsort(score[row,base[:,:keep]],axis=1,kind='stable'),axis=1)
            hits=rmsd[row,rank[:,:9]]<=2
            for k in (1,3,9):
                current=hits[:,:k].any(axis=1)
                control=base_hits[:,:k].any(axis=1)
                if k>=keep:
                    require(np.array_equal(control,current),'membership drift')
                diff=current.astype(int)-control
                d=diff.reshape(308,5).mean(axis=1)*100
                ci=np.quantile(d[draws].mean(axis=1),[.025,.975])
                summary.append([name,keep,k,current.sum(),(diff>0).sum(),(diff<0).sum(),d.mean(),*ci])
            if name in ('G1','weak_cv','metal_strain'):
                for i in range(n):
                    cases.append([name,keep,targets[i],seeds[i],*ids[i,rank[i,:9]],*rmsd[i,rank[i,:9]]])
    csvfile(out/'sensitivity.csv',['model','reorder_first','top_k','sym','gain','loss','delta_pp','ci_lo','ci_hi'],summary)
    csvfile(out/'candidates.csv',['model','reorder_first','target','seed',*[f'id{i}' for i in range(1,10)],*[f'rmsd{i}' for i in range(1,10)]],cases)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','fit','out'):
        p.add_argument(arg,type=Path)
    main(**vars(p.parse_args()))
