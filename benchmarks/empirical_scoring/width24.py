"""Apply locked pool20 out-of-fold rankings to separately generated wider pools."""
from pathlib import Path
import argparse
import json

import numpy as np
from frozen24 import TERMS, fold, require, sha
from sweep24 import scores, csvfile


def main(root, sweep, out):
    fit = json.loads((sweep/'summary.json').read_text())
    require(sha(root/'x20.npz')==fit['data_sha256'] and fit['terms']==TERMS, 'fit provenance')
    stats=[]
    detail=[]
    prefixes=[]
    for width in (20,32,50):
        with np.load(root/f'x{width}.npz') as z:
            x,ids,rmsd,t,s = [z[k] for k in ('x','ids','rmsd','targets','seeds')]
            require(z['terms'].tolist()==TERMS and sha(root/f'pool{width}/sealed.json')==str(z['seal_sha']), 'feature schema or seal')
            x[z['charge_domain'],:,TERMS.index('electrostatic')]=0
        if width==20:
            original=t,s,ids
        ot,os,oi=original
        require(np.array_equal(t,ot) and np.array_equal(s,os), 'roster mismatch')
        valid=ids>=0
        prefixes.append(dict(width=width,identical20=int((ids[:,:20]==oi).all(axis=1).sum()),
                             available=int(valid.sum()),oracle=int((rmsd.min(axis=1)<=2).sum())))
        folds=np.array([fold(k) for k in t])
        for model,weights in fit['weights'].items():
            rank=np.zeros((len(t),9),dtype=int)
            for k,weight in enumerate(weights):
                test=folds==k
                energy=scores(x[test],valid[test],np.array(weight)[None,:])[0]
                rank[test]=np.argsort(energy,axis=1,kind='stable')[:,:9]
            ranked=np.take_along_axis(rmsd,rank,axis=1)
            for n in (1,3,9):
                stats.append(dict(width=width,model=model,k=n,sym=int((ranked[:,:n].min(axis=1)<=2).sum())))
            for i in range(len(t)):
                detail.append([width,model,t[i],s[i],folds[i],*ids[i,rank[i]],*ranked[i]])
    out.mkdir()
    csvfile(out/'predictions.csv',['width','model','target','seed','fold',*[f'id{i}' for i in range(1,10)],*[f'rmsd{i}' for i in range(1,10)]],detail)
    (out/'summary.json').write_text(json.dumps(dict(prefixes=prefixes,stats=stats,fit_sha=sha(sweep/'summary.json')),indent=2))
    print(prefixes,stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','sweep','out'):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
