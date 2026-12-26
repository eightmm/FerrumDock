"""Secondary (post hoc) metal × directional H-bond × weak corrections diagnostic."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from frozen24 import TERMS, CORE, fold, require, sha
from sweep24 import scores, csvfile, pick


def main(root,out):
    out.mkdir()
    axes = {'metal_coord':[0,.375,.75,1.125,1.5,2],
            'hbond':[0,.0375,.075,.1125,.15,.225],
            'pi_parallel':[0,.0625,.125,.25],
            'torsion_strain':[0,.03125,.0625,.125]}
    grid = np.array(list(itertools.product(*axes.values())))
    w = np.tile(CORE,(len(grid),1))
    w[:,[TERMS.index(k) for k in axes]]=grid
    z=np.load(root/'x20.npz')
    require(z['terms'].tolist()==TERMS,'feature order')
    x=z['x']
    ids,rmsd=z['ids'],z['rmsd']
    valid=ids>=0
    hit=rmsd<=2
    folds=np.array([fold(t) for t in z['targets']])
    row=np.arange(len(x))
    counts=np.empty((len(w),5),int)
    summary=[]
    for j in range(0,len(w),16):
        ranks=np.argsort(scores(x,valid,w[j:j+16]),axis=2,kind='stable')[:,:,:9]
        ok=hit[row[:,None],ranks]
        for i,b in enumerate(ok):
            counts[j+i]=[b[folds==k,0].sum() for k in range(5)]
            summary.append([*grid[j+i],*[b[:,:k].any(axis=1).sum() for k in (1,3,9)],*counts[j+i]])
    fields=[*axes,'sym1','sym3','sym9',*[f'fold{k}' for k in range(5)]]
    csvfile(out/'weak.csv',fields,summary)
    small=(grid[:,2:]==0).all(axis=1)
    csvfile(out/'metal_hbond.csv',fields,[v for i,v in enumerate(summary) if small[i]])
    profiles={}
    for name,mask in [('mh_cv',small),('weak_cv',np.ones(len(grid),bool))]:
        profiles[name]=np.array([w[mask][pick(w[mask],counts[mask].sum(axis=1)-counts[mask,k])] for k in range(5)])
    for name,metal,hbond in [('metal',1.5,0),('hbond',0,.15),('combined',1.5,.15)]:
        profiles[name]=np.tile(w[(grid==[metal,hbond,0,0]).all(axis=1)],(5,1))
    profiles['metal_strain']=np.tile(w[(grid==[1.125,0,0,.0625]).all(axis=1)],(5,1))
    report={};preds=[];metal_sensitive=np.ptp(x[:,:,TERMS.index('metal_coord')],axis=1)>0
    for name,weights in {'G1':np.tile(CORE,(5,1)),**profiles}.items():
        rank=np.empty((len(x),9),int)
        for k,weight in enumerate(weights):
            test=folds==k
            rank[test]=np.argsort(scores(x[test],valid[test],weight[None,:])[0],axis=1,kind='stable')[:,:9]
        ok=hit[row[:,None],rank]
        report[name]=dict(weights=weights.tolist(),hits=[int(ok[:,:k].any(axis=1).sum()) for k in (1,3,9)],
                          metal=int(ok[metal_sensitive,0].sum()),other=int(ok[~metal_sensitive,0].sum()))
        for i,(t,s) in enumerate(zip(z['targets'],z['seeds'])):
            preds.append([20,name,t,s,folds[i],*ids[i,rank[i]],*rmsd[i,rank[i]]])
    csvfile(out/'predictions.csv',['width','model','target','seed','fold',*[f'id{i}' for i in range(1,10)],*[f'rmsd{i}' for i in range(1,10)]],preds)
    print({k:(v['hits'],v['metal'],v['other']) for k,v in report.items()})
    (out/'summary.json').write_text(json.dumps(dict(terms=TERMS,exploratory=True,data_sha=sha(root/'x20.npz'),report=report),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    main(**vars(p.parse_args()))
