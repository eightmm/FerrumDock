"""Grouped, out-of-fold frozen ranking. Run with single-thread BLAS and frozen24 NPZ."""
import argparse
import csv
import json
import itertools
from pathlib import Path

import numpy as np
from frozen24 import CORE, EXCLUDED, TERMS, fold, require, sha

ON = np.array([1.,1.,0,0,.6,.5,.35,.5,.6,.4,.15,.25,.25,.35,.15,.3,1,1.5,.5,.10])
VDW = TERMS.index('vdw')
MULT = (0.,.25,.5,1.,2.,4.)
BLENDS = (0.,.125,.25,.5,.75,1.)


def masks():
    idx = np.arange(1 << 17, dtype=np.int64)
    w = np.zeros((len(idx),20))
    w[:,2:4] = (idx >> 16)[:,None] * .25
    w[:,:2] = 1-w[:,2:4]
    w[:,4:] = ((idx[:,None] >> np.arange(16)) & 1)*ON[4:]
    return w


def choices(w, col):
    grid = BLENDS if col == 0 else MULT
    result = np.tile(w, (len(grid)+1,1))
    if col == 0:
        result[:-1,2:4] = np.array(grid)[:,None]
        result[:-1,:2] = 1-result[:-1,2:4]
    else:
        result[:-1,col] = np.array(grid)*ON[col]
    return result


def scores(x, valid, w):
    # FP64, stable ties. Missing candidates must never look like zero-energy poses.
    s = (w @ x.reshape(-1,20).T).reshape(len(w), *valid.shape)
    if not valid.all():
        s[:,~valid] = np.inf
    return s


def pick(w, hits):
    eligible = np.flatnonzero(w[:,VDW]==0)
    best = eligible[hits[eligible]==hits[eligible].max()]
    return best[np.argmin(np.count_nonzero(w[best],axis=1))]


def tune(x, valid, hit, w):
    for _ in range(2):
        for col in [0,*range(4,20)]:
            if col == VDW:
                continue
            grid = choices(w,col)
            indices = scores(x,valid,grid).argmin(axis=2)
            counts = hit[np.arange(len(x)),indices].sum(axis=1)
            w = grid[pick(grid,counts)]
    return w


def csvfile(path, fields, rows):
    with path.open('x',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def main(data,out):
    with np.load(data) as z:
        x,ids,rmsd,targets,seeds = [z[k] for k in ('x','ids','rmsd','targets','seeds')]
        require(z['terms'].tolist()==TERMS and x.shape==(1540,20,20), 'expected sealed 20-pose features')
        gated = z['charge_domain']
    require(len(set(targets))==308 and all(np.array_equal(seeds[targets==t],np.arange(42,47)) for t in set(targets)), 'seeds')
    out.mkdir()
    valid = ids>=0
    hit = rmsd<=2
    x[gated,:,TERMS.index('electrostatic')] = 0
    eligible = ~np.isin(targets,list(EXCLUDED))
    folds = np.array([fold(t) for t in targets])
    require(eligible.sum()==1515 and not hit[~eligible].any() and valid.sum(axis=1).min()>=9,'invalid labels')
    allw = masks()
    row = np.arange(len(x))
    counts = np.empty((len(allw),5),np.int32)
    for i in range(0,len(allw),64):
        best = scores(x,valid,allw[i:i+64]).argmin(axis=2)
        correct = hit[row,best]
        for k in range(5):
            counts[i:i+len(best),k] = correct[:,folds==k].sum(axis=1)
    total = counts.sum(axis=1)
    csvfile(out/'masks.csv',['mask','diagnostic_vdw','sym1','fold0','fold1','fold2','fold3','fold4'],
            ((i,int(w[VDW]!=0),total[i],*counts[i]) for i,w in enumerate(allw)))
    # Exhaustively vary all four G1 coefficients together (including off).
    active = np.flatnonzero(CORE[4:])+4
    joint = np.tile(CORE,(len(MULT)**len(active),1))
    joint[:,active] *= np.array(list(itertools.product(MULT,repeat=len(active))))
    jcounts = np.empty((len(joint),5),np.int32)
    for i in range(0,len(joint),64):
        best = scores(x,valid,joint[i:i+64]).argmin(axis=2)
        correct = hit[row,best]
        for k in range(5):
            jcounts[i:i+len(best),k] = correct[:,folds==k].sum(axis=1)
    csvfile(out/'core_grid.csv',[*[TERMS[i] for i in active],'sym1','fold0','fold1','fold2','fold3','fold4'],
            ((*w[active],sum(c),*c) for w,c in zip(joint,jcounts)))
    weights = {'G1':np.tile(CORE,(5,1)), 'core_grid_cv':[], 'mask_cv':[], 'coef_cv':[]}
    starts = []
    for k in range(5):
        train = eligible & (folds!=k)
        idx = pick(allw,total-counts[:,k])
        weights['core_grid_cv'].append(joint[pick(joint,jcounts.sum(axis=1)-jcounts[:,k])])
        starts.append(int(idx))
        weights['mask_cv'].append(allw[idx])
        weights['coef_cv'].append(tune(x[train],valid[train],hit[train],allw[idx]))
    detail=[]
    labels={}
    for name,ws in weights.items():
        labels[name] = np.zeros((len(x),9),dtype=int)
        for k,w in enumerate(ws):
            test = folds==k
            s = scores(x[test],valid[test],np.asarray(w)[None,:])[0]
            labels[name][test] = np.argsort(s,axis=1,kind='stable')[:,:9]
        for j,(t,seed) in enumerate(zip(targets,seeds)):
            ix = labels[name][j]
            detail.append([name,t,seed,folds[j],int(eligible[j]),*ids[j,ix],*rmsd[j,ix]])
    csvfile(out/'predictions.csv',['model','target','seed','fold','identity',*[f'id{i}' for i in range(1,10)],*[f'rmsd{i}' for i in range(1,10)]],detail)
    sweep=[]
    for j in range(20):
        if j in (1,2,3):
            continue
        for w in choices(CORE,j)[:-1]:
            order = np.argsort(scores(x,valid,w[None,:])[0],axis=1,kind='stable')[:,:9]
            ok = hit[row[:,None],order]
            sweep.append(['vinardo_blend' if not j else TERMS[j],w[j] if j else w[2],int(j==VDW),*[int(ok[:,:k].any(axis=1).sum()) for k in (1,3,9)]])
    csvfile(out/'individual.csv',['term','coefficient','diagnostic_vdw','sym1','sym3','sym9'],sweep)
    rng=np.random.default_rng(20261226)
    draws=rng.integers(308,size=(10000,308))
    stats=[]
    for k in (1,3,9):
        base = hit[row[:,None],labels['G1'][:,:k]].any(axis=1)
        for name,indices in labels.items():
            result = hit[row[:,None],indices[:,:k]].any(axis=1)
            delta = (result.astype(float)-base).reshape(308,5).mean(axis=1)*100
            lo,hi = np.quantile(delta[draws].mean(axis=1),[.025,.975])
            stats.append(dict(model=name,k=k,sym=int(result.sum()),gain=int((result & ~base).sum()),loss=int((base & ~result).sum()),delta_pp=float(delta.mean()),ci=[float(lo),float(hi)]))
    report=dict(data_sha256=sha(data),script_sha256=sha(Path(__file__)),terms=TERMS,scales=ON.tolist(),mask_count=len(allw),
                eligible_slots=int(eligible.sum()),gated_charge_slots=int(gated.sum()),starts=starts,weights={n:np.array(w).tolist() for n,w in weights.items()},stats=stats)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    main(**vars(p.parse_args()))
