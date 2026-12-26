"""Post hoc uniform coefficient scale × all subsets. Select per train fold only."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from frozen24 import TERMS, fold, require, sha
from sweep24 import MULT, VDW, masks, pick, scores


def main(data, out):
    z = np.load(data)
    x, ids, rmsd, targets = [z[k] for k in ('x','ids','rmsd','targets')]
    valid = ids>=0
    require(z['terms'].tolist()==TERMS and x.shape==(1540,20,20) and valid.all(), 'pool')
    x[z['charge_domain'],:,TERMS.index('electrostatic')] = 0
    hit = rmsd <= 2
    row = np.arange(len(x))
    folds = np.array([fold(t) for t in targets])
    base = masks()
    best = [None]*5
    out.mkdir()
    maxima = []
    with gzip.open(out/'all.csv.gz','xt',compresslevel=3) as stream:
        stream.write('multiplier,mask,diagnostic_vdw,sym1,fold0,fold1,fold2,fold3,fold4\n')
        for scale in MULT[1:]:
            w = base.copy()
            w[:,4:] *= scale
            counts = np.zeros((len(w),5),dtype=np.int32)
            for i in range(0,len(w),64):
                chosen = scores(x,valid,w[i:i+64]).argmin(axis=2)
                ok = hit[row,chosen]
                for k in range(5):
                    counts[i:i+len(chosen),k] = ok[:,folds==k].sum(axis=1)
            totals = counts.sum(axis=1)
            for i,c in enumerate(counts):
                stream.write(f'{scale},{i},{int(w[i,VDW]!=0)},{totals[i]},'+','.join(map(str,c))+'\n')
            maxima.append([scale,int(totals[pick(w,totals)])])
            for k in range(5):
                train_counts = totals-counts[:,k]
                i = pick(w,train_counts)
                key = (-int(train_counts[i]),int(np.count_nonzero(w[i])),scale,int(i))
                if best[k] is None or key < best[k][0]:
                    best[k] = key,w[i].copy()
    order = np.empty((len(x),9),dtype=int)
    for k,(_,weight) in enumerate(best):
        test = folds==k
        e = scores(x[test],valid[test],weight[None,:])[0]
        order[test] = np.argsort(e,axis=1,kind='stable')[:,:9]
    h = hit[row[:,None],order]
    report = dict(data_sha256=sha(data),terms=TERMS,settings=len(base)*(len(MULT)-1),
                  in_sample=maxima,cv_weights=[w.tolist() for _,w in best],
                  cv_hits=[int(h[:,:k].any(axis=1).sum()) for k in (1,3,9)])
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(maxima,report['cv_hits'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    main(**vars(p.parse_args()))
