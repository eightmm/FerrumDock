"""Post hoc leakage stress test, not a validated sequence identity or external holdout."""
import argparse
import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
from frozen24 import CORE, TERMS, fold, read, require
from leakage_audit import canon_and_scaffold, extract_receptor_seq, kmer_set
from sweep24 import pick, scores, csvfile


def main(data, prepared, grid, output):
    z = np.load(data)
    x,t,hit = z['x'],z['targets'],z['rmsd']<=2
    require(z['terms'].tolist()==TERMS and (z['ids']>=0).all(),'pool schema')
    names = sorted(set(t))
    labels = {a:a for a in names}
    seq,smiles,scaffold = {},{},{}
    for name in names:
        p=prepared/name
        seq[name] = kmer_set(extract_receptor_seq(p/'receptor/receptor.pdbqt'))
        smi=read(p/'ligand/receipt.json')['isomeric_smiles']
        smiles[name],scaffold[name]=canon_and_scaffold(smi)
        require(seq[name] and smiles[name],str(name))
    for a,b in combinations(names,2):
        if (smiles[a]==smiles[b] or (scaffold[a] and scaffold[a]==scaffold[b])
                or len(seq[a]&seq[b]) >= .5*len(seq[a]|seq[b])):
            lo,hi=sorted([labels[a],labels[b]])
            labels={k:lo if v==hi else v for k,v in labels.items()}
    groups=Counter(labels.values())
    print('groups',len(groups),'largest',groups.most_common(5))
    folds=np.array([fold(labels[k]) for k in t])
    with grid.open() as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==576,'secondary grid')
    w=np.tile(CORE,(len(rows),1))
    for name in ('metal_coord','hbond','pi_parallel','torsion_strain'):
        w[:,TERMS.index(name)]=[float(r[name]) for r in rows]
    valid=z['ids']>=0
    idx=np.arange(len(t))
    counts=np.zeros((len(w),5),dtype=int)
    for start in range(0,len(w),32):
        correct=hit[idx,scores(x,valid,w[start:start+32]).argmin(axis=2)]
        for k in range(5):
            counts[start:start+len(correct),k]=correct[:,folds==k].sum(axis=1)
    raw=scores(x,valid,CORE[None,:])[0]
    for k in range(5):
        best=pick(w,counts.sum(axis=1)-counts[:,k])
        test=folds==k
        raw[test]=scores(x[test],valid[test],w[best:best+1])[0]
        print('fold',k,'size',test.sum(),'grid',best,w[best,[17,4,5,11]])
    order=np.argsort(scores(x,valid,CORE[None,:])[0],axis=1,kind='stable')
    per_target=[]
    for n in [1,3,9,20]:
        rank=order.copy()
        rank[:,:n]=np.take_along_axis(order[:,:n],np.argsort(raw[idx[:,None],order[:,:n]],axis=1,kind='stable'),axis=1)
        bits=np.take_along_axis(hit,rank,axis=1)
        print('reorder',n,'sym',[int(bits[:,:i].any(axis=1).sum()) for i in (1,3,9)])
        for name in names:
            per_target.append([n,name,labels[name],fold(labels[name]),*[int(bits[t==name,:i].any(axis=1).sum()) for i in (1,3,9)]])
    csvfile(output,['reorder','target','group','fold','sym1','sym3','sym9'],per_target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('data','prepared','grid','output'):
        p.add_argument(arg,type=Path)
    main(**vars(p.parse_args()))
