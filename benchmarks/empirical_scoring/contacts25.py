"""Exploratory typed residue contacts, not PLIP. Separate blind feature and label passes."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from frozen24 import CORE, TERMS, EXCLUDED, require, read, sha

METALS = {'Zn','Mg','Mn','Fe','Ca','Cu','Co','Ni','Cd','Hg','Mo'}
ACCEPTOR = {'OA','NA','SA'}
KINDS = ('polar','hydrophobic','aromatic','ionic','metal','short')


def atoms(path):
    charges, parents, adjacent = {}, {}, defaultdict(set)
    for line in path.read_text().splitlines():
        fields=line.split()
        if line.startswith('atom '):
            serial=int(fields[1])
            options=dict(s.split('=',1) for s in fields[2:] if '=' in s)
            if 'formal_charge' in options:
                charges[serial]=int(options['formal_charge'])
            if 'retained_parent' in options:
                parents[serial]=int(options['retained_parent'])
        if line.startswith('bond '):
            a,b=map(int,fields[1:3]);adjacent[a].add(b);adjacent[b].add(a)
    qt=path.with_suffix('.pdbqt')
    require(sha(qt)==next(l.split()[1] for l in path.read_text().splitlines() if l.startswith('input_sha256 ')),'PDBQT hash')
    rows={int(l[6:11]):l for l in qt.read_text().splitlines() if l.startswith(('ATOM  ','HETATM'))}
    types={i:l[77:].strip() for i,l in rows.items()}
    donors={p for h,p in parents.items() if types[h]=='HD'}
    result={}
    for i,l in rows.items():
        t=types[i]
        if t in ('H','HD'):
            continue
        hydro=t in ('C','A') and all(types[j] not in ('N','NA','O','OA','S','SA') for j in adjacent[i])
        result[i]=(l[17:27].strip(),t,i in donors,t in ACCEPTOR,charges.get(i,0),hydro,
                   tuple(float(l[j:j+8]) for j in (30,38,46)))
    return result


def fingerprint(xyz,lig,rec,tree):
    contacts=set();buried=0;matched=set()
    for i,neighbors in enumerate(tree.query_ball_point(xyz,5.0)):
        _,lt,ld,la,lq,lh,_=lig[i]
        for j in neighbors:
            residue,rt,rd,ra,rq,rh,rxyz=rec[j]
            d2=sum((float(x)-y)**2 for x,y in zip(xyz[i],rxyz))
            if d2<=3.5**2 and ((ld and ra) or (la and rd)):
                if ld and ra:contacts.add(('polar',residue,'lig_donor'))
                if la and rd:contacts.add(('polar',residue,'lig_acceptor'))
                matched.add(i)
            if d2<=4.0**2 and lh and rh:
                contacts.add(('hydrophobic',residue,'C'))
            if lt==rt=='A':
                contacts.add(('aromatic',residue,'A'))
            if d2<=4.5**2 and lq*rq<0 and rt not in METALS:
                contacts.add(('ionic',residue,'+' if lq>0 else '-'));matched.add(i)
            if rt in METALS and lt in ACCEPTOR and 1.8**2<=d2<=2.8**2:
                contacts.add(('metal',residue,rt));matched.add(i)
            if d2<2.2**2 and rt not in METALS:
                contacts.add(('short',residue,lt))
        if (ld or la) and len(neighbors)>=12 and i not in matched:
            buried+=1
    counts=Counter(k for k,_,_ in contacts)
    positive={z for z in contacts if z[0]!='short'}
    return positive,dict(**{k:counts[k] for k in KINDS},buried=buried,contacts=len(positive))


def jaccard(a,b):
    return len(a&b)/max(1,len(a|b))


def selectors(info,xyz):
    # Only frozen coordinates and G1 predictions enter this function.
    out=[]
    for i,v in enumerate(info):
        fp,values=v
        seed=i//20
        others=[j for j in range(5) if j!=seed]
        cross=np.mean([jaccard(fp,info[20*j+k][0]) for j in others for k in range(3)])
        same=np.mean([jaccard(fp,info[m][0]) for m in range(20*seed,20*seed+20) if i!=m])
        support=np.mean([np.min(np.square(xyz[20*j:20*j+3]-xyz[i]).sum(axis=2).mean(axis=1))<=4 for j in others])
        out.append(dict(**values,cross=float(cross),same=float(same),support=float(support)))
    return out


def worker(args):
    root,src,t,rows,ids,order=args
    paths=[root/str(r['part'])/'tasks'/r['task'] for r in rows]
    for r,p in zip(rows,paths):
        require(sha(p/'empirical_pool.json')==r['pool_sha'] and sha(p/'manifest.json')==r['manifest_sha'],r['task'])
    m=read(paths[0]/'manifest.json')
    def load(role):
        path=Path(m['inputs'][role]['fdmol_path'])
        require(sha(path)==m['inputs'][role]['fdmol_sha256'],role)
        return atoms(path)
    rec=list(load('receptor').values());lig_map=load('ligand')
    tree=cKDTree([v[-1] for v in rec])
    pools=[read(p/'empirical_pool.json') for p in paths]
    serials=pools[0]['heavy_serials']
    require(set(serials)==set(lig_map) and all(p['heavy_serials']==serials for p in pools),t+' serials')
    lig=[lig_map[i] for i in serials]
    xyz=[]
    for j,p in enumerate(pools):
        cs=p['candidates']
        require([c['candidate_id'] for c in cs]==ids[j].tolist(),t+' ID')
        xyz.extend(cs[k]['heavy_coords'] for k in order[j])
    xyz=np.array(xyz)
    info=[fingerprint(x,lig,rec,tree) for x in xyz]
    blind=selectors(info,xyz)
    # Diagnostic only. The ligand atom correspondence uses graph, never RMSD.
    from rdkit import Chem
    sdf=paths[0]/'poses.sdf'
    require(sha(sdf)==next(a['sha256'] for a in m['artifacts'] if a['name']=='poses.sdf'),'pose digest')
    pm=Chem.RemoveHs(Chem.SDMolSupplier(str(sdf),removeHs=False)[0]);Chem.AssignStereochemistryFrom3D(pm)
    ref=Path(src[0]);require(sha(ref)==src[1],'reference digest')
    rm=Chem.RemoveHs(Chem.SDMolSupplier(str(ref),removeHs=False)[0]);Chem.AssignStereochemistryFrom3D(rm)
    mapping=pm.GetSubstructMatch(rm,useChirality=True)
    require(len(mapping)==len(lig) and np.allclose(pm.GetConformer().GetPositions(),xyz[0],atol=.000051,rtol=0),t+' graph')
    rx=rm.GetConformer().GetPositions()[np.argsort(mapping)]
    native,_=fingerprint(rx,lig,rec,tree)
    for z,(fp,_) in zip(blind,info):
        z['diagnostic_jaccard']=jaccard(fp,native)
        z['diagnostic_recovery']=len(fp&native)/max(1,len(native))
        z['diagnostic_missing']=[':'.join(c) for c in sorted(native-fp)]
    return t,blind


def main(root,source,out,workers):
    pool=root/'pool20'
    z=np.load(root/'x20.npz')
    require(sha(pool/'sealed.json')==str(z['seal_sha']) and z['terms'].tolist()==TERMS,'seal')
    require(sha(source/'source.json')=='8ff74780ed7f05a2cead087381e46bd3559dbb4e76381e59b8b455d4a1496e38','source')
    refs={r['target_id']:r['files']['reference'] for r in read(source/'source.json')['targets']}
    groups=defaultdict(list)
    for r in read(pool/'sealed.json')['rows']:
        groups[r['target']].append(r)
    out.mkdir();args=[]
    targets=z['targets'];ids=z['ids'];order=np.argsort(np.add.accumulate(z['x']*CORE,axis=2)[:,:,-1],axis=1,kind='stable')
    for t in sorted(set(targets)-EXCLUDED):
        rows=sorted(groups[t],key=lambda r:r['seed'])
        require([r['seed'] for r in rows]==[42,43,44,45,46],t)
        args.append((pool,(source/refs[t]['path'],refs[t]['sha256']),str(t),rows,ids[targets==t],order[targets==t]))
    require(len(args)==303,'roster')
    with ProcessPoolExecutor(workers) as ex:
        for t,blind in ex.map(worker,args):
            (out/(t+'.json')).write_text(json.dumps(blind,allow_nan=False))
    print('verified',len(args),'targets',len(args)*100,'candidates')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','source','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('--workers',type=int,default=6)
    main(**vars(p.parse_args()))
