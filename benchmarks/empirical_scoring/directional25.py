"""Retained-H polar geometry on native G1 top three, exploratory only."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from frozen24 import read, require, sha, EXCLUDED, CORE
from contacts25 import ACCEPTOR
from selection25 import save


def atom_rows(text):
    return {int(l[6:11]):(l[17:27],l[77:].strip(),np.array([float(l[k:k+8]) for k in (30,38,46)]))
            for l in text.splitlines() if l.startswith(('ATOM  ','HETATM'))}


def parents(path):
    hd=defaultdict(list)
    for l in path.read_text().splitlines():
        if l.startswith('atom ') and 'retained_parent=' in l:
            hd[int(l.split('retained_parent=')[1].split()[0])].append(int(l.split()[1]))
    return hd


def good(d,h,a):
    u=d-h;v=a-h
    return v@v<=2.6**2 and u@v<=-np.sqrt(.5*(u@u)*(v@v)) and min(u@u,v@v)>0


def worker(arg):
    pool,r,ids=arg
    root=pool/str(r['part'])/'tasks'/r['task'];mp=root/'manifest.json';require(sha(mp)==r['manifest_sha'],'manifest')
    m=read(mp);p=root/'poses.pdbqt';require(sha(p)==next(z['sha256'] for z in m['artifacts'] if z['name']=='poses.pdbqt'),'poses')
    require([z['candidate_id'] for z in m['poses'][:3]]==list(ids),'order')
    paths=[]
    for role in ('ligand','receptor'):
        a=m['inputs'][role];path=Path(a['fdmol_path']);require(sha(path)==a['fdmol_sha256'],'structure');paths.append(path)
    lig,rec=paths;qt=rec.with_suffix('.pdbqt');require(sha(qt)==next(l.split()[1] for l in rec.read_text().splitlines() if l.startswith('input_sha256 ')),'receptor')
    ld=parents(lig);rd=parents(rec);rs=atom_rows(qt.read_text());keys=[i for i in rs if i in rd or rs[i][1] in ACCEPTOR]
    tree=cKDTree([rs[i][2] for i in keys]);result=[]
    for block in p.read_text().split('MODEL')[1:4]:
        ls=atom_rows(block.split('ENDMDL')[0]);polar=set();strong=set()
        for i,(_,lt,x) in ls.items():
            if lt not in ACCEPTOR and i not in ld:continue
            for k in tree.query_ball_point(x,3.5):
                j=keys[k];res,rt,y=rs[j]
                for typ,donor,hs,d,a,accept in [('D',ls,ld.get(i,()),x,y,rt),('A',rs,rd.get(j,()),y,x,lt)]:
                    if accept not in ACCEPTOR:continue
                    for h in hs:
                        if donor[h][1]!='HD':continue
                        polar.add((res,typ))
                        if good(d,donor[h][2],a):strong.add((res,typ))
        result.append((len(strong),len(polar-strong)))
    require(len(result)==3,'models');return result


def main(root,out):
    p=root/'pool20';z=np.load(root/'x20.npz');mask=~np.isin(z['targets'],list(EXCLUDED));x=z['x'][mask];n=len(x);row=np.arange(n)
    g=np.add.accumulate(x*CORE,axis=2)[:,:,-1];order=np.argsort(g,axis=1,kind='stable')[:,:3];ij=(row[:,None],order)
    ids=z['ids'][mask][ij];x=x[ij];g=g[ij]
    rows=sorted((r for r in read(p/'sealed.json')['rows'] if r['target'] not in EXCLUDED),key=lambda r:(r['target'],r['seed']))
    require([(r['target'],r['seed']) for r in rows]==list(zip(z['targets'][mask],z['seeds'][mask])),'roster')
    with ProcessPoolExecutor(6) as ex:
        a=np.array(list(ex.map(worker,[(p,r,k) for r,k in zip(rows,ids)],chunksize=5)))
    rules={'base':0,'HD':-.15*a[:,:,0],'unmatched':.15*a[:,:,1],'resid':.25*x[:,:,18],'hb':.15*x[:,:,4],'both':.25*x[:,:,18]+.15*x[:,:,4]}
    h=z['rmsd'][mask][ij]<=2;res=[];choices=[];out.mkdir();idx=np.random.default_rng(20261226).integers(303,size=(10000,303))
    for name,base in [('G1',g),('MS',g+1.125*x[:,:,17]+.0625*x[:,:,11])]:
        v=h[row,base.argmin(axis=1)]
        for rule,delta in rules.items():
            k=(base+delta).argmin(axis=1);y=h[row,k];d=(y.astype(int)-v).reshape(-1,5).mean(axis=1)*100
            lo,hi=np.quantile(d[idx].mean(axis=1),[.025,.975]);res.append(dict(model=name,rule=rule,hits=y.sum(),gain=(y&~v).sum(),loss=(v&~y).sum(),delta=d.mean(),lo=lo,hi=hi));print(*res[-1].values())
            choices.extend(dict(target=r['target'],seed=r['seed'],model=name,rule=rule,g1_rank=k[i]+1,id=ids[i,k[i]],hit=int(y[i]),matched=a[i,k[i],0],unmatched=a[i,k[i],1])for i,r in enumerate(rows))
    save(out/'directional.csv',res);save(out/'directional_choices.csv',choices)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
