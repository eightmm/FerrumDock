"""Post-hoc bridge ambiguity stress test, never a native docking arm."""
import sys
from pathlib import Path
import numpy as np
from frozen24 import CORE, read, sha, features
from run_panel_v2_gpu_ablation import load_receptor_metal_coords, _parse_pdbqt_atoms, load_heavy_crystal, compute_heavy_automorphisms, symmetry_rmsd
from eval_panel_ms3 import save


def ambiguous_pair(receptor, ligand, serials, xyz):
    ions=np.array([p for _,p in load_receptor_metal_coords(receptor)])
    if len(ions)<2:return False
    types={i:t for i,t,_ in _parse_pdbqt_atoms(ligand)}
    use=[types[i] in ('N','NA','OA','O','S','SA') for i in serials]
    ds=np.sum((np.asarray(xyz)[:,use,None,:]-ions)**2,axis=3)
    return bool(np.any((ds <= 2.8**2).sum(axis=2)>=2))


def record(name,t,seed,x,hit,flag):
    g=np.add.accumulate(x*CORE,axis=1)[:,-1]
    s=g+.0625*x[:,11];m=s+1.125*x[:,17]
    return dict(panel=name,target=t,seed=seed,ambiguous=int(flag),G1=int(hit[0]),strain=int(hit[s.argmin()]),MS3=int(hit[m.argmin()]),abstain=int(hit[(s if flag else m).argmin()]))


def main(pb,panel,dump,out):
    if not __debug__:raise RuntimeError('assertions required')
    q=pb/'quality24';pool=q/'pool20';z=np.load(q/'x20.npz');assert sha(pool/'sealed.json')==str(z['seal_sha'])
    x=z['x'];rms=z['rmsd'];ids=z['ids'];targets=z['targets'];seeds=z['seeds'];rows=[]
    for i,r in enumerate(sorted(read(pool/'sealed.json')['rows'],key=lambda v:(v['target'],v['seed']))):
        t=r['target'];assert (t,r['seed'])==(targets[i],seeds[i])
        folder=pool/str(r['part'])/'tasks'/r['task'];p=folder/'empirical_pool.json';assert sha(p)==r['pool_sha']
        obj=read(p);cs=obj['candidates'];assert [c['candidate_id'] for c in cs]==ids[i].tolist()
        order=np.argsort(np.add.accumulate(x[i]*CORE,axis=1)[:,-1],kind='stable')[:3]
        base=pb/'quality23/all23b'/t
        flag=ambiguous_pair(base/'receptor/receptor.pdbqt',base/'ligand/ligand.pdbqt',obj['heavy_serials'],[cs[j]['heavy_coords'] for j in order])
        rows.append(record('pb2',t,r['seed'],x[i,order],rms[i,order]<=2,flag))
    for t in read(Path('benchmarks/panel_v2/manifest.json'))['targets']:
        f=panel/'targets'/t
        serials,ref,_,_=load_heavy_crystal(f/'crystal_ligand_heavy.json')
        perms,_=compute_heavy_automorphisms(f/'ligand.fdmol',f/'ligand.pdbqt',serials,ref,max_matches=4097)
        for seed in range(42,47):
            p=read(dump/'tasks'/f'{t}__s{seed}'/'empirical_pool.json');cs=p['candidates'];assert serials==p['heavy_serials']
            x,order=features(cs);xyz=[cs[i]['heavy_coords'] for i in order[:3]]
            hit=[symmetry_rmsd(v,ref,perms)[1]<=2 for v in xyz]
            rows.append(record('panel_v2',t,seed,x[order[:3]],hit,ambiguous_pair(f/'receptor.pdbqt',f/'ligand.pdbqt',serials,xyz)))
    for name in ('pb2','panel_v2'):
        sub=[r for r in rows if r['panel']==name];print(name,len(sub),{k:sum(r[k] for r in sub) for k in ('ambiguous','G1','strain','MS3','abstain')})
        print(sorted(set(r['target'] for r in sub if r['MS3']!=r['abstain'])))
    save(out,rows)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
