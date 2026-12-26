"""Post-hoc attribution, using only candidates verified against native Panel v2 outputs."""
import csv
import sys
from pathlib import Path
from eval_panel_ms3 import read, save, poses, load_heavy_crystal, compute_heavy_automorphisms, symmetry_rmsd
from frozen24 import features, CORE
from panel_ms3 import sha
import numpy as np


def main(root,run,dump,report,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    plan=read(run/'plan.json');rows=[]
    with (report/'trials.csv').open() as f:
        prior={(r['target'],int(r['seed'])):r for r in csv.DictReader(f)}
    for ix,t in enumerate(plan['targets']):
        folder=root/'targets'/t
        serials,ref,_,_=load_heavy_crystal(folder/'crystal_ligand_heavy.json')
        perms,_=compute_heavy_automorphisms(folder/'ligand.fdmol',folder/'ligand.pdbqt',serials,ref,max_matches=4097)
        arm='a-G1' if ix<60 else 'b-G1'
        seals=read(run/(arm+'.seal.json'))['hashes']
        for seed in range(42,47):
            k=f'{t}__s{seed}';p=dump/'tasks'/k;d=read(p/'manifest.json')
            m,ids,coords=poses(run/arm/'tasks'/k,seals[k],serials)
            assert d['inputs']==m['inputs'] and d['poses']==m['poses'] and sha(p/'poses.pdbqt')==sha(run/arm/'tasks'/k/'poses.pdbqt')
            for key in m['effort']:
                if key!='empirical_evaluations':assert d['effort'][key]==m['effort'][key],k
            obj=read(p/'empirical_pool.json');assert obj['heavy_serials']==serials
            cs=obj['candidates'];x,order=features(cs)
            assert all(c['feasible'] for c in cs) and [cs[i]['candidate_id'] for i in order[:len(ids)]]==ids
            top=x[order[:3]];core=np.add.accumulate(top*CORE,axis=1)[:,-1]
            metal=1.125*top[:,17];strain=.0625*top[:,11]
            rms=[symmetry_rmsd(coords[i],ref,perms)[1] for i in ids[:3]]
            picks={'G1':0,'metal':int(np.argmin(core+metal)),'strain':int(np.argmin(core+strain)),'MS3':int(np.argmin(core+metal+strain))}
            j=picks['MS3'];assert ids[j]==int(prior[t,seed]['MS3_id']),k
            r=dict(target=t,seed=seed,selected_rank=j+1,gap=core[j]-core[0],metal_delta=metal[j]-metal[0],strain_delta=strain[j]-strain[0])
            for name,i in picks.items():r[name+'_rmsd']=rms[i]
            rows.append(r)
    assert len(rows)==605
    save(out,rows)
    for name in ('G1','metal','strain','MS3'):
        hits=[r[name+'_rmsd']<=2 for r in rows]
        if name=='G1':base=hits
        print(name,sum(hits),sum(a and not b for a,b in zip(hits,base)),sum(b and not a for a,b in zip(hits,base)))
    for r in rows:
        if (r['G1_rmsd']<=2)!=(r['MS3_rmsd']<=2):print(r)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
