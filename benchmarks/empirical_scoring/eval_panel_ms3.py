"""Audit native G1/MS3 selections, with PB2 overlap as sensitivity only."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from leakage_audit import canon_and_scaffold, extract_receptor_seq, extract_ligand_smiles, kmer_set
from panel_ms3 import sha
from run_panel_v2_gpu_ablation import (compute_heavy_automorphisms, is_metal_target,
                                      load_heavy_crystal, symmetry_rmsd)


def read(p):
    return json.loads(p.read_text())


def overlap(panel, root, pb):
    roster=(pb/'source/roster.txt').read_text().splitlines()
    assert len(set(roster))==308
    receptors={};smiles=set();scaffolds=set()
    for name in roster:
        folder=pb/'quality23/all23b'/name
        receptors[name]=kmer_set(extract_receptor_seq(folder/'receptor/receptor.pdbqt'))
        s,c=canon_and_scaffold(read(folder/'ligand/receipt.json')['isomeric_smiles'])
        assert s and receptors[name]
        smiles.add(s);scaffolds.add(c)
    for t,m in panel.items():
        path=root/'targets'/t
        s,c=canon_and_scaffold(extract_ligand_smiles(path/'ligand.pdbqt'))
        q=kmer_set(extract_receptor_seq(path/'receptor.pdbqt'))
        similarity,nearest=max((len(q&r)/len(q|r),k) for k,r in receptors.items())
        assert t.upper() not in {k[:4] for k in roster}
        yield dict(target=t,split=m['split'],metal=int(is_metal_target(m)),ligand=m['ligand']['resname'],
                   smiles_match=int(bool(s) and s in smiles),scaffold_match=int(bool(c) and c in scaffolds),
                   closest=nearest,jaccard=similarity,low_overlap=int(bool(s and q) and s not in smiles and not (c and c in scaffolds) and similarity<.5))


def poses(folder, digest, serials):
    mp=folder/'manifest.json';assert sha(mp)==digest
    m=read(mp);p=folder/'poses.pdbqt'
    assert m['status']=='completed' and sha(p)==next(a['sha256'] for a in m['artifacts'] if a['name']==p.name)
    coords=[]
    for block in p.read_text().split('MODEL')[1:]:
        heavy=[l for l in block.splitlines() if l.startswith(('ATOM  ','HETATM')) and l[77:].strip() not in ('H','HD','HS')]
        assert [int(l[6:11]) for l in heavy]==serials
        coords.append([tuple(float(l[i:i+8]) for i in (30,38,46)) for l in heavy])
    ids=[r['candidate_id'] for r in m['poses']]
    assert len(coords)==len(ids)==len(set(ids)) and ids and np.isfinite(coords).all()
    assert all(r['intramolecular_reference']==m['poses'][0]['intramolecular'] for r in m['poses'])
    return m,ids,dict(zip(ids,coords))


def save(path,rows):
    with path.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(root,pb,run,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    plan=read(run/'plan.json');src=Path('benchmarks/panel_v2/manifest.json');assert sha(src)==plan['panel']
    panel=read(src)['targets'];results=[];targets=[];seals={}
    for part in ('a','b'):
        for arm in ('G1','MS3'):
            name=part+'-'+arm
            seals[name]=read(run/f'{name}.seal.json')
            assert sha(run/name/'batch_manifest.json')==seals[name]['batch']
    for meta in overlap(panel,root,pb):
        t=meta['target'];p=root/'targets'/t
        for name,entry in panel[t]['files'].items():
            assert sha(p/name)==entry['sha256']
        serials,ref,_,_=load_heavy_crystal(p/'crystal_ligand_heavy.json')
        perms,method=compute_heavy_automorphisms(p/'ligand.fdmol',p/'ligand.pdbqt',serials,ref,max_matches=4097)
        assert 0<len(perms)<=4096
        part='a' if plan['targets'].index(t)<60 else 'b'
        meta.update(method=method,perms=len(perms))
        for seed in range(42,47):
            k=f'{t}__s{seed}';arms=[]
            for arm in ('G1','MS3'):
                name=part+'-'+arm
                arms.append(poses(run/name/'tasks'/k,seals[name]['hashes'][k],serials))
            (a,ai,ac),(b,bi,bc)=arms
            ea=a['effort'].copy();eb=b['effort'].copy();ca=ea.pop('empirical_evaluations');cb=eb.pop('empirical_evaluations')
            assert ea==eb and a['inputs']==b['inputs'] and ac==bc and ai[3:]==bi[3:] and sorted(ai[:3])==sorted(bi[:3]),k
            assert 0<=cb-ca<=3
            scores={i:symmetry_rmsd(ac[i],ref,perms) for i in ai}
            r=dict(target=t,seed=seed,modes=len(ai),changed=int(ai[0]!=bi[0]),eval=ea['total_evaluations'])
            for arm,ids in [('G1',ai),('MS3',bi)]:
                r[arm+'_id']=ids[0];r[arm+'_direct'],r[arm+'_sym']=scores[ids[0]]
                for n in (1,3,9):
                    r[f'{arm}_top{n}']=int(any(scores[i][1]<=2 for i in ids[:n]))
            results.append(r)
        for arm in ('G1','MS3'):
            for n in (1,3,9):
                meta[f'{arm}_top{n}']=sum(r[f'{arm}_top{n}'] for r in results[-5:])
            meta[arm+'_direct']=sum(r[arm+'_direct']<=2 for r in results[-5:])
        meta['delta']=meta['MS3_top1']-meta['G1_top1'];targets.append(meta)
    assert len(results)==605 and len(targets)==121
    groups={'all':targets,'dev':[t for t in targets if t['split']=='dev'],'held_out':[t for t in targets if t['split']=='held_out'],
            'metal':[t for t in targets if t['metal']],'nonmetal':[t for t in targets if not t['metal']],
            'low_overlap':[t for t in targets if t['low_overlap']]}
    groups['low_overlap_held']=[t for t in groups['low_overlap'] if t['split']=='held_out']
    groups['low_overlap_metal']=[t for t in groups['low_overlap'] if t['metal']]
    for method in sorted({t['method'] for t in targets}):
        groups[method]=[t for t in targets if t['method']==method]
    summary=[]
    for name,sub in groups.items():
        if not sub:continue
        d=np.array([t['delta'] for t in sub])*20
        lo,hi=np.quantile(np.random.default_rng(20261226).choice(d,(10000,len(d))).mean(axis=1),[.025,.975])
        row=dict(group=name,targets=len(sub),trials=5*len(sub),delta_pp=d.mean(),lo=lo,hi=hi,positive=(d>0).sum(),negative=(d<0).sum())
        for key in ('G1_top1','MS3_top1','G1_top3','MS3_top3','G1_top9','MS3_top9','G1_direct','MS3_direct'):
            row[key]=sum(t[key] for t in sub)
        summary.append(row);print(name,*list(row.values())[1:])
    out.mkdir();save(out/'summary.csv',summary);save(out/'trials.csv',results);save(out/'targets.csv',targets)
    print('changes',sum(r['changed'] for r in results),'effort',sum(r['eval'] for r in results))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
