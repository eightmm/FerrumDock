"""Q38–39 strict atom-state symmetry and frozen G1, no crystal-driven choices."""
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem
from scipy.spatial.distance import cdist

from dock38 import schedules, unique
from frozen24 import read,require,sha
from pbconf33 import refs
from pool34 import FIELDS,agreement,greedy,stream
from rings35 import graph
from screen32 import load,save
from streams36 import inputs,native,write

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from fdprep_state_library import state_preserving_matches


def mappings(query,target):
    require(query.GetNumAtoms()==target.GetNumAtoms() and query.GetNumBonds()==target.GetNumBonds(),'graph size drift')
    raw = target.GetSubstructMatches(query,uniquify=False,useChirality=True,maxMatches=4097)
    keep = state_preserving_matches(query,target,raw)
    require(0<len(keep)<=len(raw)<=4096,'unmatched or truncated chemical state')
    return np.asarray(keep),len(raw)


def selection(score,direct,symmetric):
    first = greedy(score,direct)
    prefix = first[:3]
    protected = prefix.copy()
    for i in np.argsort(score,kind='stable'):
        if all(symmetric[i,k]>=4. for k in protected):
            protected.append(int(i))
        if len(protected)==9:
            break
    return {'direct':first,'sym':greedy(score,symmetric),'protect3':protected}


def verify_inputs(src,strict,root):
    plan = read(root/'plan.json')
    seal = read(root/'all.seal.json')
    require(sha(root/'plan.json')==seal['plan'] and sha(root/'all.json')==seal['manifest'] and
            sha(src/'plan.json')==plan['source'] and sha(src/'roster.csv')==plan['roster'] and
            sha(root/'rings.csv')==plan['rings'],'plan or roster changed')
    original = read(src/'plan.json')['prepared']
    rebuilt = read(strict/'plan.json')
    require(rebuilt['atom_state_filter'] and list(original)==list(rebuilt['prepared']),'strict eligibility drift')
    for t,meta in original.items():
        for a,b in zip(meta['selected'],rebuilt['prepared'][t]['selected'],strict=True):
            require(all(a[k]==b[k] for k in ('serials','seed','coords','energy')) and
                    all(a['receipt'][k]==b['receipt'][k] for k in ('fdmol_sha256','pdbqt_sha256')),'strict input drift '+t)
    return original,seal


def evaluate(local,src,strict,root,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    original,seal = verify_inputs(src,strict,root)
    tasks = {v['task_id']:v for v in read(root/'all.json')['tasks']}
    rings = {v['target']:v for v in load(root/'rings.csv')}
    require(tasks.keys()==seal['hashes'].keys() and original.keys()==rings.keys(),'task or ring roster')
    out.mkdir()
    rows,labels,audit,seen = [],{},[],set()
    for t,meta in original.items():
        state = inputs(t,meta,None)
        mol = graph(meta['smiles'])
        perms,n_raw = mappings(mol,mol)
        alt = int(rings[t]['alternative'])
        pending = []
        for seed in range(42,47):
            cache = {}
            for j,cs in enumerate(unique(alt)):
                for c in cs:
                    k = f'{t}_s{seed}_r{j}_c{c}'
                    seen.add(k)
                    cache[k] = stream(root,seal,k,meta['selected'][c],seed+1000*j)
            for arm,indices in schedules(alt).items():
                keys = [f'{t}_s{seed}_r{j}_c{c}' for j,c in enumerate(indices)]
                xyzs,scores,_,ids,natives,efforts,receptors = zip(*(cache[k] for k in keys))
                require(set(receptors)=={state['receptor'][0]},'receptor digest')
                xyz,score = map(np.concatenate,(xyzs,scores))
                picks = selection(score,*agreement(xyz,perms))
                j,p = divmod(picks['direct'][0],20)
                cid,k = ids[j][p],keys[j]
                require(cid==natives[j][0] and all(v[0]==20*j+p for v in picks.values()),'non-native winner')
                effort = {field:sum(e[field] for e in efforts) for field in FIELDS}
                row = dict(target=t,seed=seed,arm=arm,task=k,candidate_id=cid,native_rank=1,
                           winner=indices[j],alternative=alt,rotors=meta['selected'][0]['receipt']['torsions'],**effort)
                if k not in labels:
                    folder = root/'all/tasks'/k
                    native(folder,read(folder/'manifest.json'),read(folder/'empirical_pool.json'),tasks[k],state,
                           meta['selected'][indices[j]]['serials'])
                pending.append((row,xyz,picks))
        # All choices for this target are fixed before reading the crystal.
        path,_ = refs(local,t)
        ref = Chem.RemoveHs(Chem.SDMolSupplier(str(path),removeHs=False)[0])
        Chem.AssignStereochemistryFrom3D(ref,replaceExistingTags=True)
        indices,n = mappings(mol,ref)
        coords = ref.GetConformer().GetPositions()[indices]
        audit.append(dict(target=t,raw_self=n_raw,strict_self=len(perms),raw_ref=n,strict_ref=len(indices)))
        for row,xyz,picks in pending:
            rms = np.sqrt(cdist(xyz.reshape(80,-1),coords.reshape(len(coords),-1),'sqeuclidean').min(axis=1)/xyz.shape[1])
            require(np.isfinite(rms).all(),'nonfinite RMSD')
            for policy,chosen in picks.items():
                r = dict(**row,policy=policy,modes=len(chosen),rmsd=rms[chosen[0]],oracle=int(rms.min()<=2.),
                         **{f'top{n}':int(rms[chosen[:n]].min()<=2.) for n in (1,3,9)})
                rows.append(r)
                label = labels.setdefault(row['task'],r)
                require(label['candidate_id']==r['candidate_id'] and label['top1']==r['top1'],'conflicting winner')
    require(seen==set(tasks) and len(rows)==45*len(original),'incomplete trial set')
    save(out/'trials.csv',rows)
    save(out/'winners.csv',list(labels.values()))
    save(out/'mapping.csv',audit)
    write(out/'seal.json',{p:sha(out/p) for p in ('trials.csv','winners.csv','mapping.csv')})
    print('verified',len(seen),'tasks',len(rows),'predictions',len(labels),'unique rank ones')
    for arm in ('single','ring','multi'):
        for policy in ('direct','sym','protect3'):
            group = [r for r in rows if r['arm']==arm and r['policy']==policy]
            print(arm,policy,*[sum(r[k] for r in group) for k in ('top1','top3','top9','oracle','chains_completed','total_evaluations')])


if __name__=='__main__':
    evaluate(*(Path(p).resolve() for p in sys.argv[1:]))
