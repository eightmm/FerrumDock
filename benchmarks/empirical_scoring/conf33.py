"""Q33 paired four-way control and conformer pilot. No crystal scoring in preparation."""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from frozen24 import read, sha, features, CORE
from strain33 import graph, identity, check, minimize, Unavailable
from screen32 import save


def prepare(binary, local, out, remainder=False, pb2=False, shard=None, strict_matches=False, *, expand_split=None, stereo_h_only=False):
    if stereo_h_only and not expand_split:
        raise ValueError('retained-H supplement requires expanded sampling')
    if expand_split is not None and (not __debug__ or expand_split not in ('dev','held_out') or pb2 or remainder or not strict_matches):
        raise ValueError('expanded sampling requires checked Panel v2 symmetry and a single split')
    sys.path.insert(0,str(Path('tools').resolve()))
    import fdprep_cli as cli
    import fdprep_states as states
    import fdprep_state_library as library
    cli.pi.load_backend()
    original = read(local/'panel-ms3/paired1/plan.json')
    src = Path('benchmarks/panel_v2/manifest.json')
    assert sha(src)==original['panel'] and sha(binary)==original['binary']
    meta = read(src)['targets']
    out.mkdir()
    roster, prepared, attempts = [],{},[]
    cohort = original['targets'][32:] if remainder else original['targets'][:32]
    if pb2:
        import pbconf33
        from frozen24 import EXCLUDED
        cohort = pbconf33.inputs(local,remainder)
    if expand_split:
        cohort = sorted(t for t,v in meta.items() if v['split']==expand_split)
    if shard is not None:
        index,count = shard
        if not ((expand_split or (pb2 and remainder)) and 0<=index<count<=len(cohort)):
            raise ValueError('invalid PB2 remainder shard')
        cohort = cohort[index::count]
    for t in cohort:
        if pb2:
            if t in EXCLUDED:
                roster.append(dict(target=t,retained=0,eligible=0,reason='unresolved identity'))
                continue
            receptor,box,pdbqt = pbconf33.files(local,t)
        else:
            folder = local/'panel_v2/targets'/t
            for name,entry in meta[t]['files'].items():
                assert sha(folder/name)==entry['sha256']
            receptor,box,pdbqt = folder/'receptor.fdmol',folder/'box.json',folder/'ligand.pdbqt'
        text = pdbqt.read_text().splitlines()
        smiles, = [s.split()[2] for s in text if s.startswith('REMARK SMILES ') and not s.startswith('REMARK SMILES IDX ')]
        kept = []
        error = ''
        try:
            mol = graph(smiles)
            heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
            if stereo_h_only and len(heavy)==mol.GetNumAtoms():
                continue
            if len(heavy)!=mol.GetNumAtoms() and not stereo_h_only:
                raise Unavailable('retained stereo H')
            n = mol.GetNumAtoms()
            expected = identity(mol)
            pairs = [int(i) for s in text if s.startswith('REMARK SMILES IDX ') for i in s.split()[3:]]
            if sorted(pairs[::2])!=list(range(1,n+1)) or len(set(pairs[1::2]))!=n:
                raise Unavailable('incomplete source serial map')
            refs = dict(zip(pairs[::2],pairs[1::2],strict=True))
            perms = mol.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=4097)
            if not 0<len(perms)<=4096:
                raise Unavailable('symmetry cap')
            if strict_matches:
                perms = library.state_preserving_matches(mol,mol,perms)
                if not perms:
                    raise Unavailable('no state-preserving symmetry')
            if stereo_h_only:
                atoms = {int(l[6:11]):l[77:].strip() for l in text if l.startswith(('ATOM  ','HETATM'))}
                if any(atoms.get(refs[i+1])!='HD' for i in range(n) if i not in heavy):
                    raise Unavailable('stereo-defining H not retained')
                perms = library._heavy_automorphisms(mol)
            for seed in range(3330,3394 if expand_split else 3338):
                item = dict(target=t,seed=seed,energy='',result='')
                attempts.append(item)
                full = Chem.AddHs(mol)
                variant = (seed-3330)//16
                p = AllChem.srETKDGv3() if variant>=2 else AllChem.ETKDGv3()
                if expand_split:
                    p.useRandomCoords = bool(variant%2)
                    item['sampler'] = ('small-ring' if variant>=2 else 'standard') + ('-random' if variant%2 else '-distance')
                p.numThreads = 1
                p.randomSeed = seed
                p.enforceChirality = True
                if AllChem.EmbedMolecule(full,p)!=0:
                    item['result']='embedding failed'
                    continue
                try:
                    check(full,expected)
                    energy = minimize(full,False,expected)
                    item['energy'] = energy
                    Chem.SanitizeMol(full)
                    block = (Chem.MolToMolBlock(full)+'$$$$\n').encode('ascii')
                    if identity(states.source_molecule(block,'.sdf'))!=expected:
                        raise Unavailable('state changed after SDF')
                    xyz = library._heavy_coords_from_sdf_block(block)
                    if any(library.symmetry_rmsd(xyz,r['coords'],perms)<.5 for r in kept):
                        item['result']='duplicate'
                        continue
                    dest = out/t/str(seed)
                    dest.mkdir(parents=True)
                    info = cli.ligand(block,'sdf',dest,t,seed=seed)
                    if info['isomeric_smiles']!=expected or info['formal_charge']!=Chem.GetFormalCharge(mol):
                        raise Unavailable('state changed in preparation')
                    mapping = info['rdkit_index_to_serial']
                    states.check_export(block,(dest/'ligand.pdbqt').read_text(),mapping,expected)
                    if stereo_h_only and not set(range(n))<=mapping.keys():
                        raise Unavailable('stereo-defining H lost on export')
                    subprocess.run([binary,'inspect-prepared',dest/'ligand.fdmol'],check=True,capture_output=True,timeout=30)
                    kept.append(dict(coords=xyz,energy=energy,seed=seed,path=str(dest/'ligand.fdmol'),
                                     serials=[mapping[i] for i in heavy],receipt=info))
                    item['result']='accepted'
                except (ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
                    item['result']=str(exc)[:180]
            if not kept or (not expand_split and len(kept)<4):
                raise Unavailable('no conformers' if expand_split else 'fewer than four conformers')
            selected = sorted(kept,key=lambda x:(x['energy'],x['seed']))
            if not expand_split:
                selected = selected[:4]
            if len({c['receipt']['torsions'] for c in selected})!=1:
                raise Unavailable('torsion count drift')
            prepared[t] = dict(selected=selected,smiles=smiles,source_serials=[refs[j+1] for j in heavy],
                               receptor=str(receptor),box=str(box),receptor_sha=sha(receptor),box_sha=sha(box))
            if stereo_h_only:
                prepared[t]['heavy_indices'] = heavy
                prepared[t]['source_h'] = {str(j):refs[j+1] for j in range(n) if j not in heavy}
        except Unavailable as exc:
            error = str(exc)
        roster.append(dict(target=t,retained=len(kept),eligible=int(t in prepared),reason=error))
    save(out/'roster.csv',roster)
    save(out/'attempts.csv',attempts)
    flags = original['flags']+[original['profiles']['G1'],'--dump-empirical-pool']
    flags[flags.index('--exhaustiveness')+1]='256'
    plan = dict(binary=sha(binary),panel=sha(src),prepared=prepared,flags=flags,rdkit=rdBase.rdkitVersion,pb2=pb2)
    if expand_split:
        plan.update(expand_split=expand_split,shard=shard,sampler='4x16-mmff94s-state-v1')
        if stereo_h_only:
            plan['stereo_h_only'] = True
    (out/'plan.json').write_text(json.dumps(plan,allow_nan=False))
    print('eligible',len(prepared),'of',len(roster),'attempts',len(attempts))


def dock(binary, local, out):
    plan = read(out/'plan.json')
    if 'expand_split' in plan:
        raise ValueError('expanded libraries require explicit stream assignment')
    assert sha(binary)==plan['binary']
    src = Path('benchmarks/panel_v2/manifest.json')
    assert sha(src)==plan['panel']
    meta = read(src)['targets']
    tasks = []
    for t,v in plan['prepared'].items():
        for key in ('receptor','box'):
            p = Path(v[key])
            if plan.get('pb2'):
                assert sha(p)==v[key+'_sha']
            else:
                assert sha(p)==meta[t]['files'][p.name]['sha256']
        for seed in range(42,47):
            for j in range(4):
                # Same first stream in both arms: compute once and reuse by ID.
                for c in ([0,j] if j else [0]):
                    conf = v['selected'][c]
                    p = Path(conf['path'])
                    assert sha(p)==conf['receipt']['fdmol_sha256'] and sha(p.with_suffix('.pdbqt'))==conf['receipt']['pdbqt_sha256']
                    tasks.append(dict(task_id=f'{t}_s{seed}_r{j}_c{c}',ligand=str(p),receptor=v['receptor'],box_json=v['box'],seed=seed+1000*j))
    assert tasks and len(tasks)==35*len(plan['prepared'])
    launch(binary, out, plan, tasks)


def launch(binary, out, plan, tasks):
    if not __debug__ or not tasks or sha(binary)!=plan['binary'] or plan!=read(out/'plan.json'):
        raise ValueError('unchecked launch or changed plan')
    for name,items in [('warm',tasks[:5]),('all',tasks)]:
        path = out/(name+'.json')
        with path.open('x') as stream:
            json.dump(dict(tasks=items),stream)
        with (out/(name+'.log')).open('x') as stream:
            start = time.monotonic()
            subprocess.run([binary,*plan['flags'],'--manifest',path,'--out-dir',out/name],stdout=stream,stderr=stream,check=True,timeout=1200)
            wall = time.monotonic()-start
        batch = read(out/name/'batch_manifest.json')
        assert batch['accounting']['completed']==len(items) and batch['configuration']['ordered_pair_gradients']
        seal = {r['task_id']:[sha(out/name/'tasks'/r['task_id']/f) for f in ('manifest.json','empirical_pool.json')] for r in items}
        (out/(name+'.seal.json')).write_text(json.dumps(dict(hashes=seal,wall=wall,plan=sha(out/'plan.json'))))
        print(name,len(items),wall)


def select(candidates,quota=0):
    if quota not in (0,1,2):
        raise ValueError('unexpected stream quota')
    chosen,counts = [],{}
    ordered = sorted(candidates,key=lambda r:r[0])
    # Give each stream at most one new slot per round, then fill by score.
    for limit in [*range(1,quota+1),None]:
        for c in ordered:
            stream = c[3] if quota else None
            if limit and counts.get(stream,0)>=limit:
                continue
            if all(np.square(c[1]-b[1]).sum(axis=1).mean()>=4. for b in chosen):
                chosen.append(c)
                counts[stream] = counts.get(stream,0)+1
            if len(chosen)==9:
                return chosen
    return chosen


def evaluate(binary,local,out,diagnostic=False,quota=0):
    from run_panel_v2_gpu_ablation import load_heavy_crystal
    seal = read(out/'all.seal.json')
    assert sha(out/'plan.json')==seal['plan']
    plan = read(out/'plan.json')
    meta = read(Path('benchmarks/panel_v2/manifest.json'))['targets']
    rows = []
    for t,v in plan['prepared'].items():
        mol = graph(v['smiles'])
        if plan.get('pb2'):
            import pbconf33
            references = pbconf33.references(local,t,mol)
        else:
            p = local/'panel_v2/targets'/t/'crystal_ligand_heavy.json'
            assert sha(p)==meta[t]['files'][p.name]['sha256']
            serials,ref,elements,_ = load_heavy_crystal(p)
            indices = [serials.index(i) for i in v['source_serials']]
            assert [elements[i].upper() for i in indices]==[a.GetSymbol().upper() for a in mol.GetAtoms()]
            perms = mol.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=4097)
            assert 0<len(perms)<=4096
            references = np.array(ref)[indices][np.asarray(perms)]
        for s in range(42,47):
            for arm in ('single','multi'):
                candidates = []
                effort = dict(chains_completed=0,mc_proposals_completed=0,total_evaluations=0)
                for j in range(4):
                    c = 0 if arm=='single' else j
                    key = f'{t}_s{s}_r{j}_c{c}'
                    folder = out/'all/tasks'/key
                    assert [sha(folder/f) for f in ('manifest.json','empirical_pool.json')]==seal['hashes'][key]
                    m = read(folder/'manifest.json')
                    dump = read(folder/'empirical_pool.json')
                    conf = v['selected'][c]
                    assert m['inputs']['ligand']['fdmol_sha256']==conf['receipt']['fdmol_sha256']
                    assert m['configuration']['seed']==s+1000*j and m['status']=='completed'
                    for field in effort:
                        effort[field] += m['effort'][field]
                    raw = dump['candidates']
                    assert all(r['feasible'] and not r['polished'] for r in raw)
                    x,order = features(raw)
                    assert [raw[a]['candidate_id'] for a in order[:len(m['poses'])]]==[p['candidate_id'] for p in m['poses']]
                    scores = np.add.accumulate(x*CORE,axis=1)[:,-1]
                    idx = [dump['heavy_serials'].index(q) for q in conf['serials']]
                    assert len(set(idx))==len(idx)==len(dump['heavy_serials'])
                    for score,r in zip(scores,raw,strict=True):
                        xyz = np.array(r['heavy_coords'])[idx]
                        assert np.isfinite(xyz).all()
                        candidates.append((score,xyz,c,key,r['candidate_id']))
                chosen = select(candidates,quota)
                rms = [np.sqrt(np.square(a[1]-references).sum(axis=2).mean(axis=1).min()) for a in chosen]
                diagnostic_fields = {}
                if diagnostic:
                    # Evaluation only, after selection. Did a hit disappear from
                    # the four pools, or did the global ranker discard it?
                    best = [min(np.sqrt(np.square(a[1]-references).sum(axis=2).mean(axis=1).min())
                                for a in candidates if a[3].split('_')[-2]==f'r{j}') for j in range(4)]
                    diagnostic_fields = dict(oracle=int(min(best)<=2),min_rmsd=min(best),
                                             **{f'pool{j}':int(d<=2) for j,d in enumerate(best)})
                rows.append(dict(target=t,seed=s,arm=arm,candidates=len(candidates),modes=len(chosen),winner=chosen[0][2],
                                 task=chosen[0][3],candidate_id=chosen[0][4],rmsd=rms[0],**effort,
                                 **{f'top{n}':int(min(rms[:n])<=2) for n in (1,3,9)},**diagnostic_fields))
    if diagnostic:
        from screen32 import load
        original = load(out/'trials.csv')
        assert len(rows)==len(original)
        assert all(all(str(r[key])==v for key,v in prev.items()) for r,prev in zip(rows,original))
    if quota:
        from screen32 import load
        original = load(out/'trials.csv')
        assert len(original)==len(rows)
        for a,b in zip(original,rows):
            assert all(str(b[key])==a[key] for key in a if key not in ('top3','top9','modes'))
    save(out/(f'quota{quota}.csv' if quota else 'coverage.csv' if diagnostic else 'trials.csv'),rows)
    for arm in ('single','multi'):
        sub = [r for r in rows if r['arm']==arm]
        print(arm,len(sub),{k:sum(r[k] for r in sub) for k in ('top1','top3','top9',*effort)})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    mode = sys.argv[1]
    paths = [Path(p).resolve() for p in sys.argv[2:]]
    if mode in ('quota1','quota2'):
        evaluate(*paths,quota=int(mode[-1]))
    elif mode == 'coverage':
        evaluate(*paths,diagnostic=True)
    elif mode == 'prepare-pb2':
        prepare(*paths,pb2=True)
    elif mode == 'prepare-rest':
        prepare(*paths, remainder=True)
    else:
        {'prepare':prepare,'dock':dock,'evaluate':evaluate}[mode](*paths)
