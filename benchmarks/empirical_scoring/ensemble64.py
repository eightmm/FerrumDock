"""Panel v2 external conformer diversity controls. Run from the repository root."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tools'),str(ROOT/'benchmarks')]
from conformer_axes import topology, classify
from cooperative_panel import require, SEEDS
from run_frozen_ablation import bootstrap_ci_pp


def assign(energy, distance):
    """Nested farthest-first within 10 kcal/mol of the minimum; never force strain."""
    import math
    require(energy and all(math.isfinite(e) for e in energy) and energy==sorted(energy),'invalid energy order')
    pool = [i for i,e in enumerate(energy) if e<=energy[0]+10]
    diverse = [0]
    nearest = {i:math.inf for i in pool[1:]}
    while nearest and len(diverse)<8:
        for i in nearest:
            d = distance(i,diverse[-1])
            require(math.isfinite(d) and d>=0,'invalid conformer distance')
            nearest[i] = min(nearest[i],d)
        choice = max(nearest,key=lambda i:(nearest[i],-i))
        diverse.append(choice)
        del nearest[choice]
    def cycle(order,n):
        return [order[j%min(n,len(order))] for j in range(8)]
    return {'single':[0]*8,'energy4':cycle(pool,4),'energy8':cycle(pool,8),
            **{f'diverse{n}':cycle(diverse,n) for n in (2,4,8)}}


def symmetry(smiles):
    from strain33 import graph
    import fdprep_state_library as lib
    mol = graph(smiles)
    if mol.GetNumAtoms()!=mol.GetNumHeavyAtoms():
        return mol,lib._heavy_automorphisms(mol)
    perms = mol.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=4097)
    require(0<len(perms)<=4096,'symmetry cap')
    perms = lib.state_preserving_matches(mol,mol,perms)
    require(perms,'empty symmetry')
    return mol,perms


def check_source_stereo(mol, v, path):
    """Validate the stereo-defining H in the *input*, never a crystal reference."""
    from strain33 import Chem, check, identity
    coords = {int(l[6:11]):tuple(float(l[k:k+8]) for k in (30,38,46))
              for l in path.read_text().splitlines() if l.startswith(('ATOM  ','HETATM'))}
    mapping = dict(zip(v['heavy_indices'],v['source_serials'],strict=True))
    mapping.update({int(k):s for k,s in v['source_h'].items()})
    require(set(mapping)==set(range(mol.GetNumAtoms())) and len(set(mapping.values()))==len(mapping),
            'incomplete source stereo map')
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i,s in mapping.items():
        conf.SetAtomPosition(i,coords[s])
    copy = Chem.Mol(mol)
    copy.RemoveAllConformers()
    copy.AddConformer(conf)
    check(copy,identity(mol))


def prepare_run(local,root,out,pilot,split='dev',supplement=False):
    from conf33 import read,sha,save
    import fdprep_state_library as lib
    panel = ROOT/'benchmarks/panel_v2/manifest.json'
    meta = read(panel)['targets']
    out.mkdir()
    lib.pi.load_backend()
    require(split in ('dev','held_out') and (not pilot or split=='dev'),'invalid split')
    ids = sorted(t for t,v in meta.items() if v['split']==split)
    folders = [root/'pilot'] if pilot else [root/f'part{i}' for i in range(8)]
    if supplement:
        require(not pilot,'supplement cannot be a pilot')
        rejected = []
        for folder in folders:
            with (folder/'roster.csv').open() as f:
                rejected.extend(r['target'] for r in csv.DictReader(f) if r['reason']=='retained stereo H')
        ids = sorted(rejected)
        folders = [root/'h1']
    prepared,coverage,hashes = {},[],{}
    flags = None
    for idx,folder in enumerate(folders):
        plan = read(folder/'plan.json')
        hashes[folder.name] = sha(folder/'plan.json')
        count = 1 if supplement else len(ids) if pilot else 8
        require(bool(plan.get('stereo_h_only'))==supplement and plan['panel']==sha(panel)
                and plan['expand_split']==split and plan['shard']==(None if supplement else [idx,count])
                and plan['sampler']=='4x16-mmff94s-state-v1' and plan['binary']==sha(local/'panel-ms3/fd'),'input mismatch')
        if flags is None:
            flags = plan['flags']
        require(flags==plan['flags'],'mixed flags')
        with (folder/'roster.csv').open() as f:
            roster = list(csv.DictReader(f))
        require([r['target'] for r in roster]==ids[idx::count] and
                {r['target'] for r in roster if int(r['eligible'])}==set(plan['prepared']),'roster mismatch')
        for row in roster:
            t = row['target']
            row.update(within10=0,distinct8=0)
            coverage.append(row)
            if t not in plan['prepared']:
                continue
            v = plan['prepared'][t]
            base = local/'panel_v2/targets'/t
            for name in ('receptor.fdmol','receptor.pdbqt','ligand.fdmol','ligand.pdbqt','box.json'):
                require(sha(base/name)==meta[t]['files'][name]['sha256'],'changed input')
            require(Path(v['receptor'])==base/'receptor.fdmol' and Path(v['box'])==base/'box.json','path mismatch')
            source = topology(base,v['source_serials'])
            mol,perms = symmetry(v['smiles'])
            heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
            require(len(heavy)==len(v['source_serials']) and heavy==v.get('heavy_indices',list(range(len(heavy)))),
                    'invalid dense heavy mapping')
            if supplement:
                require(set(map(int,v['source_h']))==set(range(mol.GetNumAtoms()))-set(heavy) and v['source_h'],
                        'missing stereo H')
                check_source_stereo(mol,v,base/'ligand.pdbqt')
            choices = v['selected']
            require(len(choices)==int(row['retained'])==len({c['seed'] for c in choices}),'invalid library')
            for c in choices:
                path = Path(c['path'])
                rec = c['receipt']
                require(path==folder/t/str(c['seed'])/'ligand.fdmol' and sha(path)==rec['fdmol_sha256'] and
                        sha(path.with_suffix('.pdbqt'))==rec['pdbqt_sha256'],'conformer drift')
                mapping = rec['rdkit_index_to_serial']
                require(c['serials']==[mapping[str(i)] for i in heavy] and
                        all(k in mapping for k in v.get('source_h',{})), 'serial drift')
                classify(source,topology(path.parent,c['serials']))
            energies = [c['energy'] for c in choices]
            v['arms'] = assign(energies,lambda i,j:lib.symmetry_rmsd(choices[i]['coords'],choices[j]['coords'],perms))
            row.update(within10=sum(e<=energies[0]+10 for e in energies),distinct8=len(set(v['arms']['diverse8'])))
            prepared[t] = v
    flags[flags.index('--exhaustiveness')+1] = '128'
    save(out/'coverage.csv',coverage)
    plan = dict(split=split,binary=plan['binary'],panel=sha(panel),flags=flags,prepared=prepared,shards=hashes,
                seeds=[42] if pilot else SEEDS,roster=len(coverage),coverage=sha(out/'coverage.csv'))
    (out/'plan.json').write_text(json.dumps(plan,allow_nan=False))
    print('eligible',len(prepared),'of',len(coverage),'distinct',sum(r['distinct8'] for r in coverage))
    return plan


def tasks(plan):
    for t,v in plan['prepared'].items():
        for s in plan['seeds']:
            for j in range(8):
                for c in sorted({arm[j] for arm in v['arms'].values()}):
                    yield dict(task_id=f'{t}_s{s}_r{j}_c{c}',ligand=v['selected'][c]['path'],
                               receptor=v['receptor'],box_json=v['box'],seed=s+1000*j)


EFFORT = ('chains_completed','mc_proposals_completed','total_evaluations','empirical_evaluations','failed_local_solves')


def validated_trials(local,out,*,observe=None,timing_plan=None,packed_rows=None):
    """Reconstruct and verify each GPU pool before optional offline diagnostics."""
    import numpy as np
    from conf33 import read,sha,select
    from pool34 import stream,references
    import fdprep_state_library as lib
    lib.pi.load_backend()
    plan,seal = read(out/'plan.json'),read(out/'all.seal.json')
    if timing_plan is None:
        require(sha(out/'coverage.csv')==plan['coverage'],'coverage drift')
    else:
        require(timing_plan==plan,'paired timing plan drift')
    expected = list(tasks(plan))
    if packed_rows is not None:
        require(timing_plan is not None and len(set(packed_rows))==len(packed_rows),'invalid packed timing plan')
        for task in expected:
            task['ligand_row'] = packed_rows.index(task.pop('ligand'))
    require(sha(out/'plan.json')==seal['plan'] and
            read(out/'all.json')['tasks']==expected and set(seal['hashes'])=={t['task_id'] for t in expected},'seal mismatch')
    batch = read(out/'all/batch_manifest.json')
    counts = batch['accounting']
    require(counts['tasks_total']==counts['completed']==len(seal['hashes']) and
            counts['failed']==counts['cancelled']==0 and counts['pipeline_drained'] and counts['credits_released']
            and batch['configuration']['ordered_pair_gradients'],'incomplete or unordered batch')
    results = {}
    split = plan.get('split','dev')
    panel = ROOT/'benchmarks/panel_v2/manifest.json'
    require(sha(panel)==plan['panel'],'changed reference roster')
    meta = read(panel)['targets']
    ptx = set()
    for t,v in plan['prepared'].items():
        require(meta[t]['split']==split,'mixed evaluation split')
        mol,perms = symmetry(v['smiles'])
        ref = references(local,'panel',t,v,mol,perms)
        for s in plan['seeds']:
            cache = {}
            for arm,indices in v['arms'].items():
                pool = []
                effort = dict.fromkeys(EFFORT,0)
                for j,c in enumerate(indices):
                    key = f'{t}_s{s}_r{j}_c{c}'
                    if key not in cache:
                        conf = v['selected'][c]
                        cache[key] = stream(out,seal,key,conf,s+1000*j,chains=128,allow_underfill=True)
                        m = read(out/'all/tasks'/key/'manifest.json')
                        cfg = m['configuration']
                        require(m['objective']['scorer']=='vina-pair-reference' and cfg['search_execution']=='resident-mc'
                                and cfg['search_strategy']=='mc-chains@1' and cfg['num_modes']==9
                                and cfg['backend']=='cuda' and cfg['optimizer']=='opt00' and cfg['mc_steps_per_chain']==30
                                and cfg['local_max_evaluations']==128 and m['exit_code']==0 and
                                m['inputs']['ligand']['pdbqt_sha256']==conf['receipt']['pdbqt_sha256'] and
                                m['inputs']['receptor']['pdbqt_sha256']==meta[t]['files']['receptor.pdbqt']['sha256'],
                                'backend, budget or identity drift')
                        ptx.add(m['cuda_execution']['ptx_sha256'])
                        require(len(ptx)==1 and len(next(iter(ptx)))==64,'mixed or missing PTX')
                    xyz,score,_,ids,_,work,receptor = cache[key]
                    require(receptor==v['receptor_sha'] and np.isfinite(score).all(),'invalid stream')
                    require(work['chains_requested']==128 and work['mc_proposals_requested']==3840,'requested effort drift')
                    for field in effort:
                        effort[field] += work[field]
                    pool.extend((e,x,c,key,i) for e,x,i in zip(score,xyz,ids,strict=True))
                chosen = select(pool)
                def rms(p):
                    return np.sqrt(np.square(p[1]-ref).sum(axis=2).mean(axis=1).min())
                hits = [rms(p)<=2 for p in chosen]
                results[t,s,arm] = dict(target=t,seed=s,arm=arm,distinct=len(set(indices)),candidates=len(pool),**effort,
                    top1=int(hits[0]),top3=int(any(hits[:3])),top9=int(any(hits)),pool=int(any(hits) or any(rms(p)<=2 for p in pool)))
                if observe is not None:
                    observe(t,s,arm,pool,perms,chosen)
    return results,next(iter(ptx)),plan


def evaluate(local,out,*,destination=None,comparison=None):
    from conf33 import save
    results,ptx,plan = validated_trials(local,out)
    destination = destination or out
    summary = summarize(results,plan.get('split','dev'),sorted(plan['prepared']),plan['seeds'],plan['roster'],ptx,comparison=comparison)
    save(destination/'trials.csv',list(results.values()))
    save(destination/'summary.csv',summary)
    return results,ptx


def adaptive_arm(torsions):
    """Exploratory CH23: choose a fixed policy using only prepared flexibility."""
    require(type(torsions) is int and torsions>=0,'invalid active torsion count')
    return 'diverse2' if torsions<5 else 'diverse4' if torsions<8 else 'diverse8'


def summarize(results,split,ids,seeds,roster,ptx,*,torsions=None,comparison=None):
    summary = []
    require(ids and len(set(ids))==len(ids)<=roster and len(set(seeds))==len(seeds)>0,'invalid denominator')
    require(comparison in (None,'hybrid8','pareto8'),'unknown comparison')
    arms = ('diverse8',comparison) if comparison else ('single','energy4','energy8','diverse2','diverse4','diverse8')
    require(set(results)=={(t,s,a) for t in ids for s in seeds for a in arms},'incomplete trials')
    pairs = [('single','single'),('energy4','single'),('energy8','energy4'),
             ('diverse2','single'),('diverse4','energy4'),('diverse8','energy8'),('diverse8','diverse4'),
             ('energy8','single'),('diverse4','single'),('diverse8','single')]
    if comparison:
        require(torsions is None, 'selection comparison requires fixed width')
        pairs = [('diverse8','diverse8'),(comparison,'diverse8')]
    if torsions is not None:
        require(set(torsions)==set(ids),'incomplete flexibility roster')
        results = dict(results)
        for t in ids:
            policy = adaptive_arm(torsions[t])
            for seed in seeds:
                results[t,seed,'adaptive'] = results[t,seed,policy]
        pairs.extend(('adaptive',control) for control in ('single','diverse2','diverse4','diverse8'))
    for arm,control in pairs:
        a = [results[t,s,arm] for t in ids for s in seeds]
        b = [results[t,s,control] for t in ids for s in seeds]
        row = dict(split=split,arm=arm,control=control,planned=roster*len(seeds),eligible=len(a),
                   distinct_sum=sum(x['distinct'] for x in a),ptx_sha256=ptx,
                   underfilled=sum(x['candidates']<160 for x in a),candidates=sum(x['candidates'] for x in a),
                   different_effort=sum(x['total_evaluations']!=y['total_evaluations'] for x,y in zip(a,b,strict=True)))
        for field in EFFORT:
            row[field] = sum(x[field] for x in a)
        for m in ('top1','top3','top9','pool'):
            row[m] = sum(x[m] for x in a)
            row[m+'_gains'] = sum(x[m]>y[m] for x,y in zip(a,b,strict=True))
            row[m+'_losses'] = sum(x[m]<y[m] for x,y in zip(a,b,strict=True))
            row[m+'_delta_pp'] = 100*(row[m]-sum(x[m] for x in b))/len(a)
            groups = [(sum(results[t,s,arm][m]-results[t,s,control][m] for s in seeds),len(seeds)) for t in ids]
            row[m+'_low_pp'],row[m+'_high_pp'] = bootstrap_ci_pp(groups,seed=20261226)
        summary.append(row)
        print(arm,control,len(a),row['top1'],row['top9'],row['pool'],row['total_evaluations'])
    return summary


def replay(local,root,out,split):
    from conf33 import read,save
    out.mkdir()
    panel = read(ROOT/'benchmarks/panel_v2/manifest.json')['targets']
    ids = sorted(t for t,v in panel.items() if v['split']==split)
    results,hashes,torsions = {},set(),{}
    for name in ('gpu2' if split=='dev' else 'gpu1','hgpu1'):
        source = root/name
        plan = read(source/'plan.json')
        require(plan['seeds']==SEEDS and all(('source_h' in v)==(name=='hgpu1') for v in plan['prepared'].values()),
                'wrong supplement or seeds')
        dest = out/name
        dest.mkdir()
        rows,ptx = evaluate(local,source,destination=dest)
        require(not results.keys() & rows.keys(),'overlapping supplement')
        hashes.add(ptx)
        results.update(rows)
        for t,v in plan['prepared'].items():
            counts = {c['receipt']['torsions'] for c in v['selected']}
            require(len(counts)==1,'conformer torsion count drift')
            torsions[t] = counts.pop()
    require(len(hashes)==1,'different PTX')
    save(out/'summary.csv',summarize(results,split,ids,SEEDS,len(ids),next(iter(hashes)),torsions=torsions))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('pilot','dev','held_out','evaluate','generate','replay'))
    parser.add_argument('--supplement',action='store_true',help='separate run for retained stereo H')
    parser.add_argument('--split',choices=('dev','held_out'),help='generation or replay only')
    parser.add_argument('--part',type=int,choices=range(8),help='generation only')
    parser.add_argument('local',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    local,out = args.local.resolve(),args.out.resolve()
    if args.action=='replay':
        if not args.split or args.supplement or args.part is not None:
            parser.error('combined replay needs --split only')
        replay(local,args.root.resolve(),out,args.split)
        sys.exit(0)
    if args.action=='generate':
        if not args.split or args.supplement!=(args.part is None):
            parser.error('generation needs --split and either --part or --supplement')
        from conf33 import prepare
        prepare(local/'panel-ms3/fd',local,out,strict_matches=True,expand_split=args.split,
                shard=None if args.supplement else (args.part,8),stereo_h_only=args.supplement)
        sys.exit(0)
    if args.split or args.part is not None:
        parser.error('--split and --part are generation-only')
    if args.action!='evaluate':
        from conf33 import launch
        plan = prepare_run(local,args.root.resolve(),out,args.action=='pilot',
                           'held_out' if args.action=='held_out' else 'dev',args.supplement)
        launch(local/'panel-ms3/fd',out,plan,list(tasks(plan)))
    evaluate(local,out)
