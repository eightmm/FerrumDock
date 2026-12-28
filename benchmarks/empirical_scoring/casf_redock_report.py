"""Verify sealed CASF holo search and measure pool coverage vs rank losses. No fitting."""
import argparse
import json
import math
from pathlib import Path
import sys

from casf_redock import ARTIFACTS, SEEDS, search_flags, validate
from casf_report import collect
from casf_native import atomic_json, digest, require
from compare_engines import parse_atom, parse_poses
from run_external_panel import bootstrap_target_cluster_ci


def reference(root,run,code):
    import numpy as np
    from rdkit import Chem
    from fdprep_state_library import _heavy_automorphisms
    path = run/code/'ligand'
    raw = Chem.MolFromMol2File(str(root/'coreset'/code/f'{code}_ligand.mol2'),removeHs=False)
    require(raw is not None,'ligand parse')
    mapping = json.loads((path/'receipt.json').read_text())['rdkit_index_to_serial']
    heavy = [a.GetIdx() for a in raw.GetAtoms() if a.GetAtomicNum()>1]
    serials = [mapping[str(i)] for i in heavy]
    xyz = raw.GetConformer().GetPositions()[heavy]
    atoms = [parse_atom(line) for line in (path/'ligand.pdbqt').read_text().splitlines()
             if line.startswith(('ATOM  ','HETATM'))]
    ids = {s:identity for s,identity,_ in atoms}
    require(len(ids)==len(atoms) and set(serials)=={s for s,ident in ids.items() if ident[1] not in ('H','HD')},
            'native serial drift')
    require(all(np.max(np.abs(xyz[serials.index(s)]-pos))<=0.00050001 for s,_,pos in atoms if s in serials),
            'native geometry drift')
    permutations = np.asarray(_heavy_automorphisms(raw))
    require(any(np.array_equal(m,np.arange(len(heavy))) for m in permutations),'identity missing')
    return ids,serials,xyz,permutations


def evaluate(folder,row,ref,chains=8,local_evals=128):
    import numpy as np
    ids,serials,xyz,perms = ref
    require(row['returncode']==0 and row['hashes']=={k:digest(folder/k) for k in ARTIFACTS},'artifact drift')
    manifest,pool = [json.loads((folder/f).read_text()) for f in ARTIFACTS[:2]]
    require(validate(manifest,pool,row['seed'],chains,local_evals)==row['effort'],'effort drift')
    listed = pool['heavy_serials']
    require(len(listed)==len(serials) and set(listed)==set(serials),'pool atom drift')
    order = [listed.index(s) for s in serials]
    candidates = sorted(pool['candidates'],key=lambda c:c['input_rank'])
    require([c['input_rank'] for c in candidates]==list(range(1,len(candidates)+1)),'rank discontinuity')
    coords = np.asarray([c['heavy_coords'] for c in candidates])[:,order,:]
    require(coords.shape==(len(candidates),len(serials),3) and np.isfinite(coords).all(),'invalid coordinates')
    lookup = {c['candidate_id']:i for i,c in enumerate(candidates)}
    require(len(lookup)==len(candidates),'duplicate candidate ID')
    chosen = []
    for pose,(atoms,score) in zip(manifest['poses'],parse_poses(folder/'poses.pdbqt'),strict=True):
        require(ids=={s:key for s,(key,_) in atoms.items()} and score is not None and
                abs(score-pose['reported_score'])<=0.000501,'output identity or score drift')
        i = lookup[pose['candidate_id']]
        require(np.max(np.abs(coords[i]-[atoms[s][1] for s in serials]))<=0.00050001,'output coordinate drift')
        chosen.append(i)
    direct = np.sqrt(np.mean(np.sum((coords-xyz)**2,axis=2),axis=1))
    sym = np.minimum.reduce([np.sqrt(np.mean(np.sum((coords-xyz[perm])**2,axis=2),axis=1)) for perm in perms])
    require(np.all(sym<=direct+1e-10),'invalid symmetry')
    def hits(d):
        return dict(input1=bool(d[0]<=2),top1=bool(d[chosen[0]]<=2),top3=bool(d[chosen[:3]].min()<=2),
                    top9=bool(d[chosen].min()<=2),pool=bool(d.min()<=2))
    return dict(direct=hits(direct),sym=hits(sym),modes=len(chosen),pool_size=len(coords),
                dof=manifest['inputs']['ligand']['active_torsion_count'],automorphisms=len(perms))


def aggregate(records,key):
    good = [r for r in records if r['status']=='evaluated']
    hits = {k:sum(r[key][k] for r in good) for k in ('input1','top1','top3','top9','pool')}
    groups = {}
    for r in good:
        delta,n = groups.get(r['target'],(0,0))
        groups[r['target']] = (delta+int(r[key]['top1'])-int(r[key]['input1']),n+1)
    wins = sum(r[key]['top1'] and not r[key]['input1'] for r in good)
    return dict(hits=hits,ranking_miss=hits['pool']-hits['top1'],pool_miss=len(good)-hits['pool'],
                gains=wins,losses=wins+hits['input1']-hits['top1'],targets=len(groups),
                delta_pp=100*(hits['top1']-hits['input1'])/len(good) if good else None,
                ci95_pp=bootstrap_target_cluster_ci([groups[t] for t in sorted(groups)],seed=20261226)
                if len(groups)>1 else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','run','search','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    args = p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
    import meeko_offline
    meeko_offline.load_backend()
    panel,_ = collect(args.root,args.run)
    s = args.search
    plan,summary = [json.loads((s/name).read_text()) for name in ('plan.json','summary.json')]
    chains = plan.get('chains',8)
    local_evals = plan.get('local_evals',128)
    require(plan['native']==digest(args.run/'summary.json') and plan['flags']==search_flags(chains,local_evals) and
            plan['seeds']==list(SEEDS) and summary['plan']==digest(s/'plan.json') and
            summary['attempts']==digest(s/'attempts.jsonl'),'search receipt drift')
    records = [json.loads(line) for line in (s/'attempts.jsonl').read_text().splitlines()]
    expected = [(r['code'],seed) for r in panel if r['vina'] is not None for seed in SEEDS]
    require([(r['code'],r['seed']) for r in records]==expected and len(records)==summary['attempted'] and
            summary['completed']==sum(r['status']=='completed' for r in records),'search roster drift')
    targets = {r['code']:r['target'] for r in panel}
    require(summary['planned']==len(panel)*len(SEEDS) and
            plan['missing']==[r['code'] for r in panel if r['vina'] is None] and
            summary['unprepared']==len(plan['missing'])*len(SEEDS) and
            summary['failed']==len(records)-summary['completed'] and
            summary['completed_evaluations']==sum(r['effort']['total_evaluations'] for r in records
                                                  if r['status']=='completed'), 'summary drift')
    refs = {}
    results = []
    args.out.mkdir()
    with (args.out/'trials.private.jsonl').open('x') as stream:
        for row in records:
            code = row['code']
            item = dict(code=code,seed=row['seed'],target=targets[code],status=row['status'])
            if row['status']=='completed':
                require(digest(s/code/'box.json')==plan['boxes'][code],'box drift')
                if code not in refs:
                    refs[code] = reference(args.root,args.run,code)
                item.update(evaluate(s/code/str(row['seed'])/'out',row,refs[code],chains,local_evals),status='evaluated')
            results.append(item)
            print(json.dumps(item,allow_nan=False),file=stream)
    result = dict(chains=chains,local_evals=local_evals,search=digest(s/'summary.json'),script=digest(__file__),planned=len(panel)*len(SEEDS),
                  attempted=len(records),evaluated=sum(r['status']=='evaluated' for r in results),
                  direct=aggregate(results,'direct'),sym=aggregate(results,'sym'))
    result['trials'] = digest(args.out/'trials.private.jsonl')
    result['flexibility'] = {}
    for name,lo,hi in [('0-3',0,3),('4-7',4,7),('8+',8,math.inf)]:
        subset = [r for r in results if r['status']=='evaluated' and lo<=r['dof']<=hi]
        result['flexibility'][name] = dict(evaluated=len(subset),sym=aggregate(subset,'sym'))
    atomic_json(args.out/'summary.json',result)
    print(result)
    return 0 if result['planned']==result['evaluated'] else 3


if __name__=='__main__':
    raise SystemExit(main())
