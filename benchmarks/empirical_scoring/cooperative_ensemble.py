"""Fixed-cap CPU CSA/RE8 conformer ensembles; independent streams, shared final selection."""
import argparse
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import time

from ensemble64 import ROOT, SEEDS, require, symmetry, bootstrap_ci_pp
from cooperative_panel import BASE
from search_policy_comparison import load_records, validate_records, COMPLETE_STATUSES
from frozen24 import read, sha
from screen32 import save

PANEL = ROOT/'benchmarks/panel_v2/manifest.json'
ARMS = 'factorial_s1,steric-cooperative-v1,coop_re8,coop_csa_re8'
TOTAL = 32768


def recipes(v):
    """Reuse identical streams, never share candidates across different scientific budgets."""
    half = TOTAL//2
    first = (0,0,half)
    arms = v['arms']
    return {'full':[(0,0,TOTAL)],'split':[first,(0,1,half)],
            'energy2':[first,(arms['energy4'][1],1,half)],
            'diverse2':[first,(arms['diverse2'][1],1,half)]}


def library(root,split):
    expected = {t for t,v in read(PANEL)['targets'].items() if v['split']==split}
    out = {}
    for name in ('gpu2' if split=='dev' else 'gpu1','hgpu1'):
        folder = root/name
        plan = read(folder/'plan.json')
        require(sha(folder/'plan.json')==read(folder/'all.seal.json')['plan'] and
                plan['panel']==sha(PANEL) and plan['seeds']==SEEDS,'unsealed conformer plan')
        for t,v in plan['prepared'].items():
            require(t not in out and t in expected and ('source_h' in v)==(name=='hgpu1'),'unexpected target')
            out[t] = v
    require(set(out)==expected,'incomplete source library')
    return out


def remap(records,source,dest):
    by_id = {a['serial']:a for a in records}
    require(len(by_id)==len(records)==len(source)==len(dest)==len(set(dest)) and set(source)==set(by_id),
            'non-bijective reference map')
    return [dict(by_id[s],serial=d) for s,d in zip(source,dest,strict=True)]


def fixture(local,root,t,v,index,meta):
    src = local/'panel_v2/targets'/t
    conf = v['selected'][index]
    ligand = Path(conf['path']).parent
    dest = root/t
    dest.mkdir(parents=True)
    for name in ('receptor.fdmol','receptor.pdbqt','box.json','crystal_ligand_heavy.json'):
        require(sha(src/name)==meta[t]['files'][name]['sha256'],'source drift')
        if name.startswith('crystal'):
            data = remap(read(src/name),v['source_serials'],conf['serials'])
            (dest/name).write_text(json.dumps(data,allow_nan=False))
        else:
            shutil.copyfile(src/name,dest/name)
    for ext in ('pdbqt','fdmol'):
        name = 'ligand.'+ext
        require(sha(ligand/name)==conf['receipt'][ext+'_sha256'],'ligand drift')
        shutil.copyfile(ligand/name,dest/name)
    return {p.name:sha(p) for p in dest.iterdir()}


def run(local,root,out,split,pilot,workers,ladders,executable):
    require(1<=workers<=12,'invalid worker count')
    source = library(root,split)
    ids = ['10gs','1k1n','3ptb'] if pilot else sorted(source)
    seeds = [42] if pilot else SEEDS
    meta = read(PANEL)['targets']
    out.mkdir()
    binary = out/'bench'
    shutil.copy2(executable,binary)
    jobs,hashes = {},{}
    for t in ids:
        v = source[t]
        for c,j,cap in sorted({key for seq in recipes(v).values() for key in seq}):
            label = f'{t}-{c}-{j}-{cap}'
            folder = out/'fixtures'/str(c)
            if (t,c) not in hashes:
                hashes[t,c] = fixture(local,folder,t,v,c,meta)
            jobs[label] = dict(target=t,index=c,slot=j,cap=cap,hashes=hashes[t,c],
                args=[str(binary),'--fixtures',str(folder),'--complexes',t,'--seeds',
                      ','.join(str(s+1000*j) for s in seeds),'--budgets',str(cap),'--local-evals','128',
                      '--repeats','1','--grid-threads','1','--arms',ARMS,'--capture-hard-pool',
                      '--output',str(out/(label+'.jsonl'))])
            if ladders:
                jobs[label]['args'].extend(['--prepared-ladders',str(ladders)])
    plan = dict(jobs=jobs,split=split,pilot=pilot,ids=ids,seeds=seeds,ladders=ladders,binary=sha(binary),panel=sha(PANEL),
                revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),script=sha(Path(__file__)))
    (out/'plan.json').write_text(json.dumps(plan))
    def invoke(label):
        start = time.monotonic()
        try:
            with (out/(label+'.log')).open('x') as log:
                proc = subprocess.run(jobs[label]['args'],stdout=log,stderr=log,timeout=360)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
        raw = out/(label+'.jsonl')
        return dict(label=label,exit=code,seconds=time.monotonic()-start,sha256=sha(raw) if raw.exists() else None)
    with ThreadPoolExecutor(workers) as pool, (out/'attempts.jsonl').open('x') as f:
        for result in pool.map(invoke,jobs):
            print(json.dumps(result),file=f,flush=True)
    attempts = [json.loads(s) for s in (out/'attempts.jsonl').read_text().splitlines()]
    errors = [r for r in attempts if r['exit']!=0]
    (out/'seal.json').write_text(json.dumps(dict(plan=sha(out/'plan.json'),attempts=sha(out/'attempts.jsonl'),errors=errors)))
    print(len(jobs),'jobs',len(errors),'errors')
    require(not errors,'failed search; inspect logs')


def select(candidates,perms,*,cutoff=2.0):
    """Receptor-frame (no fit) symmetry clustering, deterministic stream/ID ties."""
    require(np.isfinite(cutoff) and cutoff>=0, 'invalid cluster cutoff')
    chosen = []
    for pose in sorted(candidates,key=lambda c:c[:3]):
        if all(np.square(pose[3][perms]-other[3]).sum(axis=2).mean(axis=1).min()>=cutoff**2 for other in chosen):
            chosen.append(pose)
            if len(chosen)==9:
                break
    return chosen


def check_jobs(raw,plan,ids,seeds,source):
    seal = read(raw/'seal.json')
    require(sha(raw/'plan.json')==seal['plan'] and sha(raw/'attempts.jsonl')==seal['attempts'] and
            sha(raw/'bench')==plan['binary'] and not seal['errors'] and plan['panel']==sha(PANEL),'seal drift')
    attempts = [json.loads(line) for line in (raw/'attempts.jsonl').read_text().splitlines()]
    jobs = plan['jobs']
    expected = {f'{t}-{c}-{j}-{n}' for t in ids for seq in recipes(source[t]).values() for c,j,n in seq}
    require(set(jobs)==expected and len(attempts)==len(expected) and {a['label'] for a in attempts}==expected
            and plan['ids']==ids and plan['seeds']==seeds,'job matrix mismatch')
    require(all(a['exit']==0 for a in attempts),'failed search')
    return {a['label']:a['sha256'] for a in attempts}


def check_starts(records,baseline,ladders):
    def starts(rows):
        return {r['seed']:r['raw_starts'] for r in rows if r['record']=='cohort'}
    actual,original = starts(records),starts(baseline)
    require(actual.keys()==original.keys() and actual,'seed mismatch')
    for seed,slots in actual.items():
        for i,(a,b) in enumerate(zip(slots,original[seed],strict=True)):
            pose = dict(b['pose'])
            if i<4*ladders:
                pose['torsions_rad'] = [0.]*len(pose['torsions_rad'])
            require(a['pose']==pose and (i<4*ladders or a==b),'changed rigid frame or unselected torsions')


def replay_target(raw,plan,hashes,t,v,local,meta,baseline,source_hashes):
    from pool34 import references
    mol,perms = symmetry(v['smiles'])
    ref = references(local,'panel',t,v,mol,perms)
    perms = np.asarray(perms)
    streams = {}
    policies = recipes(v)
    seeds = plan['seeds']
    for key in sorted({k for seq in policies.values() for k in seq}):
        c,j,n = key
        label = f'{t}-{c}-{j}-{n}'
        job = plan['jobs'][label]
        path = raw/(label+'.jsonl')
        require(sha(path)==hashes[label] and (job['target'],job['index'],job['slot'],job['cap'])==(t,c,j,n),'raw drift')
        records = load_records(path)[0]
        audit = validate_records(records)
        p = audit['protocol']
        source_hashes.add(p['harness_source_sha256'])
        require(len(source_hashes)==1 and p.get('prepared_ladders',0)==plan.get('ladders',0),'mixed harness or initialization')
        if baseline:
            prior,prior_hashes,prior_jobs = baseline
            previous = prior/path.name
            require(prior_jobs[label]['hashes']==job['hashes'] and sha(previous)==prior_hashes[label],'baseline drift')
            check_starts(records,load_records(previous)[0],plan['ladders'])
        require(audit['arms']==BASE and p['pool_schema']=='fd-hard-pool-v1' and audit['budgets']==[n] and
                p['complexes']==[t] and p['seeds']==[s+1000*j for s in seeds] and p['starts']==16 and
                p['local_evaluations']==p['local_max_iterations']==128 and p['repeats']==p['grid_threads']==1 and
                p['backend']=='single_thread_cpu_fp64_vina_grid' and
                p['optimizer']=='opt00_bfgs_armijo_frozen_exploratory_baseline','protocol mismatch')
        f = audit['fixtures'][t]
        conf = v['selected'][c]
        folder = raw/'fixtures'/str(c)/t
        require(f['input_sha256']==job['hashes']=={a.name:sha(a) for a in folder.iterdir()},'fixture drift')
        for name in ('receptor.fdmol','receptor.pdbqt','box.json'):
            require(job['hashes'][name]==meta[t]['files'][name]['sha256'],'receptor or box mismatch')
        for ext in ('fdmol','pdbqt'):
            require(job['hashes']['ligand.'+ext]==conf['receipt'][ext+'_sha256'],'conformer mismatch')
        serials = f['atom_serials']
        indices = [serials.index(i) for i in conf['serials']]
        require(sorted(indices)==f['heavy_atom_indices'] and len(set(indices))==len(indices),'heavy order mismatch')
        ref_order = [f['heavy_atom_indices'].index(i) for i in indices]
        require(np.array_equal(np.asarray(f['reference_heavy_coords_angstrom'])[ref_order],ref[0][np.argsort(perms[0])]),
                'reference mismatch')
        for r in audit['runs'].values():
            require(r['controller_matches_measured'] and r['measured_joint_evaluations']<=n and
                    r['measured_energy_only_evaluations']==0 and not r['unknown_evaluation_work'],'unverified effort')
            pool = [(x['direct_objective'],j,x['candidate_id'],np.asarray(x['atom_coords_angstrom'])[indices])
                    for x in r['hard_pool'] if x['geometry_valid']]
            streams[key,r['seed']-1000*j,r['strategy']] = (r,pool)
    for s in seeds:
        for arm in BASE:
            require(streams[(0,0,TOTAL),s,arm][0]['cohort_sha256']==streams[(0,0,TOTAL//2),s,arm][0]['cohort_sha256'],
                    'first stream starts changed')
            for method,seq in policies.items():
                parts = [streams[k,s,arm] for k in seq]
                runs = [r for r,_ in parts]
                good = all(r['status'] in COMPLETE_STATUSES for r in runs)
                pool = [x for _,entries in parts for x in entries] if good else []
                chosen = select(pool,perms)
                def hit(x):
                    return np.square(ref-x[3]).sum(axis=2).mean(axis=1).min()<=4
                hits = [hit(x) for x in chosen]
                yield dict(target=t,seed=s,arm=arm,method=method,distinct=len({x[0] for x in seq}),
                    evals=sum(r['measured_joint_evaluations'] for r in runs),
                    post=sum(r['post_search_direct_calls'] for r in runs),
                    errors=sum(r['local_errors'] for r in runs),failed=int(not good),empty=int(not pool),
                    children=sum(r['factorial_bank'].get('crossover_installed',0) for r in runs),
                    candidates=len(pool),modes=len(chosen),top1=int(any(hits[:1])),top3=int(any(hits[:3])),
                    top9=int(any(hits)),pool=int(any(hits) or any(map(hit,pool))))


def summarize(rows,ids,seeds,split):
    data = {(r['target'],r['seed'],r['arm'],r['method']):r for r in rows}
    expected = {(t,s,a,m) for t in ids for s in seeds for a in BASE for m in ('full','split','energy2','diverse2')}
    require(len(data)==len(rows) and set(data)==expected,'incomplete outcomes')
    for arm in BASE:
        for method in ('full','split','energy2','diverse2'):
            filters = [(arm,'full' if method in ('full','split') else 'split')]
            if arm==BASE[-1]:
                filters.append((BASE[-2],method))
            for control,other in filters:
                a = [data[t,s,arm,method] for t in ids for s in seeds]
                b = [data[t,s,control,other] for t in ids for s in seeds]
                yield contrast(a,b,seeds,split,arm,method,control,other)


def contrast(a,b,seeds,split,arm,method,control,other):
    require(len(a)==len(b)>0 and len(a)%len(seeds)==0,'unbalanced comparison')
    k = len(seeds)
    seen = set()
    for i in range(0,len(a),k):
        t = a[i]['target']
        require(t not in seen and all((x['target'],x['seed'])==(t,s) and (y['target'],y['seed'])==(t,s)
                for x,y,s in zip(a[i:i+k],b[i:i+k],seeds,strict=True)),'target or seed mismatch')
        seen.add(t)
    row = dict(split=split,arm=arm,method=method,control=control,reference=other,planned=len(a),
               different_effort=sum(x['evals']!=y['evals'] for x,y in zip(a,b,strict=True)))
    for field in ('distinct','evals','post','errors','failed','empty','children','candidates','modes'):
        row[field] = sum(x[field] for x in a)
    for m in ('top1','top3','top9','pool'):
        row[m] = sum(x[m] for x in a)
        delta = [x[m]-y[m] for x,y in zip(a,b,strict=True)]
        row[m+'_gains'],row[m+'_losses'] = delta.count(1),delta.count(-1)
        row[m+'_pp'] = 100*sum(delta)/len(a)
        groups = [(sum(delta[i:i+k]),k) for i in range(0,len(a),k)]
        row[m+'_low'],row[m+'_high'] = bootstrap_ci_pp(groups,seed=20261226)
    return row


def replay(local,root,raw,out,against):
    import fdprep_state_library as lib
    lib.pi.load_backend()
    plan = read(raw/'plan.json')
    source = library(root,plan['split'])
    ids = ['10gs','1k1n','3ptb'] if plan['pilot'] else sorted(source)
    seeds = [42] if plan['pilot'] else SEEDS
    hashes = check_jobs(raw,plan,ids,seeds,source)
    meta = read(PANEL)['targets']
    require(bool(plan.get('ladders'))==bool(against),'prepared starts require the matching uniform baseline')
    baseline = None
    if against:
        prior = read(against/'plan.json')
        require(not prior.get('ladders'),'expected uniform starts')
        baseline = against,check_jobs(against,prior,ids,seeds,source),prior['jobs']
    sources = set()
    rows = [r for t in ids for r in replay_target(raw,plan,hashes,t,source[t],local,meta,baseline,sources)]
    report = list(summarize(rows,ids,seeds,'pilot' if plan['pilot'] else plan['split']))
    out.mkdir()
    save(out/'trials.csv',rows)
    save(out/'summary.csv',report)
    (out/'receipt.json').write_text(json.dumps(dict(raw=sha(raw/'seal.json'),ladders=plan.get('ladders',0),
        baseline=sha(against/'seal.json') if against else None,split=plan['split'],pilot=plan['pilot'],
        trials=sha(out/'trials.csv'),summary=sha(out/'summary.csv'))))
    for r in report:
        if r['arm']==r['control']:
            print(*(r[k] for k in ('arm','method','planned','failed','evals','different_effort','post','children','top1','top9','pool')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('pilot','dev','held_out','replay'))
    parser.add_argument('--raw',type=Path)
    parser.add_argument('--against',type=Path)
    parser.add_argument('--ladders',type=int,choices=(2,4))
    parser.add_argument('--binary',type=Path,default=ROOT/'target/release/examples/search_policy_bench')
    parser.add_argument('local',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    if (args.action=='replay')!=(args.raw is not None):
        parser.error('--raw is required only for replay')
    if args.raw:
        replay(args.local.resolve(),args.root.resolve(),args.raw.resolve(),args.out.resolve(),args.against)
    else:
        run(args.local.resolve(),args.root.resolve(),args.out.resolve(),
            'held_out' if args.action=='held_out' else 'dev',args.action=='pilot',args.workers,args.ladders or 0,args.binary)
