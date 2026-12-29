"""CH25: one-way rigid frame migration, with fixed recipient work and atom mapping."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation
from cooperative_ensemble import (ARMS, BASE, COMPLETE_STATUSES, PANEL, ROOT, SEEDS, TOTAL,
    check_jobs, contrast, library, load_records, read, recipes, require, save, select,
    sha, symmetry, validate_records)
from pool34 import references


def rigid_transfer(start,indices,target,center,size):
    """Fit a proper rotation in world coordinates. Transform the root anchor too."""
    pose = start['pose']
    require(not any(pose['torsions_rad']),'receiver must preserve prepared torsions')
    all_xyz = np.asarray(start['atom_coords_angstrom'],dtype=float)
    source = all_xyz[indices]
    require(source.shape==target.shape and np.isfinite(target).all() and np.isfinite(all_xyz).all(),
            'invalid frame coordinates')
    a,b = source.mean(axis=0),target.mean(axis=0)
    u,s,vt = np.linalg.svd((source-a).T@(target-b))
    if s[1]<=1e-10*max(1.,s[0]):
        return None
    if np.linalg.det(u@vt)<0:
        u[:,-1] *= -1
    rot = Rotation.from_matrix((u@vt).T)
    xyz = rot.apply(all_xyz-a)+b
    t = rot.apply(np.asarray(pose['translation_angstrom'])-a)+b
    if np.any(np.abs(t-center)>size/2):
        return None
    initial = Rotation.from_quat(np.roll(pose['quaternion_wxyz'],-1))
    q = np.roll((rot*initial).as_quat(),1)
    return [*t,*q],xyz


def checked_stream(path,hash_value,fixture_dir,job,conf,seeds,frame_sha=None):
    require(sha(path)==hash_value,'raw search changed')
    audit = validate_records(load_records(path)[0])
    p = audit['protocol']
    t = job['target']
    f = audit['fixtures'][t]
    require(p.get('elite_frames_sha256')==frame_sha and p['prepared_ladders']==2 and p['complexes']==[t]
            and p['seeds']==seeds and p['starts']==16 and p['pool_schema']=='fd-hard-pool-v1'
            and p['grid_threads']==p['repeats']==1 and p['local_evaluations']==p['local_max_iterations']==128
            and p['backend']=='single_thread_cpu_fp64_vina_grid' and audit['arms']==BASE
            and p['optimizer']=='opt00_bfgs_armijo_frozen_exploratory_baseline' and audit['budgets']==[TOTAL//2],
            'invalid transfer protocol')
    require(f['input_sha256']==job['hashes']=={p.name:sha(p) for p in fixture_dir.iterdir()},'input drift')
    for ext in ('fdmol','pdbqt'):
        require(job['hashes']['ligand.'+ext]==conf['receipt'][ext+'_sha256'],'wrong prepared conformer')
    indices = [f['atom_serials'].index(s) for s in conf['serials']]
    require(sorted(indices)==f['heavy_atom_indices'],'non-bijective heavy map')
    starts = {s:audit['cohorts'][t,s] for s in seeds}
    runs = {}
    for r in audit['runs'].values():
        if r['strategy']!=BASE[-1]:
            continue
        require(r['controller_matches_measured'] and not r['unknown_evaluation_work'] and
                r['measured_joint_evaluations']<=TOTAL//2 and r['measured_energy_only_evaluations']==0,
                'unverified search effort')
        pool = [(x['direct_objective'],job['slot'],x['candidate_id'],np.asarray(x['atom_coords_angstrom'])[indices])
                for x in r['hard_pool'] if x['geometry_valid']]
        runs[r['seed']] = r,pool
    return f,indices,starts,runs


def schedule(history,receiver,seeds,perms,*,novel=None,guide=None):
    f,indices,starts,_ = receiver
    lines = [f['input_sha256']['ligand.fdmol']]
    fitted = {}
    for seed in seeds:
        parts = [stream[-1][seed+1000*i] for i,stream in enumerate(history)]
        pool = [x for _,candidates in parts for x in candidates]
        good = all(r['status'] in COMPLETE_STATUSES for r,_ in parts)
        bank = select(pool,perms) if good else []
        best = novel.novel(bank) if novel else bank[:2]
        for rank,slot in enumerate((0,4)):
            recipient = seed+1000*len(history)
            frame = None
            if rank<len(best):
                frame = rigid_transfer(starts[recipient]['raw_starts'][slot],indices,best[rank][3],
                                       np.array(f['box_center_angstrom']),np.array(f['box_size_angstrom']))
                if guide and frame is not None:
                    rng = np.random.default_rng([int(lines[0][:16],16),recipient,slot])
                    frame = guide.mutate(frame,best[rank][3],indices,np.array(f['box_center_angstrom']),
                                         np.array(f['box_size_angstrom']),rng)
            if frame is None:
                value = 'keep'
            else:
                value = ' '.join(format(v,'.17g') for v in frame[0])
                fitted[recipient,slot] = frame[1],best[rank][1:3]
            lines.append(f'{recipient} {slot} {value}')
    return '\n'.join(lines)+'\n',fitted


def spread_schedule(receiver,seeds,pocket=None):
    """Maximize the worst changed-pair heavy RMSD among eight zero-offset starts."""
    f,indices,starts,_ = receiver
    digest = f['input_sha256']['ligand.fdmol']
    center,size = np.asarray(f['box_center_angstrom']),np.asarray(f['box_size_angstrom'])
    lines, fitted, gaps = [digest], {}, {}
    for seed in seeds:
        recipient = seed+1000
        cohort = starts[recipient]['raw_starts'][:8]
        require(len(cohort)==8 and all(not any(p['pose']['torsions_rad']) for p in cohort),'unprepared starts')
        rng = np.random.default_rng([int(digest[:16],16),recipient])
        fixed = np.array([p['atom_coords_angstrom'] for i,p in enumerate(cohort) if i not in (0,4)])[:,indices]
        candidates = []
        for slot in (0,4):
            start = cohort[slot]
            anchor = np.asarray(start['pose']['translation_angstrom'])
            original = np.asarray(start['atom_coords_angstrom'])
            rotation = Rotation.from_quat(np.roll(start['pose']['quaternion_wxyz'],-1))
            delta = Rotation.random(64,random_state=rng)
            anchors = center+(rng.random((64,3))-0.5)*size
            xyz = (original-anchor)@delta.as_matrix().transpose(0,2,1)+anchors[:,None,:]
            frames = np.column_stack((anchors,np.roll((delta*rotation).as_quat(),1,axis=1)))
            candidates.append((frames,np.concatenate((original[None],xyz))))
        def squared(a,b):
            return np.square(a-b).sum(axis=-1).mean(axis=-1)
        a,b = [x[:,indices] for _,x in candidates]
        worst = squared(a,b)
        for x in (a,b):
            worst = np.minimum(worst,squared(x[:,None],fixed).min(axis=1))
        pick = pocket.spread(candidates,indices,center,size,worst) if pocket else int(worst.argmax())
        gaps[recipient] = float(np.sqrt(worst[0])),float(np.sqrt(worst[pick]))
        for slot,(frames,xyz) in zip((0,4),candidates,strict=True):
            value = 'keep'
            if pick:
                value = ' '.join(format(v,'.17g') for v in frames[pick-1])
                fitted[recipient,slot] = xyz[pick],pick
            lines.append(f'{recipient} {slot} {value}')
    return '\n'.join(lines)+'\n',fitted,gaps


def verify_frames(before,after,fitted):
    require(set(before)==set(after),'cohort mismatch')
    for seed,prior in before.items():
        slots = [i for i in (0,4) if (seed,i) in fitted]
        require(after[seed]['elite_slots']==slots,'incorrect installed slot list')
        for i,(a,b) in enumerate(zip(prior['raw_starts'],after[seed]['raw_starts'],strict=True)):
            if i in slots:
                require(not any(b['pose']['torsions_rad']) and
                        np.max(np.abs(fitted[seed,i][0]-b['atom_coords_angstrom']))<=1e-9,
                        'transferred atom coordinate mismatch')
            else:
                require(a==b,'unassigned recipient changed')


def outcome(t,seed,method,parts,perms,ref):
    runs = [r for r,_ in parts]
    good = all(r['status'] in COMPLETE_STATUSES for r in runs)
    pool = [x for _,candidates in parts for x in candidates] if good else []
    chosen = select(pool,perms)
    def hit(x):
        return np.square(ref-x[3]).sum(axis=2).mean(axis=1).min()<=4
    hits = [hit(x) for x in chosen]
    return dict(target=t,seed=seed,method=method,distinct=1,evals=sum(r['measured_joint_evaluations'] for r in runs),
                post=sum(r['post_search_direct_calls'] for r in runs),errors=sum(r['local_errors'] for r in runs),
                failed=int(not good),empty=int(not pool),children=sum(r['factorial_bank']['crossover_installed'] for r in runs),
                candidates=len(pool),modes=len(chosen),top1=int(any(hits[:1])),top3=int(any(hits[:3])),
                top9=int(any(hits)),pool=int(any(hits) or any(map(hit,pool))))


def launch(folder,label,directory,t,job,conf,seeds,text,replay):
    frame = folder/(label+'.frames')
    output = folder/(label+'.jsonl')
    receipt = folder/(label+'.json')
    argv = [str(folder/'bench'),'--fixtures',str(directory),'--complexes',t,'--seeds',','.join(map(str,seeds)),
            '--budgets',str(TOTAL//2),'--local-evals','128','--repeats','1','--grid-threads','1','--arms',ARMS,
            '--capture-hard-pool','--prepared-ladders','2']
    if text is not None:
        argv.extend(['--elite-frames',str(frame)])
    argv.extend(['--output',str(output)])
    if not replay:
        if text is not None:
            frame.write_text(text)
        start = time.monotonic()
        try:
            with (folder/(label+'.log')).open('x') as log:
                code = subprocess.run(argv,stdout=log,stderr=log,timeout=480).returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
        receipt.write_text(json.dumps(dict(argv=argv,exit=code,wall=time.monotonic()-start,
                                            frames=sha(frame) if text is not None else None,
                                            output=sha(output) if output.exists() else None)))
    check = read(receipt)
    require(check['exit']==0 and check['argv']==argv,'failed attempt or command drift: '+label)
    if text is not None:
        require(check['frames']==sha(frame) and frame.read_text()==text,'frame drift: '+label)
    return checked_stream(output,check['output'],directory/t,job,conf,seeds,check['frames'])


def study(local,root,raw,out,workers,replay,prefix=None,spread=False,policy=None):
    require(not (prefix and (spread or policy)) and not (spread and policy),'incompatible start policies')
    method_name = policy or ('spread' if spread else 'migrate')
    spread = spread or policy=='pocket'
    import fdprep_state_library as lib
    lib.pi.load_backend()
    plan = read(raw/'plan.json')
    require(plan['ladders']==2 and 1<=workers<=12,'wrong baseline or workers')
    source = library(root,plan['split'])
    ids = ['10gs','1k1n','3ptb'] if plan['pilot'] else sorted(source)
    seeds = [42] if plan['pilot'] else SEEDS
    hashes = check_jobs(raw,plan,ids,seeds,source)
    meta = read(PANEL)['targets']
    run = replay or out
    out.mkdir()
    binary = run/'bench'
    if not replay:
        shutil.copy2(ROOT/'target/release/examples/search_policy_bench',binary)
    config = dict(baseline=sha(raw/'seal.json'),binary=sha(binary),targets=ids,seeds=seeds,split=plan['split'])
    if policy:
        import pocket_frames
        import scipy
        config.update(policy=policy, numpy=np.__version__,scipy=scipy.__version__,
                      frames=sha(Path(pocket_frames.__file__)),runner=sha(Path(__file__)),
                      contacts=sha(Path(__file__).with_name('contacts25.py')))
    elif spread:
        config.update(policy='paired-rigid-maxmin64-v1',numpy=np.__version__)
    if prefix:
        require(read(prefix/'plan.json')==config and sha(prefix/'bench')==config['binary'],'incompatible generation prefix')
        config.update(generations=4,prefix=sha(prefix/'plan.json'))
    if replay:
        require(read(run/'plan.json')==config,'replay drift')
    else:
        (run/'plan.json').write_text(json.dumps(config))
    def one(t):
        v = source[t]
        mol,perms = symmetry(v['smiles'])
        perms = np.asarray(perms)
        def load(c,j):
            label = f'{t}-{c}-{j}-{TOTAL//2}'
            job = plan['jobs'][label]
            directory = raw/'fixtures'/str(c)/t
            require((job['target'],job['index'],job['slot'])==(t,c,j),'wrong target or stream')
            for name in ('receptor.fdmol','receptor.pdbqt','box.json'):
                require(job['hashes'][name]==meta[t]['files'][name]['sha256'],'box/receptor mismatch')
            return checked_stream(raw/(label+'.jsonl'),hashes[label],directory,job,v['selected'][c],[s+1000*j for s in seeds])
        donor = load(0,0)
        c = recipes(v)['diverse2'][1][0]
        pocket = pocket_frames.Pocket(raw/'fixtures'/'0'/t,v['selected'][0],v['selected'][c]) if policy else None
        control,history = [donor],[donor]
        frames = {s:0 for s in seeds}
        for j in range(1,4 if prefix else 2):
            idx = c if j%2 else 0
            job = dict(plan['jobs'][f'{t}-{idx}-{j%2}-{TOTAL//2}'],slot=j)
            directory = raw/'fixtures'/str(idx)
            args = (directory,t,job,v['selected'][idx],[s+1000*j for s in seeds])
            receiver = load(c,1) if j==1 else launch(run,f'{t}-{j}-plain',*args,None,replay)
            if spread:
                text,fitted,gaps = spread_schedule(receiver,seeds,pocket)
            else:
                text,fitted = schedule(history,receiver,seeds,perms,
                                       novel=pocket if policy=='novel' else None,
                                       guide=pocket if policy=='contact' else None)
            if j==1 and prefix:
                migrated = launch(prefix,t,*args,text,True)
            else:
                migrated = launch(run,t if j==1 else f'{t}-{j}-elite',*args,text,replay)
            verify_frames(receiver[2],migrated[2],fitted)
            for s in seeds:
                frames[s] += sum((s+1000*j,i) in fitted for i in (0,4))
            control.append(receiver)
            history.append(migrated)
        ref = references(local,'panel',t,v,mol,perms)
        rows = []
        for s in seeds:
            for method,streams in [('continue',control),(method_name,history)]:
                parts = [stream[-1][s+1000*j] for j,stream in enumerate(streams)]
                r = outcome(t,s,method,parts,perms,ref)
                if spread:
                    r['start_gap_A'] = gaps[s+1000][int(method==method_name)]
                r.update(distinct=1+int(c!=0),frames=frames[s] if method==method_name else 0,
                         initial_failed=sum(p[0]['initial_slots_failed'] for p in parts),
                         incomplete_starts=sum(not p[0]['initial_starts_match'] for p in parts))
                rows.append(r)
        telemetry = dict(target=t,probes=pocket.probes,contacts=pocket.contacts,changed=pocket.changed) if pocket else None
        return rows,telemetry
    with ThreadPoolExecutor(workers) as pool:
        batches = list(pool.map(one,ids))
    rows = [row for batch,_ in batches for row in batch]
    a,b = rows[1::2],rows[::2]
    summary = contrast(a,b,seeds,'pilot' if plan['pilot'] else plan['split'],BASE[-1],method_name,BASE[-1],'continue')
    if spread:
        summary.update(median_start_gap_A=float(np.median([r['start_gap_A'] for r in a])),
                       control_median_start_gap_A=float(np.median([r['start_gap_A'] for r in b])))
    summary.update(generations=4 if prefix else 2,frames=sum(x['frames'] for x in a),
                   initial_failed=sum(x['initial_failed'] for x in a),incomplete_starts=sum(x['incomplete_starts'] for x in a),
                   **{'control_'+k:sum(x[k] for x in b) for k in
                   ('evals','post','failed','errors','empty','top1','top3','top9','pool','initial_failed','incomplete_starts')})
    if policy:
        save(out/'probes.csv',[stats for _,stats in batches])
        summary.update({k:sum(stats[k] for _,stats in batches) for k in ('probes','contacts','changed')})
    save(out/'trials.csv',rows)
    save(out/'summary.csv',[summary])
    print(summary)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','raw','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--replay',type=Path)
    parser.add_argument('--prefix',type=Path,help='reuse a sealed two-stream run and extend to four generations')
    parser.add_argument('--spread',action='store_true',help='diversify two prepared hard starts without donors')
    parser.add_argument('--policy',choices=('pocket','novel','contact'),help='two-stream receptor-guided start control')
    args = parser.parse_args()
    study(args.local.resolve(),args.root.resolve(),args.raw.resolve(),args.out.resolve(),args.workers,
          args.replay.resolve() if args.replay else None,args.prefix.resolve() if args.prefix else None,args.spread,args.policy)
