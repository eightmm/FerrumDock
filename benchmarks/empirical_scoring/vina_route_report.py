"""CH64: fixed-roster timing and native symmetry hits. A repeat is not a new target."""
import argparse
import json
import re
import statistics
from pathlib import Path
import numpy as np
import vina_routes as routes
import strict_panel as strict
import fdprep_state_library as lib
from ensemble64 import require,symmetry
from conf33 import read,save,sha
from pool34 import references,stream
from diversity_fill import fill


def strict_output(path,serials):
    order = list(strict.parse_poses(path/'ligand.pdbqt')[0][0])
    lines = path.with_suffix('.log').read_text().splitlines()
    require(lines[:2]==['numerics=cpp-search-audit','cpu_workers=8'],'not strict CPU')
    work = re.fullmatch(strict.WORK,lines[2])
    header = re.fullmatch(r'finalization=vina127 margin=0\.0001 slope=1000000 energy_range=100 outside=([0-9]) total=([1-9]) best_penalty=(\S+)',lines[3])
    require(work and header and len(lines)==4+int(header[2]),'invalid work or finalization')
    xyz = []
    for rank,line in enumerate(lines[4:],1):
        if line.startswith(f'outside_energy_range={rank} '):
            continue
        require(line.startswith(f'rank={rank} ') and rank==1+len(xyz),'invalid rank')
        coords = np.asarray(json.loads(line.split(' coords=')[1]),dtype=float)
        require(coords.shape==(len(order),3) and np.isfinite(coords).all(),'invalid coordinates')
        xyz.append(coords[[order.index(s) for s in serials]])
    require(xyz and int(work[1])%8==0 and int(work[1])>0,'invalid trajectory')
    return xyz,int(work[4]),int(work[1])


def outcome(xyz,ref):
    if ref is None:
        return None,None
    require(ref.ndim==3 and ref.shape[2]==3 and len(ref)>0 and np.isfinite(ref).all() and
            all(x.shape==ref.shape[1:] and np.isfinite(x).all() for x in xyz),'invalid reference or pose')
    hits = [np.square(np.round(x,3)-ref).sum(axis=2).mean(axis=1).min()<=4 for x in xyz]
    return int(bool(hits) and hits[0]),int(any(hits))


def decode_gpu(folder,policy,data,graphs,rep,refs,*,seed=42,observe_pool=None):
    width,chains,steps,g1 = routes.POLICIES[policy]
    jobs = list(routes.jobs(data,policy,seed))
    ids = [r['task_id'] for r in jobs]
    require(read(folder/'all.json')==dict(tasks=jobs),'manifest drift')
    m = read(folder/'all/batch_manifest.json')
    require(m['configuration']['ordered_pair_gradients'] and m['accounting']['completed']==len(ids) and
            m['accounting']['pipeline_drained'] and m['accounting']['credits_released'] and
            [r['task_id'] for r in m['tasks']]==ids and not any(m['scheduler_drain_max'].values()),'incomplete GPU batch')
    seal = dict(hashes={key:[sha(folder/'all/tasks'/key/name) for name in ('manifest.json','empirical_pool.json')] for key in ids}) if g1 else None
    stats = []
    for t,v in data.items():
        pool,signature = [],[]
        calls = proposals = 0
        for j in range(width):
            c = v['arms']['diverse2'][j]
            key = f'{t}_s{seed}_r{j}_c{c}'
            d = folder/'all/tasks'/key
            a = read(d/'manifest.json')
            cfg,w = a['configuration'],a['effort']
            conf = v['selected'][c]
            require(a['exit_code']==0 and a['status']=='completed' and cfg['backend']=='cuda' and cfg['optimizer']=='opt00'
                    and cfg['seed']==seed+1000*j and cfg['local_max_evaluations']==128 and cfg['mc_steps_per_chain']==steps
                    and w['chains_requested']==chains and w['mc_proposals_requested']==chains*steps and
                    a['inputs']['receptor']['fdmol_sha256']==v['receptor_sha'] and
                    a['inputs']['ligand']['fdmol_sha256']==conf['receipt']['fdmol_sha256'] and
                    a['objective']['scorer']=='vina-pair-reference' and cfg['search_execution']=='resident-mc','GPU drift')
            calls += w['total_evaluations']
            proposals += w['mc_proposals_completed']
            require(a['cuda_execution']['ptx_sha256']=='4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9'
                    and a['inputs']['ligand']['pdbqt_sha256']==conf['receipt']['pdbqt_sha256'] and
                    0<w['chains_completed']<=chains and w['mc_proposals_completed']==steps*w['chains_completed']
                    and w['num_modes_written']==len(a['poses']),'execution drift')
            names = ('poses.sdf','poses.pdbqt','scores.tsv')
            artifacts = [sha(d/name) for name in names]
            require(dict(zip(names,artifacts))=={x['name']:x['sha256'] for x in a['artifacts']},'pose file drift')
            if g1:
                coords,scores,_,cids,_,_,_ = stream(folder,seal,key,conf,seed+1000*j,chains=chains,allow_underfill=True)
                pool.extend((score,x,c,key,cid) for score,x,cid in zip(scores,coords,cids,strict=True))
                artifacts.append(sha(d/'empirical_pool.json'))
            else:
                require(not (d/'empirical_pool.json').exists() and w.get('empirical_evaluations',0)==0 and
                        'empirical_policy' not in cfg,'unexpected reranking')
                poses = strict.parse_poses(d/'poses.pdbqt')
                require(len(poses)==len(a['poses']) and all(abs(score-p['reported_score'])<=.000501
                        for (_,score),p in zip(poses,a['poses'],strict=True)),'pose count or score drift')
                xyz = [np.array([atoms[s][1] for s in conf['serials']]) for atoms,_ in poses]
            signature.append([a['cuda_execution']['ptx_sha256'],w,artifacts])
        if g1:
            chosen = fill(pool,np.asarray(graphs[t][1]))
            xyz = [p[1] for p in chosen]
        require(0<len(xyz)<=9,'no poses')
        top1,top9 = outcome(xyz,refs.get(t))
        if g1 and observe_pool is not None:
            observe_pool(t,pool,chosen)
        stats.append(dict(target=t,policy=policy,rep=rep,calls=calls,proposals=proposals,top1=top1,top9=top9,signature=signature))
    return stats


def report(local,root,fd,raw,digest,out,reference):
    lib.pi.load_backend()
    require(sha(raw/'seal.json')==digest and read(raw/'seal.json')=={k:sha(raw/k) for k in ('plan.json','attempts.jsonl')},'seal drift')
    plan = read(raw/'plan.json')
    large = plan.get('large',False)
    source = sha(Path(routes.__file__)) if 'large' in plan else routes.PILOT_SOURCE
    data = routes.roster(root,fd,plan['native'],large)
    require(plan['source']==source and plan['seed']==42 and data==plan['prepared'] and plan['fd']==sha(fd) and
            plan['ref']==(sha(reference) if reference else None),'input drift')
    for v in data.values():
        picks = v['arms']['diverse2']
        require(picks==[0,picks[1]]*4 and picks[1]!=0 and sha(Path(v['receptor']))==v['receptor_sha'] and
                sha(Path(v['box']))==v['box_sha'],'input identity drift')
    graphs = {t:symmetry(v['smiles']) for t,v in data.items()}
    refs = {t:references(local,'panel',t,v,*graphs[t]) for t,v in data.items()} if plan['native'] else {}
    records = [json.loads(line) for line in (raw/'attempts.jsonl').read_text().splitlines()]
    stats,times,failures = [],{},[]
    if reference:
        require([r['target'] for r in records]==list(data),'CPU roster drift')
        for r in records:
            t = r['target']
            d = raw/t
            require(r['command']==[str(reference.resolve()),str(d),'--seed','42','--chains','8','--cpp-search','--vina-finalize',
                    '--grid-threads','8','--cpu-workers','8','--dock-only'] and
                    r['files']=={p.name:sha(p) for p in d.iterdir()} and r['output']==sha(d.with_suffix('.log')) and
                    r['error']==sha(d.with_suffix('.err')) and r['files']['ligand.fdmol']==data[t]['selected'][0]['receipt']['fdmol_sha256']
                    and r['files']['ligand.pdbqt']==data[t]['selected'][0]['receipt']['pdbqt_sha256']
                    and r['files']['receptor.pdbqt']==sha(Path(data[t]['receptor']).with_suffix('.pdbqt'))
                    and r['files']['receptor.fdmol']==data[t]['receptor_sha'] and r['files']['box.json']==data[t]['box_sha'],'CPU input drift')
            if r['exit']!=0:
                failures.append(t)
                continue
            xyz,calls,proposals = strict_output(d,data[t]['selected'][0]['serials'])
            top1,top9 = outcome(xyz,refs.get(t))
            stats.append(dict(target=t,policy='strict_cpu',rep=0,calls=calls,proposals=proposals,top1=top1,top9=top9,signature=[]))
        times['strict_cpu'] = [sum(r['wall'] for r in records)]
    else:
        policies = routes.LARGE_POLICIES if large else list(routes.POLICIES)
        repeats = 2 if large and plan['native'] else 4
        expected = [(rep,policy,group) for rep in range(repeats) for policy in
                    (policies if rep%2==0 else reversed(policies)) for group in ('warm','all')]
        require([(r['rep'],r['policy'],r['group']) for r in records]==expected,'GPU roster drift')
        for r in records:
            rep,policy,group = r['rep'],r['policy'],r['group']
            d = raw/f'{rep}-{policy}'
            require(r['manifest']==sha(d/(group+'.json')) and r['command']==[str(fd),*routes.flags(policy),
                    '--manifest',str(d/(group+'.json')),'--out-dir',str(d/group)],'manifest or flags drift')
            if group=='all':
                times.setdefault(policy,[]).append(r['wall'])
            if r['exit']!=0:
                failures.append((rep,policy,group))
                continue
            require(r['batch']==sha(d/group/'batch_manifest.json') and r['files']=={p.relative_to(d/group).as_posix():sha(p) for p in (d/group/'tasks').glob('*/*')},'artifact drift')
            if group=='all':
                stats.extend(decode_gpu(d,policy,data,graphs,rep,refs))
    out.mkdir()
    summary = []
    for arm,walls in times.items():
        sub = [r for r in stats if r['policy']==arm]
        first = {r['target']:r for r in sub if r['rep']==0}
        drift = sum(r['target'] not in first or r['signature']!=first[r['target']]['signature'] for r in sub)
        summary.append(dict(scope='native' if refs else 'shared',policy=arm,runs=len(walls),planned=len(data)*len(walls),completed=len(sub),
            seconds=sum(walls),median_batch_s=statistics.median(walls),effective_per_s=len(sub)/sum(walls),drift=drift,
            first_calls=sum(r['calls'] for r in first.values()),first_proposals=sum(r['proposals'] for r in first.values()),
            first_top1=sum(r['top1'] for r in first.values()) if refs else None,first_top9=sum(r['top9'] for r in first.values()) if refs else None))
    if stats:
        save(out/'trials.csv',[{k:v for k,v in r.items() if k!='signature'} for r in stats])
    save(out/'summary.csv',summary)
    (out/'failures.json').write_text(json.dumps(failures))
    return 3 if failures or any(r['drift'] for r in summary) else 0


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','fd','raw','out'):
        p.add_argument(key,type=lambda x:Path(x).resolve())
    p.add_argument('--reference',type=Path)
    p.add_argument('--digest',required=True)
    raise SystemExit(report(**vars(p.parse_args())))
