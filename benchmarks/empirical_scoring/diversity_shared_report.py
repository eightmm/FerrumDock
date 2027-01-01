"""Validate CH62 cross-target batches without treating the source crystal as a reference."""
import argparse
import json
from pathlib import Path
import numpy as np
import diversity_shared as shared
from diversity_audit import paired_cost
from diversity_batch_report import check_run_batches,signature
from diversity_screen import ranked_rows
from ensemble64 import EFFORT,require,symmetry,tasks
from conf33 import read,save,sha
from pool34 import stream
import fdprep_state_library as lib


def replay(directory,plan,permutations):
    jobs = list(tasks(plan))
    seal = read(directory/'all.seal.json')
    ids = [job['task_id'] for job in jobs]
    require(plan==read(directory/'plan.json') and seal['plan']==sha(directory/'plan.json') and
            read(directory/'all.json')==dict(tasks=jobs) and len(ids)==len(set(ids)) and
            set(ids)==set(seal['hashes']),'unexpected jobs')
    warm = read(directory/'warm.seal.json')
    require(warm['plan']==seal['plan'] and read(directory/'warm.json')==dict(tasks=jobs[:5]) and
            warm['hashes']=={k:[sha(directory/'warm/tasks'/k/f) for f in ('manifest.json','empirical_pool.json')] for k in ids[:5]},
            'warmup drift')
    m = read(directory/'all/batch_manifest.json')
    width = int(plan['flags'][plan['flags'].index('--max-inflight')+1])
    check_run_batches(directory,m,ids,width,16,None)
    require(m['grid_cache']['misses']==1 and m['grid_cache']['hits']==len(ids)-1,'unexpected grid churn')
    snapshots,ranked,ptx = {},[],set()
    effort = dict.fromkeys(EFFORT,0)
    for t,v in plan['prepared'].items():
        pool = []
        for j,c in enumerate(v['arms']['diverse2']):
            key = f'{t}_s42_r{j}_c{c}'
            conf = v['selected'][c]
            xyz,scores,_,cids,_,work,receptor = stream(directory,seal,key,conf,42+j*1000,chains=128,allow_underfill=True)
            folder = directory/'all/tasks'/key
            data = read(folder/'manifest.json')
            cfg = data['configuration']
            require(receptor==v['receptor_sha'] and cfg['search_execution']=='resident-mc' and
                    cfg['search_strategy']=='mc-chains@1' and cfg['backend']=='cuda' and cfg['optimizer']=='opt00' and
                    data['objective']['scorer']=='vina-pair-reference' and data['exit_code']==0 and
                    cfg['num_modes']==9 and cfg['mc_steps_per_chain']==30 and cfg['local_max_evaluations']==128 and
                    work['chains_requested']==128 and work['mc_proposals_requested']==3840 and
                    data['inputs']['ligand']['pdbqt_sha256']==conf['receipt']['pdbqt_sha256'] and np.isfinite(scores).all(),
                    'unexpected identity or work')
            snapshots[key] = signature(folder)
            ptx.add(data['cuda_execution']['ptx_sha256'])
            for field in effort:
                effort[field] += work[field]
            pool.extend((e,x,c,key,i) for e,x,i in zip(scores,xyz,cids,strict=True))
        ranked.extend(ranked_rows(t,42,pool,permutations[t]))
    require(len(ptx)==1 and len(snapshots)==len(ids) and 0<seal['wall']<1200,'invalid result')
    return snapshots,ranked,dict(width=width,ptx=ptx.pop(),wall=seal['wall'],ligands=len(permutations),
        tasks=len(ids),modes=len(ranked),batches=m['batches']['dispatched'],max_tasks=m['batches']['max_tasks'],
        grid_ms=m['grid_cache']['grid_build_ms_total'],wait_ms=m['stage_profile_ms']['resident_wait_snapshot'],**effort)


def report(root,binary,raw,out,digest,pilot):
    lib.pi.load_backend()
    log = raw/'attempts.jsonl'
    order = 'AB' if pilot else shared.ORDER
    options = shared.cohort(root,binary,64 if pilot else 16)
    meta = read(raw/'run.json')
    require(sha(log)==digest and meta['source']==sha(Path(shared.__file__)) and meta['order']==order and
            meta['binary']==sha(binary),'run drift')
    records = [json.loads(line) for line in log.read_text().splitlines()]
    require(len(records)==len(order),'missing runs')
    perms = {t:symmetry(v['smiles'])[1] for t,v in options['A']['prepared'].items()}
    out.mkdir()
    rows = []
    for i,(label,r) in enumerate(zip(order,records,strict=True)):
        d = raw/f'{i:02}-{label}'
        require(r==dict(index=i,label=label,run=sha(raw/'run.json'),seal=sha(d/'all.seal.json'),
                        batch=sha(d/'all/batch_manifest.json'),warm=sha(d/'warm.seal.json'),status='complete'),'attempt drift')
        current,ranked,stats = replay(d,options[label],perms)
        if not i:
            control,reference = current,ranked
            save(out/'ranked.csv',ranked)
        require(not i or stats['ptx']==rows[0]['ptx'],'PTX drift')
        drift = {field+'_drift':sum(v[field]!=control[k][field] for k,v in current.items())
                 for field in ('outputs','pool','effort','poses')}
        rows.append(dict(index=i,**stats,**drift,selection_drift=int(ranked!=reference)))
    save(out/'runs.csv',rows)
    summary = dict(n=len(perms),drift_runs=sum(any(v for k,v in r.items() if k.endswith('_drift')) for r in rows))
    if not pilot:
        summary.update(paired_cost([r['wall'] for r in rows],order))
    for width in (5,32):
        group = [r for r in rows if r['width']==width]
        summary[f'width{width}_ligands_per_s'] = sum(r['ligands'] for r in group)/sum(r['wall'] for r in group)
    save(out/'summary.csv',[summary])
    print(summary)
    return 3 if summary['drift_runs'] else 0


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','binary','raw','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument('--digest',required=True)
    p.add_argument('--pilot',action='store_true')
    raise SystemExit(report(**vars(p.parse_args())))
