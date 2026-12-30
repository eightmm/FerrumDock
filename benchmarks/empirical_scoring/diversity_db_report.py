"""Independent CH63 PyArrow readback, including the full unfiltered empirical pool."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

FILES = {'poses_sdf':'poses.sdf','poses_pdbqt':'poses.pdbqt','scores_tsv':'scores.tsv',
         'manifest_json':'manifest.json','empirical_pool_json':'empirical_pool.json'}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def validate(files):
    m = json.loads(files['manifest_json'])
    pool = json.loads(files['empirical_pool_json'])
    require(m['status']=='completed' and m['exit_code']==0 and len(m['poses'])>0 and
            pool['pose_ranking']=='empirical-core-v1' and 0<len(pool['candidates'])<=20,'missing poses or pool')
    ids = [x['candidate_id'] for x in pool['candidates']]
    require(len(ids)==len(set(ids)) and all(p['candidate_id'] in ids for p in m['poses']),'pool identity drift')
    hashes = {name:hashlib.sha256(files[k].encode()).hexdigest() for k,name in FILES.items() if k!='manifest_json'}
    require({a['name']:a['sha256'] for a in m['artifacts']}=={name:d for name,d in hashes.items() if name!='empirical_pool.json'},
            'pose payload digest drift')
    # Box, objective, configuration and provenance are task identity too. Only timings may differ.
    identity = {k:v for k,v in m.items() if k!='timing_ms'}
    if m['cuda_execution']:
        timings = {'grid_upload_ms','grid_kernel_ms','grid_validate_dtoh_ms','htod_ms','kernel_ms','dtoh_ms'}
        identity['cuda_execution'] = {k:v for k,v in m['cuda_execution'].items() if k not in timings}
    # Canonical JSON distinguishes false from 0 and preserves signed zero.
    manifest = hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return dict(poses=m['poses'],effort=m['effort'],hashes=hashes,manifest=manifest,
                inputs=[m['inputs'][k]['fdmol_sha256'] for k in ('ligand','receptor')],
                ptx=(m['cuda_execution'] or {}).get('ptx_sha256'),seed=m['configuration']['seed'])


def rows(directory,database):
    if database:
        parquet = pq.ParquetFile(directory/'results.parquet')
        require(parquet.schema_arrow.names==['task_id','status','failure_kind','message','best_score','modes_written',
                                             'total_evaluations',*FILES],'unexpected DB schema')
        for batch in parquet.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                result = validate(row)
                require(row['status']=='completed' and row['modes_written']==len(result['poses']) and
                        row['total_evaluations']==result['effort']['total_evaluations'] and
                        row['failure_kind']=='' and row['message']=='','invalid DB metadata')
                # The column is full precision; the manifest, like the file arm, records six decimals.
                score = row['best_score']
                reported = result['poses'][0]['reported_score']
                require(type(score) is float and math.isfinite(score) and type(reported) in (int,float)
                        and float(f'{score:.6f}')==reported,
                        'DB best score drift')
                yield row['task_id'],result
    else:
        for d in (directory/'tasks').iterdir():
            yield d.name,validate({k:(d/name).read_bytes().decode() for k,name in FILES.items()})


def save(path,records):
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def packed_tasks(raw,meta):
    # CH63 recorded the plan and row order in run.json, but not separate
    # manifest hashes. Reproduce the pinned runner's first-seen packing.
    from ensemble64 import tasks
    indices = {}
    items = list(tasks(meta['plan']))
    for item in items:
        item['ligand_row'] = indices.setdefault(item.pop('ligand'),len(indices))
    require(list(indices)==meta['rows'],'packed ligand order drift')
    for name,group in [('warm',items[:5]),('all',items)]:
        require((raw/(name+'.json')).read_bytes()==json.dumps(dict(tasks=group)).encode(),
                f'{name} task manifest drift')
    return items


def report(raw,out,digest,smoke):
    log = raw/'attempts.jsonl'
    meta_bytes = (raw/'run.json').read_bytes()
    meta = json.loads(meta_bytes)
    order = 'AB' if smoke else 'ABBABAABABBABAABABBA'
    attempts = log.read_bytes()
    require(hashlib.sha256(attempts).hexdigest()==digest and meta['order']==order and
            meta['source']==sha(Path(__file__).with_name('diversity_database.py')), 'run identity drift')
    records = [json.loads(line) for line in attempts.splitlines()]
    require(len(records)==2*len(order) and meta['library']=={p.name:sha(p) for p in (raw/'library').iterdir()},'incomplete run')
    meta_hash = hashlib.sha256(meta_bytes).hexdigest()
    require(all(r['meta']==meta_hash for r in records),'run metadata drift')
    tasks = packed_tasks(raw,meta)
    expected = {t['task_id']:t for t in tasks}
    require(len(tasks)==len(expected)==128 and len({t['ligand_row'] for t in tasks})==32,'unexpected cohort')
    result = []
    kernels = set()
    for i,label in enumerate(order):
        directory = raw/f'{i:02}-{label}'
        db = label=='B'
        for j,name in enumerate(('warm','all')):
            r = records[2*i+j]
            d = directory/name
            require((r['index'],r['label'],r['name'],r['exit'])==(i,label,name,0)
                    and r['batch']==sha(d/'batch_manifest.json') and r['journal']==sha(d/'journal.jsonl')
                    and ('--result-db' in r['cmd'])==db and 0<r['wall']<300,'attempt drift')
            m = read(d/'batch_manifest.json')
            cfg = m['configuration']
            require(m['accounting']['completed']==(5 if j==0 else 128) and m['accounting']['pipeline_drained'] and
                    m['accounting']['credits_released'] and cfg['ordered_pair_gradients'] and cfg['backend']=='cuda'
                    and cfg['verify_overlap']==16 and cfg['max_inflight']==cfg['resident_stream_limit']==32 and
                    not any(m['scheduler_drain_max'].values()),'unexpected accounting')
            if db:
                require(m['result_db_format']=='text-empirical-pool-v1' and m['result_db_sha256']==sha(d/'results.parquet'),'DB drift')
            else:
                require(r['files']=={p.relative_to(d).as_posix():sha(p) for p in (d/'tasks').glob('*/*')},'artifact drift')
        current = {}
        for key,row in rows(d,db):
            require(key not in current and key in expected and row['seed']==expected[key]['seed'],'duplicate or wrong seed')
            work = row['effort']
            require(work['chains_requested']==128 and work['mc_proposals_requested']==3840 and
                    isinstance(row['ptx'],str) and len(row['ptx'])==64,'unexpected effort or CUDA backend')
            kernels.add(row['ptx'])
            current[key] = row
        require(set(current)==set(expected) and len(kernels)==1,'missing tasks or mixed PTX')
        if not i:
            baseline = current
        drift = sum(current[k]!=baseline[k] for k in expected)
        size = (d/'results.parquet').stat().st_size if db else sum(p.stat().st_size for p in (d/'tasks').glob('*/*'))
        result.append(dict(index=i,arm=label,wall=r['wall'],drift=drift,payload_bytes=size,
                           calls=sum(v['effort']['total_evaluations'] for v in current.values()),
                           commit_ack_ms=m['stage_profile_ms'].get('writer_commit_ack')))
    out.mkdir()
    save(out/'runs.csv',result)
    summary = dict(pairs=len(order)//2,drift=sum(r['drift'] for r in result))
    for arm in ('A','B'):
        group = [r for r in result if r['arm']==arm]
        summary[arm+'_ligands_per_s'] = 16*len(group)/sum(r['wall'] for r in group)
        summary[arm+'_bytes'] = np.median([r['payload_bytes'] for r in group])
    if not smoke:
        pairs = [{r['arm']:r['wall'] for r in result[i:i+2]} for i in range(0,len(order),2)]
        delta = np.array([100*(p['B']/p['A']-1) for p in pairs]).reshape(5,2)
        sampled = np.random.default_rng(20261226).integers(0,5,(10000,5))
        summary['overhead_pct'] = np.median(delta)
        summary['low_pct'],summary['high_pct'] = np.quantile(np.median(delta[sampled],axis=(1,2)),[.025,.975])
    save(out/'summary.csv',[summary])
    print(summary)
    return 3 if summary['drift'] else 0


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--digest',required=True)
    parser.add_argument('--smoke',action='store_true')
    sys.exit(report(**vars(parser.parse_args())))
