"""Paired CH59/60 readback: exact effort, all published poses and retained pools."""
import argparse
import json
from pathlib import Path
import statistics
import diversity_batch as batch
import diversity_packed as packed
import diversity_timing as timing
from diversity_audit import paired_cost
from diversity_fill import fill
from conf33 import read,save,sha
from ensemble64 import require,tasks,validated_trials
import numpy as np


def signature(folder):
    m = read(folder/'manifest.json')
    artifacts = {a['name']:a['sha256'] for a in m['artifacts']}
    require(len(m['artifacts'])==3 and set(artifacts)=={'poses.sdf','poses.pdbqt','scores.tsv'} and
            all(sha(folder/k)==v for k,v in artifacts.items()),'published pose or score drift')
    return dict(effort=m['effort'],poses=m['poses'],pool=sha(folder/'empirical_pool.json'),outputs=artifacts)


def check_batch(m,expected,width,streams,overlap):
    cfg = m['configuration']
    require(cfg['backend']=='cuda' and cfg['resident_mc'] and cfg['ordered_pair_gradients'] and
            cfg['max_inflight']==width and cfg['resident_stream_limit']==streams and
            cfg.get('verify_overlap')==overlap and cfg.get('verify_overlap_receptors')==(4 if overlap else None),
            'execution configuration drift')
    batches = m.get('batches')
    require(isinstance(batches,dict) and 'workspace_oom_splits' in batches,'incomplete or retried batch')
    splits = batches['workspace_oom_splits']
    retries = batches.get('workspace_oom_exact_retries',0)
    grid_retries = batches.get('grid_oom_exact_retries',0)
    drain = m.get('scheduler_drain_max')
    fields = {'unfinished','running_batches','occupied_slots','grid_pins','pending_loads','work_bytes'}
    failures = m['grid_cache'].get('build_failures')
    require(isinstance(drain,dict) and set(drain)==fields and
            all(type(v) is int and v==0 for v in drain.values()) and
            type(failures) is int and failures==0,'incomplete drain or failed grid build')
    require([r['task_id'] for r in m['tasks']]==expected and all(r['status']=='completed' and
            type(r['attempts']) is int and r['attempts']==1
            for r in m['tasks']) and m['accounting']['completed']==len(expected) and
            m['accounting']['pipeline_drained'] is True and m['accounting']['credits_released'] is True and
            type(m['scheduler_drain_samples']) is int and m['scheduler_drain_samples']>0 and
            type(splits) is int and splits==0 and
            type(retries) is int and retries==0 and
            type(grid_retries) is int and grid_retries==0,'incomplete or retried batch')


def check_run_batches(directory,measured,expected,width,streams,overlap):
    check_batch(read(directory/'warm/batch_manifest.json'),expected[:5],width,streams,overlap)
    check_batch(measured,expected,width,streams,overlap)


def report(local,root,binary,raw,digest,out,mode):
    meta = read(raw/'run.json')
    log = raw/'attempts.jsonl'
    require(sha(log)==digest,'changed attempt log')
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    is_pack = mode!='width'
    order = 'AB' if mode=='smoke' else timing.ORDER
    require(meta['order']==order and len(entries)==len(order)*(2 if is_pack else 1),'missing attempts')
    if is_pack:
        plan,rows,items = packed.inputs(root,binary)
        require(meta['source']==sha(Path(packed.__file__)) and meta['plan']==plan and meta['rows']==rows and
                meta['library']=={p.name:sha(p) for p in (raw/'library').iterdir()},'library drift')
        plans = dict.fromkeys('AB',plan)
    else:
        require(meta['source']==sha(Path(batch.__file__)) and meta['binary']==sha(binary) and
                meta['parent']==sha(Path(timing.__file__)),'timing provenance drift')
        plans = batch.plans(root,binary)
        rows = None
        items = list(tasks(plans['A']))
    out.mkdir()
    records,ptx,baseline,selected = [],set(),{},{}
    expected = [t['task_id'] for t in items]
    require(len(set(expected))==len(expected)==64,'wrong task count')
    for i,arm in enumerate(order):
        d = (raw/f'{i:02}-{arm}').resolve()
        plan = plans[arm]
        manifest = d/'all/batch_manifest.json'
        m = read(manifest)
        if is_pack:
            for j,name in enumerate(('warm','all')):
                r = entries[2*i+j]
                cmd = [str(binary),*packed.flags(plan,raw/'library',arm),'--manifest',str(d/(name+'.json')),'--out-dir',str(d/name)]
                require((r['index'],r['arm'],r['name'],r['exit'],r['command'])==(i,arm,name,0,cmd) and
                        r['meta']==sha(raw/'run.json') and r['seal']==sha(d/(name+'.seal.json')) and
                        r['wall']==read(d/(name+'.seal.json'))['wall'] and r['batch']==sha(d/name/'batch_manifest.json'),
                        'packed attempt drift')
        else:
            require(entries[i]==dict(index=i,arm=arm,plan=sha(d/'plan.json'),status='complete',seal=sha(d/'all.seal.json'),
                                      warm=sha(d/'warm.seal.json'),batch=sha(manifest)),'width attempt drift')
        warm = read(d/'warm.seal.json')
        require(read(d/'warm.json')['tasks']==items[:5] and warm['plan']==sha(d/'plan.json') and
                warm['hashes']=={k:[sha(d/'warm/tasks'/k/f) for f in ('manifest.json','empirical_pool.json')]
                                 for k in expected[:5]},'warm-up drift')
        check_run_batches(d,m,expected,32 if is_pack or arm=='B' else 5,32 if is_pack else 16,
                          16 if is_pack and arm=='B' else None)
        winners = {}
        def observe(t,s,a,pool,perms,chosen):
            winners[t,s] = [(p[3],p[4]) for p in fill(pool,np.asarray(perms))]
        results,kernel,_ = validated_trials(local,d,timing_plan=plan,packed_rows=rows,observe=observe)
        ptx.add(kernel)
        require(len(ptx)==1 and len(results)==len(winners)==8 and all(len(v)==9 for v in winners.values()),'selection or PTX drift')
        actual = {k:signature(d/'all/tasks'/k) for k in expected}
        if not i:
            baseline,selected = actual,winners
        drift = {field+'_drift':sum(actual[k][field]!=baseline[k][field] for k in expected) for field in ('effort','poses','pool','outputs')}
        wall = read(d/'all.seal.json')['wall']
        require(0<wall<300,'invalid elapsed time')
        records.append(dict(index=i,arm=arm,wall=wall,ligands_per_s=8/wall,selection_drift=int(selected!=winners),**drift,
                            calls=sum(x['effort']['total_evaluations'] for x in actual.values()),
                            max_tasks=m['batches']['max_tasks'],batches=m['batches']['dispatched'],
                            grid_ms=m['grid_cache']['grid_build_ms_total'],wait_ms=m['stage_profile_ms']['resident_wait_snapshot']))
    save(out/'runs.csv',records)
    summary = dict(mode=mode,ptx=next(iter(ptx)),binary=sha(binary),drift_runs=sum(any(v for k,v in r.items() if k.endswith('_drift')) for r in records))
    if mode!='smoke':
        summary.update(paired_cost([r['wall'] for r in records],order))
    for arm in 'AB':
        for field in ('wall','ligands_per_s','calls','max_tasks','batches','grid_ms','wait_ms'):
            summary[arm+'_'+field] = statistics.median(r[field] for r in records if r['arm']==arm)
    save(out/'summary.csv',[summary])
    print(summary)
    return 3 if summary['drift_runs'] else 0


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','binary','raw','out'):
        p.add_argument(key,type=lambda x:Path(x).resolve())
    p.add_argument('--digest',required=True)
    p.add_argument('--mode',choices=('smoke','packed','width'),required=True)
    raise SystemExit(report(**vars(p.parse_args())))
