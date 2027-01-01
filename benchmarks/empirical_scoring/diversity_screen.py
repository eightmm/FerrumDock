"""Run or replay diverse2 at narrow/wide CUDA admission, then publish symmetry-filtered pose identities.

Panel v2 research driver. Selected coordinates stay in the sealed empirical pools.
The output is a ranked index, not a finalized result database.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import diversity_batch as batch
from diversity_batch_report import signature,check_run_batches
from diversity_fill import fill
from conf33 import launch,read,save,sha
from ensemble64 import require,tasks,validated_trials,SEEDS


def ranked_rows(target,seed,pool,perms):
    winners = fill(pool,np.asarray(perms))
    require(winners and winners[0] is min(pool,key=lambda x:x[0]),'changed leader')
    return [dict(target=target,seed=seed,rank=i,task_id=key,candidate_id=cid,conformer=c,ranking_key=score)
            for i,(score,_,c,key,cid) in enumerate(winners,1)]


def run(local,root,binary,out,width,replay,digest,against):
    plan = batch.plans(root,binary)['B' if width==32 else 'A']
    plan['seeds'] = SEEDS
    jobs = list(tasks(plan))
    ids = [j['task_id'] for j in jobs]
    require(len(ids)==len(set(ids))==320,'unexpected panel size')
    out.mkdir(mode=0o700)
    raw = replay or out
    if not replay:
        (out/'plan.json').write_text(json.dumps(plan))
        launch(binary,out,plan,jobs)
        digest = sha(out/'all.seal.json')
        print('seal',digest,flush=True)
    require(digest==sha(raw/'all.seal.json'),'untrusted raw input')
    m = read(raw/'all/batch_manifest.json')
    check_run_batches(raw,m,ids,width,16,None)
    index = []
    def observe(t,s,a,pool,perms,chosen):
        index.extend(ranked_rows(t,s,pool,perms))
    results,ptx,_ = validated_trials(local,raw,observe=observe,timing_plan=plan)
    require(len(results)==40 and len(index)<=360,'incomplete cohort')
    save(out/'ranked.csv',index)
    save(out/'trials.csv',list(results.values()))
    if against:
        expected = batch.plans(root,binary)['A']
        expected['seeds'] = SEEDS
        require(width==32 and expected==read(against/'plan.json'),'invalid narrow baseline')
        for file in ('ranked.csv','trials.csv'):
            require(sha(against/file)==sha(out/file),'narrow/wide drift: '+file)
    for k in ids:
        current = signature(raw/'all/tasks'/k)
        if against:
            require(current==signature(against/'all/tasks'/k),'artifact or effort drift: '+k)
    wall = read(raw/'all.seal.json')['wall']
    summary = dict(width=width,trials=len(results),stream_tasks=len(ids),output_modes=len(index),
                   wall=wall,trials_per_s=len(results)/wall,ptx=ptx,binary=sha(binary),seal=digest,
                   calls=sum(v['total_evaluations'] for v in results.values()),batches=m['batches']['dispatched'],
                   max_tasks=m['batches']['max_tasks'],grid_misses=m['grid_cache']['misses'],
                   ranked_sha=sha(out/'ranked.csv'),compared=bool(against))
    save(out/'summary.csv',[summary])
    print(summary)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','binary','out'):
        p.add_argument(key,type=lambda x:Path(x).resolve())
    p.add_argument('--width',type=int,required=True,choices=(5,32))
    p.add_argument('--against',type=Path)
    p.add_argument('--replay',type=Path)
    p.add_argument('--digest')
    args = p.parse_args()
    if bool(args.replay)!=bool(args.digest):
        p.error('replay needs an external seal')
    run(**vars(args))
