"""CH57: retained-pose diversity, not chain exploration or molecular validity."""
import argparse
import json
from pathlib import Path
import numpy as np
import diversity_timing as timing
import ensemble64 as en
from conf33 import read,save,sha
from pool34 import agreement

BANKS = {
    'expand1/gpu2':'88977f4d503098a21cd7d3ed2b292c2dc457fb95299502721e8ae9d04b17e739',
    'expand1/hgpu1':'6e8bcae79ad6cfec69cfd24428d867cd96325b8bec59de39d72553f84ff20c63',
    'expand-held1/gpu1':'ab943cfb019321b44b0e32455d1deec7b98873833a4434cebf7960f5ee3de862',
    'expand-held1/hgpu1':'139115fb6ab125ad7a1f5ee6321ca023e083b5ae0486590597024946511f5f82',
}
ARMS = ('single','energy4','energy8','diverse2','diverse4','diverse8')


def centers(distance):
    """Uncapped greedy suppression in score order; distances are squared Å."""
    keep = []
    blocked = np.zeros(len(distance),dtype=bool)
    for i in range(len(distance)):
        if not blocked[i]:
            keep.append(i)
            blocked |= distance[i]<4.
    return keep


def measure(pool,perms,chosen):
    ranked = sorted(pool,key=lambda p:p[0])
    _,dist = agreement(np.stack([p[1] for p in ranked]),perms)
    selected = {id(p) for p in chosen}
    indices = [i for i,p in enumerate(ranked) if id(p) in selected]
    en.require(len(indices)==len(chosen) and len(pool)>=20,'invalid pool or selection')
    keep = centers(dist)
    return dict(unique=len(keep),unique20=sum(i<20 for i in keep),
                unique_output=len(centers(dist[np.ix_(indices,indices)])))


def audit(local,root,out):
    out.mkdir()
    trials,summary,ptx = [],[],set()
    for name,digest in BANKS.items():
        d = root/name
        en.require(sha(d/'all.seal.json')==digest,'changed historical seal')
        measures = {}
        def record(t,s,a,pool,perms,chosen):
            measures[t,s,a] = measure(pool,perms,chosen)
        rows,kernel,plan = en.validated_trials(local,d,observe=record)
        ptx.add(kernel)
        split = plan.get('split','dev')
        trials.extend(dict(split=split,**r,**measures[k]) for k,r in rows.items())
    en.require(len(ptx)==1,'mixed PTX')
    meta = read(en.ROOT/'benchmarks/panel_v2/manifest.json')['targets']
    for split,count in [('dev',82),('held_out',39)]:
        ids = sorted(t for t,v in meta.items() if v['split']==split)
        rows = [r for r in trials if r['split']==split]
        lookup = {(r['target'],r['seed'],r['arm']):r for r in rows}
        en.require(len(ids)==count and len(lookup)==len(rows) and
                   set(lookup)=={(t,s,a) for t in ids for s in en.SEEDS for a in ARMS},'roster drift')
        for arm in ARMS:
            pairs = [(lookup[t,s,arm],lookup[t,s,'single']) for t in ids for s in en.SEEDS]
            row = dict(split=split,arm=arm,trials=len(pairs),ptx=next(iter(ptx)),
                       unequal_calls=sum(a['total_evaluations']!=b['total_evaluations'] for a,b in pairs))
            for field in ('top1','top9','pool','candidates',*en.EFFORT):
                row[field] = sum(a[field] for a,b in pairs)
            for field in ('unique','unique20','unique_output'):
                row[field] = sum(a[field] for a,b in pairs)/len(pairs)
                groups = [(sum(lookup[t,s,arm][field]-lookup[t,s,'single'][field] for s in en.SEEDS),len(en.SEEDS)) for t in ids]
                low,high = en.bootstrap_ci_pp(groups,seed=20261226)
                row[field+'_delta'] = sum(v for v,n in groups)/len(pairs)
                row[field+'_low'],row[field+'_high'] = low/100,high/100
            summary.append(row)
    save(out/'trials.csv',trials)
    save(out/'summary.csv',summary)


def paired_cost(times,order):
    en.require(len(times)==len(order)==20 and all(np.isfinite(x) and x>0 for x in times),'invalid timing denominator')
    blocks = len(times)//4
    for i in range(0,len(times),4):
        en.require(order[i:i+4] in ('ABBA','BAAB'),'unbalanced order')
    ratios = [dict(zip(order[i:i+2],times[i:i+2],strict=True)) for i in range(0,len(times),2)]
    costs = np.array([p['B']/p['A'] for p in ratios]).reshape(blocks,2)
    # Keep both adjacent pairs together when resampling a crossover block.
    samples = np.random.default_rng(20261226).integers(0,blocks,(10000,blocks))
    lo,hi = np.quantile(np.median(costs[samples],axis=(1,2)),[.025,.975])
    return dict(pairs=len(ratios),blocks=blocks,median_overhead_pct=100*(np.median(costs)-1),
                low_pct=100*(lo-1),high_pct=100*(hi-1))


def report(local,root,out,raw,binary,digest):
    plans = timing.prepare(root,binary)
    run = read(raw/'run.json')
    en.require(run['order']==timing.ORDER and run['source']==sha(Path(timing.__file__)) and
               run['binary']==sha(binary),'timing configuration drift')
    attempts = raw/'attempts.jsonl'
    en.require(sha(attempts)==digest,'attempts drift')
    rows = [json.loads(line) for line in attempts.read_text().splitlines()]
    en.require(len(rows)==len(timing.ORDER),'incomplete attempts')
    out.mkdir()
    records,ptx,controls = [],set(),{}
    for i,(label,r) in enumerate(zip(timing.ORDER,rows,strict=True)):
        d = raw/f'{i:02}-{label}'
        en.require(r==dict(index=i,label=label,status='complete',plan=sha(d/'plan.json'),
                           seal=sha(d/'all.seal.json'),warm=sha(d/'warm.seal.json')),'attempt drift')
        warm = read(d/'warm.seal.json')
        items = list(en.tasks(plans[label]))[:5]
        en.require(read(d/'warm.json')==dict(tasks=items) and warm['plan']==r['plan'] and
                   np.isfinite(warm['wall']) and warm['wall']>0 and warm['hashes']=={
                       t['task_id']:[sha(d/'warm/tasks'/t['task_id']/file) for file in ('manifest.json','empirical_pool.json')]
                       for t in items},'warm-up drift')
        results,kernel,_ = en.validated_trials(local,d,timing_plan=plans[label])
        ptx.add(kernel)
        seal = read(d/'all.seal.json')
        signature = {k:v[1] for k,v in seal['hashes'].items()}
        en.require(len(ptx)==1 and len(results)==8 and len(signature)==64,'unexpected workload')
        ref,baseline = controls.setdefault(label,(signature,results))
        records.append(dict(index=i,arm=timing.ARMS[label],wall=seal['wall'],warm=warm['wall'],
                            pool_drift=sum(v!=ref[k] for k,v in signature.items()),
                            trial_drift=sum(v!=baseline[k] for k,v in results.items()),
                            **{key:sum(v[key] for v in results.values()) for key in en.EFFORT}))
    save(out/'runs.csv',records)
    summary = paired_cost([r['wall'] for r in records],timing.ORDER)
    summary.update(binary=sha(binary),ptx=next(iter(ptx)),pool_drift=sum(r['pool_drift'] for r in records),
                   trial_drift=sum(r['trial_drift'] for r in records))
    for arm in timing.ARMS.values():
        group = [r for r in records if r['arm']==arm]
        summary[arm+'_median_s'] = np.median([r['wall'] for r in group])
        summary[arm+'_mean_calls'] = sum(r['total_evaluations'] for r in group)/len(group)
    save(out/'summary.csv',[summary])
    return 3 if summary['pool_drift'] or summary['trial_drift'] else 0


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='mode',required=True)
    for mode in ('audit','report'):
        sub = modes.add_parser(mode)
        for key in ('local','root','out')+(('raw','binary') if mode=='report' else ()):
            sub.add_argument(key,type=Path)
        if mode=='report':
            sub.add_argument('--digest',required=True)
    args = vars(p.parse_args())
    raise SystemExit({'audit':audit,'report':report}[args.pop('mode')](**args))
