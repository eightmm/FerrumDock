"""CH58: symmetry-aware output selection on frozen single/diverse2 GPU pools."""
import argparse
import csv
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from scipy.spatial.distance import cdist
import diversity_audit as audit
from diversity_timing import ARMS
import ensemble64 as en
from conf33 import read,save,select,sha
from pool34 import agreement,references


def fill(pool,perms):
    """G1 order, stable ties. Block only poses strictly within 2 Å of a winner."""
    ranked = sorted(pool,key=lambda p:p[0])
    xyz = np.stack([p[1] for p in ranked])
    n,atoms,_ = xyz.shape
    flat = xyz.reshape(n,-1)
    chosen = []
    blocked = np.zeros(n,dtype=bool)
    for i in range(n):
        if blocked[i]:
            continue
        chosen.append(ranked[i])
        if len(chosen)==9:
            break
        # One winner at a time, not a candidate x candidate x symmetry tensor.
        # Keep the same operand order as agreement() to match FP64 boundaries.
        for start in range(0,len(perms),32):
            variants = xyz[i,perms[start:start+32],:].reshape(-1,atoms*3)
            distances = cdist(flat[i+1:],variants,'sqeuclidean')/atoms
            blocked[i+1:] |= np.any(distances<4.,axis=1)
    return chosen


def indices(pool,poses):
    loc = {id(p):i for i,p in enumerate(pool)}
    return [loc[id(p)] for p in poses]


def compare(pool,perms,original,ref,reverse):
    perms = np.asarray(perms)
    ranked = sorted(pool,key=lambda p:p[0])
    _,distance = agreement(np.stack([p[1] for p in ranked]),perms)
    expected = audit.centers(distance)[:9]
    times = {'direct':[],'symmetric':[]}
    baseline = indices(ranked,original)
    # Alternate order for two adjacent pairs, with inputs/automorphisms ready.
    for arm in ('BAAB' if reverse else 'ABBA'):
        start = perf_counter_ns()
        poses = select(pool) if arm=='A' else fill(pool,perms)
        elapsed = perf_counter_ns()-start
        times['direct' if arm=='A' else 'symmetric'].append(elapsed)
        en.require(indices(ranked,poses)==(baseline if arm=='A' else expected),'selection replay drift')
    en.require(expected[0]==baseline[0]==0,'changed leader')
    def hit(i):
        return int(np.square(ranked[i][1]-ref).sum(axis=2).mean(axis=1).min()<=4.)
    result = dict(changed=int(expected!=baseline),direct_unique=len(audit.centers(distance[np.ix_(baseline,baseline)])),
                  symmetric_unique=len(expected),top1=hit(0),direct_count=len(baseline))
    for name,order in [('direct',baseline),('symmetric',expected)]:
        result[name+'_us'] = sum(times[name])/2000
        hits = [hit(i) for i in order]
        for k in (3,9):
            result[f'{name}_top{k}'] = max(hits[:k])
    return result


def summarize(rows,ids,split,arm):
    data = {(r['target'],r['seed']):r for r in rows}
    en.require(len(rows)==len(data) and set(data)=={(t,s) for t in ids for s in en.SEEDS},'incomplete fill panel')
    summary = dict(split=split,arm=arm,trials=len(rows),changed=sum(r['changed'] for r in rows),
                   top1=sum(r['top1'] for r in rows),direct_underfilled=sum(r['direct_count']<9 for r in rows),
                   symmetric_underfilled=sum(r['symmetric_unique']<9 for r in rows))
    for name in ('direct','symmetric'):
        summary[name+'_median_us'] = np.median([r[name+'_us'] for r in rows])
        summary[name+'_mean_unique'] = np.mean([r[name+'_unique'] for r in rows])
    for k in ('top3','top9'):
        a,b = 'direct_'+k,'symmetric_'+k
        summary[a],summary[b] = sum(r[a] for r in rows),sum(r[b] for r in rows)
        delta = [r[b]-r[a] for r in rows]
        summary[k+'_gains'],summary[k+'_losses'] = delta.count(1),delta.count(-1)
        groups = [(sum(data[t,s][b]-data[t,s][a] for s in en.SEEDS),len(en.SEEDS)) for t in ids]
        summary[k+'_low_pp'],summary[k+'_high_pp'] = en.bootstrap_ci_pp(groups,seed=20261226)
    return summary


def study(local,root,out):
    out.mkdir()
    trials,summary,ptx = [],[],set()
    for name,digest in audit.BANKS.items():
        directory = root/name
        en.require(sha(directory/'all.seal.json')==digest,'source drift')
        plan = read(directory/'plan.json')
        split = plan.get('split','dev')
        refs = {}
        def record(t,s,arm,pool,perms,chosen):
            if arm not in ARMS.values():
                return
            if t not in refs:
                v = plan['prepared'][t]
                mol,_ = en.symmetry(v['smiles'])
                refs[t] = references(local,'panel',t,v,mol,perms)
            trials.append(dict(split=split,target=t,seed=s,arm=arm,
                               **compare(pool,perms,chosen,refs[t],s%2)))
        results,kernel,_ = en.validated_trials(local,directory,observe=record)
        ptx.add(kernel)
        for r in trials[-len(plan['prepared'])*len(en.SEEDS)*2:]:
            old = results[r['target'],r['seed'],r['arm']]
            en.require((r['top1'],r['direct_top3'],r['direct_top9'])==(old['top1'],old['top3'],old['top9']),'reference drift')
    en.require(len(ptx)==1,'mixed PTX')
    roster = read(en.ROOT/'benchmarks/panel_v2/manifest.json')['targets']
    for split in ('dev','held_out'):
        ids = sorted(t for t,v in roster.items() if v['split']==split)
        for arm in ARMS.values():
            rows = [r for r in trials if r['split']==split and r['arm']==arm]
            summary.append(summarize(rows,ids,split,arm))
    save(out/'timings.csv',[{k:r.pop(k) for k in ('direct_us','symmetric_us')} | {k:r[k] for k in ('target','seed','arm')} for r in trials])
    save(out/'trials.csv',trials)
    save(out/'summary.csv',summary)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','out'):
        parser.add_argument(key,type=Path)
    study(**vars(parser.parse_args()))
